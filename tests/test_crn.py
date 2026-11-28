"""Numpy-only tests for the data generator, features and OpenMax port:  python tests/test_crn.py"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from crnpuea import signals as S
from crnpuea.openmax import fit_openmax, openmax_scores, open_set_predict, hazen_percentile

def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (("  " + info) if info else "")); return ok
res = []
rng = np.random.default_rng(0)

# 1. feature extractor shape + known values on a pure complex tone (no noise)
t = np.arange(S.BLOCK_LEN) / S.FS
tone = np.exp(2j * np.pi * 1e6 * t)[None, :]
f = S.block_features(tone)[0]
res.append(check("features shape (B,9)", S.block_features(np.vstack([tone, tone])).shape == (2, 9)))
res.append(check("tone: mean magnitude 1, variance 0", abs(f[0] - 1) < 1e-12 and abs(f[1]) < 1e-12))
res.append(check("tone: freq centroid near 1 MHz", abs(f[5] - 1e6) < 0.1e6, f"{f[5]:.0f} Hz"))

# 2. FSK collapse in 'matlab' mode vs corrected mode
s_m = S.baseband("KnownPUEA", rng, "matlab"); s_c = S.baseband("KnownPUEA", rng, "corrected")
res.append(check("'matlab' FSK mode: unit magnitude, std ~ 1.0002 (matches the author's MATLAB check)", np.allclose(np.abs(s_m), 1) and abs(np.std(s_m) - 1.0002) < 2e-3, f"std={np.std(s_m):.4f}"))
res.append(check("'matlab' FSK mode: every symbol aliases to one tone (s[n+1] = -s[n])", np.max(np.abs(s_m[1:] + s_m[:-1])) < 1e-6))
res.append(check("'corrected' FSK mode is not constant", np.std(s_c) > 0.1, f"std={np.std(s_c):.2f}"))

# 3. unit average power after fading normalisation, noise class has no signal
x = S.baseband("UnknownPUEA", rng) ; res.append(check("16QAM unit average power", abs(np.mean(np.abs(x) ** 2) - 1) < 0.15, f"{np.mean(np.abs(x)**2):.3f}"))
rel = [np.abs(h).std() / np.abs(h).mean() for h in (S.rayleigh_flat(rng) for _ in range(300))]
res.append(check("fading gain nearly constant over a signal (median relative std < 0.05)", np.median(rel) < 0.05, f"median {np.median(rel):.3f}"))
h_all = np.concatenate([S.rayleigh_flat(rng)[::400] for _ in range(2000)])
res.append(check("fading is Rayleigh-like: E|h|^2 ~ 1", abs(np.mean(np.abs(h_all) ** 2) - 1) < 0.1, f"{np.mean(np.abs(h_all)**2):.3f}"))

# 4. tiny dataset end to end (shapes, split sizes, unknown only in test, normalisation from train)
t0 = time.time()
D = S.make_dataset(n_per_class=8, seed=1, pseudo_per_snr=4, verbose=False)
res.append(check("dataset shapes", D["Xtr"].shape[1:] == (9, 32) and D["Xte"].shape[1:] == (9, 32)))
n_known = 8 * 3 * 5
res.append(check("split sizes 70/15/15 of known", len(D["Xtr"]) == int(n_known * .7) and len(D["Xva"]) == int(n_known * .15)))
res.append(check("test = known test + all unknown", int((D["yte"] == S.UNKNOWN_INDEX).sum()) == 8 * 5 and D["yte"].max() == 3))
res.append(check("no unknown label in train/val", D["ytr"].max() <= 2 and D["yva"].max() <= 2))
tr_flat = D["Xtr"].transpose(1, 0, 2).reshape(9, -1)
res.append(check("train features normalised (mean~0, std~1)", np.abs(tr_flat.mean(1)).max() < 1e-4 and np.abs(tr_flat.std(1, ddof=1) - 1).max() < 1e-3))
res.append(check("dataset has no NaN", not np.isnan(D["Xtr"]).any(), f"{time.time()-t0:.1f}s"))

# 5. OpenMax port on synthetic clusters: unknown cluster must get higher unknown score
K, dim = 3, 16
centers = rng.normal(0, 6, (K, dim))
def draw(c, n): return centers[c] + rng.normal(0, 1, (n, dim))
AVtr = np.vstack([draw(c, 400) for c in range(K)]); ytr = np.repeat(np.arange(K), 400)
def softmax_from_av(AV):  # fake classifier: softmax of negative distance to centers
    z = -np.linalg.norm(AV[:, None, :] - centers[None], axis=2); z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
Ptr = softmax_from_av(AVtr)
MAV, wp = fit_openmax(AVtr, ytr, Ptr.argmax(1), K, eta=20)
AVk = np.vstack([draw(c, 200) for c in range(K)]); AVu = rng.normal(0, 6, (600, dim)) + 12
om_k = openmax_scores(AVk, softmax_from_av(AVk), MAV, wp); om_u = openmax_scores(AVu, softmax_from_av(AVu), MAV, wp)
res.append(check("OpenMax: scores sum to 1", np.allclose(om_k.sum(1), 1)))
res.append(check("OpenMax: unknown score higher for far-away samples", om_u[:, -1].mean() > om_k[:, -1].mean(),
                 f"{om_u[:,-1].mean():.4f} vs {om_k[:,-1].mean():.4f}"))
delta = hazen_percentile(om_k[:, -1], 90)
pred = open_set_predict(om_u, delta, 3)
res.append(check("OpenMax: flags most far-away samples as unknown at 90th-percentile threshold", (pred == 3).mean() > 0.8, f"{(pred==3).mean():.2f}"))
res.append(check("hazen percentile matches MATLAB prctile on 1..10 (p=90 -> 9.5)", abs(hazen_percentile(np.arange(1, 11), 90) - 9.5) < 1e-9))
print("\n%d/%d passed" % (sum(res), len(res))); sys.exit(0 if all(res) else 1)
