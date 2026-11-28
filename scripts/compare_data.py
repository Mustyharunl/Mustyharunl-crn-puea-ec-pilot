"""Print per-class, per-SNR mean RAW feature values for one or two datasets (e.g. MATLAB export vs Python port).
  python scripts/compare_data.py data/crn_puea_matlabdata.npz data/crn_puea_matlab.npz"""
import sys
import numpy as np
NAMES = ["Mean", "Var", "Skew", "Kurt", "PeakP", "FCent", "FSpread", "CycStr", "AlphaPk"]
CLS = ["KnownPUEA", "Noise", "PU", "UnknownPUEA"]
for path in sys.argv[1:]:
    D = np.load(path, allow_pickle=True)
    mu, sd = D["mu"].reshape(1, 9, 1), D["sd"].reshape(1, 9, 1)
    print(f"\n=== {path}   (pooled train mean / std per feature, raw units)")
    print("mean:", " ".join(f"{v:10.4g}" for v in D["mu"].ravel()))
    print("std :", " ".join(f"{v:10.4g}" for v in D["sd"].ravel()))
    print(f"{'class':12s} {'SNR':>4s}  " + " ".join(f"{n:>10s}" for n in NAMES))
    for c, name in enumerate(CLS):
        X, y, snr = (D["Xte"], D["yte"], D["snr_te"]) if c == 3 else (D["Xtr"], D["ytr"], D["snr_tr"])
        for s in sorted(set(snr.tolist())):
            m = (y == c) & (snr == s)
            if m.sum() == 0:
                continue
            raw = X[m] * sd + mu                      # (n, 9, 32) back to raw units
            print(f"{name:12s} {s:+4d}  " + " ".join(f"{v:10.4g}" for v in raw.mean(axis=(0, 2))))
