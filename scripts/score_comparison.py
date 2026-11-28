"""Train the thesis detector with several seeds and compare four open-set scores on the SAME trained network:
OpenMax-style (thesis), max-softmax, energy, Mahalanobis. Shows whether the run-to-run instability comes from
the network's representation or from the OpenMax scoring. Threshold for every score = 90th percentile of the
known validation scores (same rule as the thesis).
  python scripts/score_comparison.py --data data/crn_puea_matlabdata.npz --seeds 0 1 2 3 4"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from crnpuea.detector import THESIS_CFG, build_model, train_model, extract
from crnpuea.openmax import fit_openmax, openmax_scores, hazen_percentile
from crnpuea.scoring import msp_score, energy_score, fit_mahalanobis, mahalanobis_score
from crnpuea.signals import UNKNOWN_INDEX

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--device", default="cpu"); ap.add_argument("--out", default=None)
a = ap.parse_args()
D = {k: v for k, v in np.load(a.data, allow_pickle=True).items()}
ytr, yva, yte = [np.asarray(D[k]).astype(np.int64) for k in ("ytr", "yva", "yte")]
out = a.out or f"results/score_comparison_{os.path.splitext(os.path.basename(a.data))[0]}.csv"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
METHODS = ["openmax", "msp", "energy", "mahalanobis"]
rows = []


def all_scores(model, X, om_stats, mh_stats):
    P, A = extract(model, X, a.device)
    with torch.no_grad():
        L = model.fc2(F.relu(torch.as_tensor(A, dtype=torch.float32))).numpy()
    return dict(openmax=openmax_scores(A, P, om_stats[0], om_stats[1])[:, -1], msp=msp_score(P),
                energy=energy_score(L), mahalanobis=mahalanobis_score(A, mh_stats))


for seed in a.seeds:
    torch.manual_seed(seed)                                   # seed BEFORE the weights are initialised
    model = train_model(build_model(THESIS_CFG), D["Xtr"], ytr, D["Xva"], yva, a.epochs, a.lr, 32, seed, device=a.device)
    P_tr, A_tr = extract(model, D["Xtr"], a.device)
    om_stats = fit_openmax(A_tr, ytr, P_tr.argmax(1), 3, eta=THESIS_CFG["eta"])
    mh_stats = fit_mahalanobis(A_tr, ytr, 3)
    S_va = all_scores(model, D["Xva"], om_stats, mh_stats)
    S_te = all_scores(model, D["Xte"], om_stats, mh_stats)
    unk = yte == UNKNOWN_INDEX
    line = []
    for m in METHODS:
        delta = hazen_percentile(S_va[m], 90)
        rec = float((S_te[m][unk] > delta).mean()); fa = float((S_te[m][~unk] > delta).mean())
        auc = float(roc_auc_score(unk.astype(int), S_te[m]))
        rows.append(dict(seed=seed, method=m, auroc=auc, unknown_recall=rec, known_false_alarm=fa))
        line.append(f"{m}: AUROC {auc:.3f} recall {100*rec:.1f}%")
    print(f"seed {seed}:  " + "  |  ".join(line), flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "method", "auroc", "unknown_recall", "known_false_alarm"])
        w.writeheader(); w.writerows(rows)
print(f"\nsummary over {len(a.seeds)} seeds (file: {out})")
print(f"{'method':12s} {'AUROC mean':>11s} {'std':>7s} {'min':>7s} | {'recall mean':>11s} {'std':>7s} {'min':>7s}")
for m in METHODS:
    au = np.array([r["auroc"] for r in rows if r["method"] == m]); rc = np.array([r["unknown_recall"] for r in rows if r["method"] == m])
    print(f"{m:12s} {au.mean():11.3f} {au.std(ddof=1) if len(au)>1 else 0:7.3f} {au.min():7.3f} | {rc.mean():11.3f} {rc.std(ddof=1) if len(rc)>1 else 0:7.3f} {rc.min():7.3f}")
