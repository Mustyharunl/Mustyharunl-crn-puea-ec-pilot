"""Train the thesis configuration on the Python-generated data and compare with the MATLAB results.
  python scripts/fidelity_check.py --data data/crn_puea_matlab.npz --device cpu
Thesis reference values: closed-set 99.96 %, open-set accuracy 92.40 %, unknown recall 92.9 % (4646/5000), AUROC 0.98."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from crnpuea.detector import THESIS_CFG, build_model, train_model, extract, n_params
from crnpuea.openmax import fit_openmax, openmax_scores, open_set_predict, hazen_percentile
from crnpuea.metrics import summarize
from crnpuea.signals import UNKNOWN_INDEX, SNR_DB

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--device", default="cpu")
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
D = {k: v for k, v in np.load(a.data, allow_pickle=True).items()}
import torch
torch.manual_seed(a.seed)                      # seed BEFORE the weights are initialised
model = build_model(THESIS_CFG)
print("parameters:", n_params(model))
model = train_model(model, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, 1e-4, 32, a.seed, device=a.device)
P_tr, A_tr = extract(model, D["Xtr"], a.device)
print("training accuracy: %.2f%%" % (100 * (P_tr.argmax(1) == D["ytr"]).mean()))
MAV, wp = fit_openmax(A_tr, D["ytr"], P_tr.argmax(1), 3, eta=20)
for c, (shape, scale) in enumerate(wp):
    print(f"class {c}: Weibull shape={shape:.4f} scale={scale:.4f}")
P_va, A_va = extract(model, D["Xva"], a.device)
delta = hazen_percentile(openmax_scores(A_va, P_va, MAV, wp)[:, -1], 90)
P_te, A_te = extract(model, D["Xte"], a.device)
om = openmax_scores(A_te, P_te, MAV, wp)
known = D["yte"] != UNKNOWN_INDEX
print("closed-set accuracy (known test only): %.2f%%" % (100 * (P_te[known].argmax(1) == D["yte"][known]).mean()))
pred = open_set_predict(om, delta, UNKNOWN_INDEX)
r = summarize(D["yte"], pred, om[:, -1], D["snr_te"])
print("open-set accuracy (all test): %.2f%%   unknown recall: %.2f%% (%d/%d)   known false alarm: %.2f%%   AUROC: %.4f"
      % (100 * r["open_set_accuracy"], 100 * r["unknown_recall"], round(r["unknown_recall"] * r["n_unknown"]),
         r["n_unknown"], 100 * r["known_false_alarm"], r["auroc"]))
print("SNR   Pd      Pfa")
for s in SNR_DB:
    print(f"{s:+3d}  {r['per_snr'][s]['Pd']:.4f}  {r['per_snr'][s]['Pfa']:.4f}")
