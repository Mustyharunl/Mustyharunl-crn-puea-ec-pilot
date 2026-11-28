"""Train the thesis configuration with several random seeds on the SAME data and report the spread.
  python scripts/seed_sweep.py --data data/crn_puea_matlab.npz --seeds 0 1 2 3 4 5 6 7 8 9
Resumable per dataset: seeds already in results/seed_sweep_<dataset>.csv are skipped."""
import argparse, csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from crnpuea.detector import THESIS_CFG, evaluate_thesis
from crnpuea.signals import SNR_DB

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--device", default="cpu")
ap.add_argument("--drop-features", type=int, nargs="*", default=[], help="feature indices (0-8) to remove, e.g. 8 = Alpha Peak")
a = ap.parse_args()
stem = os.path.splitext(os.path.basename(a.data))[0]
out = a.out or f"results/seed_sweep_{stem}.csv"
D = {k: v for k, v in np.load(a.data, allow_pickle=True).items()}
cfg = dict(THESIS_CFG)
cfg["features"] = tuple(i for i in range(9) if i not in a.drop_features)
print("features used:", cfg["features"], flush=True)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
cols = ["seed", "closed_set_accuracy", "open_set_accuracy", "unknown_recall", "auroc", "known_false_alarm", "seconds"] + \
       [f"Pd_{s}" for s in SNR_DB] + [f"Pfa_{s}" for s in SNR_DB]
done = set()
if os.path.exists(out):
    for r in csv.DictReader(open(out)):
        if r.get("seed") not in (None, ""):
            done.add(int(r["seed"]))
new_file = not os.path.exists(out)
with open(out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    if new_file:
        w.writeheader()
    for seed in a.seeds:
        if seed in done:
            continue
        info, test = evaluate_thesis(cfg, D, seed=seed, epochs=a.epochs, lr=a.lr, device=a.device)
        row = dict(seed=seed, closed_set_accuracy=test["closed_set_accuracy"], open_set_accuracy=test["open_set_accuracy"],
                   unknown_recall=test["unknown_recall"], auroc=test["auroc"],
                   known_false_alarm=test["known_false_alarm"], seconds=info["seconds"])
        for s in SNR_DB:
            row[f"Pd_{s}"] = test["per_snr"][s]["Pd"]; row[f"Pfa_{s}"] = test["per_snr"][s]["Pfa"]
        w.writerow(row); f.flush()
        print(f"seed {seed}: closed {100*row['closed_set_accuracy']:.2f}%  open-set acc {100*row['open_set_accuracy']:.2f}%  "
              f"unknown recall {100*row['unknown_recall']:.2f}%  AUROC {row['auroc']:.4f}  ({row['seconds']:.0f}s)", flush=True)
rows = [r for r in csv.DictReader(open(out)) if r.get("open_set_accuracy") not in (None, "")]
print(f"\nsummary over {len(rows)} seeds   (file: {out})")
for k in ("closed_set_accuracy", "open_set_accuracy", "unknown_recall", "auroc", "known_false_alarm"):
    v = np.array([float(r[k]) for r in rows])
    print(f"  {k:20s} mean {v.mean():.4f}  std {v.std(ddof=1) if len(v)>1 else 0:.4f}  min {v.min():.4f}  median {np.median(v):.4f}  max {v.max():.4f}")
