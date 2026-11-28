"""Evaluate every configuration of a small, fully enumerated search space ONCE and store the objectives
(a tabulated benchmark, as in NAS-Bench). Resumable: rerun the command to continue after an interruption.
  python scripts/build_table.py --data data/crn_puea_matlab.npz --epochs 8 --device cpu
Use --max-configs 3 for a quick smoke test."""
import argparse, csv, itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from crnpuea.detector import evaluate_config

FEATURE_SETS = {"all": tuple(range(9)), "no_freq": (0, 1, 2, 3, 4, 7, 8),
                "no_cyclo": (0, 1, 2, 3, 4, 5, 6), "no_moments": (4, 5, 6, 7, 8)}
SPACE = [("conv1", [16, 32]), ("conv2", [32, 64]), ("gru", [32, 64, 128]), ("drop", [0.2, 0.4]),
         ("eta", [10, 30]), ("features", list(FEATURE_SETS))]

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", default="results/table.csv")
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--device", default="cpu"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-configs", type=int, default=None)
ap.add_argument("--n-seeds", type=int, default=3, help="training seeds averaged per configuration")
a = ap.parse_args()
D = {k: v for k, v in np.load(a.data, allow_pickle=True).items()}
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
grid = list(itertools.product(*[range(len(v)) for _, v in SPACE]))
cols = [n + "_i" for n, _ in SPACE] + ["f1", "f2", "f3", "f1_std", "f2_std", "test_open_set_accuracy",
                                          "test_unknown_recall", "test_auroc", "test_known_false_alarm", "seconds"]
done = set()
if os.path.exists(a.out):
    with open(a.out) as f:
        for row in csv.DictReader(f):
            done.add(tuple(int(row[n + "_i"]) for n, _ in SPACE))
new_file = not os.path.exists(a.out)
count = 0
with open(a.out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    if new_file:
        w.writeheader()
    for g in grid:
        if g in done:
            continue
        if a.max_configs is not None and count >= a.max_configs:
            break
        cfg = {n: SPACE[j][1][g[j]] for j, (n, _) in enumerate(SPACE)}
        cfg["features"] = FEATURE_SETS[cfg["features"]]
        runs = [evaluate_config(cfg, D, a.seed + k, a.epochs, a.lr, 32, a.device)[0] for k in range(a.n_seeds)]
        res = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        res["f1_std"] = float(np.std([r["f1"] for r in runs])); res["f2_std"] = float(np.std([r["f2"] for r in runs]))
        res["seconds"] = float(np.sum([r["seconds"] for r in runs]))
        w.writerow({**{n + "_i": g[j] for j, (n, _) in enumerate(SPACE)}, **{k: res[k] for k in cols if k in res}})
        f.flush(); count += 1
        print(f"[{len(done)+count}/{len(grid)}] {g} f1={res['f1']:.3f} f2={res['f2']:.3f} f3={res['f3']:.0f} "
              f"test_recall={res['test_unknown_recall']:.3f} ({res['seconds']:.0f}s)", flush=True)
print("done" if len(done) + count >= len(grid) else "partial: rerun to continue")
