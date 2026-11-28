"""Compare NSGA-II, weighted-sum DE and random search on the tabulated benchmark.
  python scripts/run_search.py --table results/table.csv --budget 40 --runs 30"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare
from ec.problems import TabularProblem
from ec.algorithms import CountingEvaluator, nsga2, make_int_variation, random_search, weighted_sum_de
from ec.indicators import hypervolume, nondominated_mask

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True); ap.add_argument("--budget", type=int, default=40)
ap.add_argument("--runs", type=int, default=30); ap.add_argument("--pop", type=int, default=8)
ap.add_argument("--out-prefix", default=None)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.table)))
gcols = [c for c in rows[0] if c.endswith("_i")]
G = np.array([[int(r[c]) for c in gcols] for r in rows])
Fraw = np.array([[float(r["f1"]), float(r["f2"]), float(r["f3"])] for r in rows])
mock = "mock" in os.path.basename(a.table).lower()
prefix = a.out_prefix or ("results/MOCK_" if mock else "results/")
prob = TabularProblem(G, Fraw)
print(f"table: {len(G)} configurations, cards={prob.cards}" + ("   *** MOCK DATA: not a result ***" if mock else ""))
hv_full = hypervolume(prob.F[nondominated_mask(prob.F)], prob.ref)
vary = make_int_variation(prob.cards)
algos = {
    "NSGA-II": lambda ev, r: nsga2(ev, prob.sample, vary, a.pop, r),
    "WeightedSum-DE": lambda ev, r: weighted_sum_de(ev, prob.cards, prob.m, r),
    "Random": lambda ev, r: random_search(ev, prob.sample, r),
}
checkpoints = list(range(5, a.budget + 1, 5))
final, curves = {k: [] for k in algos}, {k: [] for k in algos}
for run in range(a.runs):
    for name, fn in algos.items():
        ev = CountingEvaluator(prob, a.budget)
        fn(ev, np.random.default_rng(1000 * run + 7))
        Fo = np.array(ev.order_f)
        curves[name].append([hypervolume(Fo[:k], prob.ref) / hv_full for k in checkpoints])
        final[name].append(hypervolume(Fo, prob.ref) / hv_full)
print(f"\nfinal hypervolume as a fraction of the true front's ({a.runs} runs, budget {a.budget} of {len(G)}):")
for k, v in final.items():
    print(f"  {k:15s} mean {np.mean(v):.4f}  median {np.median(v):.4f}  std {np.std(v):.4f}")
names = list(algos)
print("\nFriedman test across the three methods: p = %.4g" % friedmanchisquare(*[final[n] for n in names]).pvalue)
for other in names[1:]:
    d = np.array(final["NSGA-II"]) - np.array(final[other])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    print(f"Wilcoxon signed-rank, NSGA-II vs {other}: p = {p:.4g}  (mean difference {d.mean():+.4f})")
os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
with open(prefix + "search_final_hv.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["run"] + names)
    for i in range(a.runs):
        w.writerow([i] + [final[n][i] for n in names])
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in names:
    m, s = np.mean(curves[n], 0), np.std(curves[n], 0)
    ax[0].plot(checkpoints, m, marker="o", label=n); ax[0].fill_between(checkpoints, m - s, m + s, alpha=0.15)
ax[0].set_xlabel("unique evaluations"); ax[0].set_ylabel("hypervolume / true-front hypervolume"); ax[0].legend()
ax[1].boxplot([final[n] for n in names]); ax[1].set_xticklabels(names); ax[1].set_ylabel("final hypervolume ratio")
fig.suptitle(("MOCK DATA - NOT A RESULT - " if mock else "") + f"tabulated benchmark ({len(G)} configs), budget {a.budget}")
fig.tight_layout(); fig.savefig(prefix + "search_hv.png", dpi=150)
print("wrote", prefix + "search_final_hv.csv", "and", prefix + "search_hv.png")
