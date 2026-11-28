"""Plain-python tests (no pytest needed):  python tests/run_tests.py"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from ec.indicators import hypervolume, nondominated_mask
from ec.problems import zdt1, zdt1_front, dtlz2, dtlz2_front, TabularProblem
from ec.algorithms import (CountingEvaluator, nsga2, sbx_pm_variation, make_int_variation, random_search,
                           weighted_sum_de, de_minimize, BudgetExhausted, fast_nd_sort, crowding_distance)

def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (("  " + info) if info else ""))
    return ok

results = []

# --- hypervolume against analytic / hand-computed values
results.append(check("hv2d hand example", abs(hypervolume(np.array([[1, 3], [2, 2], [3, 1]]), [4, 4]) - 6.0) < 1e-12))
results.append(check("hv3d single point", abs(hypervolume(np.array([[1, 1, 1]]), [2, 2, 2]) - 1.0) < 1e-12))
results.append(check("hv3d two points", abs(hypervolume(np.array([[1, 1, 1.5], [1.5, 1.5, 1]]), [2, 2, 2]) - 0.625) < 1e-12,
                     "expected 0.625"))
hv_true = hypervolume(zdt1_front(4000), [1.1, 1.1])
results.append(check("hv2d ZDT1 true front vs analytic 0.876667", abs(hv_true - 0.876667) < 2e-3, f"got {hv_true:.5f}"))

# --- non-dominated sort and crowding
F = np.array([[1, 5], [2, 3], [3, 4], [4, 1], [5, 5]], float)
fr = fast_nd_sort(F)
results.append(check("non-dominated sort fronts", [sorted(x.tolist()) for x in fr] == [[0, 1, 3], [2], [4]]))
cd = crowding_distance(F[fr[0]])
results.append(check("crowding boundary points infinite", np.isinf(cd[0]) and np.isinf(cd[2]) and np.isfinite(cd[1])))

# --- NSGA-II on ZDT1 (10 variables, 15000 evaluations; 30 variables needs far more evaluations)
N = 10
rng = np.random.default_rng(0)
ev = CountingEvaluator(zdt1, 15000, integer=False)
nsga2(ev, lambda r: r.random(N), sbx_pm_variation(N), 100, rng)
Fa = np.array(ev.order_f); Fa = Fa[nondominated_mask(Fa)]
hv = hypervolume(Fa, [1.1, 1.1])
results.append(check("NSGA-II ZDT1 reaches >=98% of true-front HV", hv / hv_true >= 0.98, f"ratio {hv/hv_true:.4f}, evals {ev.used}"))
ev_r = CountingEvaluator(zdt1, 15000, integer=False)
random_search(ev_r, lambda r: r.random(N), np.random.default_rng(0))
Fr = np.array(ev_r.order_f); hv_r = hypervolume(Fr[nondominated_mask(Fr)], [1.1, 1.1])
results.append(check("NSGA-II beats random search on ZDT1", hv > 5 * hv_r, f"{hv/hv_true:.3f} vs {hv_r/hv_true:.3f}"))

# --- NSGA-II on DTLZ2 (3 objectives)
ev3 = CountingEvaluator(dtlz2, 20000, integer=False)
nsga2(ev3, lambda r: r.random(12), sbx_pm_variation(12), 100, np.random.default_rng(1))
F3 = np.array(ev3.order_f); F3 = F3[nondominated_mask(F3)]
hv3 = hypervolume(F3, [1.1] * 3); hv3_true = hypervolume(dtlz2_front(80), [1.1] * 3)
results.append(check("NSGA-II DTLZ2 reaches >=90% of true-front HV", hv3 / hv3_true >= 0.90, f"ratio {hv3/hv3_true:.4f}"))

# --- DE minimises the sphere function
sphere = lambda x: float(np.sum((x - 0.3) ** 2))
class Cnt:  # budget guard for DE
    def __init__(s, n): s.n = n; s.k = 0
    def __call__(s, x):
        if s.k >= s.n: raise BudgetExhausted
        s.k += 1; return sphere(x)
xb, fb = de_minimize(Cnt(6000), np.zeros(10), np.ones(10), 40, np.random.default_rng(2))
results.append(check("DE minimises 10-D sphere", fb < 1e-6, f"best {fb:.2e}"))

# --- tabular problem + integer operators + weighted-sum DE end to end
cards = [2, 2, 3, 2, 2, 4]
import itertools
G = np.array(list(itertools.product(*[range(c) for c in cards])))
r0 = np.random.default_rng(3)
obj = np.column_stack([r0.random(len(G)), r0.random(len(G)), G.sum(axis=1) + r0.random(len(G))])
tp = TabularProblem(G, obj)
for name, runner in [
    ("nsga2", lambda ev, r: nsga2(ev, tp.sample, make_int_variation(tp.cards), 8, r)),
    ("random", lambda ev, r: random_search(ev, tp.sample, r)),
    ("wsum_de", lambda ev, r: weighted_sum_de(ev, tp.cards, tp.m, r)),
]:
    ev = CountingEvaluator(tp, 40)
    runner(ev, np.random.default_rng(4))
    results.append(check(f"tabular run '{name}' uses its budget without exceeding it", 20 <= ev.used <= 40, f"used {ev.used}/40"))

print("\n%d/%d passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
