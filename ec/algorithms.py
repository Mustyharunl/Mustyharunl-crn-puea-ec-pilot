"""NSGA-II, differential evolution (DE/rand/1/bin), random search and a weighted-sum-DE baseline.
All optimisers count *unique* evaluations (results are cached, as in tabulated NAS benchmarks)."""
import numpy as np
from .indicators import nondominated_mask


class BudgetExhausted(Exception):
    pass


class CountingEvaluator:
    """Wraps an objective function; counts unique evaluations; raises BudgetExhausted when spent."""

    def __init__(self, fn, budget, integer=True):
        self.fn, self.budget, self.integer = fn, int(budget), integer
        self.cache, self.order_x, self.order_f = {}, [], []

    @property
    def used(self):
        return len(self.cache)

    def key(self, x):
        if self.integer:
            return tuple(int(round(v)) for v in x)
        return tuple(np.asarray(x, float).tolist())

    def __call__(self, x):
        k = self.key(x)
        if k in self.cache:
            return self.cache[k]
        if len(self.cache) >= self.budget:
            raise BudgetExhausted
        f = np.asarray(self.fn(x), dtype=float)
        self.cache[k] = f
        self.order_x.append(np.asarray(x).copy())
        self.order_f.append(f)
        return f


# ----------------------------------------------------------------------------- NSGA-II
def fast_nd_sort(F):
    F = np.asarray(F, float)
    n = len(F)
    dominated_by = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if np.all(F[i] <= F[j]) and np.any(F[i] < F[j]):
                dominated_by[i].append(j); dom_count[j] += 1
            elif np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                dominated_by[j].append(i); dom_count[i] += 1
    fronts, cur = [], [i for i in range(n) if dom_count[i] == 0]
    while cur:
        fronts.append(np.array(cur))
        nxt = []
        for i in cur:
            for j in dominated_by[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        cur = nxt
    return fronts


def crowding_distance(F):
    F = np.asarray(F, float)
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        d[:] = np.inf
        return d
    for k in range(m):
        o = np.argsort(F[:, k], kind="stable")
        d[o[0]] = d[o[-1]] = np.inf
        span = F[o[-1], k] - F[o[0], k]
        if span <= 0:
            continue
        d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return d


def _rank_crowd(F):
    rank = np.zeros(len(F), dtype=int)
    crowd = np.zeros(len(F))
    for r, fr in enumerate(fast_nd_sort(F)):
        rank[fr] = r
        crowd[fr] = crowding_distance(F[fr])
    return rank, crowd


def _tournament(rank, crowd, rng):
    a, b = rng.integers(len(rank), size=2)
    if rank[a] != rank[b]:
        return a if rank[a] < rank[b] else b
    return a if crowd[a] >= crowd[b] else b


def _try_eval(evaluate, x):
    """Return (f, is_new). Duplicates return the cached value with is_new=False."""
    n0 = evaluate.used
    f = evaluate(x)
    return f, evaluate.used > n0


def nsga2(evaluate, sample, vary, pop_size, rng, max_stall=2000):
    """Run NSGA-II until `evaluate` raises BudgetExhausted (swallowed here)."""
    X, F = [], []
    try:
        guard = 0
        while len(X) < pop_size and guard < 100 * pop_size:
            x = sample(rng); guard += 1
            f, new = _try_eval(evaluate, x)
            if new:
                X.append(x); F.append(f)
        F = np.array(F)
        stall = 0
        while stall < max_stall:
            rank, crowd = _rank_crowd(F)
            off_x, off_f = [], []
            tries = 0
            while len(off_x) < pop_size and tries < 20 * pop_size:
                tries += 1
                p1, p2 = _tournament(rank, crowd, rng), _tournament(rank, crowd, rng)
                for c in vary(X[p1], X[p2], rng):
                    f, new = _try_eval(evaluate, c)
                    if new:
                        off_x.append(c); off_f.append(f)
            if not off_x:
                stall += 1
                x = sample(rng)
                f, new = _try_eval(evaluate, x)
                if new:
                    off_x, off_f = [x], [f]
                else:
                    continue
            stall = 0
            Xall, Fall = X + off_x, np.vstack([F, np.array(off_f)])
            keep = []
            for fr in fast_nd_sort(Fall):
                if len(keep) + len(fr) <= pop_size:
                    keep.extend(fr.tolist())
                else:
                    cd = crowding_distance(Fall[fr])
                    keep.extend(fr[np.argsort(-cd, kind="stable")][: pop_size - len(keep)].tolist())
                    break
            X, F = [Xall[i] for i in keep], Fall[keep]
    except BudgetExhausted:
        pass


# ----------------------------------------------------------------------------- variation
def make_int_variation(cards, pc=0.9):
    """Uniform crossover + random-reset mutation for categorical (integer) genotypes."""
    cards = list(cards)
    pm = 1.0 / len(cards)

    def vary(p1, p2, rng):
        c1, c2 = np.array(p1, int), np.array(p2, int)
        if rng.random() < pc:
            mask = rng.random(len(cards)) < 0.5
            c1[mask], c2[mask] = np.array(p2, int)[mask], np.array(p1, int)[mask]
        for c in (c1, c2):
            for j, k in enumerate(cards):
                if rng.random() < pm:
                    c[j] = rng.integers(k)
        return [c1, c2]
    return vary


def sbx_pm_variation(n, eta_c=15.0, eta_m=20.0, pc=0.9):
    """Real-coded SBX crossover + polynomial mutation on [0,1]^n (for ZDT/DTLZ tests)."""
    def vary(p1, p2, rng):
        c1, c2 = np.array(p1, float), np.array(p2, float)
        if rng.random() < pc:
            for i in range(n):
                if rng.random() < 0.5 and abs(p1[i] - p2[i]) > 1e-14:
                    u = rng.random()
                    beta = (2 * u) ** (1 / (eta_c + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                    c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
                    c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])
        for c in (c1, c2):
            for i in range(n):
                if rng.random() < 1.0 / n:
                    u = rng.random()
                    d = (2 * u) ** (1 / (eta_m + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta_m + 1))
                    c[i] = c[i] + d
        return [np.clip(c1, 0, 1), np.clip(c2, 0, 1)]
    return vary


# ----------------------------------------------------------------------------- DE
def de_minimize(f, lower, upper, pop_size, rng, F=0.5, CR=0.9, decode=None, max_gen=100000):
    """DE/rand/1/bin. f(decoded x) -> scalar; stops when f raises BudgetExhausted."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    d = len(lower)
    dec = decode or (lambda z: z)
    pop = lower + rng.random((pop_size, d)) * (upper - lower)
    fit = np.full(pop_size, np.inf)
    try:
        for i in range(pop_size):
            fit[i] = f(dec(pop[i]))
        for _ in range(max_gen):
            for i in range(pop_size):
                r = rng.choice([j for j in range(pop_size) if j != i], 3, replace=False)
                mutant = np.clip(pop[r[0]] + F * (pop[r[1]] - pop[r[2]]), lower, upper)
                cross = rng.random(d) < CR
                cross[rng.integers(d)] = True
                trial = np.where(cross, mutant, pop[i])
                ft = f(dec(trial))
                if ft <= fit[i]:
                    pop[i], fit[i] = trial, ft
    except BudgetExhausted:
        pass
    i = int(np.argmin(fit))
    return pop[i], float(fit[i])


# ----------------------------------------------------------------------------- baselines
def random_search(evaluate, sample, rng, max_draws=1000000):
    try:
        for _ in range(max_draws):
            evaluate(sample(rng))
    except BudgetExhausted:
        pass


def weight_vectors(m, k):
    """k roughly evenly spread weight vectors on the simplex (2 or 3 objectives)."""
    if m == 2:
        w = np.linspace(0.0, 1.0, k)
        return np.column_stack([w, 1 - w])
    n = 1
    while (n + 1) * (n + 2) // 2 < k:
        n += 1
    pts = np.array([[i / n, j / n, (n - i - j) / n] for i in range(n + 1) for j in range(n + 1 - i)])
    return pts[np.linspace(0, len(pts) - 1, k).astype(int)]


def weighted_sum_de(evaluate, cards, m, rng, k_weights=4, pop_size=6):
    """Weighted-sum scalarisation minimised by DE; the budget is split equally across weights."""
    W = weight_vectors(m, k_weights)
    per = max(1, evaluate.budget // len(W))
    cards_arr = np.array(cards)
    upper, lower = cards_arr - 1e-9, np.zeros(len(cards))
    decode = lambda z: np.minimum(np.floor(z), cards_arr - 1).astype(int)
    for w in W:
        cap = min(evaluate.used + per, evaluate.budget)

        def scalar(g, w=w, cap=cap):
            if evaluate.used >= cap and evaluate.key(g) not in evaluate.cache:
                raise BudgetExhausted
            return float(np.dot(w, evaluate(g)))
        de_minimize(scalar, lower, upper, min(pop_size, per), rng, decode=decode)
        if evaluate.used >= evaluate.budget:
            break


def archive_front(evaluate):
    F = np.array(evaluate.order_f)
    return F[nondominated_mask(F)]
