"""Test problems (ZDT1, DTLZ2) and a tabulated benchmark wrapper."""
import numpy as np


def zdt1(x):
    x = np.asarray(x, float)
    f1 = x[0]
    g = 1.0 + 9.0 * np.mean(x[1:])
    return np.array([f1, g * (1.0 - np.sqrt(f1 / g))])


def zdt1_front(n=2000):
    f1 = np.linspace(0, 1, n)
    return np.column_stack([f1, 1 - np.sqrt(f1)])


def dtlz2(x, m=3):
    x = np.asarray(x, float)
    g = np.sum((x[m - 1:] - 0.5) ** 2)
    f = np.empty(m)
    for i in range(m):
        v = 1.0 + g
        for j in range(m - 1 - i):
            v *= np.cos(x[j] * np.pi / 2)
        if i > 0:
            v *= np.sin(x[m - 1 - i] * np.pi / 2)
        f[i] = v
    return f


def dtlz2_front(n=60):
    pts = []
    for a in np.linspace(0, 1, n):
        for b in np.linspace(0, 1, n):
            t1, t2 = a * np.pi / 2, b * np.pi / 2
            pts.append([np.cos(t1) * np.cos(t2), np.cos(t1) * np.sin(t2), np.sin(t1)])
    return np.array(pts)


class TabularProblem:
    """A fully enumerated benchmark: every genotype (tuple of category indices) has a stored
    objective vector. Objectives are min-max normalised to [0,1]; reference point 1.1."""

    def __init__(self, genotypes, objectives):
        self.G = np.asarray(genotypes, dtype=int)
        raw = np.asarray(objectives, dtype=float)
        self.lo, self.hi = raw.min(axis=0), raw.max(axis=0)
        span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        self.F = (raw - self.lo) / span
        self.cards = [int(self.G[:, j].max()) + 1 for j in range(self.G.shape[1])]
        self.lookup = {tuple(int(v) for v in g): i for i, g in enumerate(self.G)}
        self.m = self.F.shape[1]
        self.ref = np.full(self.m, 1.1)

    def __call__(self, g):
        return self.F[self.lookup[tuple(int(v) for v in g)]]

    def sample(self, rng):
        return self.G[rng.integers(len(self.G))].copy()
