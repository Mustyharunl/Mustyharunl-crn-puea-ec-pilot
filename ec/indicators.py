"""Pareto utilities and exact hypervolume (minimisation) for 2 and 3 objectives."""
import numpy as np


def nondominated_mask(F):
    F = np.asarray(F, dtype=float)
    n = len(F)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dom.any():
            keep[i] = False
    return keep


def hv2d(F, ref):
    F = np.asarray(F, dtype=float)
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 0], kind="stable")]
    hv, prev_y = 0.0, ref[1]
    for x, y in F:
        if y < prev_y:
            hv += (ref[0] - x) * (prev_y - y)
            prev_y = y
    return float(hv)


def hv3d(F, ref):
    F = np.asarray(F, dtype=float)
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 2], kind="stable")]
    zs = list(F[:, 2]) + [ref[2]]
    hv = 0.0
    for i in range(len(F)):
        dz = zs[i + 1] - zs[i]
        if dz > 0:
            hv += dz * hv2d(F[: i + 1, :2], ref[:2])
    return float(hv)


def hypervolume(F, ref):
    ref = np.asarray(ref, dtype=float)
    m = len(ref)
    if m == 2:
        return hv2d(F, ref)
    if m == 3:
        return hv3d(F, ref)
    raise NotImplementedError("exact hypervolume implemented for 2 or 3 objectives")
