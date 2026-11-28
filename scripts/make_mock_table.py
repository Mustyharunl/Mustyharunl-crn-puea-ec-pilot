"""Writes a SYNTHETIC table (NOT real results) so the search harness can be tested without training."""
import csv, itertools, os, sys
import numpy as np
rng = np.random.default_rng(0)
cards = [2, 2, 3, 2, 2, 4]
G = list(itertools.product(*[range(c) for c in cards]))
cols = ["conv1_i", "conv2_i", "gru_i", "drop_i", "eta_i", "features_i", "f1", "f2", "f3"]
os.makedirs("results", exist_ok=True)
with open("results/MOCK_table.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    for g in G:
        size = (g[0] + 1) * 2 + (g[1] + 1) * 3 + (g[2] + 1) * 5
        f3 = 1000 * size * (1 + 0.1 * rng.random())
        f1 = 0.5 - 0.08 * np.log(size) + 0.05 * g[4] - 0.03 * (g[5] == 0) + 0.06 * rng.random()
        f2 = 0.35 - 0.04 * g[3] - 0.02 * g[2] + 0.08 * (g[5] == 3) + 0.05 * rng.random()
        w.writerow(list(g) + [f1, f2, f3])
print("wrote results/MOCK_table.csv (synthetic)")
