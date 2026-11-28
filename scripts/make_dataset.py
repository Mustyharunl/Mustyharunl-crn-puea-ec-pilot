"""Generate the dataset:  python scripts/make_dataset.py --fsk-mode matlab --out data/crn_puea_matlab.npz"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from crnpuea.signals import make_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--fsk-mode", choices=["matlab", "corrected"], default="matlab")
ap.add_argument("--n-per-class", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or f"data/crn_puea_{a.fsk_mode}.npz"
t = time.time()
D = make_dataset(a.n_per_class, a.seed, a.fsk_mode)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
np.savez_compressed(out, **{k: v for k, v in D.items()})
print(f"saved {out}  train={len(D['Xtr'])} val={len(D['Xva'])} test={len(D['Xte'])} "
      f"(unknown in test={(D['yte']==3).sum()})  {time.time()-t:.0f}s")
