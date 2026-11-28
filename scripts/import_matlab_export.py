"""Convert the numeric export of the MATLAB sequence dataset (matlab_seq_export.mat) to this project's .npz format.
  python scripts/import_matlab_export.py --in matlab_seq_export.mat --out data/crn_puea_matlabdata.npz"""
import argparse, os, sys
import numpy as np
from scipy.io import loadmat

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
m = loadmat(a.inp)
vec = lambda k: np.asarray(m[k]).ravel()
D = dict(Xtr=np.asarray(m["Xtr"], np.float32), ytr=vec("ytr").astype(np.int64), snr_tr=vec("snrTr").astype(int),
         Xva=np.asarray(m["Xva"], np.float32), yva=vec("yva").astype(np.int64), snr_va=np.zeros(len(vec("yva")), int),
         Xte=np.asarray(m["Xte"], np.float32), yte=vec("yte").astype(np.int64), snr_te=vec("snrTe").astype(int),
         Xps=np.zeros((0, 9, 32), np.float32), snr_ps=np.zeros(0, int),
         mu=vec("mu").astype(float), sd=vec("sd").astype(float), fsk_mode="matlab_export")
for k in ("Xtr", "Xva", "Xte"):
    assert D[k].ndim == 3 and D[k].shape[1:] == (9, 32), f"{k} has shape {D[k].shape}, expected (N, 9, 32)"
assert set(np.unique(D["ytr"])) <= {0, 1, 2} and set(np.unique(D["yte"])) <= {0, 1, 2, 3}
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.savez_compressed(a.out, **D)
print(f"saved {a.out}: train={len(D['Xtr'])} val={len(D['Xva'])} test={len(D['Xte'])} "
      f"(unknown in test={(D['yte']==3).sum()}); classes in train={np.unique(D['ytr']).tolist()}")
