"""numpy-only tests for the alternative open-set scores:  python tests/test_scoring.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from sklearn.metrics import roc_auc_score
from crnpuea.scoring import msp_score, energy_score, fit_mahalanobis, mahalanobis_score

def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (("  " + info) if info else "")); return ok
res = []
rng = np.random.default_rng(0)
K, d = 3, 16
centers = rng.normal(0, 6, (K, d))
A = np.vstack([centers[c] + rng.normal(0, 1, (500, d)) for c in range(K)]); y = np.repeat(np.arange(K), 500)
st = fit_mahalanobis(A, y, K)
Ak = np.vstack([centers[c] + rng.normal(0, 1, (200, d)) for c in range(K)])
Au = rng.normal(0, 6, (600, d)) + 10
sk, su = mahalanobis_score(Ak, st), mahalanobis_score(Au, st)
res.append(check("mahalanobis returns one score per sample", sk.shape == (len(Ak),) and su.shape == (len(Au),)))
res.append(check("mahalanobis known mean close to dimension (16)", abs(sk.mean() - d) < 2.0, f"{sk.mean():.2f}"))
res.append(check("mahalanobis separates unknown (AUROC > 0.99)", roc_auc_score(np.r_[np.zeros(len(sk)), np.ones(len(su))], np.r_[sk, su]) > 0.99))
L = rng.normal(0, 3, (500, 3)); P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
res.append(check("msp score in [0,1)", bool((msp_score(P) >= 0).all() and (msp_score(P) < 1).all())))
res.append(check("energy equals -logsumexp", bool(np.allclose(energy_score(L), -np.log(np.exp(L).sum(1))))))
print("\n%d/%d passed" % (sum(res), len(res))); sys.exit(0 if all(res) else 1)
