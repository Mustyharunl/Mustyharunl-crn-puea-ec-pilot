"""Alternative open-set scores (all: higher = more likely unknown). numpy only."""
import numpy as np


def msp_score(P):
    """1 - maximum softmax probability (Hendrycks & Gimpel baseline)."""
    return 1.0 - P.max(axis=1)


def energy_score(L):
    """Negative log-sum-exp of the logits (energy-based score)."""
    m = L.max(axis=1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(L - m).sum(axis=1)))


def fit_mahalanobis(A, y, n_classes, ridge=1e-3):
    """Class means and a shared (tied) covariance of the penultimate activations of the training set."""
    means = np.stack([A[y == c].mean(axis=0) for c in range(n_classes)])
    centred = A - means[y]
    cov = centred.T @ centred / len(A) + ridge * np.eye(A.shape[1])
    return dict(means=means, prec=np.linalg.inv(cov))


def mahalanobis_score(A, stats):
    """Squared Mahalanobis distance to the nearest class mean."""
    d = [np.einsum("ij,jk,ik->i", A - m, stats["prec"], A - m) for m in stats["means"]]
    return np.min(np.stack(d, axis=1), axis=1)
