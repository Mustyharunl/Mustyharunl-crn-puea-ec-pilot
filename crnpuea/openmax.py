"""OpenMax-style open-set scoring, ported from the thesis MATLAB code (note: it recalibrates softmax
probabilities and re-applies softmax, a variant of the original logit-based OpenMax)."""
import numpy as np
from scipy.stats import weibull_min


def hazen_percentile(x, p):
    """Matches MATLAB prctile."""
    return float(np.percentile(x, p, method="hazen"))


def fit_openmax(AV, y, pred, n_classes, eta=20):
    MAV = np.zeros((n_classes, AV.shape[1]))
    params = []
    for c in range(n_classes):
        AVc = AV[(y == c) & (pred == c)]
        MAV[c] = AVc.mean(0)
        d = np.linalg.norm(AVc - MAV[c], axis=1)
        tail = np.sort(d)[::-1][: min(eta, len(d))]
        shape, _, scale = weibull_min.fit(tail, floc=0)
        params.append((shape, scale))
    return MAV, params


def openmax_scores(AV, probs, MAV, params, alpha=None):
    """Returns (N, K+1) scores; the last column is the unknown score."""
    N, K = probs.shape
    alpha = K if alpha is None else alpha
    w = np.zeros((N, K))
    for c in range(K):
        d = np.linalg.norm(AV - MAV[c], axis=1)
        shape, scale = params[c]
        w[:, c] = weibull_min.cdf(d, shape, loc=0, scale=scale)
    order = np.argsort(-probs, axis=1)
    mask = np.zeros((N, K), bool)
    for k in range(min(alpha, K)):
        mask[np.arange(N), order[:, k]] = True
    w *= mask
    comb = np.column_stack([probs * (1 - w), (probs * w).sum(1)])
    e = np.exp(comb - comb.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def open_set_predict(om, delta, unknown_index):
    K = om.shape[1] - 1
    pred = om[:, :K].argmax(1)
    pred[om[:, K] > delta] = unknown_index
    return pred
