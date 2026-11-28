import numpy as np
from sklearn.metrics import roc_auc_score
from .signals import UNKNOWN_INDEX, SNR_DB


def per_snr_pd_pfa(y_true, y_pred, snr):
    """Pd = unknown flagged as unknown; Pfa = known samples flagged as unknown (as in Objective 3)."""
    out = {}
    for s in sorted(set(snr.tolist())):
        m = snr == s
        pos = y_true[m] == UNKNOWN_INDEX
        flag = y_pred[m] == UNKNOWN_INDEX
        out[s] = dict(Pd=float((flag & pos).sum() / max(pos.sum(), 1)),
                      Pfa=float((flag & ~pos).sum() / max((~pos).sum(), 1)))
    return out


def summarize(y_true, y_pred, unknown_score, snr):
    pos = y_true == UNKNOWN_INDEX
    return dict(
        open_set_accuracy=float((y_pred == y_true).mean()),
        unknown_recall=float((y_pred[pos] == UNKNOWN_INDEX).mean()),
        known_false_alarm=float((y_pred[~pos] == UNKNOWN_INDEX).mean()),
        auroc=float(roc_auc_score(pos.astype(int), unknown_score)),
        n_unknown=int(pos.sum()), n_known=int((~pos).sum()),
        per_snr=per_snr_pd_pfa(y_true, y_pred, snr))
