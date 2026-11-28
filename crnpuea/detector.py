"""PyTorch port of the thesis CNN-GRU + OpenMax detector, plus the evaluation used by the pilot.
(Written for the user's Anaconda machine; not executed in the authoring sandbox.)"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .signals import SNR_DB, UNKNOWN_INDEX
from .openmax import fit_openmax, openmax_scores, open_set_predict, hazen_percentile
from .metrics import summarize

ALL_FEATURES = tuple(range(9))
THESIS_CFG = dict(conv1=64, conv2=128, gru=512, drop=0.3, fc=128, eta=20, features=ALL_FEATURES)


class CNNGRU(nn.Module):
    """conv-BN-ReLU-dropout-pool x2 -> GRU(last) -> dropout -> fc1 (activation vector) -> ReLU -> dropout -> fc2."""

    def __init__(self, n_in, conv1, conv2, gru, fc, drop_conv, drop_head, n_classes=3):
        super().__init__()
        self.c1, self.b1 = nn.Conv1d(n_in, conv1, 3, padding=1), nn.BatchNorm1d(conv1)
        self.c2, self.b2 = nn.Conv1d(conv1, conv2, 3, padding=1), nn.BatchNorm1d(conv2)
        self.pool = nn.MaxPool1d(2, 2, ceil_mode=True)
        self.gru = nn.GRU(conv2, gru, batch_first=True)
        self.d1, self.d2 = nn.Dropout(drop_conv), nn.Dropout(drop_conv)
        self.d3, self.d4 = nn.Dropout(drop_head), nn.Dropout(drop_head)
        self.fc1, self.fc2 = nn.Linear(gru, fc), nn.Linear(fc, n_classes)

    def forward(self, x):                                     # x: (N, n_in, 32)
        x = self.pool(self.d1(F.relu(self.b1(self.c1(x)))))
        x = self.pool(self.d2(F.relu(self.b2(self.c2(x)))))
        _, h = self.gru(x.transpose(1, 2))
        av = self.fc1(self.d3(h[-1]))                         # penultimate activation vector (pre-ReLU)
        return self.fc2(self.d4(F.relu(av))), av


def build_model(cfg):
    return CNNGRU(len(cfg["features"]), cfg["conv1"], cfg["conv2"], cfg["gru"], cfg.get("fc", 128),
                  cfg["drop"], min(cfg["drop"] + 0.1, 0.6))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def train_model(model, Xtr, ytr, Xva, yva, epochs, lr, batch=32, seed=0, patience=10, val_freq=30, device="cpu"):
    """Adam, shuffle every epoch, validation every `val_freq` iterations, stop after `patience`
    validations without improvement (mirrors the MATLAB trainingOptions; last-iteration weights kept)."""
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr, Xva = [torch.as_tensor(a, dtype=torch.float32).to(device) for a in (Xtr, Xva)]
    ytr, yva = [torch.as_tensor(a, dtype=torch.long).to(device) for a in (ytr, yva)]
    best, bad, it, stop = float("inf"), 0, 0, False
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), device=device)
        model.train()
        for i in range(0, len(Xtr), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(Xtr[idx])[0], ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); it += 1
            if it % val_freq == 0:
                model.eval()
                with torch.no_grad():
                    vl = F.cross_entropy(model(Xva)[0], yva).item()
                model.train()
                if vl < best:
                    best, bad = vl, 0
                else:
                    bad += 1
                    if bad >= patience:
                        stop = True; break
        if stop:
            break
    return model


@torch.no_grad()
def extract(model, X, device="cpu", chunk=1024):
    model.eval()
    probs, avs = [], []
    X = torch.as_tensor(X, dtype=torch.float32)
    for i in range(0, len(X), chunk):
        logits, av = model(X[i:i + chunk].to(device))
        probs.append(F.softmax(logits, 1).cpu().numpy()); avs.append(av.cpu().numpy())
    return np.concatenate(probs), np.concatenate(avs)


def evaluate_config(cfg, data, seed=0, epochs=8, lr=1e-3, batch=32, device="cpu", train_fraction=1.0):
    """Train one detector and return design-phase objectives (f1,f2,f3) computed WITHOUT the final test
    unknown family, plus report-only test metrics on the 16-QAM unknown family."""
    t0 = time.time()
    feat = list(cfg["features"])
    sel = lambda X: np.ascontiguousarray(X[:, feat, :])
    rng = np.random.default_rng(seed)
    ntr = int(len(data["Xtr"]) * train_fraction)
    tr_idx = rng.permutation(len(data["Xtr"]))[:ntr]
    Xtr, ytr = sel(data["Xtr"])[tr_idx], data["ytr"][tr_idx]
    Xva, yva, Xps, Xte = sel(data["Xva"]), data["yva"], sel(data["Xps"]), sel(data["Xte"])
    torch.manual_seed(seed)                                   # seed BEFORE the weights are initialised
    model = train_model(build_model(cfg), Xtr, ytr, Xva, yva, epochs, lr, batch, seed, device=device)
    P_tr, A_tr = extract(model, Xtr, device)
    MAV, wp = fit_openmax(A_tr, ytr, P_tr.argmax(1), 3, eta=cfg["eta"])
    score = lambda X: openmax_scores(*(lambda p, a: (a, p, MAV, wp))(*extract(model, X, device)))
    om_va, om_ps, om_te = score(Xva), score(Xps), score(Xte)
    delta = hazen_percentile(om_va[:, -1], 90)               # global percentile threshold (as in the thesis)
    f1 = 1.0 - float((om_ps[:, -1] > delta).mean())          # 1 - recall on the pseudo-unknown (8-PSK) family
    f2 = max(float((om_va[data["snr_va"] == s, -1] > delta).mean()) for s in SNR_DB)
    f3 = float(n_params(model))
    pred = open_set_predict(om_te, delta, UNKNOWN_INDEX)
    test = summarize(data["yte"], pred, om_te[:, -1], data["snr_te"])
    return dict(f1=f1, f2=f2, f3=f3, delta=delta, test_open_set_accuracy=test["open_set_accuracy"],
                test_unknown_recall=test["unknown_recall"], test_auroc=test["auroc"],
                test_known_false_alarm=test["known_false_alarm"], seconds=time.time() - t0), test


def evaluate_thesis(cfg, data, seed=0, epochs=20, lr=1e-4, batch=32, device="cpu"):
    """Train and evaluate exactly as the thesis did (global 90th-percentile threshold); returns
    (info, test) where `test` is the metrics dict (open-set accuracy, unknown recall, AUROC, per-SNR Pd/Pfa)."""
    t0 = time.time()
    feat = list(cfg["features"])
    sel = lambda X: np.ascontiguousarray(X[:, feat, :])
    Xtr, Xva, Xte, ytr = sel(data["Xtr"]), sel(data["Xva"]), sel(data["Xte"]), np.asarray(data["ytr"]).astype(np.int64)
    torch.manual_seed(seed)                                   # seed BEFORE the weights are initialised
    model = train_model(build_model(cfg), Xtr, ytr, sel(data["Xva"]), np.asarray(data["yva"]).astype(np.int64),
                        epochs, lr, batch, seed, device=device)
    P_tr, A_tr = extract(model, Xtr, device)
    MAV, wp = fit_openmax(A_tr, ytr, P_tr.argmax(1), 3, eta=cfg["eta"])
    P_va, A_va = extract(model, Xva, device)
    delta = hazen_percentile(openmax_scores(A_va, P_va, MAV, wp)[:, -1], 90)
    P_te, A_te = extract(model, Xte, device)
    om = openmax_scores(A_te, P_te, MAV, wp)
    yte = np.asarray(data["yte"]).astype(np.int64)
    known = yte != UNKNOWN_INDEX
    pred = open_set_predict(om, delta, UNKNOWN_INDEX)
    test = summarize(yte, pred, om[:, -1], np.asarray(data["snr_te"]))
    test["closed_set_accuracy"] = float((P_te[known].argmax(1) == yte[known]).mean())
    return dict(seconds=time.time() - t0, delta=delta), test
