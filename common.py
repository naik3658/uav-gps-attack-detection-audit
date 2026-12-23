import os, time, json
import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from sklearn import metrics as skm
import feats

L = 50


def windows(f, names, stride, scaler=None):
    x = feats.matrix(f.d, names)
    if scaler is not None:
        x = np.clip((x - scaler[0]) / scaler[1], -1e3, 1e3).astype(np.float32)
    n = len(x)
    if n < L:
        return np.zeros((0, L, len(names)), np.float32), np.zeros(0, np.int8), np.zeros(0, int)
    starts = np.arange(0, n - L + 1, stride)
    idx = starts[:, None] + np.arange(L)[None]
    return x[idx], f.label[starts + L - 1], starts + L - 1


def fit_scaler(flights, names, benign_only=False):
    xs = []
    for f in flights:
        x = feats.matrix(f.d, names)
        xs.append(x[f.label == 0] if benign_only else x)
    x = np.concatenate(xs)
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def stack(flights, names, stride, scaler, max_per_flight=None, rng=None):
    X, Y, G = [], [], []
    for i, f in enumerate(flights):
        x, y, _ = windows(f, names, stride, scaler)
        if max_per_flight and len(y) > max_per_flight:
            sel = np.sort((rng or np.random.default_rng(0)).choice(len(y), max_per_flight, replace=False))
            x, y = x[sel], y[sel]
        X.append(x); Y.append(y); G += [i] * len(y)
    return np.concatenate(X), np.concatenate(Y), np.array(G)


def summ(x):
    """window statistics for non-sequential models"""
    return np.concatenate([x.mean(1), x.std(1), x.min(1), x.max(1), x[:, -1], x[:, -1] - x[:, -2]], 1)


def metrics(y, score, pred):
    out = {"n": int(len(y)), "n_attack": int(y.sum())}
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    out.update(tp=tp, fp=fp, fn=fn, tn=tn)
    out["recall"] = tp / (tp + fn) if tp + fn else None
    out["fpr"] = fp / (fp + tn) if fp + tn else None
    out["precision"] = tp / (tp + fp) if tp + fp else (None if tp + fn == 0 else 0.0)
    if out["recall"] is not None and out["precision"] is not None:
        p, r = out["precision"], out["recall"]
        out["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(skm.roc_auc_score(y, score))
        out["pr_auc"] = float(skm.average_precision_score(y, score))
    return out


def jdump(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
