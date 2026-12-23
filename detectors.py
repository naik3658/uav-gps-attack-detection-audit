import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from common import summ


class RF:
    supervised = True
    def __init__(s, seed): s.m = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=4, random_state=seed)
    def fit(s, x, y): s.m.fit(summ(x), y); return s
    def score(s, x): return s.m.predict_proba(summ(x))[:, 1]
    thr = 0.5


class XGB:
    supervised = True
    def __init__(s, seed):
        from xgboost import XGBClassifier
        s.m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                            random_state=seed, n_jobs=4, eval_metric="logloss")
    def fit(s, x, y):
        w = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
        s.m.fit(summ(x), y, sample_weight=w); return s
    def score(s, x): return s.m.predict_proba(summ(x))[:, 1]
    thr = 0.5


class LSTMClf:
    supervised = True
    thr = 0.5
    def __init__(s, seed, epochs=15): s.seed, s.epochs = seed, epochs
    def fit(s, x, y):
        import keras, models
        keras.utils.set_random_seed(s.seed)
        s.m = models.build_classifier(x.shape[1], x.shape[2], 1e-3)
        cw = {0: 1.0, 1: float((y == 0).sum() / max(1, (y == 1).sum()))}
        cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
        s.m.fit(x, y, validation_split=0.1, epochs=s.epochs, batch_size=256, class_weight=cw, verbose=0, callbacks=cb)
        return s
    def score(s, x): return s.m.predict(x, batch_size=2048, verbose=0).ravel()


class Unsup:
    """benign-only detectors; threshold = q-th percentile of benign training scores"""
    supervised = False
    q = 99.0
    def calibrate(s, xb): s.thr = float(np.percentile(s.score(xb), s.q)); return s


class LSTMAE(Unsup):
    def __init__(s, seed, epochs=15): s.seed, s.epochs = seed, epochs
    def fit(s, x, y=None):
        import keras, models
        keras.utils.set_random_seed(s.seed)
        s.m = models.build_autoencoder(x.shape[1], x.shape[2], 1e-3)
        cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
        s.m.fit(x, x, validation_split=0.1, epochs=s.epochs, batch_size=256, verbose=0, callbacks=cb)
        return s
    def score(s, x):
        r = s.m.predict(x, batch_size=2048, verbose=0); return np.abs(x - r).mean((1, 2))


class IForest(Unsup):
    def __init__(s, seed): s.m = IsolationForest(n_estimators=300, random_state=seed, n_jobs=4)
    def fit(s, x, y=None): s.m.fit(summ(x)); return s
    def score(s, x): return -s.m.score_samples(summ(x))


class PhysCheck(Unsup):
    """Robust consistency check: window score = max over features of the window-mean |x - median| / MAD,
    with median and MAD estimated on benign training windows. No learning beyond two statistics per feature."""
    def __init__(s, seed=0): pass
    def fit(s, x, y=None):
        flat = x.reshape(-1, x.shape[2])
        s.med = np.median(flat, 0); s.mad = np.median(np.abs(flat - s.med), 0) * 1.4826
        s.mad[s.mad < 1e-3] = 1e-3
        return s
    def score(s, x): return (np.abs(x - s.med) / s.mad).mean(1).max(1)


MODELS = {"rf": RF, "xgb": XGB, "lstm": LSTMClf, "ae": LSTMAE, "iforest": IForest, "phys": PhysCheck}
