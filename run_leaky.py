"""E1: what a leaky protocol reports on the same data.
  rows  : single 100 Hz rows of the 3 live flights, random stratified 80/20 split (as in several public repos/papers)
  win   : overlapping windows (L=50, stride 5) of all 10 flights, random 80/20 split
usage: python run_leaky.py <mode> <featureset> <model> <seeds> <outdir>"""
import sys, os, numpy as np
from sklearn.model_selection import train_test_split
import load, feats, common
from detectors import MODELS
from sklearn.ensemble import RandomForestClassifier

mode, fs, mname, seeds, outdir = sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(',')], sys.argv[5]
os.makedirs(outdir, exist_ok=True)
names = feats.FEATURE_SETS[fs]
W = load.whelan()
res = {}
for seed in seeds:
    if mode == 'rows':
        fl = [f for f in W if f.source == 'hardware']
        x = np.concatenate([feats.matrix(f.d, names) for f in fl]); y = np.concatenate([f.label for f in fl])
        xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, stratify=y, random_state=seed)
        m = RandomForestClassifier(300, n_jobs=4, random_state=seed).fit(xtr, ytr)
        s = m.predict_proba(xte)[:, 1]
    else:
        sc = common.fit_scaler(W, names)
        x, y, _ = common.stack(W, names, 5, sc, max_per_flight=12000, rng=np.random.default_rng(seed))
        xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, stratify=y, random_state=seed)
        m = MODELS[mname](seed).fit(xtr, ytr)
        s = m.score(xte)
    res[seed] = common.metrics(yte, s, (s > 0.5).astype(int))
    print(mode, fs, mname, seed, {k: round(v, 4) for k, v in res[seed].items() if isinstance(v, float)}, flush=True)
common.jdump(res, f"{outdir}/leaky_{mode}_{fs}_{mname}.json")
