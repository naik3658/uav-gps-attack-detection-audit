"""Window-length sensitivity: leave-one-flight-out RF with windows of L samples (test windows non-overlapping, stride L).
usage: python run_winlen.py <featureset> <L> <seeds> <outdir>"""
import sys, os, numpy as np, json
import load, feats, common
from detectors import MODELS
fs, L, seeds, outdir = sys.argv[1], int(sys.argv[2]), [int(s) for s in sys.argv[3].split(',')], sys.argv[4]
common.L = L
names = feats.FEATURE_SETS[fs]; F = load.whelan(); res = {}
for seed in seeds:
    rng = np.random.default_rng(seed); Y, P, per = [], [], {}
    for k, test in enumerate(F):
        train = [f for j, f in enumerate(F) if j != k]
        sc = common.fit_scaler(train, names)
        x, y, _ = common.stack(train, names, max(5, L // 5), sc, max_per_flight=4000, rng=rng)
        m = MODELS['rf'](seed).fit(x, y)
        xt, yt, _ = common.windows(test, names, L, sc); p = m.score(xt) > 0.5
        Y.append(yt); P.append(p)
        per[test.fid] = float(p[yt == 1].mean()) if yt.any() else float(p.mean())
    Y, P = np.concatenate(Y), np.concatenate(P)
    tp = (P & (Y == 1)).sum(); f1 = 2 * tp / (P.sum() + Y.sum())
    res[seed] = {'f1': float(f1), 'per': per}
    print(fs, L, seed, round(float(f1), 3), flush=True)
json.dump(res, open(f'{outdir}/winlen_{fs}_L{L}.json', 'w'), indent=1)
