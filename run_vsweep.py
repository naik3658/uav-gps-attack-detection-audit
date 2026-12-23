"""E6b: same as run_vehicle.py but stores raw scores and the benign-training score percentiles, so that the
false-alarm / detection trade-off can be traced over the calibration percentile q (no test data used to pick q).
usage: python run_vsweep.py <featureset> <model> <outdir>"""
import sys, os, collections, numpy as np
import load, feats, common
from detectors import MODELS

fs, mname, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
QS = np.array([90, 95, 97, 98, 99, 99.5, 99.8, 99.9, 99.95])
names = feats.FEATURE_SETS[fs]; M = MODELS[mname]
rng = np.random.default_rng(0)
V = load.flight_review('vehicle'); H = load.flight_review('hardware')
byv = collections.defaultdict(list)
for f in V: byv[f.vehicle].append(f)
byv = {k: v for k, v in byv.items() if len(v) >= 4}


def fit(train):
    sc = common.fit_scaler(train, names, benign_only=True)
    x, y, _ = common.stack(train, names, 10, sc, max_per_flight=3000, rng=rng)
    m = M(0); m.fit(x); return m, sc, np.percentile(m.score(x), QS)


out = {'qs': QS}
pool = [f for f in H if getattr(f, 'vehicle', None) not in set(byv)]
crowd, csc, cq = fit([pool[i] for i in rng.choice(len(pool), min(120, len(pool)), replace=False)])
out['crowd__q'] = cq
for vid, fl in byv.items():
    for k, test in enumerate(fl):
        out[f"{vid[:8]}|{test.fid}|crowd__s"] = crowd.score(common.windows(test, names, 50, csc)[0])
        m, sc, q = fit([f for j, f in enumerate(fl) if j != k])
        out[f"{vid[:8]}|{test.fid}|vehicle__s"] = m.score(common.windows(test, names, 50, sc)[0])
        out[f"{vid[:8]}|{test.fid}|vehicle__q"] = q
W = {f.fid: f for f in load.whelan()}
pairs = {"live_normal": ["live_gps_spoof", "live_gps_jam"], "quad_sitl_normal": ["quad_sitl_gps_spoof"], "vtol_sitl_normal": ["vtol_sitl_gps_spoof"]}
for cal, tg in pairs.items():
    m, sc, q = fit([W[cal]])
    for t in tg:
        x, y, _ = common.windows(W[t], names, 50, sc)
        out[f"attack|{t}|vehicle__s"], out[f"attack|{t}|vehicle__q"], out[f"attack|{t}__y"] = m.score(x), q, y
        out[f"attack|{t}|crowd__s"] = crowd.score(common.windows(W[t], names, 50, csc)[0])
np.savez_compressed(f"{outdir}/vsweep_{fs}_{mname}.npz", **out)
print('done', fs, mname, flush=True)
