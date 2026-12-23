"""E6: crowd calibration vs same-vehicle calibration of benign-trained detectors.
For each public vehicle with >= 4 usable flights, hold out one flight at a time:
  vehicle : fit + threshold on that vehicle's other flights
  crowd   : fit + threshold on Flight Review hardware flights of OTHER vehicles (fixed sample)
Report window FPR on the held-out flight. Attack side: the Whelan live vehicle (Holybro S500) calibrated on
its benign flight, tested on its spoofing and jamming flights; same for SITL airframes with a benign flight.
usage: python run_vehicle.py <featureset> <model> <q> <outdir>"""
import sys, os, collections, numpy as np
import load, feats, common
from detectors import MODELS

fs, mname, q, outdir = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
os.makedirs(outdir, exist_ok=True)
names = feats.FEATURE_SETS[fs]
M = MODELS[mname]
rng = np.random.default_rng(0)
V = load.flight_review('vehicle')
H = load.flight_review('hardware')
byv = collections.defaultdict(list)
for f in V: byv[f.vehicle].append(f)
byv = {k: v for k, v in byv.items() if len(v) >= 4}
vids = set(byv)


def fit(train, seed=0):
    sc = common.fit_scaler(train, names, benign_only=True)
    x, y, _ = common.stack(train, names, 10, sc, max_per_flight=3000, rng=rng)
    m = M(seed); m.q = q; m.fit(x); m.calibrate(x)
    return m, sc


out = {}
crowd_pool = [f for f in H if getattr(f, 'vehicle', None) not in vids]
crowd_idx = rng.choice(len(crowd_pool), min(120, len(crowd_pool)), replace=False)
crowd, csc = fit([crowd_pool[i] for i in crowd_idx])
for vid, fl in byv.items():
    for k, test in enumerate(fl):
        xt, _, _ = common.windows(test, names, 50, csc)
        out[f"{vid[:8]}|{test.fid}|crowd"] = crowd.score(xt) > crowd.thr
        m, sc = fit([f for j, f in enumerate(fl) if j != k])
        xt, _, _ = common.windows(test, names, 50, sc)
        out[f"{vid[:8]}|{test.fid}|vehicle"] = m.score(xt) > m.thr
# attack side
W = {f.fid: f for f in load.whelan()}
pairs = {"live": ["live_normal"], "quad": ["quad_sitl_normal"], "vtol": ["vtol_sitl_normal"]}
targets = {"live": ["live_gps_spoof", "live_gps_jam"], "quad": ["quad_sitl_gps_spoof"], "vtol": ["vtol_sitl_gps_spoof"]}
for p, cal in pairs.items():
    m, sc = fit([W[c] for c in cal])
    for t in targets[p]:
        xt, yt, tt = common.windows(W[t], names, 50, sc)
        out[f"attack|{t}|vehicle__y"] = yt; out[f"attack|{t}|vehicle__s"] = m.score(xt); out[f"attack|{t}|vehicle__thr"] = np.float64(m.thr)
        xt, yt, tt = common.windows(W[t], names, 50, csc)
        out[f"attack|{t}|crowd__y"] = yt; out[f"attack|{t}|crowd__s"] = crowd.score(xt); out[f"attack|{t}|crowd__thr"] = np.float64(crowd.thr)
np.savez_compressed(f"{outdir}/vehicle_{fs}_{mname}_q{q:g}.npz", **out)
print('vehicles', len(byv), 'flights', sum(len(v) for v in byv.values()), 'crowd', len(crowd_idx), flush=True)
