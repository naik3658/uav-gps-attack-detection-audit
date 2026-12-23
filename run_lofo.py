"""E2: leave-one-flight-out on the UAV Attack Dataset (10 flights), every feature set x model x seed.
usage: python run_lofo.py <featureset> <model> <seeds comma> <outdir>"""
import sys, os, time, numpy as np
import load, feats, common
from detectors import MODELS

fs, mname, seeds, outdir = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(',')], sys.argv[4]
os.makedirs(outdir, exist_ok=True)
names = feats.FEATURE_SETS[fs]
F = load.whelan()
for seed in seeds:
    path = f"{outdir}/lofo_{fs}_{mname}_s{seed}.npz"
    if os.path.exists(path): continue
    rng = np.random.default_rng(seed); t0 = time.time()
    res = {}
    for k, test in enumerate(F):
        train = [f for j, f in enumerate(F) if j != k]
        M = MODELS[mname]
        sc = common.fit_scaler(train, names, benign_only=not M.supervised)
        x, y, _ = common.stack(train, names, 20, sc, max_per_flight=4000, rng=rng)
        m = M(seed)
        if M.supervised:
            m.fit(x, y)
        else:
            xb = x[y == 0]; m.fit(xb); m.calibrate(xb)
        xt, yt, tt = common.windows(test, names, 50, sc)
        s = m.score(xt)
        res[test.fid] = dict(y=yt, s=s, t=tt, thr=np.float64(m.thr))
    np.savez_compressed(path, **{f"{fid}__{k}": v for fid, d in res.items() for k, v in d.items()})
    print(fs, mname, seed, f"{time.time()-t0:.0f}s", flush=True)
