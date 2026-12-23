"""E4 (sim->real) and E5 (train on crowd of real benign flights).
usage: python run_transfer.py <setting> <featureset> <model> <seeds> <outdir>
  setting s2r : train on the 7 Whelan SITL flights; test on the 3 live flights and on Flight Review hardware flights
  setting fr  : train (benign only) on half of the Flight Review hardware flights (split by flight, per seed);
                test on the other half, on the 3 live flights and on the 3 SITL spoofing flights
"""
import sys, os, time, numpy as np
import load, feats, common
from detectors import MODELS

setting, fs, mname, seeds, outdir = sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(',')], sys.argv[5]
os.makedirs(outdir, exist_ok=True)
names = feats.FEATURE_SETS[fs]
W = load.whelan()
FRH = load.flight_review('hardware')
FRS = load.flight_review('sitl')
live = [f for f in W if f.source == 'hardware']
sitl = [f for f in W if f.source == 'sitl']
M = MODELS[mname]
for seed in seeds:
    path = f"{outdir}/{setting}_{fs}_{mname}_s{seed}.npz"
    if os.path.exists(path): continue
    rng = np.random.default_rng(seed); t0 = time.time()
    if setting == 'all':
        train = W
        tests = FRH
    elif setting == 's2r':
        train = sitl + (FRS if not M.supervised else [])
        tests = live + FRH
    else:
        if M.supervised:
            raise SystemExit('fr setting is benign-only')
        perm = rng.permutation(len(FRH)); half = len(FRH) // 2
        train = [FRH[i] for i in perm[:half]]
        tests = [FRH[i] for i in perm[half:]] + live + [f for f in sitl if f.attack != 'normal']
    sc = common.fit_scaler(train, names, benign_only=not M.supervised)
    per = 4000 if setting in ('s2r', 'all') else 1500
    x, y, _ = common.stack(train, names, 20, sc, max_per_flight=per, rng=rng)
    m = M(seed)
    if M.supervised:
        m.fit(x, y)
    else:
        xb = x[y == 0]; m.fit(xb); m.calibrate(xb)
    out = {}
    for f in tests:
        xt, yt, tt = common.windows(f, names, 50, sc)
        if len(yt) == 0: continue
        out[f"{f.fid}__y"], out[f"{f.fid}__s"], out[f"{f.fid}__t"] = yt, m.score(xt), tt
    out["thr"] = np.float64(m.thr)
    out["train_ids"] = np.array([f.fid for f in train])
    np.savez_compressed(path, **out)
    print(setting, fs, mname, seed, len(train), len(tests), f"{time.time()-t0:.0f}s", flush=True)
