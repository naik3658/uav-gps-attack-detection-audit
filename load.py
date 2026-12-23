import glob, os, numpy as np, pandas as pd
import feats
WD = '/tmp/w/exp/whelan'
MAP = {"vz": "vehicle_local_position__vz", "x": "vehicle_local_position__x", "y": "vehicle_local_position__y",
       "ref_lat": "vehicle_local_position__ref_lat", "ref_lon": "vehicle_local_position__ref_lon"}

class Flight:
    def __init__(s, fid, attack, source, d, label, platform):
        s.fid, s.attack, s.source, s.d, s.label, s.platform = fid, attack, source, d, label, platform

def whelan():
    man = pd.read_csv(f'{WD}/flights.csv'); out = []
    for r in man.itertuples():
        df = pd.read_csv(f'{WD}/{r.file}').ffill().bfill()
        cols = {c: df[c].to_numpy() for c in feats.RAW20}
        for k, c in MAP.items():
            if c in df: cols[k] = df[c].to_numpy()
        plat = r.flight_id.split('_')[0]
        out.append(Flight(r.flight_id, r.attack_type, r.source, feats.build(cols), df['label'].to_numpy().astype(np.int8),
                          'live' if plat == 'live' else plat))
    return out

def flight_review(group=None, limit=None):
    import json
    sel = json.load(open('/tmp/w/fr/selection.json')); meta = {}
    for g in ('hardware', 'sitl', 'vehicle'):
        for x in sel.get(g, []): meta.setdefault(x['log_id'], ({}, x))[0][g] = 1
    out = []
    for p in sorted(glob.glob('/tmp/w/fr/npz/*.npz')):
        lid = os.path.basename(p)[:-4]
        if lid not in meta: continue
        gs, x = meta[lid]
        if group and group not in gs: continue
        g = group or next(iter(gs))
        if x.get('sys_hw') == 'SITL' and g != 'sitl': continue  # simulator logs mislabelled as real uploads
        z = np.load(p); cols = {k: z[k] for k in z.files}
        if len(cols['lat']) < 6000: continue
        # drop rows before first valid 3D fix (pre-arm, indoor start)
        ok = np.where(cols['fix_type'] >= 3)[0]
        if len(ok) < 6000: continue
        cols = {k: v[ok[0]:] for k, v in cols.items()}
        d = feats.build(cols)
        need = set(n for v in feats.FEATURE_SETS.values() for n in v)
        d = {k: np.asarray(d[k], np.float32) for k in need}
        fl = Flight('fr_' + lid[:8], 'normal', 'fr_' + g, d, np.zeros(len(cols['lat']), np.int8), x.get('sys_hw')); fl.vehicle = x.get('vehicle_uuid'); out.append(fl)
        if limit and len(out) >= limit: break
    return out
