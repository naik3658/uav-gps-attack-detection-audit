"""Operating curves from vsweep_*.npz: benign false alarms vs attack detection over calibration percentile q."""
import glob, os, json, numpy as np
K, M = 3, 5
def persist(p):
    c = np.convolve(p.astype(int), np.ones(M, int))[:len(p)]; return c >= K
def events(a):
    a = a.astype(int); return int(((a[1:] == 1) & (a[:-1] == 0)).sum() + (len(a) and a[0] == 1))
res = {}
for p in sorted(glob.glob('out/vsweep_*.npz')):
    z = np.load(p); qs = z['qs']; name = os.path.basename(p)[7:-4]; r = {'q': qs.tolist()}
    for mode in ('crowd', 'vehicle'):
        keys = [k[:-3] for k in z.files if k.endswith(f'|{mode}__s') and not k.startswith('attack')]
        fpr = np.zeros((len(qs), len(keys))); ev = np.zeros(len(qs)); hrs = 0; anyal = np.zeros((len(qs), len(keys)))
        for j, k in enumerate(keys):
            s = z[k + '__s']; thr = z['crowd__q'] if mode == 'crowd' else z[k + '__q']; hrs += len(s) * 0.5 / 3600
            for i in range(len(qs)):
                a = s > thr[i]; fpr[i, j] = a.mean(); pe = persist(a); ev[i] += events(pe); anyal[i, j] = pe.any()
        d = {'flights': len(keys), 'hours': hrs, 'fpr_mean': fpr.mean(1).tolist(), 'fpr_median': np.median(fpr, 1).tolist(),
             'alarms_per_hour': (ev / hrs).tolist(), 'flights_with_alarm': anyal.mean(1).tolist()}
        boot = np.array([[fpr[i, np.random.default_rng(b).integers(0, len(keys), len(keys))].mean() for b in range(500)] for i in range(len(qs))])
        d['fpr_ci95'] = np.percentile(boot, [2.5, 97.5], axis=1).T.tolist()
        for t in ('live_gps_spoof', 'live_gps_jam', 'quad_sitl_gps_spoof', 'vtol_sitl_gps_spoof'):
            k = f'attack|{t}|{mode}'
            if k + '__s' not in z.files: continue
            s = z[k + '__s']; y = z[f'attack|{t}__y']; thr = z['crowd__q'] if mode == 'crowd' else z[k + '__q']
            rec, fb, dl = [], [], []
            for i in range(len(qs)):
                a = s > thr[i]; pe = persist(a); rec.append(float(a[y == 1].mean())); fb.append(float(a[y == 0].mean()))
                hit = np.where(pe & (y == 1))[0]; dl.append(float((hit[0] - np.argmax(y)) * 0.5) if len(hit) else None)
            d[t] = {'recall': rec, 'fpr_benign_part': fb, 'delay_s': dl}
        r[mode] = d
    res[name] = r
json.dump(res, open('results/sweep.json', 'w'), indent=1)
for n, r in res.items():
    print('==', n)
    for mode in ('crowd', 'vehicle'):
        d = r[mode]
        for i, q in enumerate(r['q']):
            print(f"{mode:7s} q{q:<6} FPR {d['fpr_mean'][i]*100:6.2f}% med {d['fpr_median'][i]*100:5.2f}% al/h {d['alarms_per_hour'][i]:6.2f} anyAl {d['flights_with_alarm'][i]:.2f} | " +
                  ' '.join(f"{t[:9]} {d[t]['recall'][i]:.2f}/{d[t]['delay_s'][i]}" for t in ('live_gps_spoof','live_gps_jam','quad_sitl_gps_spoof','vtol_sitl_gps_spoof') if t in d))
