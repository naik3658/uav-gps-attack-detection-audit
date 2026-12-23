"""What triggers false alarms on public benign flights? For the all->FR PCR random forest (seed 0), compare alarm
windows with non-alarm windows of the same flight on interpretable quantities, and assign the dominant cause."""
import numpy as np, json, load, collections
z = np.load('out/all_PCR_rf_s0.npz'); thr = float(z['thr'])
H = {f.fid: f for f in load.flight_review('hardware')}
rows = []; cause = collections.Counter(); share = collections.Counter()
for fid, f in H.items():
    s = z[f'{fid}__s']; t = z[f'{fid}__t']; a = s > thr
    if a.sum() < 3: continue
    d = f.d
    def wmed(key, idx): return float(np.median(np.concatenate([d[key][max(0, i - 49):i + 1] for i in idx])))
    al, nal = t[a], t[~a] if (~a).sum() else t[a]
    q = {}
    q['vres'] = (wmed('r_vn', al) ** 2 + wmed('r_ve', al) ** 2) ** .5
    q['vres_abs'] = float(np.median(np.concatenate([np.hypot(d['r_vn'], d['r_ve'])[max(0, i - 49):i + 1] for i in al])))
    q['vres_base'] = float(np.median(np.concatenate([np.hypot(d['r_vn'], d['r_ve'])[max(0, i - 49):i + 1] for i in nal])))
    for k in ('eph_rel', 'sats_rel', 'fix_drop', 'spec_force', 'gyro_norm', 'gps_speed'):
        q[k] = wmed(k, al); q[k + '_base'] = wmed(k, nal)
    if q['fix_drop'] > 0.5: c = 'loss of 3D fix'
    elif q['eph_rel'] > 0.5 or q['sats_rel'] < -3: c = 'receiver quality degraded'
    elif q['vres_abs'] > max(1.0, 3 * q['vres_base']): c = 'GPS-EKF velocity disagreement'
    elif abs(q['spec_force']) > 3 or q['gyro_norm'] > 2: c = 'aggressive manoeuvre or vibration'
    else: c = 'no single dominant cause'
    cause[c] += 1; share[c] += int(a.sum())
    rows.append((fid, int(a.sum()), round(a.mean(), 3), c, {k: round(v, 2) for k, v in q.items()}))
rows.sort(key=lambda r: -r[1])
out = {'flights_with_alarm_windows': len(rows), 'cause_flights': cause, 'cause_windows': share, 'top': rows[:12]}
json.dump(out, open('results/fa_cases.json', 'w'), indent=1, default=str)
print(len(rows), dict(cause), dict(share)); [print(r[:4]) for r in rows[:12]]
