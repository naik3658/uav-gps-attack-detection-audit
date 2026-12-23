"""Aggregate all experiment outputs into results/summary.json and results/tables.md."""
import glob, json, collections, os, re
import numpy as np
from scipy.stats import wilcoxon
import common

OUT = '/tmp/w/exp/out'; RES = '/tmp/w/exp/results'
os.makedirs(RES, exist_ok=True)
K, M = 3, 5  # persistence: alarm event when >= K of the last M windows (0.5 s each) exceed threshold
summary = {}


def persist(p):
    p = p.astype(int); c = np.convolve(p, np.ones(M, int))[:len(p)]
    return c >= K


def events(a):
    a = a.astype(int); return int(((a[1:] == 1) & (a[:-1] == 0)).sum() + (a[0] == 1 if len(a) else 0))


def ms(v):
    v = [x for x in v if x is not None and not np.isnan(x)]
    return (float(np.mean(v)), float(np.std(v))) if v else (None, None)


def load_npz(path):
    z = np.load(path); d = collections.defaultdict(dict); extra = {}
    for k in z.files:
        if '__' in k:
            fid, key = k.rsplit('__', 1); d[fid][key] = z[k]
        else:
            extra[k] = z[k]
    return d, extra


# ---------------- E2 leave-one-flight-out
lofo = collections.defaultdict(lambda: collections.defaultdict(list))
for p in sorted(glob.glob(f'{OUT}/lofo_*.npz')):
    _, fs, m, s = os.path.basename(p)[:-4].split('_', 3) if p.count('PCR_KIN') == 0 else (None, 'PCR_KIN', *os.path.basename(p)[:-4].split('_')[3:])
    d, _ = load_npz(p)
    Y, S, P = [], [], []
    per = {}
    for fid, r in d.items():
        pred = (r['s'] > r['thr']).astype(int)
        Y.append(r['y']); S.append(r['s'] - r['thr']); P.append(pred)
        per[fid] = common.metrics(r['y'], r['s'], pred)
    Y, S, P = map(np.concatenate, (Y, S, P))
    tot = common.metrics(Y, S, P)
    key = (fs, m)
    lofo[key]['f1'].append(tot.get('f1')); lofo[key]['pr_auc'].append(tot.get('pr_auc'))
    lofo[key]['fpr'].append(tot['fpr']); lofo[key]['recall'].append(tot['recall'])
    for fid in ('live_gps_spoof', 'live_gps_jam'):
        lofo[key]['rec_' + fid].append(per[fid]['recall'])
    lofo[key]['rec_sitl_spoof'].append(np.mean([per[f]['recall'] for f in per if 'sitl_gps_spoof' in f]))
    lofo[key]['fpr_live_normal'].append(per['live_normal']['fpr'])
    # per-flight balanced accuracy for paired tests (attack flights only)
    lofo[key]['bacc_flights'].append([0.5 * (per[f]['recall'] + 1 - per[f]['fpr']) for f in sorted(per) if per[f]['n_attack']])
summary['lofo'] = {f'{k[0]}|{k[1]}': {m: ms(v) if m != 'bacc_flights' else v for m, v in d.items()} for k, d in lofo.items()}
# paired test: PCR vs RAW20 per model on per-flight balanced accuracy pooled over seeds
tests = {}
for m in ('rf', 'xgb', 'iforest', 'phys', 'lstm', 'ae'):
    a, b = lofo.get(('RAW20', m)), lofo.get(('PCR', m))
    if a and b:
        n = min(len(a['bacc_flights']), len(b['bacc_flights']))
        x = np.ravel(a['bacc_flights'][:n]); y = np.ravel(b['bacc_flights'][:n])
        try: tests[m] = {'n_pairs': int(len(x)), 'mean_diff_PCR_minus_RAW': float(np.mean(y - x)), 'p': float(wilcoxon(y, x).pvalue)}
        except ValueError: tests[m] = {'n_pairs': int(len(x)), 'mean_diff_PCR_minus_RAW': 0.0, 'p': 1.0}
summary['lofo_tests'] = tests

# ---------------- E1 leaky
summary['leaky'] = {}
for p in glob.glob(f'{OUT}/leaky_*.json'):
    r = json.load(open(p)); name = os.path.basename(p)[6:-5]
    summary['leaky'][name] = {k: ms([v.get(k) for v in r.values()]) for k in ('f1', 'recall', 'fpr', 'pr_auc')}

# ---------------- E4/E5 transfer
tr = collections.defaultdict(lambda: collections.defaultdict(list))
for p in sorted(glob.glob(f'{OUT}/s2r_*.npz') + glob.glob(f'{OUT}/fr_*.npz') + glob.glob(f'{OUT}/all_*.npz')):
    b = os.path.basename(p)[:-4]
    setting = b.split('_')[0]; rest = b[len(setting) + 1:]
    mm = re.match(r'(.+)_([a-z]+)_s(\d+)$', rest); fs, m = mm.group(1), mm.group(2)
    d, ex = load_npz(p); thr = float(ex['thr'])
    key = (setting, fs, m)
    frf, fra, hrs, fev = [], [], 0.0, 0
    for fid, r in d.items():
        pred = r['s'] > thr
        if fid.startswith('fr_'):
            frf.append(pred.mean()); pe = persist(pred); fev += events(pe); hrs += len(pred) * 0.5 / 3600
            fra.append(pe.any())
        else:
            y = r['y']
            if y.any():
                tr[key]['rec_' + fid].append(pred[y == 1].mean())
                pe = persist(pred); hit = np.where(pe & (y == 1))[0]
                a0 = np.argmax(y)
                tr[key]['delay_' + fid].append((hit[0] - a0) * 0.5 if len(hit) else np.nan)
            tr[key]['fpr_' + fid].append(pred[y == 0].mean() if (y == 0).any() else np.nan)
    if frf:
        tr[key]['fr_window_fpr'].append(float(np.mean(frf)))
        tr[key]['fr_flights_with_alarm'].append(float(np.mean(fra)))
        tr[key]['fr_alarms_per_hour'].append(fev / hrs)
summary['transfer'] = {'|'.join(k): {m: ms(v) for m, v in d.items()} for k, d in tr.items()}

# ---------------- E6 vehicle calibration
veh = {}
for p in sorted(glob.glob(f'{OUT}/vehicle_*.npz')):
    name = os.path.basename(p)[8:-4]
    z = np.load(p); r = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in z.files:
        if k.startswith('attack'):
            continue
        v, f, mode = k.split('|'); a = z[k]
        r[mode]['fpr'].append(a.mean()); pe = persist(a); r[mode]['events'].append(events(pe)); r[mode]['hours'].append(len(a) * 0.5 / 3600)
        r[mode]['any'].append(pe.any())
    res = {}
    for mode, d in r.items():
        f = np.array(d['fpr'])
        boot = [np.random.default_rng(i).choice(f, len(f)).mean() for i in range(1000)]
        res[mode] = {'flights': len(f), 'fpr_mean': float(f.mean()), 'fpr_ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     'fpr_median': float(np.median(f)), 'alarms_per_hour': float(np.sum(d['events']) / np.sum(d['hours'])),
                     'flights_with_alarm': float(np.mean(d['any']))}
    for k in z.files:
        if k.startswith('attack') and k.endswith('__y'):
            b = k[:-3]; y = z[k]; pred = z[b + '__s'] > z[b + '__thr']; pe = persist(pred)
            hit = np.where(pe & (y == 1))[0]
            res[b.split('|', 1)[1]] = {'recall': float(pred[y == 1].mean()), 'fpr_benign_part': float(pred[y == 0].mean()),
                                       'delay_s': float((hit[0] - np.argmax(y)) * 0.5) if len(hit) else None}
    veh[name] = res
summary['vehicle'] = veh
if os.path.exists(f'{OUT}/shortcut.json'):
    summary['shortcut'] = json.load(open(f'{OUT}/shortcut.json'))
common.jdump(summary, f'{RES}/summary.json')


def f(x, d=3):
    return '--' if x is None or x[0] is None else (f'{x[0]:.{d}f} ± {x[1]:.{d}f}' if x[1] else f'{x[0]:.{d}f}')


L = ['## LOFO (UAV Attack Dataset, 10 flights)', '', '| features | model | F1 | PR-AUC | FPR | live spoof rec | live jam rec | SITL spoof rec | FPR live_normal | runs |', '|' + '---|' * 10]
for k, d in sorted(summary['lofo'].items()):
    fs, m = k.split('|')
    L.append(f"| {fs} | {m} | {f(d['f1'])} | {f(d['pr_auc'])} | {f(d['fpr'], 4)} | {f(d['rec_live_gps_spoof'], 2)} | {f(d['rec_live_gps_jam'], 2)} | {f(d['rec_sitl_spoof'], 2)} | {f(d['fpr_live_normal'], 3)} | {len(d['bacc_flights'])} |")
L += ['', '## PCR vs RAW20 paired Wilcoxon (per attack flight balanced accuracy)', '', json.dumps(tests, indent=1), '', '## Leaky', '']
for k, d in sorted(summary['leaky'].items()):
    L.append(f"| {k} | F1 {f(d['f1'],4)} | rec {f(d['recall'],4)} | FPR {f(d['fpr'],4)} |")
L += ['', '## Transfer', '']
for k, d in sorted(summary['transfer'].items()):
    L.append(f"- {k}: " + '; '.join(f'{m} {f(v, 3)}' for m, v in sorted(d.items())))
L += ['', '## Vehicle calibration', '', json.dumps(veh, indent=1), '', '## Shortcut', '', json.dumps(summary.get('shortcut'), indent=1)]
open(f'{RES}/tables.md', 'w').write('\n'.join(L))
print('\n'.join(L[:60]))
