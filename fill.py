"""Build manuscript.tex from /tmp/w/v2/*.tex, filling numbers and tables from results/summary.json and results/sweep.json.
Every number in the results comes from these files; anything missing is printed in red as a TODO."""
import json, sys, re, numpy as np
sys.path.insert(0, '/tmp/w/exp')
S = json.load(open('/tmp/w/exp/results/summary.json'))
SW = json.load(open('/tmp/w/exp/results/sweep.json'))
V2 = '/tmp/w/v2'
M = {}


def pct(x, d=1): return f'{100 * x:.{d}f}\\%'
def g(d, k, i=0):
    v = d.get(k); return None if v is None or v[0] is None else v[i]
def pm(v, d=3):
    if v is None or v[0] is None: return '--'
    return f'{v[0]:.{d}f}' + (f'\\,$\\pm$\\,{v[1]:.{d}f}' if v[1] and round(v[1], d) > 0 else '')


L = S['lofo']; T = S['transfer']; SC = S.get('shortcut', {})
M['lkRows'] = f"{S['leaky']['rows_RAW20_rf']['f1'][0]:.4f}"
M['lkWin'] = f"{S['leaky']['win_RAW20_rf']['f1'][0]:.4f}"
M['lkWinX'] = f"{S['leaky']['win_RAW20_xgb']['f1'][0]:.4f}"
M['lofoRawRF'] = f"{L['RAW20|rf']['f1'][0]:.3f}"
M['lofoRawXGB'] = f"{L['RAW20|xgb']['f1'][0]:.3f}"
M['lofoDispRF'] = f"{L['DISP20|rf']['f1'][0]:.3f}"
M['lofoDispXGB'] = f"{L['DISP20|xgb']['f1'][0]:.3f}"
M['lofoPcrRF'] = f"{L['PCR|rf']['f1'][0]:.3f}"
M['lofoPcrRFap'] = f"{L['PCR|rf']['pr_auc'][0]:.3f}"
M['lofoPcrXGB'] = f"{L['PCR|xgb']['f1'][0]:.3f}"
M['rawRFspoof'] = pct(L['RAW20|rf']['rec_live_gps_spoof'][0], 0)
M['rawRFjam'] = pct(L['RAW20|rf']['rec_live_gps_jam'][0], 0)
M['rawRFlivefpr'] = pct(L['RAW20|rf']['fpr_live_normal'][0])
M['pcrRFjam'] = pct(L['PCR|rf']['rec_live_gps_jam'][0], 0)
M['kinRFspoof'] = f"{L['PCR_KIN|rf']['rec_live_gps_spoof'][0]:.2f}"
M['pcrIFsitl'] = f"{L['PCR|iforest']['rec_sitl_spoof'][0]:.2f}"
M['pcrIFspoof'] = f"{L['PCR|iforest']['rec_live_gps_spoof'][0]:.2f}"
M['pcrIFjam'] = f"{L['PCR|iforest']['rec_live_gps_jam'][0]:.2f}"
imp = dict((k, v) for k, v in SC.get('importance_RAW20', []))
if imp:
    M['impLon'] = f"{imp['lon']:.2f}"; M['impLat'] = f"{imp['lat']:.2f}"; M['impLL'] = pct(imp['lon'] + imp['lat'], 0)
    M['impEph'] = f"{imp['eph']:.2f}"; M['impEpv'] = f"{imp['epv']:.2f}"
for k, n in (('scRaw', 'RAW20'), ('scDisp', 'DISP20'), ('scPCR', 'PCR'), ('scKin', 'PCR_KIN')):
    if n in SC: M[k] = f"{SC[n][0]:.2f}"


def tr(key, m, i=0):
    d = T.get(key, {}); v = d.get(m); return None if v is None else v[i]


v = tr('s2r|PCR|iforest', 'rec_live_gps_spoof');  M['sIFspoof'] = f'{v:.2f}' if v is not None else None
v = tr('s2r|PCR|iforest', 'rec_live_gps_jam');    M['sIFjam'] = f'{v:.2f}' if v is not None else None
v = tr('s2r|PCR|iforest', 'fr_flights_with_alarm'); M['sIFany'] = pct(v, 0) if v is not None else None
v = tr('s2r|PCR|iforest', 'fr_alarms_per_hour'); M['sIFaph'] = f'{v:.0f}' if v is not None else None
for fs, p in (('PCR', 'allPcrRF'), ('RAW20', 'allRawRF')):
    k = f'all|{fs}|rf'
    if k in T:
        M[p + 'fpr'] = pct(tr(k, 'fr_window_fpr')); M[p + 'aph'] = f"{tr(k, 'fr_alarms_per_hour'):.1f}"; M[p + 'any'] = pct(tr(k, 'fr_flights_with_alarm'), 0)
if 'fr|PCR|iforest' in T:
    M['frIFaph'] = f"{tr('fr|PCR|iforest', 'fr_alarms_per_hour'):.1f}"; M['frIFspoof'] = pct(tr('fr|PCR|iforest', 'rec_live_gps_spoof'), 0)

# calibration sweep
def op(name, mode, q=99.9):
    r = SW[name]; i = r['q'].index(q); d = r[mode]
    o = {'fpr': d['fpr_mean'][i], 'ci': d['fpr_ci95'][i], 'aph': d['alarms_per_hour'][i], 'any': d['flights_with_alarm'][i], 'hours': d['hours'], 'n': d['flights']}
    for t in ('live_gps_spoof', 'live_gps_jam', 'quad_sitl_gps_spoof', 'vtol_sitl_gps_spoof'):
        if t in d: o[t] = (d[t]['recall'][i], d[t]['delay_s'][i], d[t]['fpr_benign_part'][i])
    return o
if 'PCR_iforest' in SW:
    a = op('PCR_iforest', 'vehicle'); c = op('PCR_iforest', 'crowd')
    M['vSpoof'] = pct(a['live_gps_spoof'][0], 0); M['vSpoofDelay'] = f"{a['live_gps_spoof'][1]:.1f}"
    M['vJam'] = pct(a['live_gps_jam'][0], 0); M['vJamDelay'] = f"{a['live_gps_jam'][1]:.1f}"
    M['vAph'] = f"{a['aph']:.1f}"; M['vFpr'] = pct(a['fpr'], 2); M['vFprCI'] = f"{100*a['ci'][0]:.2f}--{100*a['ci'][1]:.2f}\\%"
    M['vAny'] = pct(a['any'], 0); M['cAph'] = f"{c['aph']:.1f}"; M['cSpoof'] = pct(c['live_gps_spoof'][0], 0); M['cJam'] = pct(c['live_gps_jam'][0], 0)
    M['vSitl'] = f"{np.mean([a['quad_sitl_gps_spoof'][0], a['vtol_sitl_gps_spoof'][0]]):.2f}"
    M['vHours'] = f"{a['hours']:.1f}"
if 'RESID_phys' in SW:
    b = op('RESID_phys', 'vehicle'); M['pcSitl'] = f"{np.mean([b['quad_sitl_gps_spoof'][0], b['vtol_sitl_gps_spoof'][0]]):.2f}"; M['pcSpoof'] = pct(b['live_gps_spoof'][0], 0)
if 'RAW20_phys' in SW:
    M['rawJamBenign'] = pct(op('RAW20_phys', 'vehicle')['live_gps_jam'][2], 0)

# static facts from the data section (computed in load/selection, see README)
M.update({'nFR': '325', 'hFR': '33.2', 'bFR': '155', 'nSITL': '99', 'nV': '37', 'nVF': '215'})
M.update({'costPhys': '0.01~ms', 'costRF': '10~ms', 'costIF': '12~ms'})
# deep models (filled when runs exist)
for fs in ('RAW20', 'PCR'):
    for m in ('lstm', 'ae'):
        k = f'{fs}|{m}'
        if k in L: M[f'{m}{fs.lower().replace("20","")}F'] = f"{L[k]['f1'][0]:.3f}"

# ---------------- tables
NAMES = {'rf': 'RF', 'xgb': 'XGB', 'lstm': 'LSTM-C', 'ae': 'LSTM-AE', 'iforest': 'IForest', 'phys': 'PhysCheck'}
rows = ['\\begin{tabular}{@{}llccccccc@{}}', '\\toprule',
        'Protocol / features & Model & F1 & PR-AUC & FPR & Spoof (live) & Jam (live, unseen) & Spoof (SITL) & FPR (live benign) \\\\', '\\midrule']
for k, nm in (('rows_RAW20_rf', 'Random rows / RAW20'), ('win_RAW20_rf', 'Random windows / RAW20')):
    d = S['leaky'][k]
    rows.append(f"{nm} & RF & {pm(d['f1'],4)} & {pm(d['pr_auc'],3)} & {pm(d['fpr'],4)} & \\multicolumn{{4}}{{c}}{{(pooled random split)}} \\\\")
rows.append('\\midrule')
for fs in ('RAW20', 'DISP20', 'PCR_KIN', 'PCR'):
    first = True
    for m in ('rf', 'xgb', 'lstm', 'ae', 'iforest', 'phys'):
        k = f'{fs}|{m}'
        if k not in L: continue
        d = L[k]; lab = ('LOFO / ' + fs.replace('_', '-')) if first else ''; first = False
        bold = (lambda s: '\\textbf{' + s + '}') if (fs == 'PCR' and m == 'rf') else (lambda s: s)
        rows.append(f"{lab} & {NAMES[m]} & {bold(pm(d['f1']))} & {pm(d['pr_auc'])} & {pm(d['fpr'],4)} & {pm(d['rec_live_gps_spoof'],2)} & {pm(d['rec_live_gps_jam'],2)} & {pm(d['rec_sitl_spoof'],2)} & {pm(d['fpr_live_normal'],3)} \\\\")
    rows.append('\\midrule')
rows[-1] = '\\bottomrule'; rows.append('\\end{tabular}')
LOFOTABLE = '\n'.join(rows)

rows = ['\\begin{tabular}{@{}llcccccc@{}}', '\\toprule', 'Setting & Model & Spoof & Jam & FPR & Alarms/h & Fl. \\\\', '\\midrule']
for st in ('s2r', 'all'):
    for fs in ('RAW20', 'PCR'):
        for m in ('rf', 'xgb', 'iforest', 'phys'):
            k = f'{st}|{fs}|{m}'
            if k not in T: continue
            sp = tr(k, 'rec_live_gps_spoof'); jm = tr(k, 'rec_live_gps_jam')
            rows.append(f"{'Sim$\\to$real' if st=='s2r' else 'All$\\to$FR'} {fs} & {NAMES[m]} & {'--' if sp is None else f'{sp:.2f}'} & {'--' if jm is None else f'{jm:.2f}'} & {pct(tr(k,'fr_window_fpr'))} & {tr(k,'fr_alarms_per_hour'):.1f} & {pct(tr(k,'fr_flights_with_alarm'),0)} \\\\")
    rows.append('\\midrule')
for fs in ('RAW20', 'PCR'):
    for m in ('iforest', 'phys'):
        k = f'fr|{fs}|{m}'
        if k in T:
            rows.append(f"FR benign$\\to$FR {fs} & {NAMES[m]} & {tr(k,'rec_live_gps_spoof'):.2f} & {tr(k,'rec_live_gps_jam'):.2f} & {pct(tr(k,'fr_window_fpr'))} & {tr(k,'fr_alarms_per_hour'):.1f} & {pct(tr(k,'fr_flights_with_alarm'),0)} \\\\")
rows += ['\\bottomrule', '\\end{tabular}']
TRANSFERTABLE = '\n'.join(rows).replace('Sim$\\to$real', 'S$\\to$R').replace('All$\\to$FR', 'All$\\to$FR').replace('FR benign$\\to$FR', 'FR$\\to$FR')

rows = ['\\begin{tabular}{@{}llccccc@{}}', '\\toprule', 'Detector & Calib. & FPR & A/h & Spoof & Jam & SITL \\\\', '\\midrule']
for name, lab in (('RAW20_phys', 'PhysCheck, RAW20'), ('RESID_phys', 'PhysCheck, RESID'), ('PCR_phys', 'PhysCheck, PCR'), ('DISP20_iforest', 'IForest, DISP20'), ('PCR_iforest', 'IForest, PCR')):
    if name not in SW: continue
    for mode in ('crowd', 'vehicle'):
        o = op(name, mode)
        rows.append(f"{lab if mode=='crowd' else ''} & {'crowd' if mode=='crowd' else 'vehicle'} & {pct(o['fpr'],2)} & {o['aph']:.1f} & {o['live_gps_spoof'][0]:.2f} & {o['live_gps_jam'][0]:.2f} & {np.mean([o['quad_sitl_gps_spoof'][0], o['vtol_sitl_gps_spoof'][0]]):.2f} \\\\")
rows += ['\\bottomrule', '\\end{tabular}']
CALIBTABLE = '\n'.join(rows)


# shortcut table
imp_all = json.load(open('/tmp/w/exp/results/importance.json')) if __import__('os').path.exists('/tmp/w/exp/results/importance.json') else {}
imp_all['RAW20'] = SC.get('importance_RAW20', [])
rows = ['\\begin{tabular}{@{}lc@{\\hspace{8pt}}lr' + ('lr' if 'PCR' in imp_all else '') + '@{}}', '\\toprule',
        'Features & Sim vs.\\ real & RAW20 input & Imp.' + (' & PCR input & Imp.' if 'PCR' in imp_all else '') + ' \\\\', '\\midrule']
fsl = [('RAW20', 'RAW20'), ('DISP20', 'DISP20'), ('PCR', 'PCR'), ('PCR_KIN', 'PCR-KIN'), ('RESID', 'RESID'), None, None, None]
def tt(n): return '\\texttt{' + n.replace('_', '\\_') + '}'
for i in range(8):
    left = f"{fsl[i][1]} & {SC[fsl[i][0]][0]:.3f}" if fsl[i] and fsl[i][0] in SC else ' & '
    r = imp_all['RAW20'][i]; mid = f"{tt(r[0])} & {r[1]:.2f}"
    right = (f" & {tt(imp_all['PCR'][i][0])} & {imp_all['PCR'][i][1]:.2f}" if 'PCR' in imp_all else '')
    rows.append(f"{left} & {mid}{right} \\\\")
rows += ['\\bottomrule', '\\end{tabular}']
SHORTCUTTABLE = '\n'.join(rows)
P = json.load(open('/tmp/w/exp/results/persist.json'))
rows = ['\\begin{tabular}{@{}lccccc@{}}', '\\toprule', '$k$/$m$ & A/h & Fl. & Spoof rec. (delay) & Jam rec. (delay) \\\\', '\\midrule']
for k, r in P.items():
    f2 = lambda t: f"{t[0]:.2f} ({t[1]:.1f}~s)" if t[1] is not None else f"{t[0]:.2f} (--)"
    rows.append(f"{k} & {r['aph']:.2f} & {pct(r['any'],0)} & {f2(r['live_gps_spoof'])} & {f2(r['live_gps_jam'])} \\\\")
rows += ['\\bottomrule', '\\end{tabular}']
PERSISTTABLE = '\n'.join(rows)

DEEP = open(f'{V2}/deep.tex').read() if __import__('os').path.exists(f'{V2}/deep.tex') else ''
def lf(k, m, d=3):
    v = L.get(k, {}).get(m); return '\\todo{' + k + m + '}' if v is None else pm(v, d)
DEEP = DEEP.replace('%%LSTMRAW%%', lf('RAW20|lstm', 'f1')).replace('%%LSTMRAWSPOOF%%', lf('RAW20|lstm', 'rec_live_gps_spoof', 2)) \
    .replace('%%LSTMRAWSITL%%', lf('RAW20|lstm', 'rec_sitl_spoof', 2)).replace('%%LSTMRAWJAM%%', lf('RAW20|lstm', 'rec_live_gps_jam', 2)) \
    .replace('%%LSTMPCR%%', lf('PCR|lstm', 'f1')).replace('%%LSTMPCRJAM%%', lf('PCR|lstm', 'rec_live_gps_jam', 2)).replace('%%LSTMPCRSITL%%', lf('PCR|lstm', 'rec_sitl_spoof', 2))
ae = []
for fs in ('RAW20', 'PCR'):
    if f'{fs}|ae' in L:
        d = L[f'{fs}|ae']; ae.append(f"with {fs} it reaches F1 {d['f1'][0]:.3f} and flags {pct(d['fpr_live_normal'][0],0)} of the benign live flight")
AET = ('The LSTM autoencoder, trained on benign windows only and run with one seed because each run takes about two hours on our hardware, behaves like the other benign-trained detectors under pooled calibration: ' + '; '.join(ae) + '.') if ae else ''
DEEP = DEEP.replace('%%AETEXT%%', AET)
import glob as _g
wrows = ['\\begin{tabular}{@{}lcccc@{}}', '\\toprule', 'Window & RAW20 F1 & PCR F1 & PCR jam rec. & PCR FPR (live benign) \\\\', '\\midrule']
for Lw in (25, 50, 100, 200):
    vals = {}
    for fs in ('RAW20', 'PCR'):
        if Lw == 50:
            d = L[f'{fs}|rf']; vals[fs] = (d['f1'][0], d['f1'][1], d['rec_live_gps_jam'][0], d['fpr_live_normal'][0])
        else:
            p = f'/tmp/w/exp/out/winlen_{fs}_L{Lw}.json'
            if not __import__('os').path.exists(p): continue
            dd = json.load(open(p)); f = [v['f1'] for v in dd.values()]
            vals[fs] = (np.mean(f), np.std(f), np.mean([v['per']['live_gps_jam'] for v in dd.values()]), np.mean([v['per']['live_normal'] for v in dd.values()]))
    if len(vals) < 2: continue
    wrows.append(f"{Lw} ({Lw/100:g}~s) & {vals['RAW20'][0]:.3f} & {vals['PCR'][0]:.3f} & {vals['PCR'][2]:.2f} & {pct(vals['PCR'][3])} \\\\")
wrows += ['\\bottomrule', '\\end{tabular}']
WINTABLE = '\n'.join(wrows)
ABL = open(f'{V2}/ablation.tex').read() if __import__('os').path.exists(f'{V2}/ablation.tex') else ''
ABS = open(f'{V2}/abstract.tex').read()
doc = open(f'{V2}/front.tex').read() + open(f'{V2}/results.tex').read() + open(f'{V2}/discussion.tex').read() + open(f'{V2}/back.tex').read()
doc = doc.replace('%%ABSTRACT%%', ABS).replace('%%LOFOTABLE%%', LOFOTABLE).replace('%%TRANSFERTABLE%%', TRANSFERTABLE).replace('%%CALIBTABLE%%', CALIBTABLE).replace('%%DEEPRESULTS%%', DEEP).replace('%%SHORTCUTTABLE%%', SHORTCUTTABLE).replace('%%PERSISTTABLE%%', PERSISTTABLE).replace('%%P11%%', f"{P['1/1']['aph']:.1f}").replace('%%P35%%', f"{P['3/5']['aph']:.1f}").replace('%%ABLATIONCALIB%%', ABL).replace('%%WINTABLE%%', WINTABLE)
defs = '\n'.join(f'\\newcommand{{\\{k}}}{{{v if v is not None else chr(92)+"todo{"+k+"}"}}}' for k, v in M.items())
used = set(re.findall(r'\\([a-zA-Z]+)\{\}', doc)); missing = [u for u in used if u not in M and u not in ('maketitle',)]
for u in missing: defs += f'\n\\newcommand{{\\{u}}}{{\\todo{{{u}}}}}'
doc = doc.replace('\\begin{document}', defs + '\n\\begin{document}', 1)
open(f'{V2}/manuscript.tex', 'w').write(doc)
print('missing macros:', missing)
