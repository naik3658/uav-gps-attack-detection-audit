"""Paper figures from real outputs. usage: python figs.py <vehicle npz name, e.g. RESID_phys_q99.5>"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import load

RES = '/tmp/w/exp/results/figures'; os.makedirs(RES, exist_ok=True)
C = ['#257de0', '#f47230', '#00b894', '#f2a600']  # validated categorical slots 1-4
INK, INK2 = '#1f1f1f', '#6b6b6b'
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'lines.linewidth': 1.5,
                     'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.dpi': 300})
VEH = sys.argv[1] if len(sys.argv) > 1 else 'RESID_phys_q99.5'


def vres(f):
    return np.hypot(f.d['r_vn'], f.d['r_ve'])


def ecdf(ax, v, label, c, ls='-'):
    v = np.sort(v[np.isfinite(v)]); ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls, label=label)


def winmed(v, L=50):
    n = len(v) // L; return np.median(v[:n * L].reshape(n, L), 1)


# --- Fig: residual distributions (window medians, 0.5 s)
W = {f.fid: f for f in load.whelan()}
FR = load.flight_review('hardware')
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
groups = [('Public PX4 benign flights (n=%d)' % len(FR), np.concatenate([winmed(vres(f)) for f in FR]),
           np.concatenate([winmed(f.d['eph_rel']) for f in FR]), C[0], '-'),
          ('UAV Attack live benign flight', winmed(vres(W['live_normal'])), winmed(W['live_normal'].d['eph_rel']), C[2], '-')]
for fid, c, name in (('live_gps_spoof', C[1], 'UAV Attack live spoofing (attack windows)'), ('live_gps_jam', C[3], 'UAV Attack live jamming (attack windows)')):
    f = W[fid]; m = f.label == 1
    groups.append((name, winmed(vres(f)[m]), winmed(f.d['eph_rel'][m]), c, '--'))
for name, a, b, c, ls in groups:
    ecdf(axs[0], a, name, c, ls); ecdf(axs[1], b, name, c, ls)
axs[0].set_xscale('log'); axs[0].set_xlim(1e-3, 1e2)
axs[0].set_xlabel('Horizontal GPS–EKF velocity residual (m/s)'); axs[0].set_ylabel('Cumulative fraction of windows')
axs[1].set_xlabel('Relative horizontal accuracy  log(eph / take-off eph)'); axs[1].set_xlim(-2, 4)
axs[1].legend(loc='lower right', fontsize=6)
fig.savefig(f'{RES}/fig_residual_cdf.pdf'); plt.close(fig)

# --- Fig: live spoofing time series with alarms
fig, axs = plt.subplots(3, 1, figsize=(7.0, 3.6), sharex=True)
for ax, fid in zip(axs[:2], ('live_gps_spoof', 'live_gps_jam')):
    f = W[fid]; t = np.arange(len(f.label)) / 100.0
    ax.plot(t, vres(f), color=C[0], lw=0.8, label='velocity residual (m/s)')
    ax.plot(t, f.d['sats_rel'], color=C[1], lw=0.8, label='satellites − take-off median')
    lab = f.label.astype(bool)
    ax.fill_between(t, 0, 1, where=lab, transform=ax.get_xaxis_transform(), color='#d9d9d9', lw=0, label='labelled attack')
    zs = np.load('/tmp/w/exp/out/vsweep_PCR_iforest.npz'); qi = list(zs['qs']).index(99.9)
    k = f'attack|{fid}|vehicle'
    if k + '__s' in zs.files:
        s = zs[k + '__s'] > zs[k + '__q'][qi]; tw = (np.arange(len(s)) * 50 + 49) / 100.0
        ax.plot(tw[s], np.full(s.sum(), ax.get_ylim()[1] * 0.92), '|', color=INK, ms=4, label='alarm (PCR + isolation forest, same-vehicle, q=99.9)')
    ax.set_ylabel(fid.replace('live_gps_', '').capitalize())
axs[0].legend(loc='upper left', fontsize=6.5, ncol=2)
f = W['live_normal']; t = np.arange(len(f.label)) / 100.0
axs[2].plot(t, vres(f), color=C[0], lw=0.8); axs[2].plot(t, f.d['sats_rel'], color=C[1], lw=0.8)
axs[2].set_ylabel('Benign'); axs[2].set_xlabel('Time since first 3D fix (s)')
fig.savefig(f'{RES}/fig_timeseries.pdf'); plt.close(fig)

# --- Fig: leakage (same model, three splits)
S = json.load(open('/tmp/w/exp/results/summary.json'))
bars = []
for name, key in (('Random rows', 'rows_RAW20_rf'), ('Random windows', 'win_RAW20_rf')):
    if key in S['leaky']: bars.append((name, S['leaky'][key]['f1'][0]))
if 'RAW20|rf' in S['lofo']: bars.append(('Leave one flight out', S['lofo']['RAW20|rf']['f1'][0]))
fig, ax = plt.subplots(figsize=(3.4, 1.8))
y = np.arange(len(bars))
ax.barh(y, [b[1] for b in bars], color=C[0], height=0.5)
for i, b in enumerate(bars): ax.text(b[1] + 0.01, i, f'{b[1]:.3f}', va='center', color=INK, fontsize=7)
ax.set_yticks(y, [b[0] for b in bars]); ax.set_xlim(0, 1.12); ax.set_xlabel('F1 (random forest, raw 20 features)'); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
fig.savefig(f'{RES}/fig_leakage.pdf'); plt.close(fig)
print('ok', os.listdir(RES))

# --- Fig: operating curves, crowd vs same-vehicle calibration
SW = json.load(open('/tmp/w/exp/results/sweep.json'))
name = sys.argv[2] if len(sys.argv) > 2 else 'PCR_iforest'
r = SW[name]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, t, title in zip(axs, ('live_gps_spoof', 'live_gps_jam'), ('Over-the-air spoofing', 'Over-the-air jamming')):
    for (mode, lab), c in zip((('crowd', 'Crowd calibration'), ('vehicle', 'Same-vehicle calibration')), C):
        x = np.array(r[mode]['alarms_per_hour']); y = np.array(r[mode][t]['recall'])
        ax.plot(x, y, '-o', color=c, ms=3.5, label=lab)
    ax.set_xscale('log'); ax.set_title(title, fontsize=8, color=INK)
fig.supxlabel('Alarm events per flight hour on held-out benign flights (log scale)', fontsize=8, y=-0.04); axs[0].set_ylabel('Recall on attack windows'); axs[0].legend(loc='center right', fontsize=6.5); axs[0].set_ylim(-0.03, 1.03)
fig.savefig(f'{RES}/fig_operating.pdf'); plt.close(fig)
print('operating ok')

# --- Fig: per-vehicle false positives, crowd vs same-vehicle (q=99.9)
zs = np.load('/tmp/w/exp/out/vsweep_PCR_iforest.npz'); qi = list(zs['qs']).index(99.9)
import collections
pv = collections.defaultdict(lambda: {'crowd': [], 'vehicle': []})
VMAP = {f.fid: f.vehicle for f in load.flight_review('vehicle')}
for k in zs.files:
    if k.endswith('|vehicle__s') and not k.startswith('attack'):
        b = k[:-len('|vehicle__s')]; v = VMAP[b.split('|')[1]]
        pv[v]['vehicle'].append((zs[k] > zs[b + '|vehicle__q'][qi]).mean())
        pv[v]['crowd'].append((zs[b + '|crowd__s'] > zs['crowd__q'][qi]).mean())
cx = np.array([np.mean(d['crowd']) for d in pv.values()]) * 100; vy = np.array([np.mean(d['vehicle']) for d in pv.values()]) * 100
fl = 0.003
fig, ax = plt.subplots(figsize=(3.4, 3.0))
ax.scatter(np.maximum(cx, fl), np.maximum(vy, fl), s=22, color=C[0], edgecolor='white', linewidth=0.8, zorder=3)
ax.plot([fl, 100], [fl, 100], color=INK2, lw=0.8, ls='--'); ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(fl * 0.7, 100); ax.set_ylim(fl * 0.7, 100)
ax.set_xlabel('Crowd calibration: mean window FPR (%)'); ax.set_ylabel('Same-vehicle calibration: mean window FPR (%)')
ax.text(0.02, 0.97, f'{len(pv)} vehicles; points on the axes edge\nhad no false positive (plotted at {fl}%)', transform=ax.transAxes, va='top', fontsize=6, color=INK2)
fig.savefig(f'{RES}/fig_pervehicle.pdf'); plt.close(fig)
print('pervehicle ok', int((cx < vy).sum()), int((cx > vy).sum()), int((cx == vy).sum()))

# --- Fig: per-flight heatmap of LOFO results (seed means)
import glob as _g
flights = ['live_gps_spoof', 'live_gps_jam', 'plane_sitl_gps_spoof', 'quad_sitl_gps_spoof', 'vtol_sitl_gps_spoof',
           'live_normal', 'h480_sitl_normal', 'quad_sitl_normal', 'tail_sitl_normal', 'vtol_sitl_normal']
cfg = [(fs, m) for fs in ('RAW20', 'DISP20', 'PCR') for m in ('rf', 'xgb', 'lstm', 'ae', 'iforest', 'phys')]
cfg = [c for c in cfg if _g.glob(f'/tmp/w/exp/out/lofo_{c[0]}_{c[1]}_s*.npz')]
Mx = np.zeros((len(cfg), len(flights)))
for i, (fs, m) in enumerate(cfg):
    vals = []
    for p in sorted(_g.glob(f'/tmp/w/exp/out/lofo_{fs}_{m}_s*.npz')):
        zz = np.load(p); row = []
        for fl in flights:
            y = zz[fl + '__y']; pr = zz[fl + '__s'] > zz[fl + '__thr']
            row.append(pr[y == 1].mean() if y.any() else pr[y == 0].mean())
        vals.append(row)
    Mx[i] = np.mean(vals, 0)
NM = {'rf': 'RF', 'xgb': 'XGB', 'lstm': 'LSTM-C', 'ae': 'LSTM-AE', 'iforest': 'IForest', 'phys': 'PhysCheck'}
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list('b', ['#ffffff', '#257de0', '#0e3d7e'])
fig, ax = plt.subplots(figsize=(7.0, 0.22 * len(cfg) + 1.2))
cmo = LinearSegmentedColormap.from_list('o', ['#ffffff', '#f47230', '#8a3a10'])
A = np.ma.array(Mx, mask=np.zeros_like(Mx, bool)); A.mask[:, 5:] = True
B = np.ma.array(Mx, mask=np.zeros_like(Mx, bool)); B.mask[:, :5] = True
ax.imshow(A, cmap=cm, vmin=0, vmax=1, aspect='auto'); ax.imshow(B, cmap=cmo, vmin=0, vmax=0.5, aspect='auto')
for i in range(len(cfg)):
    for j in range(len(flights)):
        ax.text(j, i, f'{Mx[i, j]:.2f}', ha='center', va='center', fontsize=5.5, color='white' if (Mx[i, j] > 0.55 if j < 5 else Mx[i, j] > 0.3) else INK)
ax.set_yticks(range(len(cfg)), [f'{fs} / {NM[m]}' for fs, m in cfg], fontsize=6)
ax.set_xticks(range(len(flights)), [f.replace('_gps_', ' ').replace('_sitl', ' SITL').replace('_', ' ') for f in flights], rotation=30, ha='right', fontsize=6)
ax.axvline(4.5, color=INK, lw=1); ax.grid(False)
for k in range(1, 3): ax.axhline(sum(1 for c in cfg if c[0] in ('RAW20', 'DISP20', 'PCR')[:k]) - 0.5, color=INK, lw=0.8)
ax.set_title('Attack flights: recall                                                     Benign flights: false-positive rate', fontsize=7, color=INK)
fig.savefig(f'{RES}/fig_perflight.pdf'); plt.close(fig)
print('perflight ok')

# --- Fig: source signatures (receiver statistics per flight) and per-vehicle residual bands
import glob as _g2
def fstats(fl):
    return [(np.median(f.d['eph'] if 'eph' in f.d else np.nan), np.median(f.d['satellites_used'] if 'satellites_used' in f.d else np.nan)) for f in fl]
FRS = load.flight_review('sitl')
groups = [('UAV Attack SITL', [f for f in W.values() if f.source == 'sitl']), ('Flight Review SITL', FRS),
          ('UAV Attack live', [f for f in W.values() if f.source == 'hardware']), ('Flight Review hardware', FR)]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
order = [3, 1, 0, 2]
for k in order:
    (lab, fl), c = groups[k], C[k]
    st = np.array(fstats(fl)); big = k != 3
    axs[0].scatter(st[:, 1] + (np.random.default_rng(k).normal(0, 0.15, len(st)) if big else 0), st[:, 0], s=28 if big else 9, color=c, label=lab,
                   edgecolor='white' if not big else INK, linewidth=0.5, alpha=1.0 if big else 0.55, zorder=3 if big else 2, marker='o' if k != 0 else 'D')
axs[0].set_yscale('log'); axs[0].set_xlabel('Median satellites used per flight'); axs[0].set_ylabel('Median eph per flight (m)')
axs[0].legend(fontsize=6, loc='upper right')
band = np.sort(json.load(open('/tmp/w/exp/results/evasion.json'))['band'])
axs[1].plot(band, np.arange(1, len(band) + 1) / len(band), color=C[0], drawstyle='steps-post', label='per vehicle (same-vehicle band)')
axs[1].axvline(35.28, color=C[1], ls='--', lw=1.2, label='all 325 public flights (crowd band)')
axs[1].set_xscale('log'); axs[1].set_xlabel('99.9th pct. of benign velocity residual (m/s)'); axs[1].set_ylabel('Cumulative fraction of vehicles')
axs[1].legend(fontsize=6, loc='lower right')
fig.savefig(f'{RES}/fig_sources_bands.pdf'); plt.close(fig)
print('sources ok')
