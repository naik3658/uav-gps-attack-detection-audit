"""E3: how easily does each feature set reveal WHERE data came from (simulator vs real vehicle)?
Benign windows only; 5-fold GroupKFold by flight; random forest on window statistics.
Also: impurity importance of a RAW20 random forest trained on all 10 UAV Attack flights (attack vs benign)."""
import numpy as np, collections
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
import load, feats, common

rng = np.random.default_rng(0)
W = load.whelan()
H = load.flight_review('hardware'); S = load.flight_review('sitl')
H = [H[i] for i in rng.choice(len(H), 60, replace=False)]
S = [S[i] for i in rng.choice(len(S), 60, replace=False)]
fl = [f for f in W if f.attack == 'normal'] + H + S
lab = np.array([1 if f.source in ('hardware', 'fr_hardware') else 0 for f in fl])
out = {}
for fs in ["RAW20", "DISP20", "PCR", "PCR_KIN", "RESID"]:
    names = feats.FEATURE_SETS[fs]
    X, Y, G = [], [], []
    for i, f in enumerate(fl):
        x, _, _ = common.windows(f, names, 100)
        if len(x) > 300: x = x[np.sort(rng.choice(len(x), 300, replace=False))]
        X.append(common.summ(x)); Y += [lab[i]] * len(x); G += [i] * len(x)
    X, Y, G = np.concatenate(X), np.array(Y), np.array(G)
    accs = []
    for tr, te in GroupKFold(5).split(X, Y, G):
        m = RandomForestClassifier(200, n_jobs=4, random_state=0, class_weight='balanced').fit(X[tr], Y[tr])
        accs.append(balanced_accuracy_score(Y[te], m.predict(X[te])))
    out[fs] = (float(np.mean(accs)), float(np.std(accs)))
    print(fs, 'sim-vs-real balanced acc %.3f +- %.3f' % out[fs], flush=True)
# importance on the attack task
names = feats.RAW20
sc = common.fit_scaler(W, names)
x, y, _ = common.stack(W, names, 20, sc, max_per_flight=4000, rng=rng)
m = RandomForestClassifier(300, n_jobs=4, random_state=0, class_weight='balanced_subsample').fit(common.summ(x), y)
imp = m.feature_importances_.reshape(6, len(names)).sum(0)
order = np.argsort(-imp)
out['importance_RAW20'] = [(names[i], float(imp[i])) for i in order]
print(out['importance_RAW20'][:8])
common.jdump(out, 'out/shortcut.json')
