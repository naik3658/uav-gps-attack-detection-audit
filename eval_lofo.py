import sys, glob, numpy as np, json, collections
import common
def load(path):
    z = np.load(path); d = collections.defaultdict(dict)
    for k in z.files:
        fid, key = k.split('__'); d[fid][key] = z[k]
    return d
def summarize(path):
    d = load(path); per = {}
    Y, S, P = [], [], []
    for fid, r in d.items():
        pred = (r['s'] > r['thr']).astype(int)
        per[fid] = common.metrics(r['y'], r['s'], pred)
        Y.append(r['y']); P.append(pred)
        # scores are not comparable across folds (different models); pooled AUC uses rank within fold
        S.append(r['s'] - r['thr'])
    Y, S, P = map(np.concatenate, (Y, S, P))
    return common.metrics(Y, S, P), per
if __name__ == '__main__':
    for p in sorted(glob.glob(sys.argv[1] + '/lofo_*.npz')):
        tot, per = summarize(p)
        att = {k: v['recall'] for k, v in per.items() if v['n_attack']}
        ben = {k: round(v['fpr'], 3) for k, v in per.items()}
        print(p.split('/')[-1], 'F1=%.3f rec=%.3f fpr=%.4f prauc=%.3f' % (tot.get('f1') or 0, tot['recall'], tot['fpr'], tot.get('pr_auc', 0)))
        print('   recall', {k: round(v, 2) for k, v in att.items()})
        print('   fpr', ben)
