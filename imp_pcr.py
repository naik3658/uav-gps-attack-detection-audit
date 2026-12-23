import numpy as np, json, load, feats, common
from sklearn.ensemble import RandomForestClassifier
rng=np.random.default_rng(0); W=load.whelan(); out={}
for fs in ('RAW20','PCR'):
    names=feats.FEATURE_SETS[fs]; sc=common.fit_scaler(W,names)
    x,y,_=common.stack(W,names,20,sc,max_per_flight=4000,rng=rng)
    m=RandomForestClassifier(300,n_jobs=4,random_state=0,class_weight='balanced_subsample').fit(common.summ(x),y)
    imp=m.feature_importances_.reshape(6,len(names)).sum(0); o=np.argsort(-imp)
    out[fs]=[(names[i],float(imp[i])) for i in o]
json.dump(out,open('results/importance.json','w'),indent=1); print(out['PCR'][:8])
