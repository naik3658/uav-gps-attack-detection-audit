import numpy as np, json
z=np.load('out/vsweep_PCR_iforest.npz'); qs=list(z['qs']); i=qs.index(99.9)
def ev(a): a=a.astype(int); return int(((a[1:]==1)&(a[:-1]==0)).sum()+(len(a) and a[0]==1))
out={}
for K,M in ((1,1),(2,3),(3,5),(5,10),(8,10)):
    def per(p): return np.convolve(p.astype(int),np.ones(M,int))[:len(p)]>=K
    E=0;H=0;anyf=[]
    for k in z.files:
        if k.endswith('|vehicle__s') and not k.startswith('attack'):
            b=k[:-len('|vehicle__s')]; a=per(z[k]>z[b+'|vehicle__q'][i]); E+=ev(a); H+=len(a)*0.5/3600; anyf.append(a.any())
    r={'aph':E/H,'any':float(np.mean(anyf))}
    for t in ('live_gps_spoof','live_gps_jam'):
        s=z[f'attack|{t}|vehicle__s']; y=z[f'attack|{t}__y']; a=per(s>z[f'attack|{t}|vehicle__q'][i])
        h=np.where(a&(y==1))[0]; r[t]=(float(a[y==1].mean()), float((h[0]-np.argmax(y))*0.5) if len(h) else None)
    out[f'{K}/{M}']=r; print(K,M,r)
json.dump(out,open('results/persist.json','w'),indent=1)
