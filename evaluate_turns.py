"""Evaluate after fitting. Never use the independent reconstruction to choose paths."""
from pathlib import Path as P
import numpy as np
from ref.locate import load,near
from fetch import read,put,sha
import time
u=9.362
turns=range(40,48)
def metrics(dist,want):
    valid=np.isfinite(dist).sum(axis=0)
    order=dist.argsort(axis=0)
    closest=np.take_along_axis(dist,order,axis=0)
    first,second=closest[:2]
    labels=order[0]+40
    safe=(valid>=2)&(first<=45)&(second>=2*first)
    return dict(nodes=len(labels),turns={int(k):int(((labels==k)&(valid>=1)).sum())for k in np.unique(labels)},near=int((labels==want).sum()),twoFound=int((valid>=2).sum()),safe=int((safe&(labels==want)).sum()),safeOther=int((safe&(labels!=want)).sum()),caution=int((~safe).sum()),dMedian_um=round(float(np.median(first)),3),d95_um=round(float(np.percentile(first,95)),3),want95_um=round(float(np.percentile(dist[want-40],95)),3))
def main():
    assert all(sha(P('ref')/i['path'])==i['sha256'] for i in read('inputs.json'))
    out=P('results'); report=[]
    surfaces=[load(P(f'ref/turns/PHerc0139_t{k:03d}')) for k in turns]
    files=sorted(p for p in out.glob('*.npz') if p.stem.startswith(('core','north','south','beyond')))
    for f in files:
        target=42
        entry=dict(window=f.stem,target=target,methods={})
        data=dict(np.load(f))
        names=[k for k in data if k not in ('s','t')]
        shapes=[data[k].shape for k in names]
        pts=np.concatenate([data[k].reshape(-1,3)[:,::-1] for k in names],axis=0)
        ref=np.stack([near(q,valid,pts,reach=60)[0] for q,valid in surfaces])*u
        assert (np.isfinite(ref).sum(0)>=1).all()
        pieces=np.split(ref,len(names),axis=1)
        for label,ds in zip(names,pieces):
            entry['methods'][label]=metrics(ds,target)
        np.savez_compressed(out/('d-'+f.stem+'.npz'),**dict(zip(names,pieces)))
        print(f.stem,' / '.join(k+' '+str(v['safe'])+'/'+str(v['nodes'])+' other '+str(v['safeOther'])for k,v in entry['methods'].items()),flush=True)
        report.append(entry)
    put(out/'turns.json',report)
if __name__=='__main__':main()
