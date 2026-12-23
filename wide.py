"""Larger joint fit. Reject a whole location if a side is absent or changes turns."""
from experiment import spans,project,raw,ct,m7,infer,np,points,stats,vol,Path,put,write_xyz,check_inputs
from fetch import sha,read
from evaluate_turns import metrics,turns,load,near,u
from section import plane
from region import at
import json
def main():
    check_inputs(True)
    out=Path('results')
    assert all(sha(Path('ref')/i['path'])==i['sha256'] for i in read('inputs.json'))
    surfaces=[load(Path(f'ref/turns/PHerc0139_t{k:03d}')) for k in turns]
    records=[]
    for n,g,meshes,s,t,d in spans():
        ss=np.arange(len(s)+40);tt=np.arange(-60,61)
        a=project(meshes['w046'],g,ss,tt)[...,0]
        entry=dict(location=n,rows=len(tt),cols=len(ss),missing=int((~np.isfinite(a)).sum()),export=False)
        records.append(entry)
        if entry['missing']:
            print('skip',n,entry['missing']);continue
        cv=raw(g,ct,ss,tt,d)
        mp=raw(g,m7,ss,tt,d)
        face,curve=infer(cv,mp,d,a[:,:5].copy())
        pub=points(g,ss,tt,a)
        trace=points(g,ss,tt,curve).astype('f4').astype('f8')
        # Compare the reference release in the same rays as the candidate.
        peer=project(surfaces[2][0][...,::-1].astype(float),g,ss,tt)[...,0]
        assert np.isfinite(peer).all()
        peer_xyz=points(g,ss,tt,peer)
        for title,xyz in [('published',pub),('trace',trace),('reference',peer_xyz)]:
            entry[title]=stats(g,xyz,vol(ct,g))
            if title=='reference':continue
            pts=xyz.reshape(-1,3)[:,::-1]
            dd=np.stack([near(q,valid,pts,reach=60)[0] for q,valid in surfaces])*u
            entry[title]['check']=metrics(dd,42)
            np.save(out/f'{title}-dist-{n}.npy',dd)
        common=np.load(out/f'core{n}.npz')['trace']
        delta=np.linalg.norm(trace[24:-24,:-40]-common,axis=2)
        entry.update(shift95=float(np.percentile(delta,95)),shiftMax=float(delta.max()))
        sc=entry['trace']; sf=sc['check']
        entry['export']=bool(sf['safe']>=.99*sf['nodes'] and not sf['safeOther'] and not sc['edgesOverTwo'] and sc['below75']<.1*sc['points'] and delta.max()<=4)
        if entry['export']:
            target=out/f'pherc0139-s{n}-wide.tifxyz'
            result,entry['geometry']=write_xyz(trace,target,g)
            assert np.array_equal(result,trace)
            entry['sha256']={p.name:sha(p) for p in sorted(target.iterdir())}
        print(n,entry['export'],entry['shiftMax'],sf,flush=True)
        # Extra positions are not used to calculate a pooled test score.
        np.savez_compressed(out/f'wide{n}.npz',published=pub,trace=trace,reference=peer_xyz,s=ss,t=tt)
    put(out/'wide.json',records)
if __name__=='__main__':main()
