"""Fit only from the original scan products. The peer turn files are never read here."""
from profile_grid import *
from follow import infer
from region import at
from fetch import put,sha
from rebuild import write_xyz
from track import paths,refine
import sys
def stats(g,x,ct_lookup):
    samples=ct_lookup(x)
    return dict(points=int(samples.size),below75=int((samples<75).sum()),below65=int((samples<65).sum()),below85=int((samples<85).sum()),median=float(np.median(samples)),edgesOverTwo=int(sum((abs(np.diff(x,axis=i)@g['axes'][1])>2).sum()for i in [0,1])))
def run(online=False):
    check_inputs(not online)
    out=Path('results')
    out.mkdir(exist_ok=True)
    records=[]
    for n,g,meshes,s,t,d in spans():
        sample=vol(ct,g)
        for case in ('core','north','south','beyond'):
            sc,tc=s,t
            if case=='north':tc=np.arange(37,61)
            if case=='south':tc=np.arange(-60,-36)
            if case=='beyond':sc=np.arange(len(s)+40)
            a=project(meshes['w046'],g,sc,tc)[...,0]
            if not np.isfinite(a).all():
                records.append(dict(n=n,case=case,skip='invalid projection',invalid=int((~np.isfinite(a)).sum())))
                continue
            try:
                cv=raw(g,ct,sc,tc,d)
                mp=raw(g,m7,sc,tc,d)
            except (AssertionError,KeyError):
                records.append(dict(n=n,case=case,skip='no full CT/M7 coverage in pinned blocks'))
                continue
            face,z=infer(cv,mp,d,a[:,:5].copy())
            if case=='core':
                old=refine(cv,d,paths(cv,d,a,which="A",weight=.38))
                methods=dict(published=a,ctonly=old,face=face,trace=z)
            else:methods=dict(published=a,trace=z)
            extent=slice(len(s),None) if case=='beyond'else slice(None)
            ss=sc[extent]
            grid={k:points(g,ss,tc,v[:,extent]) for k,v in methods.items()}
            entry=dict(n=n,case=case,shape=list(grid['trace'].shape[:2]))
            if case=='core':
                grid['trace']=grid['trace'].astype('f4').astype('f8')
            for k in grid:entry[k]=stats(g,grid[k],sample)
            np.savez_compressed(out/f'{case}{n}.npz',**grid,s=ss,t=tc)
            records.append(entry)
            print(n,case,[(k,entry[k]['below75']) for k in grid],entry['trace']['edgesOverTwo'],flush=True)
    put(out/'samples.json',records)
if __name__=='__main__':run('--fetch' in sys.argv)
