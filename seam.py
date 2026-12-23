"""Merge two overlapping accepted TIFXYZ patches in their common local chart."""
from pathlib import Path
import numpy as np, tifffile
from section import plane,vol
from region import project
from experiment import spans,points,ct,sha,put
from fetch import read
from evaluate_turns import metrics,near,load,turns,u
from scipy.ndimage import distance_transform_edt,label
out=Path("results")
def weighted(a,b):
    ok=np.isfinite(a);other=np.isfinite(b);valid=ok|other
    if not np.any(ok&other) or label(valid)[1]!=1:raise ValueError("Disconnected")
    err=abs(a-b)[ok&other]
    if err.max()>4 or np.percentile(err,95)>1:raise ValueError("Conflicting overlap")
    weights=[distance_transform_edt(np.pad(x,1))[1:-1,1:-1]**2 for x in (ok,other)]
    merged=np.full(a.shape,np.nan)
    merged[valid]=((weights[0]*np.nan_to_num(a)+weights[1]*np.nan_to_num(b))[valid]/
                   (weights[0]+weights[1])[valid])
    return merged,valid
def flat_grid(g,a,b,s,t,alt=False):
    first=np.full((len(t),len(s)),np.nan)
    first[-60-t[0]:61-t[0],:261]=plane(g,a)[...,1]
    second=project(b,g,s,t,alt)[...,0]
    return weighted(first,second)
def main():
    assert [x['export'] for x in read(out/'wide.json')]==[True,True,False]
    f1,f2,_=list(spans())
    g=f1[1]
    x,y=[np.load(out/f'wide{n}.npz')['trace'] for n in [1,2]]
    p=plane(g,y)
    assert p[...,0].min()>0 and abs(p[...,2]).max()<218
    s=np.arange(0,int(np.ceil(p[...,0].max()))+1)
    t=np.arange(int(np.floor(p[...,2].min())),int(np.ceil(p[...,2].max()))+1)
    z,ok=flat_grid(g,x,y,s,t)
    alt,ok2=flat_grid(g,x,y,s,t,True)
    assert np.array_equal(ok,ok2)
    sep=float(np.max(abs(z-alt)[ok]))
    loc=points(g,s,t,z).astype('f4')
    loc[~ok]=-1
    flat=loc[ok].astype('f8')
    depth=plane(g,loc.astype('f8'))[...,1]
    depth[~ok]=np.nan
    slopes=np.concatenate([np.diff(depth,axis=i).ravel() for i in (0,1)])
    worst=float(np.nanmax(abs(slopes)))
    valid=ok[:-1,:-1]&ok[1:,:-1]&ok[1:,1:]&ok[:-1,1:]
    v00,v10,v11,v01=(m[valid].astype(float) for m in (loc[:-1,:-1],loc[1:,:-1],loc[1:,1:],loc[:-1,1:]))
    tri=np.stack([np.cross(b-a,c-a) for a,b,c in [(v00,v10,v11),(v00,v11,v01),(v00,v10,v01),(v10,v11,v01)]])
    area=(np.linalg.norm(tri[:2],axis=-1).sum()*.5)*(.009362**2)
    proj=(tri@g['axes'][1]).min()
    useful=np.zeros_like(ok)
    for row in (0,1):
        for col in (0,1):
            useful[row:row+len(ok)-1,col:col+len(s)-1]|=valid
    # Only sample within a previously available block group.
    left=np.broadcast_to(((t[:,None]>=-60)&(t[:,None]<=60))&(s[None,:]<=260),ok.shape)
    intensity=np.zeros(ok.shape,'f4')
    for side,frame in ((ok&left,g),(ok&~left,f2[1])):
        intensity[side]=vol(ct,frame)(loc[side].astype(float))
    arr=intensity[ok]
    d=np.stack([near(*load(Path(f'ref/turns/PHerc0139_t{k:03d}')),flat[:,::-1],reach=60)[0]for k in turns])*u
    check=metrics(d,42)
    report=dict(validVertices=len(flat),cells=int(valid.sum()),outside=int((~ok).sum()),orphan=int((ok&~useful).sum()),islands=label(valid)[1],areaMM2=float(area),minProjectedArea=float(proj),maxDepthEdge=worst,diagonalChange=sep,below75=int((arr<75).sum()),**check)
    print(report,flush=True)
    assert worst<=2 and sep<1 and label(valid)[1]==1 and (ok==useful).all() and proj>.99 and (arr<75).mean()<.10 and check['safe']==len(arr)
    dest=out/'pherc0139-joined-from-a.tifxyz'
    dest.mkdir(exist_ok=True)
    for j,k in enumerate("xyz"):tifffile.imwrite(dest/(k+'.tif'),loc[...,j],metadata=None)
    put(dest/'meta.json',dict(bbox=[flat.min(0).tolist(),flat.max(0).tolist()],format='tifxyz',scale=[1.,1.],type='seg',uuid=dest.stem))
    reload,mask=load(dest)
    assert np.array_equal(ok,mask) and np.array_equal(loc,reload[...,::-1])
    put(out/'seam.json',dict(**report,sha256={p.name:sha(p)for p in sorted(dest.iterdir())}))
    np.savez_compressed(out/'seam-preview.npz',intensity=intensity,mask=ok)
if __name__=='__main__':main()
