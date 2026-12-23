"""Where two independently seeded grids cover the same voxel rays, measure their separation."""
from profile_grid import *
from section import plane
from fetch import put
from scipy.spatial import cKDTree
out=[]
for n,g,m,s,t,d in spans():
    if n==3:break
    a,b=[np.load(f'results/wide{k}.npz')for k in (n,3-n)]
    for key in ('published','trace','reference'):
        p=plane(g,a[key])
        dist=cKDTree(b[key].reshape(-1,3)).query(a[key].reshape(-1,3))[0]
        item=dict(frame=n,method=key,near1=int((dist<=1).sum()),near2=int((dist<=2).sum()),nearest=float(dist.min()))
        for alt in (True,False):
            # Patches are small. Keep the corner crop within the range used by project().
            depth=project(b[key],g,a['s'],a['t'],alt)[...,0]
            mask=np.isfinite(depth)
            delta=abs(p[...,1]-depth)[mask]
            result=dict(rays=len(delta))
            if len(delta):
                result.update(median=float(np.median(delta)),p95=float(np.percentile(delta,95)),worst=float(delta.max()),over2=int((delta>2).sum()))
            item['alt'if alt else 'standard']=result
        out.append(item);print(n,key,item['nearest'],item['standard'],flush=True)
put('results/overlap.json',out)
