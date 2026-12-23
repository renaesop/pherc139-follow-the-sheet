"""Fix short, paired depth jumps only in columns intersecting a known missing band."""
import numpy as np
def jumps(h,missing):
    # A single one-way jump, real fold, or gap-free input is not enough to act.
    if not missing.any(): return h
    d=np.diff(h,axis=0)
    edges=np.abs(d)>8
    y,x=np.nonzero(edges)
    idx=np.lexsort((y,x))
    y,x=y[idx],x[idx]
    u,v,x0=y[:-1],y[1:],x[:-1]
    n=v-u
    count=np.cumsum(missing,dtype=int)
    valid=((x0==x[1:])&(n>0)&(n<=9)&(3*(count[v]-count[u])>=n)
        &(d[u,x0]*d[v,x0]<0)&(np.abs(h[u,x0]-h[v+1,x0])<=n+1))
    a,b,j=u[valid],v[valid],x0[valid]
    # Consecutive runs on opposite sides of a common boundary are ambiguous. Abstain.
    touch=(a[1:]==b[:-1])&(j[1:]==j[:-1])
    take=np.ones(len(j),bool)
    take[1:] &= ~touch;take[:-1]&=~touch
    a,b,j=a[take],b[take],j[take]
    out=h.copy()
    for k in range(1,10):
        sel=b-a>=k
        lo,hi,cols=a[sel],b[sel]+1,j[sel]
        value=h[lo,cols]+k/(hi-lo)*(h[hi,cols]-h[lo,cols])
        out[lo+k,cols]=value
    return out

