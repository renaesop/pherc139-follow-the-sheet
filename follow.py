"""Continue a papyrus surface from one edge using a CT + M7 cost volume."""
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d

def follow(cv,mp,d,start,alpha=0.7,slope=.24,seedcols=5,lateral=.08):
    surface=np.clip(gaussian_filter(mp.astype('f4'),(1.55,1.2,.8))/160,0,1)
    tissue=np.clip((gaussian_filter(cv.astype('f4'),(1.55,1.2,.9))-42)/96,0,1)
    costs=(1-alpha)*(1-tissue)**2+alpha*(1-surface)**2
    coord=d.astype('f4')[None,None,:]
    dist=abs(coord-start[:,0,None,None])
    costs+=.04*(dist/48)**4
    costs[:,:seedcols]+=.04*(coord-start[:,:seedcols,None])**2
    nt,ns,nd=costs.shape
    history=np.zeros(costs.shape,'i1')
    def trace(costs):
        prior=costs[:,0].copy()
        for j in range(1,ns):
            ext=np.pad(prior,((0,0),(1,1)),constant_values=1.e9)
            l=ext[:,:-2]+slope
            r=ext[:,2:]+slope
            history[:,j]=( (r<prior)&(r<l) ).astype('i1') - ((l<prior)&(l<=r))
            prior=costs[:,j]+np.minimum(np.minimum(l,r),prior)
        path=np.empty((nt,ns),'f4')
        idx=prior.argmin(1)
        for j in reversed(range(ns)):
            path[:,j]=d[idx]
            idx+=history[np.arange(nt),j,idx]
        return path
    z=trace(costs)
    for sig in (5.,3.,1.5):
        center=gaussian_filter1d(z,sig,axis=0)
        z=trace(costs+lateral*(coord-center[...,None])**2)
    return gaussian_filter(z,(1.35,1.3))

def tissue_near_face(cv,d,face,limit=2.75):
    """Stop at the first tissue plateau. Do not go to an unconstrained maximum."""
    from scipy.ndimage import map_coordinates
    smoothed=gaussian_filter(cv.astype('f4'),(.9,.9,.7))
    r,c=np.indices(face.shape)
    offsets=np.arange(-limit,limit+.01,.25)
    response=np.stack([map_coordinates(smoothed,(r,c,face-d[0]+u),order=1,mode="nearest") for u in offsets],-1)
    cost=np.maximum(110.-response,0.)**2+38.*offsets**2
    change=offsets[cost.argmin(-1)]
    return face+gaussian_filter(change,(1.6,1.6))

def infer(cv,mp,d,start):
    if start.shape!=(cv.shape[0],5) or not np.isfinite(start).all(): raise ValueError('Five seed columns required')
    face=follow(cv,mp,d,start,1.)
    return face,tissue_near_face(cv,d,face)
