from scipy.ndimage import gaussian_filter as gf
import numpy as np
from follow import tissue_near_face
from rebuild import points
from advance import match
def finish(c,d,f,s,t,g,sample,radius=.75):
    """Nudge the interpolated curve toward tissue, using the original voxels."""
    v=tissue_near_face(c,d,f)
    offsets=np.linspace(-radius,radius,11)
    xyz=points(g,s,t,v)
    near=np.stack([sample(xyz+g['axes'][1]*o) for o in offsets],-1)
    score=gf(np.maximum(105.-near,0)**2,(.6,.6,0))+100.*offsets**2
    delta=offsets[score.argmin(2)]
    return gf(v+gf(delta,(1.6,1.6)),(.8,.8))
def fit(c,m,d,seed,s,t,g,sample):
    f=match(c,m,d,seed,weight=.004,channel=.5)
    return finish(c,d,f,s,t,g,sample)
