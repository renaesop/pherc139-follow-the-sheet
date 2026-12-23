"""A local propagation in the transverse direction. Fitter reads no reference surface."""
import numpy as np
from scipy.ndimage import gaussian_filter as gf, gaussian_filter1d as gf1
from follow import infer,tissue_near_face
def interp(x,depth,d):
 j=np.arange(x.shape[0])[:,None];p=np.clip(depth-d[0],0,x.shape[1]-1.001)
 k=p.astype(int)
 return x[j,k]*(k+1-p)+x[j,k+1]*(p-k)
