"""Track from both adjacent and earlier rows at different baselines."""
import numpy as np
from scipy.ndimage import gaussian_filter as gf, gaussian_filter1d as gf1
from propagate import interp
from follow import infer
def match(c,m,d,seed,*,channel=.8,r=16,steps=(1,4,8),weight=.012,cut=3,drift=.12):
 mid=c.shape[0]//2
 sl=slice(mid-cut,mid+cut+1)
 f,_=infer(c[sl],m[sl],d,seed[sl])
 front=np.empty(c.shape[:2]);front[sl]=f
 cv=gf(c,(.75,1,.95))/95; surf=gf(m,(.75,1,.95))/160
 stepgrid=np.arange(-1.75,1.76,.25)
 offsets=np.arange(-r,r+.01,2.)
 for sign in [-1,1]:
  for row in range(mid+sign*(cut+1),mid+sign*(mid+1),sign):
   prev=row-sign;center=front[prev]
   speed=gf1((front[prev]-front[prev-sign*3])/3.,5.).clip(-1.65,1.65)
   guess=center+speed
   test=guess[:,None]+stepgrid
   cost=.003*stepgrid[None,:]**2 +.015*np.maximum(0,abs(test-center[:,None])-1.5)**2
   for field,w in ((cv,1-channel),(surf,channel)):
    candidate=interp(field[row],(test[:,:,None]+offsets).reshape(len(test),-1),d).reshape(*test.shape,-1)
    loss=np.zeros_like(cost);norm=0
    for lag in steps:
     j=row-sign*lag
     if (j-mid)*sign < -cut:continue
     template=interp(field[j],front[j,:,None]+offsets,d)
     wt=lag**(-.45)
     loss+=wt*np.mean(np.minimum((candidate-template[:,None,:])**2,.65),axis=-1)
     norm+=wt
    cost+=w*gf1(loss/norm,2.7,axis=0)
   cost+=weight*(1-np.clip(interp(surf[row],test,d),0,1))**2
   fit=test[np.arange(len(test)),np.argmin(cost,axis=1)]
   front[row]=gf1((1-drift)*fit+drift*guess,.8)
 return gf(front,(.95,.95))
