from profile_grid import *
from follow import infer
from region import at
from scipy.ndimage import gaussian_filter
def tilted(g,tangent):
 a=g['axes']
 sn=tangent/np.hypot(1,tangent);cs=1/np.hypot(1,tangent)
 return {**g,'axes':np.stack([a[0],cs*a[1]+sn*a[2],cs*a[2]-sn*a[1]])}
def volume(g,g1,source,x,y,d):
 sample=vol(source,g)
 result=np.empty((len(y),len(x),len(d)),dtype='f4')
 for i in range(0,len(y),8):
  tt,ss,dd=np.meshgrid(y[i:i+8],x,d,indexing='ij')
  result[i:i+8]=sample(xyz(g1,np.stack((ss,dd,tt),-1)))
 return result
def get(n,radius=60,extra=40):
 for num,g,meshes,s,t,d in spans():
  if num!=n:continue
  x=np.arange(len(s)+extra);y=np.arange(-radius,radius+1)
  near=np.arange(-12,13)
  base=project(meshes['w046'],g,x[:5],near)[...,0]
  angle=-float(np.polyfit(near,np.median(base,axis=1),1)[0])
  g1=tilted(g,angle)
  a=project(meshes['w046'],g1,x,y)[...,0]
  print('chart',num,'slope',round(angle,3),'shape',a.shape,'missing',int(np.isnan(a).sum()),'seeds',np.round(a[::10,0]).astype(float),flush=True)
  c=volume(g,g1,ct,x,y,d)
  prob=volume(g,g1,m7,x,y,d)
  return dict(a=a,s=x,t=y,d=d,cv=c,mp=prob,origin=g1['origin'],axes=g1['axes'],slope=angle)
