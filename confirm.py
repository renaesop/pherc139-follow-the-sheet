"""Reproduce the tilted chart for the third location and test the frozen fit."""
from chart import *
from polish import fit
from evaluate_turns import load,near,metrics,turns,u
from rebuild import write_xyz
from fetch import sha,read,put
from section import plane
from experiment import stats
import sys
out=Path('results')
def checks(x,ref):
 xyz=x.reshape(-1,3)[:,::-1]
 dist=np.stack([near(q,valid,xyz,reach=60)[0] for q,valid in ref])*u
 return metrics(dist,42)
def compute(z,g,sample,sl=None):
 y,x=sl or (slice(None),slice(None))
 return fit(z['cv'][y,x],z['mp'][y,x],z['d'],z['a'][y,:5],z['s'][x],z['t'][y],g,sample)
def run():
 check_inputs(True);out.mkdir(exist_ok=True)
 assert all(sha(Path('ref')/j['path'])==j['sha256']for j in read('inputs.json'))
 sample=vol(ct,next(t[1] for t in spans()if t[0]==3))
 z=get(3);g=dict(axes=z['axes'],origin=z['origin'])
 a=z['a'];assert a.shape==(121,243) and np.isfinite(a).all()
 v=compute(z,g,sample)
 inside=(slice(24,-24),slice(None,-40))
 core=compute(z,g,sample,inside)
 delta=np.abs(core-v[inside])
 old=infer(z['cv'],z['mp'],z['d'],a[:,:5])[1]
 def positions(data,depth):
  return points(g,data['s'],data['t'],depth).astype('f4').astype('f8')
 trace=positions(z,v)
 # Fit the extension independently, before opening the comparison surfaces.
 ex=None
 try:
  e=get(3,68,48)
  assert np.allclose(e['axes'],z['axes'])
  if np.isfinite(e['a'][:,:5]).all():
   ex=positions(e,compute(e,g,sample))
 except (AssertionError,FileNotFoundError) as err:
  print('Extended field outside cached scan',type(err).__name__)
 ref=[load(Path(f'ref/turns/PHerc0139_t{n:03d}'))for n in turns]
 peer=project(ref[2][0][...,::-1].astype(float),g,z['s'],z['t'])[...,0]
 assert np.isfinite(peer).all()
 measures=dict(tiltSlope=z['slope'],tiltDegrees=float(np.rad2deg(np.arctan(z['slope']))),missing=0,coreMax=float(delta.max()),core95=float(np.percentile(delta,95)))
 arrays={'w046':positions(z,a),'oldOnNewChart':positions(z,old),'candidate':trace,'reference':positions(z,peer)}
 for k,x in arrays.items():
  r=stats(g,x,sample)
  if k!='reference':r['distances']=checks(x,ref)
  measures[k]=r
  print(k,r,flush=True)
 r=measures['candidate'];sc=r['distances']
 accept=bool(sc['safe']>=.99*sc['nodes'] and not sc['safeOther'] and not r['edgesOverTwo'] and r['below75']<.10*r['points'] and delta.max()<=4)
 measures['passesPriorGates']=accept
 assert accept
 target=out/'pherc0139-tilted-third.tifxyz'
 reread,measures['geometry']=write_xyz(trace,target,g)
 assert np.array_equal(reread,trace)
 measures['outerTrial']=dict(fitted=ex is not None,exported=False)
 if ex is not None:
  overlap=(slice(8,-8),slice(None,-8))
  outside=np.ones(ex.shape[:2],bool);outside[overlap]=False
  dlt=np.linalg.norm(ex[overlap]-trace,axis=-1)
  ext=ex[outside];er=checks(ext,ref)
  measures['outerTrial'].update(comparison=er,below75=int((sample(ext)<75).sum()),displacementMax=float(dlt.max()),displacement95=float(np.percentile(dlt,95)),missingW046=int(np.isnan(e['a']).sum()),fullGridEdgesOverTwo=stats(g,ex,sample)['edgesOverTwo'])
  print(measures['outerTrial'],flush=True)
 put(out/'third.json',measures)
 np.savez_compressed(out/'third.npz',**arrays,s=z['s'],t=z['t'])
if __name__=='__main__':run()
