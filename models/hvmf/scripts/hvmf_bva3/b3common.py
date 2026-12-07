"""Exclusive BVA3 paths; immutable historical inputs and deterministic analysis."""
from pathlib import Path
import os,sys,json,hashlib,datetime,time,argparse,importlib.util
sys.dont_write_bytecode=True
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[var]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
BASE=ROOT/'results/human_view_motion_foundation';OUT=BASE/'hvmf_bva3_continuity_persistence_v1'
STAGES={'BVA1':'hvmf_bva1_behavioral_validation_v1','CE1':'hvmf_stage2_ce1_continuous_execution_v1','CE2':'hvmf_stage2_ce2t_temporal_subgoal_v1','S1':'hvmf_stage2_t2s1_spatial_goal_v1','J1':'hvmf_stage2_t2j1_joint_spatiotemporal_v1','J2':'hvmf_stage2_t2j2_joint_execution_v1','BF':'gru_mdn_v1_5_behavior_factorized_v1','I2':'hvmf_i2_goal_trend_execution_v1','RCA':'hvmf_speed_rca_v1'}
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def binding(path):
 p=Path(path);h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return {'bytes':p.stat().st_size,'sha256':h.hexdigest()}
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return clean(x.item())
 if isinstance(x,float) and not np.isfinite(x):return None
 if isinstance(x,Path):return str(x)
 return x
def read(p):return json.loads(Path(p).read_text('utf8'))
def save(name,v):
 assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def textfile(name,v):
 assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v,encoding='utf8')
def npz(name,**v):
 assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def arrays(p,keys=None):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in (z.files if keys is None else keys)}
def check():
 assert binding(OUT/'protocol.json')['sha256']==(OUT/'protocol.sha256').read_text().strip();return read(OUT/'protocol.json')
def load_models_module():
 sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t2j2'))
 spec=importlib.util.spec_from_file_location('BVA3_readonly_joint_model',ROOT/'scripts/hvmf_stage2_t2j2/model.py')
 m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def inside(v,lo,hi,lop=False,hip=False):return np.where(lop,v>lo,v>=lo)&np.where(hip,v<hi,v<=hi)
def speed(history):return np.linalg.norm(history[:,-3:].sum(1),axis=-1)/.3
def goal_class(v,g):
 # Original retrospective class definitions applied to a scripted deployable representative.
 low=v<=.05;target=g<=.05;goal=np.where(low,np.where(target,1,2),np.where(target,0,3))
 trend=np.where(g-v<-.025,0,np.where(g-v>.025,2,1));return (3*goal+trend).astype(np.int64)
def signals(history,y):
 h=np.broadcast_to(history,y.shape[:-2]+history.shape[-2:]);full=np.concatenate([h,y],-2);T=y.shape[-2]
 step=np.linalg.norm(y,axis=-1)/.1
 chord=np.linalg.norm(sum(full[...,20-k:20-k+T,:] for k in range(3)),axis=-1)/.3
 acc=np.diff(full[...,-T-2:,:],axis=-2)/.1**2
 return {'speed':step,'chord_speed':chord,'path_speed':sum(np.linalg.norm(full[...,20-k:20-k+T,:],axis=-1) for k in range(3))/.3,'acceleration':np.linalg.norm(acc[...,1:,:],axis=-1),'jerk':np.linalg.norm(np.diff(acc,axis=-2)/.1,axis=-1)}
def person_values(v,c,mask=None):
 v=np.asarray(v,float)
 while v.ndim>1:v=v.mean(-1)
 mask=np.ones(len(v),bool) if mask is None else np.asarray(mask,bool)
 people=np.unique(c['person']);p=np.full(len(people),np.nan);counts=[]
 for i,person in enumerate(people):
  ii=np.flatnonzero(mask&(c['person']==person));bs=np.unique(c['original_block_id'][ii]);ss=len(np.unique(c['segment'][ii]));counts.append([len(bs),ss])
  if len(bs)>=5 and ss>=2:
   vals=[v[ii[c['original_block_id'][ii]==b]].mean() for b in bs]
   if np.isfinite(vals).all():p[i]=np.mean(vals)
 return p,np.array(counts),people
def summary(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)];n=len(v)
 if not n:return {'mean':None,'ci95':None,'people':0,'supported':False}
 r=np.random.Generator(np.random.PCG64(841102));bs=v[r.integers(n,size=(10000,n))].mean(1)
 return {'mean':float(v.mean()),'ci95':np.quantile(bs,[.025,.975]).tolist(),'people':n,'supported':n>=12,'role':'DEVELOPMENT_ENGINEERING_DIAGNOSTIC_NOT_HUMAN_ACCEPTANCE'}
