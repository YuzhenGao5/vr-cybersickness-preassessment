"""MCL4 isolated research paths and provenance; all inherited assets read-only."""
from pathlib import Path
import os,sys,json,hashlib,time,datetime,importlib.util
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
BASE=ROOT/'results/human_view_motion_foundation'
OUT=BASE/'hvmf_mcl4_control_recovery_v1'
L3=BASE/'hvmf_mcl3l_selective_control_transfer_v1'
M2=BASE/'hvmf_mcl2_temporal_stability_v1'
E3=BASE/'hvmf_mcl3e_temporal_control_integration_v1'
P3=BASE/'hvmf_mcl3p_temporal_control_integration_v1'
M1=BASE/'hvmf_mcl1_multisource_continuity_v1'
B3=BASE/'hvmf_bva3_continuity_persistence_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
SEEDS=[2901,2902];FAMILIES=['SPEED_RETURN','JOINT_RETURN','LOW_CYCLE']
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def read(p):return json.loads(Path(p).read_text('utf8'))
def binding(p):
 p=Path(p);h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return dict(bytes=p.stat().st_size,sha256=h.hexdigest())
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return clean(x.item())
 if isinstance(x,Path):return str(x)
 if isinstance(x,float) and not np.isfinite(x):return None
 return x
def save(name,x,exclusive=False):
 assert not (OUT/'manifest.json').exists(),'Sealed branch'
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 if exclusive:assert not p.exists(),p
 p.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def npz(name,**x):
 assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 assert not p.exists(),p;np.savez_compressed(p,**x)
def arrays(p,keys=None):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in (z.files if keys is None else keys)}
def keyseed(x):return int.from_bytes(hashlib.sha256(x.encode()).digest()[:8],'little')
def module(name,path):
 path=Path(path);sys.path.insert(0,str(path.parent));s=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def check():
 p=read(OUT/'protocol.json');assert binding(OUT/'protocol.json')['sha256']==(OUT/'protocol.sha256').read_text().strip()
 for n,bb in p['implementation'].items():assert binding(CODE/n)==bb,('Frozen implementation changed',n)
 for n,bb in p['inputs'].items():assert binding(ROOT/n)==bb,('Frozen source changed',n)
 return p
def previous_compute(exclude=()):
 """Each run counted once; training manifests include final validation draws."""
 total=0;resources={}
 paths=[OUT/'profile_runtime_manifest.json',OUT/'reference_manifest.json']
 paths+=list(OUT.glob('training_*_manifest.json'))+list(OUT.glob('execution_*_manifest.json'))+list(OUT.glob('technical_execution_*_manifest.json'))
 for path in paths:
  if path.name in exclude:continue
  r=read(path);ledger=r.get('ledger',{})
  if path.name=='profile_runtime_manifest.json':
   total+=r.get('actual_motion_ticks',ledger.get('attempted_motion_ticks',ledger.get('actual_generated_motion_ticks',0)))
  else:total+=ledger.get('attempted_motion_ticks',ledger.get('actual_generated_motion_ticks',0))
  resources[path.name]=r.get('resources',{})
 return total,resources
class Resource:
 def __init__(self,cpu=1800,wall=2700,rss=8*2**30,gpu=6*2**30):
  import psutil
  self.p=psutil.Process();self.start=time.perf_counter();self.cpu=time.process_time()
  self.caps=dict(cpu_seconds=cpu,wall_seconds=wall,peak_rss_bytes=rss,peak_gpu_reserved_bytes=gpu)
 def snapshot(self,torch=None):
  mem=self.p.memory_info()
  return dict(cpu_seconds=time.process_time()-self.cpu,wall_seconds=time.perf_counter()-self.start,
   peak_rss_bytes=mem.peak_wset,rss_bytes=mem.rss,
   peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if torch is not None and torch.cuda.is_available() else 0,
   peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if torch is not None and torch.cuda.is_available() else 0,caps=self.caps)
 def check(self,torch=None):
  r=self.snapshot(torch)
  for k,v in self.caps.items():assert r[k]<=v,(k,r[k],v)
  return r
