"""Isolated MCL6 local study. Historical models/data are read-only."""
from pathlib import Path
import os,sys,json,hashlib,time,datetime,importlib.util
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
BASE=ROOT/'results/human_view_motion_foundation'
OUT=BASE/'hvmf_mcl6_reliable_stochastic_control_v1'
M5=BASE/'hvmf_mcl5_targeted_control_recovery_v1';M5CODE=ROOT/'scripts/hvmf_mcl5'
M4=BASE/'hvmf_mcl4_control_recovery_v1';M4CODE=ROOT/'scripts/hvmf_mcl4'
M2=BASE/'hvmf_mcl2_temporal_stability_v1';L3=BASE/'hvmf_mcl3l_selective_control_transfer_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
SEEDS=[2901,2902];FAMILIES=['SPEED_RETURN','JOINT_RETURN','LOW_CYCLE']
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def read(path):return json.loads(Path(path).read_text('utf8'))
def binding(path):
 path=Path(path);h=hashlib.sha256()
 with path.open('rb') as f:
  for c in iter(lambda:f.read(2**20),b''):h.update(c)
 return dict(bytes=path.stat().st_size,sha256=h.hexdigest())
def clean(v):
 if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [clean(x) for x in v]
 if isinstance(v,np.ndarray):return clean(v.tolist())
 if isinstance(v,np.generic):return clean(v.item())
 if isinstance(v,Path):return str(v)
 if isinstance(v,float) and not np.isfinite(v):raise ValueError('Nonfinite evidence; preserve explicitly')
 return v
def save(name,value,exclusive=True):
 assert not (OUT/'manifest.json').exists(),'Sealed branch'
 path=(OUT/name).resolve();assert path.is_relative_to(OUT.resolve());path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x' if exclusive else 'w',encoding='utf8') as f:json.dump(clean(value),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def npz(name,**values):
 assert not (OUT/'manifest.json').exists();p=(OUT/name).resolve();assert p.is_relative_to(OUT.resolve());p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:np.savez_compressed(f,**values)
def arrays(path,keys=None):
 with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in (z.files if keys is None else keys)}
def keyseed(label):return int.from_bytes(hashlib.sha256(('HVMF-MCL6/'+label).encode()).digest()[:8],'little')
def module(name,path):
 p=Path(path);sys.path.insert(0,str(p.parent));s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
class Resource:
 def __init__(self,cpu=300,wall=600,rss=8*2**30,gpu=8*2**30):
  import psutil
  self.process=psutil.Process();self.start=time.perf_counter();self.cpu=time.process_time()
  self.caps=dict(cpu_seconds=cpu,wall_seconds=wall,peak_rss_bytes=rss,peak_gpu_reserved_bytes=gpu)
 def snapshot(self,torch=None):
  m=self.process.memory_info()
  return dict(cpu_seconds=time.process_time()-self.cpu,wall_seconds=time.perf_counter()-self.start,peak_rss_bytes=m.peak_wset,rss_bytes=m.rss,
    peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if torch is not None and torch.cuda.is_available() else 0,
    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if torch is not None and torch.cuda.is_available() else 0,caps=self.caps)
 def check(self,torch=None):
  v=self.snapshot(torch)
  for k,cap in self.caps.items():assert v[k]<=cap,(k,v[k],cap)
  return v
