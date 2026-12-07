"""MCL1 exclusive paths and immutable input helpers; no computation on import."""
from pathlib import Path
import os, sys, json, hashlib, datetime, time, importlib.util
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; CODE=Path(__file__).parent
BASE=ROOT/'results/human_view_motion_foundation'
OUT=BASE/'hvmf_mcl1_multisource_continuity_v1'
BVA3=BASE/'hvmf_bva3_continuity_persistence_v1'
CE1=BASE/'hvmf_stage2_ce1_continuous_execution_v1'
ARMS=['STATIC_FIT','DYNAMIC_FIT','STATIC_MIX','DYNAMIC_MIX']
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def binding(p):
 p=Path(p);h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return dict(bytes=p.stat().st_size,sha256=h.hexdigest())
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return clean(x.item())
 if isinstance(x,Path):return str(x)
 if isinstance(x,float) and not np.isfinite(x):return None
 return x
def read(p):return json.loads(Path(p).read_text('utf8'))
def save(name,v):
 assert not (OUT/'manifest.json').exists()
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def textfile(name,v):
 assert not (OUT/'manifest.json').exists()
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v,encoding='utf8')
def npz(name,**v):
 assert not (OUT/'manifest.json').exists()
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def arrays(p,keys=None):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in (z.files if keys is None else keys)}
def module(name,path):
 path=Path(path);sys.path.insert(0,str(path.parent));s=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def old():return module('MCL1_readonly_BVA3',ROOT/'scripts/hvmf_bva3/b3common.py')
def check():
 assert binding(OUT/'protocol.json')['sha256']==(OUT/'protocol.sha256').read_text().strip()
 return read(OUT/'protocol.json')
def keyseed(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'little')
