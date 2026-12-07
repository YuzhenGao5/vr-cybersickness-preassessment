"""Exclusive T2-J2 namespace. Historical code and assets remain read-only."""
from pathlib import Path
import sys, os, json, hashlib, time, datetime, argparse
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]; CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t2j1'))
import j1common as j1
from j1common import np,bf,t1,cl,legacy,pp,go,GO1,I2,BF,T1,BRP,STATE,PEOPLE,EPS,PRIMARY,CE1,CE2,S1
from j1common import read,archive,sha,binding,rel,module,now,person,ci,keyseed,inside,endpoint_bounds,compatible_interval
J1=j1.OUT
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_t2j2_joint_execution_v1'
AUTH=OUT/'USER_AUTHORIZATION.md'

def save(name,value):
    assert not (OUT/'manifest.json').exists(),'Sealed output is immutable'
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(bf.clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)

def npz(name,**value):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**value)

def textfile(name,value):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf8')

def check():assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()

def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]}
    v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'time':now()});save('runtime.json',v)

def charge(kind,n):
    r=read(OUT/'resource_ledger.json');r[kind]=r.get(kind,0)+int(n)
    r['closed_loop_rows']=sum(r.get(k,0) for k in ['local_rows','intervention_rows','joint_rows','external_rows','technical_rows'])
    assert r['closed_loop_rows']<=r['cap'];save('resource_ledger.json',r)

def checkpoint(name,value):
    import torch
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');torch.save(value,tmp);tmp.replace(p)
