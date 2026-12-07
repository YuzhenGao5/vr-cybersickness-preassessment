"""Exclusive T2-S1 namespace; all historical dependencies are read-only."""
from pathlib import Path
import sys, os, json, hashlib, time, datetime, argparse
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).parent
sys.path.insert(0, str(ROOT/'scripts/hvmf_stage2_ce1'))
import ccommon as ce
np=ce.np; bf=ce.bf; cl=ce.cl; t1=ce.t1; legacy=ce.legacy; go=ce.go
PEOPLE=ce.PEOPLE; CE1=ce.OUT; GO1=ce.GO1; I2=ce.I2; BF=ce.BF
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_t2s1_spatial_goal_v1'
read=ce.read; archive=ce.archive; sha=ce.sha; binding=ce.binding; module=ce.module; rel=ce.rel
person=ce.person; ci=ce.ci; keyseed=ce.keyseed; EPS=ce.EPS; PRIMARY=ce.PRIMARY
center_legal=ce.center_legal; center_bounds=ce.center_bounds
def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def save(name,value):
    assert not (OUT/'manifest.json').exists(), 'Sealed output is immutable'
    p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True); q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(bf.clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8'); q.replace(p)
def npz(name,**value):
    assert not (OUT/'manifest.json').exists()
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**value)
def textfile(name,value):
    assert not (OUT/'manifest.json').exists()
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf8')
def check(): assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]}
    v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'time':now()});save('runtime.json',v)
def charge(kind,n):
    r=read(OUT/'resource_ledger.json');r[kind]=r.get(kind,0)+int(n)
    r['closed_loop_rows']=sum(r.get(k,0) for k in ['local_rows','intervention_rows','joint_rows','external_rows','technical_rows'])
    assert r['closed_loop_rows']<=700000;save('resource_ledger.json',r)
def checkpoint(name,value):
    import torch
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');torch.save(value,q);q.replace(p)
