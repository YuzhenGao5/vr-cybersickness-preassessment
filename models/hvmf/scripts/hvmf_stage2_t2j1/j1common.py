"""Exclusive T2-J1 namespace; sealed CE1/CE2-T/T2-S1 remain read-only."""
from pathlib import Path
import sys,os,json,hashlib,time,datetime,argparse
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_ce2t'))
import qcommon as qt
from qcommon import np,bf,t1,cl,legacy,pp,go,GO1,I2,BF,T1,BRP,STATE,PEOPLE,EPS,PRIMARY
from qcommon import read,archive,sha,binding,rel,module,now,person,ci,keyseed,inside,endpoint_bounds,compatible_interval
CE1=qt.CE1;CE2=qt.OUT
S1=ROOT/'results/human_view_motion_foundation/hvmf_stage2_t2s1_spatial_goal_v1'
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_t2j1_joint_spatiotemporal_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
def save(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(bf.clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def npz(name,**v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def textfile(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v,encoding='utf8')
def check():assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]};v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'time':now()});save('runtime.json',v)
def charge(kind,n):
    r=read(OUT/'resource_ledger.json');r[kind]=r.get(kind,0)+int(n);r['closed_loop_rows']=sum(r.get(k,0) for k in ['local_rows','intervention_rows','joint_rows','external_rows','technical_rows']);assert r['closed_loop_rows']<=r['cap'];save('resource_ledger.json',r)
