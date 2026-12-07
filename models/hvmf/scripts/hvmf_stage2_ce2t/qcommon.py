"""CE2-T exclusive outputs; all historical implementations are read-only."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]; CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_ce1'))
import ccommon as ce
from ccommon import np,bf,t1,cl,legacy,pp,go,GO1,I2,BF,T1,BRP,STATE,PEOPLE,EPS,PRIMARY
from ccommon import read,archive,sha,binding,rel,module,now,person,ci,keyseed
import os,json,hashlib,time,datetime,argparse
CE1=ce.OUT
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_ce2t_temporal_subgoal_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
def save(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(bf.clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def npz(name,**v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def textfile(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v,encoding='utf8')
def check():assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]};v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'time':now()});save('runtime.json',v)
def charge(kind,n):
    r=read(OUT/'resource_ledger.json');r[kind]+=int(n);r['closed_loop_rows']=sum(r[k] for k in ['local_rows','intervention_rows','joint_rows','external_rows','technical_rows']);assert r['closed_loop_rows']<=r['cap'];save('resource_ledger.json',r)
def inside(v,lo,hi,lop=False,hip=False):
    return np.where(lop,np.asarray(v)>lo,np.asarray(v)>=lo)&np.where(hip,np.asarray(v)<hi,np.asarray(v)<=hi)
def endpoint_bounds(v,joint):
    """Original endpoint set, before CE1's center-tolerance expansion."""
    v,a=np.broadcast_arrays(np.asarray(v,float),np.asarray(joint,int));g=a//3;t=a%3
    lo=np.zeros(v.shape);hi=np.full(v.shape,np.inf);lop=np.zeros(v.shape,bool);hip=np.zeros(v.shape,bool)
    hi=np.where(g==1,.05,hi);lo=np.where(g==3,.05,lo);lop|=g==3
    for tr in (0,1,2):
        m=t==tr
        if tr in (1,2):
            x=v+(.025 if tr==2 else -.025);op=tr==2;take=m&(x>lo);tie=m&(x==lo);lo=np.where(take,x,lo);lop=np.where(take,op,lop)|(tie&op)
        if tr in (0,1):
            x=v+(-.025 if tr==0 else .025);op=tr==0;take=m&(x<hi);tie=m&(x==hi);hi=np.where(take,x,hi);hip=np.where(take,op,hip)|(tie&op)
    valid=np.where(v<=.05,np.isin(g,[1,2]),np.isin(g,[0,3]))&((hi>lo)|((hi==lo)&~(lop|hip)))
    return lo,hi,lop,hip,valid
def compatible_interval(v,joint,lower,upper,lower_open=False,upper_open=False):
    lo,hi,lop,hip,valid=endpoint_bounds(v,joint)
    lower,upper=np.asarray(lower),np.asarray(upper);lower_open,upper_open=np.asarray(lower_open),np.asarray(upper_open)
    nl=np.maximum(lo,lower);nu=np.minimum(hi,upper)
    nlop=np.where(lo>lower,lop,np.where(lo<lower,lower_open,lop|lower_open));nuop=np.where(hi<upper,hip,np.where(hi>upper,upper_open,hip|upper_open))
    ok=valid&((nu>nl)|((nu==nl)&~(nlop|nuop)))
    midpoint=(nl+nu)/2
    return nl,nu,nlop,nuop,ok,midpoint
