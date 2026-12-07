"""CE1 exclusive utilities; original GO1/I2 implementations stay immutable."""
from pathlib import Path
import sys,os,json,hashlib,time,datetime,argparse
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_go1'))
import gcommon as go
np=go.np;bf=go.bf;t1=go.t1;cl=go.cl;legacy=go.legacy;pp=go.pp;GO1=go.OUT;I2=go.I2;BF=go.BF;T1=go.T1;BRP=go.BRP;STATE=go.STATE;PEOPLE=go.PEOPLE
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_ce1_continuous_execution_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
read=go.read;archive=go.archive;sha=go.sha;binding=go.binding;rel=go.rel;module=go.module;EPS=.025
PRIMARY=('W1_speed','W1_acceleration','W1_jerk','speed_sequence_ES','Cartesian_ES','ABS_speed_direction_joint_total_variation')
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def save(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(bf.clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def npz(name,**v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def textfile(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v,encoding='utf8')
def check():assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]};v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'time':now()});save('runtime.json',v)
def keyseed(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'little')
def local_uniform(q):return np.random.Generator(np.random.PCG64(keyseed(f'HVMF-CE1/local-target/1701/{q}'))).random()
def center_bounds(v,joint):
    """First intersect original endpoint constraints, THEN expand by tolerance."""
    v=np.asarray(v,float);a=np.broadcast_to(joint,v.shape);g=a//3;t=a%3;lo=np.zeros(v.shape);hi=np.full(v.shape,np.inf);lop=np.zeros(v.shape,bool);hip=np.zeros(v.shape,bool)
    low_constraint=(g==1);hi[low_constraint]=.05
    nonlow=g==3;lo[nonlow]=.05;lop[nonlow]=True
    for tr in [0,1,2]:
        mask=t==tr
        if tr in [1,2]:
            l=v+(.025 if tr==2 else -.025);op=tr==2;take=mask&(l>lo);tie=mask&(l==lo);lo[take]=l[take];lop[take]=op;lop[tie]|=op
        if tr in [0,1]:
            u=v+(-.025 if tr==0 else .025);op=tr==0;take=mask&(u<hi);tie=mask&(u==hi);hi[take]=u[take];hip[take]=op;hip[tie]|=op
    nonempty=(hi>lo)|((hi==lo)&~(lop|hip));state_legal=np.where(v<=.05,np.isin(g,[1,2]),np.isin(g,[0,3]));valid=nonempty&state_legal
    expanded=lo-EPS;open_lower=lop&(expanded>=0);lower=np.maximum(0,expanded);upper=hi+EPS
    return lower,upper,open_lower,hip,valid
def center_legal(v,joint,target):
    lo,hi,lop,hip,valid=center_bounds(v,joint);return valid&np.where(lop,target>lo,target>=lo)&np.where(hip,target<hi,target<=hi)
def person(v,c,gate=5,segments=2):return cl.person(v,c,gate=gate,segments=segments)
def ci(v):return t1.ci(v)
def charge(kind,n):
    r=read(OUT/'resource_ledger.json');r[kind]+=int(n);r['closed_loop_rows']=sum(r[k] for k in ['local_rows','intervention_rows','joint_rows','external_rows','technical_rows']);assert r['closed_loop_rows']<=r['cap'];save('resource_ledger.json',r)
