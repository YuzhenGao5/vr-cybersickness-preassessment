"""I1 exclusive helpers; imports never execute experiments or write historical files."""
from pathlib import Path
import sys,os,json,hashlib,time,datetime
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_e1_conditional_execution'))
import ecommon as e
import numpy as np
bf=e.bf;motion=e.motion;scoring=e.scoring
HOME=e.HOME;E1=e.OUT;BF=e.BF;DENSE=e.DENSE;OUT=HOME/'hvmf_i1_goal_conditioned_execution_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
PEOPLE=e.PEOPLE;SEEDS=e.SEEDS;GOALS=('ENTER_LOW','HOLD_LOW','EXIT_LOW','STAY_NONLOW');ARMS=('CM','G')
read=e.read;archive=e.archive;sha=e.sha;binding=e.binding;rel=e.rel;mean=e.mean;hp=e.hp;positions=e.positions;stable=e.stable

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,v):
    assert not (OUT/'manifest.json').exists(),'Sealed I1 is read only'
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(e.clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def npz(name,**v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def cohort(kind):return archive(E1/f'evidence/{kind}.npz')
def chord(h,y):
    # h N20x2; y NxMxTx2 (or NxTx2). Includes initial causal state at index zero.
    if y.ndim==3:y=y[:,None]
    z=np.concatenate([np.broadcast_to(h[:,None,-3:],(len(h),y.shape[1],3,2)),y],axis=2)
    return np.linalg.norm(np.lib.stride_tricks.sliding_window_view(z,3,axis=2).sum(-1),axis=-1)/.3
def goal(h,y):
    low=chord(h,y)<=.05
    return np.where(low[:,:,0],np.where(low[:,:,1:].all(2),1,2),np.where(low[:,:,1:].any(2),0,3)).astype(np.int64)
def ci(x,seed=e.BOOT):
    x=np.asarray(x,float);assert x.shape==(22,);idx=np.random.default_rng(seed).integers(0,22,(2000,22));bs=mean(x[idx],1);bs=bs[np.isfinite(bs)]
    return {'mean':float(mean(x)),'ci95':np.quantile(bs,[.025,.975]) if len(bs) else [None,None],'ci97_5':np.quantile(bs,[.0125,.9875]) if len(bs) else [None,None],'people':int(np.isfinite(x).sum()),'per_person':x}
def paired(a,b,seed=e.BOOT):
    a=np.asarray(a);b=np.asarray(b);ok=np.isfinite(a).all(0)&np.isfinite(b).all(0);d=np.where(ok,a-b,np.nan);r=ci(mean(d,0),seed);r['per_seed']={str(s):ci(d[i],seed) for i,s in enumerate(SEEDS)};r['status']='INSUFFICIENT_SUPPORT' if r['people']<12 else 'LOWER' if r['ci95'][1]<0 else 'HIGHER' if r['ci95'][0]>0 else 'UNRESOLVED';return r
def check():
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    assert read(OUT/'technical_admission.json')['status']=='PASS'
def charge(kind,n,new=0,legacy=0,selector=0):
    r=read(OUT/'resource_ledger.json');assert r['active'] is None
    assert r[kind]+n<=r['caps'][kind];r['active']={'kind':kind,'rows':n,'new_adapter':new,'legacy_adapter':legacy,'selector':selector};save('resource_ledger.json',r)
def commit():
    r=read(OUT/'resource_ledger.json');x=r['active'];assert x is not None;r[x['kind']]+=x['rows']
    for k in ['new_adapter','legacy_adapter','selector']:r[k+'_rows']+=x[k]
    r['active']=None;save('resource_ledger.json',r)
def timed(stage,start):
    p=OUT/'runtime.json';r=read(p) if p.exists() else {'python':sys.executable,'runs':[]};r['runs'].append({'stage':stage,'wall_seconds':time.monotonic()-start,'finished_utc':now()});save('runtime.json',r)
def textfile(name,text):
    assert not (OUT/'manifest.json').exists();(OUT/name).write_text(text,encoding='utf8')
