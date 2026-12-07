"""T1-CL isolated utilities and deterministic task monitoring; historical modules read-only."""
from pathlib import Path
import sys,os,json,hashlib,time,datetime,importlib.util
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t1_temporal_organization'))
import tcommon as t1
np=t1.np;bf=t1.bf;legacy=t1.legacy;motion=t1.motion;scoring=t1.scoring
read=t1.read;archive=t1.archive;sha=t1.sha;binding=t1.binding;mean=t1.mean;rel=t1.rel
signals=t1.signals;chord=t1.chord;positions=t1.positions;hp=t1.hp;features=t1.features;probabilities=t1.probabilities
PEOPLE=t1.PEOPLE;SEEDS=t1.SEEDS;BOOT_INDEX=t1.BOOT_INDEX
T1=t1.OUT;I2=t1.I2;E1=t1.E1;STATE=t1.STATE
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_t1_closed_loop_execution_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
TASKS=('DECELERATE_NONLOW','ENTER_AND_SETTLE_LOW','HOLD_LOW','RECOVER_NONLOW')
ARMS=('SINGLE','REPEAT','CLOSED_LOOP')
STATUS=('ACTIVE','PARTIAL_PROGRESS','ACHIEVED','REGRESSION_AFTER_ACHIEVEMENT','COMPLETED','TIMEOUT','FAILED','INFEASIBLE','NUMERICAL_FAILURE')
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def save(name,value):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(bf.clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def npz(name,**values):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**values)
def textfile(name,value):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf8')
def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]};v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'finished':now()});save('runtime.json',v)
def check():assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
def cohort(kind='principal'):return archive(OUT/f'evidence/{kind}.npz')
def subset(c,ids):return {k:v[ids] for k,v in c.items() if hasattr(v,'shape') and v.ndim and len(v)==len(c['person'])}
def indices(task):return archive(OUT/'evidence/task_assignment.npz')[TASKS[task]+'_indices']
def prediction(task,arm,seed):
    actual='REPEAT' if task!=0 and arm=='CLOSED_LOOP' else arm
    return archive(OUT/f'predictions/{TASKS[task]}/{actual}/seed{seed}.npz')
def person(x,c,mask=None,gate=5,segments=2):
    x=np.asarray(x,float);mask=np.ones(len(x),bool) if mask is None else mask;v=[]
    for p in PEOPLE:
        ix=np.flatnonzero((c['person']==p)&mask);valid=np.isfinite(x[ix]).reshape(len(ix),-1).any(1) if len(ix) else np.zeros(0,bool);ix=ix[valid]
        v.append(float(mean(x[ix])) if len(ix)>=gate and len(set(c['segment'][ix]))>=segments else np.nan)
    return np.array(v)
def ci(x):return t1.ci(np.asarray(x))
def estimate(a):
    a=np.asarray(a);x=mean(a,0) if a.ndim==2 else a;r=ci(x);r['supported']=r['people']>=12
    if a.ndim==2:r['per_seed']={str(s):ci(a[i]) for i,s in enumerate(SEEDS)}
    return r
def contrast(a,b,factor=1.):
    a=np.asarray(a);b=np.asarray(b);ok=np.isfinite(a).all(0)&np.isfinite(b).all(0);r=estimate(np.where(ok,a-factor*b,np.nan));r['status']='INSUFFICIENT_SUPPORT' if r['people']<12 else 'LOWER' if r['ci95'][1]<0 else 'HIGHER' if r['ci95'][0]>0 else 'UNRESOLVED';return r
def category_uniform(seed,queries,block):
    return np.array([np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(f'HVMF-Stage2-T1/condition/{seed}/{q}/member/{m}/block/{block}'.encode()).digest()[:8],'little'))).random() for q in queries for m in range(16)])
def initial_speed(h):return np.linalg.norm(h[:,-3:].sum(1),axis=1)/.3
def task_trace(task,v0,speed):
    """Inputs are initial chord and actual future chord. Shape rows,T; no human input."""
    v0=np.asarray(v0);s=np.asarray(speed);T=s.shape[1];low=s<=.05
    ok=(s<v0[:,None]-.025)&~low if task==0 else low if task in [1,2] else ~low
    sustained=np.zeros_like(ok)
    if T>=3:sustained[:,2:]=ok[:,2:]&ok[:,1:-1]&ok[:,:-2]
    ever=np.maximum.accumulate(sustained,1);first=np.where(ever[:,-1],np.argmax(sustained,1)+1,T+1)
    crossing=np.maximum.accumulate(ok,1);strict=np.logical_and.accumulate(low,1)
    success=strict[:,-1] if task==2 else sustained[:,-1]
    previous=np.concatenate([(v0<=.05)[:,None],low[:,:-1]],1)
    entries=(~previous)&low;exits=previous&~low
    regression=ever&~ok;postfirst=np.arange(1,T+1)[None,:]>first[:,None]
    excessive=np.maximum(0,np.take_along_axis(s,np.minimum(first-1,T-1)[:,None],1)-s)*postfirst if task==0 else np.zeros_like(s)
    failed=(~strict[:,-1]) if task==2 else np.zeros(len(v0),bool)
    partial=crossing[:,-1]&~success&~failed
    final=np.where(success,0,np.where(failed,3,np.where(partial,1,2)))
    return {'sample_target':ok,'sustained':sustained,'ever_achieved':ever,'first_achievement_tick':first,'first_crossing_tick':np.where(crossing[:,-1],np.argmax(ok,1)+1,T+1),'strict_survival':strict,'deadline_success':success,'regression':regression,'entries':entries,'exits':exits,'LOW':low,'excess_deceleration':excessive,'final_class':final,'cumulative_change':s-v0[:,None]}
def policy(task,arm,v0,s):
    low=s[:,-1]<=.05
    if task==0:
        reached=task_trace(0,v0,s)['sustained'][:,-1] if s.shape[1]>=3 else np.zeros(len(v0),bool)
        return np.where(low,2,3),np.where(low,2,np.where((arm=='CLOSED_LOOP')&reached,1,0))
    if task in [1,2]:return np.where(low,1,0),np.where(low,1,0)
    return np.where(low,2,3),np.where(low,2,1)
def condition_actual(h,y):return legacy.goal(h,y)[:,0],bf.labels(h,y)[0]
def block_status(task,v0,s,deadline=False):
    z=task_trace(task,v0,s);ach=z['sustained'][:,-1];ever=z['ever_achieved'][:,-1];partial=z['sample_target'].any(1);status=np.where(ach,2,np.where(ever,3,np.where(partial,1,0)))
    if task==2:status=np.where(z['strict_survival'][:,-1],2,6)
    if deadline:status=np.where(z['deadline_success'],4,np.where(task==2,6,5))
    return status
def synthetic_checks():
    v=np.array([.3,.3]);s=np.array([[.2,.2,.2,.3,.3,.3],[.2,.2,.3,.3,.3,.3]])
    z=task_trace(0,v,s);assert z['first_achievement_tick'].tolist()==[3,7];assert not z['deadline_success'].any();assert z['regression'][0,3:].all()
    g,t=policy(0,'CLOSED_LOOP',v,s[:,:3]);assert t.tolist()==[1,0];assert policy(0,'REPEAT',v,s[:,:3])[1].tolist()==[0,0]
    z=task_trace(2,np.array([.02]),np.array([[.02,.1,.02,.02,.02,.02]]));assert not z['deadline_success'][0] and z['sustained'][0,-1]
    z=task_trace(0,np.array([.3]),np.full((1,6),.275));assert not z['deadline_success'][0]
    for task in [1,2,3]:
        for s in [np.full((2,6),.02),np.full((2,6),.2)]:
            a=policy(task,'REPEAT',v,s);b=policy(task,'CLOSED_LOOP',v,s);assert all(np.array_equal(x,y) for x,y in zip(a,b))
    return {'exact_strict_thresholds':True,'fixed_initial_reference':True,'crossing_not_sustained':True,'regression_retained':True,'holding_failure_irreversible':True,'binary_policy_equivalence':True}
