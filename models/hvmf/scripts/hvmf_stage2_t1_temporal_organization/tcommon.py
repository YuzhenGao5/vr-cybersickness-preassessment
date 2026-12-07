"""Isolated T1 utilities. Historical imports are read-only; no execution on import."""
from pathlib import Path
import os, sys, json, hashlib, time, datetime
sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/hvmf_i2_goal_trend_execution'))
import common2 as legacy
import numpy as np
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance

HOME = ROOT/'results/human_view_motion_foundation'
OUT = HOME/'hvmf_stage2_t1_temporal_organization_v1'
CODE = Path(__file__).parent
I2 = legacy.OUT
BF = legacy.BF
E1 = legacy.E1
BASE = HOME/'v2'
C1 = HOME/'hvmf_c1_final_common_comparison_v1'
STATE = ROOT/'docs/HVMF_STAGE2_TRANSLATION_RESEARCH_STATE.md'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
PEOPLE = tuple(legacy.PEOPLE)
SEEDS = (1701,1702,1703)
GOALS = tuple(legacy.GOALS)
TRENDS = tuple(legacy.TRENDS)
ARMS = ('H','A','B','C','D')
FEATURES = ('current_LOW','chord_speed','instant_speed','mean_speed_last6','previous_chord_delta','log1p_observed_age_ticks','left_censored','previous_ENTER','previous_HOLD','previous_EXIT','previous_STAY','previous_DECREASE','previous_MAINTAIN','previous_INCREASE')
CLASSES = {0:np.array([0,1,2,9,10,11]), 1:np.array([3,4,5,6,7,8])}
read=legacy.read; archive=legacy.archive; mean=legacy.mean; sha=legacy.sha; binding=legacy.binding
motion=legacy.motion; scoring=legacy.scoring; bf=legacy.bf
hp=legacy.hp; positions=legacy.positions; signals=legacy.signals; chord=legacy.chord
BOOT=2026112803
BOOT_INDEX=np.random.default_rng(BOOT).integers(0,22,(2000,22))

def rel(path): return Path(path).resolve().relative_to(ROOT).as_posix()
def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def save(name,value):
    assert not (OUT/'manifest.json').exists(), 'T1 is sealed'
    p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(bf.clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(p)
def npz(name,**values):
    assert not (OUT/'manifest.json').exists()
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**values)
def textfile(name,value):
    assert not (OUT/'manifest.json').exists()
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf8')
def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]}
    v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'finished':now()});save('runtime.json',v)
def check():
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
def cohort(): return archive(OUT/'evidence/cohort.npz')
def ci(x):
    x=np.asarray(x,float);assert x.shape==(22,)
    bs=mean(x[BOOT_INDEX],1);bs=bs[np.isfinite(bs)]
    return {'mean':float(mean(x)),'ci95':np.quantile(bs,[.025,.975]) if len(bs) else [None,None], 'ci97_5':np.quantile(bs,[.0125,.9875]) if len(bs) else [None,None], 'people':int(np.isfinite(x).sum())}
def paired(new,old):
    new=np.asarray(new);old=np.asarray(old)
    if new.ndim==1:new=np.repeat(new[None],3,0);old=np.repeat(old[None],3,0)
    good=np.isfinite(new).all(0)&np.isfinite(old).all(0)
    diff=np.where(good,new-old,np.nan);v=ci(mean(diff,0));v['per_seed']={str(s):ci(diff[i]) for i,s in enumerate(SEEDS)}
    v['status']='INSUFFICIENT_SUPPORT' if v['people']<12 else 'LOWER' if v['ci95'][1]<0 else 'HIGHER' if v['ci95'][0]>0 else 'UNRESOLVED'
    return v
def comparison(values,arms):
    v=np.asarray(values);r={'levels':{a:ci(np.where(np.isfinite(v[i]).all(0),mean(v[i],0),np.nan)) for i,a in enumerate(arms)}}
    for a,b in [('C','B'),('C','A'),('B','A'),('D','C'),('D','B'),('D','A')]:
        if a in arms and b in arms:r[a+'_minus_'+b]=paired(v[arms.index(a)],v[arms.index(b)])
    return r
def person_values(x,c,gate=5):
    x=np.asarray(x,float);out=[]
    for p in PEOPLE:
        ix=np.flatnonzero(c['person']==p)
        ok=np.isfinite(x[ix]).reshape(len(ix),-1).any(1) if len(ix) else np.zeros(0,bool)
        ii=ix[ok]
        out.append(float(mean(x[ii])) if len(ii)>=gate and len(set(c['segment'][ii]))>=2 else np.nan)
    return np.array(out)

def features(prefix):
    """Only observed increments; prefix shape (rows, observed_ticks, 2)."""
    d=np.asarray(prefix,np.float64);assert d.ndim==3 and d.shape[1]>=20
    cs=np.linalg.norm(np.lib.stride_tricks.sliding_window_view(d,3,axis=1).sum(-1),axis=-1)/.3
    low=cs<=.05;cur=low[:,-1];same=low==cur[:,None]
    age=np.where(same.all(1),same.shape[1],np.argmax(~same[:,::-1],axis=1)).astype(int)
    censored=age==same.shape[1]
    before=low[:,-7];past=low[:,-6:]
    previous_goal=np.where(before,np.where(past.all(1),1,2),np.where(past.any(1),0,3))
    delta=cs[:,-1]-cs[:,-7];previous_trend=np.where(delta<-.025,0,np.where(delta>.025,2,1))
    speed=np.linalg.norm(d[:,-6:],axis=-1)/.1
    x=np.column_stack([cur,cs[:,-1],speed[:,-1],speed.mean(1),delta,np.log1p(age),censored,np.eye(4)[previous_goal],np.eye(3)[previous_trend]])
    return x,age,censored

def probabilities(params,x,arm):
    out=np.zeros((len(x),12));ncol=5 if arm=='B' else 14
    for state in [0,1]:
        ix=np.flatnonzero(x[:,0]==state)
        if not len(ix):continue
        p=params[str(state)];z=(x[ix,:ncol]-np.array(p['center']))/np.array(p['scale'])
        logits=z@np.array(p['W']).T+np.array(p['intercept']);pp=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
        out[np.ix_(ix,p['classes'])]=pp
    return out

def state_joint(low):
    """Future-only six-tick joint probabilities, equal query/member weighting."""
    assert low.shape[-1]>6
    code=low[...,:-6].astype(int)*2+low[...,6:].astype(int)
    return np.stack([(code==k).mean(-1) for k in range(4)],-1)

def prediction(arm,seed,horizon=100):
    c=cohort()
    if arm=='H':return c['human'][:,None,:horizon]
    if arm=='A':
        z=archive(BF/f'predictions/seed{seed}.npz',['query_id','increments'])
        ix=np.array([{q:i for i,q in enumerate(z['query_id'])}[q] for q in c['query_id']]);return z['increments'][ix,:,:horizon]
    return archive(OUT/f'predictions/{arm}/seed{seed}.npz',['increments'])['increments'][:,:,:horizon]

def support_mask(res,key):
    """Same query support semantics as the sealed C1 scorer."""
    k=key.removeprefix('ABS_');fm=motion.feature_map(res);n=next(iter(fm.values())).shape[0];mask=np.zeros(n,bool)
    if k in scoring.EVENT_METRICS:
        for i in range(n):mask[i]=scoring.event_values(res,k,np.array([i]))[1]>0
    elif k in fm:
        for i in range(n):
            evt=scoring.event_scalar_support(res,k,np.array([i]));mask[i]=(evt[0]>0) if evt is not None else np.isfinite(fm[k][i]).any()
        if k.startswith(('direction_rate_abs_speed_bin','chord_speed_direction_rate_bin')):
            label=('speed_bin' if k.startswith('direction_rate_abs_speed_bin') else 'direction_rate_bin')+k[-1];mask=res['support']['speed_direction_bins'][label].sum(1)>0
    elif k.startswith('W1_'):
        name=k[3:];v=fm.get(name,res['base']['signals'].get(name,res['signals'].get(name)));mask=np.isfinite(v).reshape(n,-1).any(1)
    elif k in ['speed_direction_joint_total_variation','direction_world_total_variation']:
        ck='speed_direction_joint_counts' if k.startswith('speed') else 'direction_world_counts';mask=res[ck].reshape(n,-1).sum(1)>0
    else:raise KeyError(k)
    return mask

def natural(c,y):
    """All 300 frozen metrics, with C1 contributing-anchor and event gates."""
    bins=read(bf.OLD/'evidence/speed_direction_bins.json');names=list(archive(bf.V13/'evidence/motion_person.npz',['metric_names'])['metric_names'])
    values=np.full((22,len(names)),np.nan);eligible=np.zeros_like(values,bool);counts=np.zeros_like(values,int)
    for fold in range(4):
        ix=np.flatnonzero(c['fold']==fold);h=c['history'][ix]
        human=motion.evaluate(hp(h),positions(h,c['human'][ix,None]),bins[str(fold)])
        res=motion.evaluate(hp(h),positions(h,y[ix]),bins[str(fold)])
        masks={k:support_mask(res,k) for k in names};hm={k:support_mask(human,k) for k in names}
        for person in set(c['person'][ix]):
            j=np.flatnonzero(c['person'][ix]==person);pi=PEOPLE.index(person);v,e,ns,nq=scoring.person_metrics(res,human,j)
            assert list(v)==names;values[pi]=list(v.values())
            for ki,k in enumerate(names):
                mask=masks[k].copy()
                if k.startswith(('ABS_','W1_')):mask &= hm[k]
                jj=j[mask[j]];sg=len(set(c['segment'][ix[jj]]));nk=k.removeprefix('ABS_')
                rare=nk in scoring.EVENT_METRICS or scoring.event_scalar_support(res,nk,j) is not None or nk in ['direction_change_across_low_abs','turn_profile_speed_change','reversal_profile_speed_change']
                eligible[pi,ki]=e[k] and len(jj)>=(30 if rare else 5) and sg>=2;counts[pi,ki]=len(jj)
    return names,values,eligible,counts

def extra_scores(c,y):
    sg=signals(c['history'],y);lo=chord(c['history'],y)<=.05;future=lo[:,:,1:]
    p1=np.full(22,np.nan)
    if y.shape[2]>6:
        hj=state_joint(chord(c['history'],c['human'][:,None])[:,:,1:]<=.05);mj=state_joint(future)
        for pi,p in enumerate(PEOPLE):
            ix=np.flatnonzero(c['person']==p)
            if len(ix)>=5 and len(set(c['segment'][ix]))>=2:p1[pi]=.5*abs(mj[ix].mean((0,1))-hj[ix].mean((0,1))).sum()
    speed=sg['speed'];table=motion.fair_path(speed[...,None],np.linalg.norm(c['human'],axis=-1)[...,None]/.1)[0]
    path=motion.fair_path(np.cumsum(y,2),np.cumsum(c['human'],1))[0]
    entries=(~lo[:,:,:-1])&lo[:,:,1:];exits=lo[:,:,:-1]&~lo[:,:,1:]
    strict=entries&(np.cumsum(exits,2)>0)
    out={'P1_state_TV':p1,'speed_sequence_fit':person_values(table[:,0],c),'speed_sequence_halfspread':person_values(table[:,1],c),'speed_sequence_ES':person_values(table[:,2],c),'Cartesian_fit':person_values(path[:,0],c),'Cartesian_halfspread':person_values(path[:,1],c),'Cartesian_ES':person_values(path[:,2],c)}
    for k,v in {'chord_LOW_occupancy':future.mean(2),'INSTANT_LOW_occupancy':(speed<=.05).mean(2),'LOW_entries_per_second':entries.sum(2)/(y.shape[2]*.1),'LOW_exits_per_second':exits.sum(2)/(y.shape[2]*.1),'strict_return_count':strict.sum(2),'state_switch_count':(entries|exits).sum(2),'within_member_speed_SD':speed.std(2),'between_member_speed_SD':speed.std(1).mean(1),'exact_zero_occupation':(np.linalg.norm(y,axis=-1)==0).mean(2),'no_state_switch_fraction':~(entries|exits).any(2)}.items():out[k]=person_values(v,c)
    en,_=legacy.old.energy(c['history'],y)
    for k,v in en.items():
        out[k]=person_values(v,c)
        out[k+'_realized_LOW']=person_values(np.where(future,v,np.nan),c,30)
    return out
