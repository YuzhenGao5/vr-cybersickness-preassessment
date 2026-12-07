"""Isolated PP definitions. All old model, task and motion operators are read-only."""
from pathlib import Path
import sys,hashlib,json,time,datetime,importlib.util
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t1_closed_loop_execution'))
import clcommon as cl
np=cl.np;bf=cl.bf;t1=cl.t1;legacy=cl.legacy;motion=cl.motion
CL=cl.OUT;T1=cl.T1;I2=cl.I2;STATE=cl.STATE
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_t1_predictive_planning_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
read=cl.read;archive=cl.archive;binding=cl.binding;sha=cl.sha;rel=cl.rel;now=cl.now
TASKS=cl.TASKS[:2];ARMS=('A','B','C');SEEDS=(1701,1702);PEOPLE=cl.PEOPLE
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
ro=module('cl_integrity',ROOT/'scripts/hvmf_stage2_t1_closed_loop_execution/reproduce.py')
oldgen=module('original_frozen_generator',ROOT/'scripts/hvmf_stage2_t1_temporal_organization/generate.py')
def save(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(bf.clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def textfile(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v,encoding='utf8')
def npz(name,**v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]};v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'time':now()});save('runtime.json',v)
def check():assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
def cohort(task):return archive(OUT/f'evidence/task{task}.npz')
def state_speed(h):return np.linalg.norm(np.sum(h[:,-3:],axis=1),axis=1)/.3
def canonical(task,v0,s):return cl.policy(task,'CLOSED_LOOP',np.asarray(v0),np.asarray(s))
def supported(fold):
    rows=read(OUT/'condition_support.json')['records'];return {r['goal_id']*3+r['trend_id'] for r in rows if int(r['fold'])==fold and r['anchors']>=30 and r['people']>=4 and r['segments']>=2}
def candidates(task,v0,s,fold):
    g,_=canonical(task,[v0],s[None]);g=int(g[0]);v=float(s[-1]);support=supported(fold);accepted=[];rejected=[]
    for tr in range(3):
        reason=None
        if g*3+tr not in support:reason='original_outer_training_support_below_30_4_2'
        elif tr==0 and v<=.025:reason='nonnegative_speed_cannot_drop_strictly_more_than_0p025'
        elif g==3 and tr==0 and v<=.075:reason='STAY_NONLOW_endpoint_incompatible_with_DECREASE'
        elif g==1 and tr==2 and v>=.025:reason='HOLD_LOW_endpoint_incompatible_with_INCREASE'
        (rejected if reason else accepted).append({'class':g*3+tr,'reason':reason} if reason else g*3+tr)
    assert accepted,'No supported legal candidate; do not substitute a new model'
    return np.array(accepted,int),rejected
def predicted_summary(task,v0,prefix,forecast,current):
    n=len(forecast);s=np.concatenate([np.broadcast_to(prefix,(n,len(prefix))),forecast],axis=1);target=(s>.05)&(s<v0-.025) if task==0 else s<=.05
    run=np.zeros(n,int)
    for k in range(1,min(3,s.shape[1])+1):run+=target[:,-k:].all(1)
    end=forecast[:,-1];gap=np.maximum(end-(v0-.025),0)+np.maximum(.05-end,0) if task==0 else np.maximum(end-.05,0)
    lo=forecast<=.05;previous=np.c_[np.full(n,current<=.05),lo[:,:-1]]
    violation=lo.any(1) if task==0 else (previous&~lo).any(1)
    complete=run==3
    return {'success':complete,'violation':violation,'run_fraction':run/3.,'negative_gap':-gap,'speed':end}
def rank(summary,prob,classes,deadline_available):
    keys=[]
    for i,c in enumerate(classes):
        r=summary[i];keys.append((float(np.mean(r['success'])) if deadline_available else 0.,-float(np.mean(r['violation'])),float(np.mean(r['run_fraction'])),float(np.mean(r['negative_gap'])),float(prob[i]),-int(c)))
    order=sorted(range(len(keys)),key=lambda i:keys[i],reverse=True);best=order[0];ties=[i for i in range(len(keys)) if keys[i][:4]==keys[best][:4]];without_prior=min(ties,key=lambda i:int(classes[i]))
    return best,keys,{'prior_tie_opportunity':len(ties)>1,'prior_changed_final_choice':best!=without_prior,'lexicographic_ties_before_prior':len(ties)}
def rng_for(label):return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'little')))
def prediction_key(task,seed,q,k,m):return f'HVMF-T1-PP/prediction/task{task}/seed{seed}/{q}/block{k}/member{m}'
def execution_rng(seed,q):return np.random.Generator(np.random.PCG64(bf.original_common.keyseed(f'{seed}/{q}/member/0')))
def prior_uniform(seed,q,k):return float(cl.category_uniform(seed,[q],k)[0])
def stats(x):return ro.estimate(np.asarray(x,float))
def person_mean(values,people):return np.array([ro.nanmean(np.asarray(values)[np.asarray(people)==p]) if np.any(np.asarray(people)==p) else np.nan for p in PEOPLE])
