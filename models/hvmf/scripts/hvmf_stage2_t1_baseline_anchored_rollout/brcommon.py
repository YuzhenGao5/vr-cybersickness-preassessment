"""BRP isolated helpers; historical PP/CL/model implementations remain read-only."""
from pathlib import Path
import sys,json,hashlib,time,datetime,argparse
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t1_predictive_planning'))
import ppcommon as pp
np=pp.np;cl=pp.cl;bf=pp.bf;t1=pp.t1;legacy=pp.legacy;motion=pp.motion
PP=pp.OUT;CL=pp.CL;T1=pp.T1;I2=pp.I2;STATE=pp.STATE
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_t1_baseline_anchored_rollout_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
TASKS=pp.TASKS;SEEDS=pp.SEEDS;PEOPLE=pp.PEOPLE;ARMS=('A','B','C','D');STAGES=('Approach','Capture','Settle')
read=pp.read;archive=pp.archive;binding=pp.binding;sha=pp.sha;rel=pp.rel;now=pp.now;module=pp.module;ro=pp.ro
state_speed=pp.state_speed;canonical=pp.canonical;candidates=pp.candidates;execution_rng=pp.execution_rng;stats=pp.stats;person_mean=pp.person_mean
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
def predkey(task,seed,q,k,m):return f'HVMF-T1-BRP/prediction/task{task}/seed{seed}/{q}/block{k}/member{m}'
def stage(task,v0,s):
    if not len(s):return 'Approach'
    target=(s>.05)&(s<v0-.025) if task==0 else s<=.05
    return 'Settle' if len(target)>=3 and target[-3:].all() else 'Capture' if target[-1] else 'Approach'
def choose(classes,counts,prior,base):
    classes=list(classes);counts=np.asarray(counts);prior=np.asarray(prior)
    if base not in classes:return base,'BASE_NOT_LEGAL',False
    bi=classes.index(base);alternatives=[i for i,a in enumerate(classes) if a!=base]
    if not alternatives:return base,'NO_ALTERNATIVE',False
    if counts.max()==0:return base,'ALL_ZERO',False
    if np.all(counts==counts[bi]):return base,'ALL_EQUAL',False
    best=max(alternatives,key=lambda i:(int(counts[i]),float(prior[i]),-int(classes[i])))
    if counts[best]-counts[bi]<2:return base,'GAIN_BELOW_2_OF_16',False
    ties=[i for i in alternatives if counts[i]==counts[best]];without_prior=min(ties,key=lambda i:classes[i]);return classes[best],'REPLACE_AT_LEAST_2_OF_16',best!=without_prior
def actual(task,arm,seed,j):
    root=OUT if arm=='D' else PP;return archive(root/f'actual/task{task}/{arm}/seed{seed}_case{j:02d}.npz')
def pmean(v,c):return person_mean(np.mean(v,axis=0),c['person'])
