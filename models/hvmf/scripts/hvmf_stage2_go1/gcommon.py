"""GO1 isolated utilities. Historical implementations are imported read-only."""
from pathlib import Path
import sys,json,hashlib,time,datetime,argparse,importlib.util,os
sys.dont_write_bytecode=True
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[_key]='1'
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t1_baseline_anchored_rollout'))
import brcommon as br
np=br.np;t1=br.t1;cl=br.cl;bf=br.bf;legacy=br.legacy;pp=br.pp
BRP=br.OUT;PP=br.PP;T1=br.T1;I2=br.I2;BF=t1.BF;STATE=br.STATE
OUT=ROOT/'results/human_view_motion_foundation/hvmf_stage2_go1_goal_conditioned_organization_v1'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
PEOPLE=t1.PEOPLE;ARMS=('A','B','C','D');read=br.read;archive=br.archive;sha=br.sha;binding=br.binding;rel=br.rel;now=t1.now;module=br.module
FEATURES=tuple(t1.FEATURES)+('remaining_fraction','goal_center','goal_width','signed_interval_gap','lower_open','upper_open')
def save(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(bf.clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def textfile(name,v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v,encoding='utf8')
def npz(name,**v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def timing(stage,start):
    p=OUT/'runtime.json';v=read(p) if p.exists() else {'python':sys.executable,'runs':[]};v['runs'].append({'stage':stage,'seconds':time.perf_counter()-start,'time':now()});save('runtime.json',v)
def check():assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
def stage(speed,lower,upper,open_lower=False,open_upper=False):
    s=np.asarray(speed);ok=((s>lower) if open_lower else (s>=lower))&((s<upper) if open_upper else (s<=upper))
    if not len(s):return 0,0,False
    run=0
    for hit in ok[::-1]:
        if not hit:break
        run+=1
    ever=any(ok[i-2:i+1].all() for i in range(2,len(ok)))
    return (2 if run>=3 else 1 if run else 3 if ever else 0),run,ever and not ok[-1]
def features(prefix,lower,upper,remaining,open_lower,open_upper):
    x,age,cens=t1.features(prefix);v=x[:,1];lower=np.broadcast_to(lower,v.shape);upper=np.broadcast_to(upper,v.shape);center=(lower+upper)/2;gap=np.where(v<lower,v-lower,np.where(v>upper,v-upper,0.))
    return np.column_stack([x,np.broadcast_to(remaining,v.shape)/24,center,upper-lower,gap,np.broadcast_to(open_lower,v.shape),np.broadcast_to(open_upper,v.shape)])
def probabilities(params,x,arm):
    from scipy.special import logsumexp
    if arm=='A':return t1.probabilities(params,x[:,:14],'C')
    xx=x.copy()
    if arm=='B':xx[:,15:]=0
    out=np.zeros((len(xx),12))
    for state in [0,1]:
        ix=np.flatnonzero(xx[:,0]==state)
        if not len(ix):continue
        p=params[str(state)];z=(xx[ix]-np.array(p['center']))/np.array(p['scale']);logits=z@np.array(p['W']).T+np.array(p['intercept']);out[np.ix_(ix,p['classes'])]=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
    return out
def ci(v):return t1.ci(v)
def person(v,people,segments,gate=5):
    out=np.full(22,np.nan);v=np.asarray(v)
    for pi,p in enumerate(PEOPLE):
        mask=np.asarray(people)==p;valid=np.isfinite(v[mask]).reshape(mask.sum(),-1).any(1) if mask.any() else [];ix=np.flatnonzero(mask)[valid]
        if len(ix)>=gate and len(set(np.asarray(segments)[ix]))>=2:out[pi]=float(np.nanmean(v[ix]))
    return out
def source_cache():return archive(OUT/'evidence/source_motion_cache.npz')
def episode_arrays(meta,cache):
    h=[];y=[]
    for si,a in zip(meta['segment_index'],meta['anchor_index']):
        offset=int(cache['offsets'][si]);d=cache['increments'][offset:cache['offsets'][si+1]];h.append(d[a-20:a]);y.append(d[a:a+24])
    return np.array(h),np.array(y)
