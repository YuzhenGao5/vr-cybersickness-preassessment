"""Exclusive E1 utilities. No execution on import; historical writes forbidden."""
from pathlib import Path
import os,sys,json,hashlib,time,datetime,warnings
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).parent;HOME=ROOT/'results/human_view_motion_foundation'
sys.path.insert(0,str(ROOT/'scripts/hvmf_behavior_factorized'))
import bf_common as bf
import numpy as np
from scipy.stats import wasserstein_distance
import motion_metrics as motion
import score_motion as scoring
OUT=HOME/'hvmf_e1_conditional_execution_v1';BF=bf.OUT;BASE=bf.BASE;DENSE=bf.AUDIT;TARGET=bf.FEEDBACK;R1=bf.R1;C1=HOME/'hvmf_c1_final_common_comparison_v1';J2=HOME/'hvmf_j2_endpoint_tied_phase_v1'
PEOPLE=tuple(bf.PEOPLE);SEEDS=(1701,1702,1703);LABELS=('DECREASE','MAINTAIN','INCREASE');BOOT=2026112803;REFBOOT=2026112807
read=bf.read;archive=bf.archive;clean=bf.clean;mean=bf.mean
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def binding(p):return {'bytes':Path(p).stat().st_size,'sha256':sha(p)}
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def save(name,value):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def npz(name,**v):
    assert not (OUT/'manifest.json').exists();p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**v)
def stable(key):return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8],'little')
def hp(h):return np.concatenate([np.zeros(h.shape[:-2]+(1,2)),np.cumsum(h,axis=-2)],axis=-2)
def positions(h,y):return hp(h)[:,None,-1:]+np.cumsum(y,axis=2)
def schedule(h,y):
    full=np.concatenate([h,y],axis=1);labels=[];starts=[];deltas=[]
    for i in range(0,y.shape[1],6):
        c,v,dv=bf.labels(full[:,i:i+20],y[:,i:i+6]);labels.append(c);starts.append(v);deltas.append(dv)
    return np.stack(labels,1),np.stack(starts,1),np.stack(deltas,1)
def ci(x,seed=BOOT):
    x=np.asarray(x,float);assert x.shape==(22,);draw=np.random.default_rng(seed).integers(0,22,(2000,22));v=mean(x[draw],1);v=v[np.isfinite(v)];return {'mean':float(mean(x)),'ci95':np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None],'people':int(np.isfinite(x).sum()),'per_person':x}
def compare(d,c,seed=BOOT):
    d=np.asarray(d,float);c=np.asarray(c,float);ok=np.isfinite(d).all(0)&np.isfinite(c).all(0) if d.ndim==2 else np.isfinite(d)&np.isfinite(c);dd=mean(d,0) if d.ndim==2 else d;cc=mean(c,0) if c.ndim==2 else c;z=ci(np.where(ok,cc-dd,np.nan),seed);lo,hi=z['ci95'];status='INSUFFICIENT_SUPPORT' if z['people']<12 else 'CONDITIONED_LOWER' if hi<0 else 'AUTONOMOUS_LOWER' if lo>0 else 'UNRESOLVED_DIFFERENCE'
    return {'D':ci(np.where(ok,dd,np.nan),seed),'C':ci(np.where(ok,cc,np.nan),seed),'C_minus_D':z,'status':status,'per_seed':{str(s):ci(np.where(ok,c[i]-d[i],np.nan),seed) for i,s in enumerate(SEEDS)} if d.ndim==2 else {}}
def support(c,mask=None,gate=5,exclude=False):
    mask=np.ones(len(c['person']),bool) if mask is None else mask;counts=[];ok=[]
    for p in PEOPLE:
        ix=(c['person']==p)&mask;n=int(ix.sum());sg=len(set(c['segment'][ix]));counts.append([n,sg]);ok.append(n>=gate and sg>=2 and not(exclude and p=='WITHHELD_HISTORICAL_EXCLUSION'))
    return np.array(ok),np.array(counts)
def pm(x,c,mask=None,gate=5,exclude=False):
    mask=np.ones(len(c['person']),bool) if mask is None else mask;out=[]
    for p in PEOPLE:
        ix=(c['person']==p)&mask;z=np.asarray(x)[ix];finite=np.isfinite(z).reshape(len(z),-1).any(1) if len(z) else np.zeros(0,bool);ids=np.flatnonzero(ix)[finite]
        out.append(float(mean(mean(np.asarray(x)[ids],tuple(range(1,np.asarray(x).ndim))))) if len(ids)>=gate and len(set(c['segment'][ids]))>=2 and not(exclude and p=='WITHHELD_HISTORICAL_EXCLUSION') else np.nan)
    return np.array(out)
def check():
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip();assert read(OUT/'frozen_candidate_verification.json')['status']=='PASS'
def timed(stage,start,cpu):
    p=OUT/'runtime.json';r=read(p) if p.exists() else {'runs':[],'environment':sys.executable};r['runs'].append({'stage':stage,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu});save('runtime.json',r)
def cohort(kind):return archive(OUT/f'evidence/{kind}.npz')
def old_predictions(kind,arm,seed):
    c=cohort(kind)
    if kind in ['early_low','adjacent_low','instant_low']:
        a=archive(BF/f'targeted/{arm}/seed{seed}.npz',['query_id','increments','condition','phase'])
    else:a=archive(BF/(f'oracle/C/seed{seed}.npz' if arm=='C' else f'predictions/seed{seed}.npz'),['query_id','increments','condition','phase'])
    ix=np.array([{q:i for i,q in enumerate(a['query_id'])}[q] for q in c['query_id']]);h=c['human'].shape[1];return {k:v[ix,:,:h] if v.ndim>=3 else v[ix] for k,v in a.items()}
