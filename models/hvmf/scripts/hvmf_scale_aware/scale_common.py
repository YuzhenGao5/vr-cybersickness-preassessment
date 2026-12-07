"""Isolated V1.4 orchestration; immutable V1.3/V1.2 infrastructure is reused."""
from pathlib import Path
import os,sys,time,json,hashlib,importlib.util
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_budget_extension'))
import budget_common as inherited
from budget_common import *
CODE=Path(__file__).resolve().parent;V13=inherited.OUT;HOME=V13.parent
R1=HOME/'stage1_human_reference_acceptance_v1';R2=HOME/'stage1_early_low_event_reference_v1'
OUT=HOME/'gru_mdn_v1_4_scale_aware_v1';DOC=ROOT/'docs/HUMAN_VIEW_MOTION_FOUNDATION_V1_4_SCALE_AWARE_REPORT.md'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
CONFIG=dict(inherited.CONFIG);BOOT_SEED=2026112803;REF_BOOT_SEED=2026112807
def archive(path,keys=None):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in (a.files if keys is None else keys)}
load_npz=archive
def save(path,value):
    path=Path(path).resolve();assert path.is_relative_to(OUT.resolve()) and not (OUT/'manifest.json').exists(),path
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(path)
def module(name,path):return original_common.module(name,path)
def frozen_check(require_admission=True):
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for name,b in p['source_bindings'].items():assert binding(ROOT/name)==b,name
    for name,b in p['frozen_local_bindings'].items():assert binding(OUT/name)==b,name
    if require_admission:assert read(OUT/'technical_admission.json')['status']=='PASS'
    return p
def historical_integrity():
    records={};state=(ROOT/'docs/RESEARCH_STATE.md').read_bytes()
    for label,folder,n,extras in [('V1.1',BASE,303,[]),('V1.2',OLD,231,['figures.rar']),('V1.2-D',AUDIT,139,[]),('V1.2-F',FEEDBACK,67,[]),('V1.3',V13,187,['checkpoints.zip','figures.zip']),('Stage1-R1',R1,127,['figures.zip']),('Stage1-R2',R2,53,[])]:
        m=read(folder/'manifest.json');receipt=read(folder/'seal_verification.json');assert sha(folder/'manifest.json')==receipt['manifest_sha256'];assert len(m['files'])==n
        for name,b in m['files'].items():assert binding(ROOT/name)==b,name
        prefix=folder.relative_to(ROOT).as_posix()+'/'
        actual={p.relative_to(ROOT).as_posix() for p in folder.rglob('*') if p.is_file() and p not in [folder/'manifest.json',folder/'seal_verification.json']};expected={name for name in m['files'] if name.startswith(prefix)}
        assert not expected-actual and actual-expected=={prefix+e for e in extras},label
        sp=m['state_prefix'];assert hashlib.sha256(state[:sp['bytes']]).hexdigest()==sp['sha256']
        records[label]={'bound_files':n,'bound_content':'PASS','strict_directory':'FAIL' if extras else 'PASS','qualification':'PASS_BOUND_CONTENT_WITH_UNSEALED_EXTRA' if extras else 'PASS','manifest':binding(folder/'manifest.json'),'unbound_extras':{prefix+e:binding(folder/e) for e in extras}}
    return records
def weighted_quantile(x,people,levels):
    x=np.asarray(x,float);people=np.asarray(people);assert x.ndim==1 and np.isfinite(x).all()
    w=np.zeros(len(x))
    for person in np.unique(people):w[people==person]=1/np.sum(people==person)
    order=np.argsort(x,kind='stable');mass=np.cumsum(w[order]);return x[order][np.minimum(np.searchsorted(mass,np.asarray(levels)*mass[-1],side='left'),len(x)-1)]
def personmean(x,people):
    x=np.asarray(x);return np.stack([np.mean(x[people==p],axis=0) if np.any(people==p) else np.full(x.shape[1:],np.nan) for p in PEOPLE])
def mean(x,axis=None):
    x=np.asarray(x,float);n=np.isfinite(x).sum(axis=axis);return np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)
def ci(values,seed=BOOT_SEED):
    v=np.asarray(values,float);assert v.shape==(22,);ix=np.random.default_rng(seed).integers(0,22,(2000,22));b=mean(v[ix],1);ok=np.isfinite(b)
    return {'mean':float(mean(v)) if np.isfinite(v).any() else None,'ci95':np.quantile(b[ok],[.025,.975]).tolist() if ok.any() else [None,None],'people':int(np.isfinite(v).sum()),'valid_bootstrap_replicates':int(ok.sum())}
def contrast(new,old,seed=BOOT_SEED):
    new=np.asarray(new,float);old=np.asarray(old,float);valid=np.isfinite(new)&np.isfinite(old);n=np.where(valid,new,np.nan);o=np.where(valid,old,np.nan);effect=ci(n-o,seed)
    status='INSUFFICIENT_SUPPORT' if effect['people']<12 else 'SUPPORTED_IMPROVEMENT' if effect['ci95'][1]<0 else 'SUPPORTED_DETERIORATION' if effect['ci95'][0]>0 else 'UNRESOLVED_DIFFERENCE'
    return {'new':ci(n,seed),'old':ci(o,seed),'new_minus_old':effect,'per_person_new':clean(n),'per_person_old':clean(o),'per_person_difference':clean(n-o),'status_lower_is_better':status}
def reserve_rows(scope,n,label):
    path=OUT/'inference_resource_ledger.json';ledger=read(path);assert scope in ['benchmark','targeted'] and ledger['active'] is None
    assert ledger[scope]['rows']+n<=ledger[scope]['cap'];ledger['active']={'scope':scope,'rows':n,'label':label,'uncertain_if_interrupted':[0,n]};save(path,ledger)
def commit_rows():
    path=OUT/'inference_resource_ledger.json';ledger=read(path);item=ledger['active'];assert item is not None
    ledger[item['scope']]['rows']+=item['rows'];ledger['calls'].append(item);ledger['active']=None;save(path,ledger)
def checked_forward(net,x,scope,label):
    reserve_rows(scope,len(x),label);raw=net(x);commit_rows();return raw
def load_outer(fold,seed,device=None):
    import torch
    m=read(OUT/'training_manifest.json');assert m['status']=='COMPLETE';rec=m['outer_models'][f'fold{fold}_seed{seed}'];path=ROOT/rec['checkpoint'];assert binding(path)==rec['binding']
    ck=torch.load(path,map_location='cpu',weights_only=False);net=original_model.HistoryGRUMDN().to(device or backend());net.load_state_dict(ck['model']);net.eval()
    assert ck['role']=='outer' and ck['fold']==fold and ck['seed']==seed
    return net,float(ck['scale']),float(ck['scale_floor'])
