"""Local-only HVMF V1.2 infrastructure. Never writes into a preceding experiment."""
from pathlib import Path
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import hashlib, json, sys, importlib.util
from datetime import datetime, timezone
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CODE=Path(__file__).resolve().parent
BASE=ROOT/'results/human_view_motion_foundation/v2'
OUT=ROOT/'results/human_view_motion_foundation/gru_mdn_history_only_v1'
SEEDS=(1701,1702,1703)
HORIZONS=(3,6,12,24,36,100)
SALT='HVMF-V1.2-inner-three-20261127-v1'
BOOT_SEED=2026112712
CONFIG={'input_dim':2,'history_increments':20,'gru_layers':1,'hidden_size':32,'dropout':0.,'components':3,'raw_output_dim':18,'sigma_floor':.01,'rho_limit':.995,'optimizer':'AdamW','lr':.001,'weight_decay':.0001,'batch_size':256,'gradient_norm_limit':1.,'max_epochs':40,'max_updates_per_fit':4000,'patience':8,'seeds':list(SEEDS),'dtype':'float32','objective':'single-step joint increment NLL only','max_fits':24,'max_total_updates':96000,'sigma_near_bound':.011,'rho_near_bound':.99}

def now(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
    if isinstance(v,(np.bool_,)):return bool(v)
    if isinstance(v,Path):return str(v)
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
    return v
def save(p,v):
    p=Path(p).resolve()
    assert p.is_relative_to(OUT.resolve()),p
    if (OUT/'manifest.json').exists():raise RuntimeError('experiment sealed')
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');q.replace(p)
def binding(p):return {'bytes':Path(p).stat().st_size,'sha256':sha(p)}
def keyseed(key):return int.from_bytes(hashlib.sha256(('HVMF-V1.2/'+key).encode()).digest()[:8],'little')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def base_features():return module('hvmf_frozen_features',BASE/'evidence/score_features.py')
def check_baseline():
    r=module('hvmf_baseline_readonly',BASE/'reproduce.py').verify_release()
    rec=read(BASE/'method_recommendation.json')
    assert rec['final_decision']=='PARTIAL_MOTION_GAIN_ONLY'
    assert rec['absolute_human_reference']=='INSUFFICIENT_REFERENCE_SUPPORT'
    assert rec['official_unconditioned_learned_foundation'] is None
    return r
def backend():
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'
def load_data():
    with np.load(BASE/'evidence/data.npz',allow_pickle=False) as a:
        pos=a['pos'];offsets=a['offsets'];times=a['time_s'];ages=a['native_age_s']
    segments=read(BASE/'evidence/segments.json')
    split=read(BASE/'participant_split_manifest.json')
    assert len(segments)==247 and len(offsets)==248 and len(split['fit_people'])==22
    assert offsets[0]==0 and offsets[-1]==len(pos) and pos.shape[1]==2 and np.isfinite(pos).all()
    paths=[pos[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
    for s,p,a,b in zip(segments,paths,offsets[:-1],offsets[1:]):
        assert s['person'] in split['fit_people'] and s['fold']==split['membership'][s['person']]
        assert s['provenance']['partition']=='Fit22' and s['recording'].split('/')[-1] in split['readable_configurations']
        assert len(p)==s['grid_frames'] and (len(p)<2 or np.allclose(np.diff(times[a:b]),.1,atol=1e-10))
        assert np.all((ages[a:b]>=-1e-12)&(ages[a:b]<=.100000001))
    return segments,paths,split
def windows(segments,paths):
    hs=[];ys=[];people=[];rec=[];sg=[];anchors=[]
    for si,(s,p) in enumerate(zip(segments,paths)):
        d=np.diff(p,axis=0)
        for i in range(20,len(p)-1):
            hs.append(d[i-20:i]);ys.append(d[i]);people.append(s['person']);rec.append(s['recording']);sg.append(si);anchors.append(i)
    return {'history':np.asarray(hs),'target':np.asarray(ys),'person':np.asarray(people),'recording':np.asarray(rec),'segment_index':np.asarray(sg),'anchor_index':np.asarray(anchors)}
def partitions(split):
    out={}
    for f,row in split['folds'].items():
        ordered=sorted(row['train_people'],key=lambda p:hashlib.sha256(f'{SALT}/{f}/{p}'.encode()).hexdigest())
        out[f]={**row,'inner_validation':ordered[:3],'inner_train':sorted(ordered[3:]),'sha256_order':ordered}
    return out
def scale_for(w,people):
    moments={p:float(np.mean(w['history'][w['person']==p]**2)) for p in people}
    s=float(np.sqrt(np.mean(list(moments.values()))))
    if not np.isfinite(s) or s<=1e-12:raise ValueError('TECHNICAL_ADMISSION_FAILED: degenerate scale')
    return {'scale':s,'person_second_moments':moments,'people':list(people),'window_counts':{p:int(np.sum(w['person']==p)) for p in people},'definition':'sqrt(equal-person mean of within-window mean over 20 increments and two squared source X/Z components); histories only; no centering'}
def frozen_check():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for path,b in p['frozen_files'].items():assert sha(ROOT/path)==b['sha256'],path
    assert read(OUT/'technical_admission.json')['status']=='PASS'
    return p
