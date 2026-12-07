"""V1.3 isolated orchestration around the immutable V1.2 implementation."""
from pathlib import Path
import os,sys,json,hashlib,importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent
OLD=ROOT/'results/human_view_motion_foundation/gru_mdn_history_only_v1'
BASE=ROOT/'results/human_view_motion_foundation/v2'
AUDIT=ROOT/'results/human_view_motion_foundation/gru_mdn_v1_2_focused_dynamics_audit_v1'
FEEDBACK=ROOT/'results/human_view_motion_foundation/gru_mdn_v1_2_early_feedback_intervention_v1'
OUT=ROOT/'results/human_view_motion_foundation/gru_mdn_v1_3_budget_extension_v1'
sys.path.insert(0,str(ROOT/'scripts/hvmf_gru_mdn'))
import common as original_common
import model as original_model
import train as original_train
import numpy as np
from datetime import datetime,timezone
SEEDS=(1701,1702,1703);HORIZONS=(3,6,12,24,36,100);BOOT_SEED=2026112803
PEOPLE=tuple(sorted(original_common.read(BASE/'participant_split_manifest.json')['fit_people']))
CONFIG={**original_common.CONFIG,'max_epochs':80,'max_updates_per_fit':8000,'max_total_updates':192000}
read=original_common.read;sha=original_common.sha;binding=original_common.binding;clean=original_common.clean
backend=original_common.backend;load_data=original_common.load_data;windows=original_common.windows
def now():return datetime.now(timezone.utc).isoformat()
def save(path,value):
    path=Path(path).resolve();assert path.is_relative_to(OUT.resolve()),path
    assert not (OUT/'manifest.json').exists(),'sealed'
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(path)
def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def frozen_check(require_admission=True):
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for name,b in p['source_bindings'].items():assert binding(ROOT/name)==b,name
    for name,b in p['frozen_local_bindings'].items():assert binding(OUT/name)==b,name
    if require_admission:assert read(OUT/'technical_admission.json')['status']=='PASS'
    return p
def outer_record(fold,seed):
    m=read(OUT/'training_manifest.json');assert m['status']=='COMPLETE'
    return m['outer_models'][f'fold{fold}_seed{seed}']
def load_outer(fold,seed,device=None):
    import torch
    r=outer_record(fold,seed);path=ROOT/r['checkpoint'];assert binding(path)==r['binding']
    c=torch.load(path,map_location='cpu',weights_only=False)
    net=original_model.HistoryGRUMDN().to(device or backend());net.load_state_dict(c['model']);net.eval()
    assert c['fold']==int(fold) and c['seed']==int(seed) and c['role']=='outer'
    return net,float(c['scale'])
def ci(values):
    v=np.asarray(values,dtype=float);assert v.shape==(22,)
    if not np.isfinite(v).any():return {'mean':None,'ci95':[None,None],'people':0,'valid_bootstrap_replicates':0}
    ix=np.random.default_rng(BOOT_SEED).integers(0,22,(2000,22));x=v[ix];n=np.isfinite(x).sum(1)
    b=np.divide(np.nansum(x,1),n,out=np.full(2000,np.nan),where=n>0)
    return {'mean':float(np.nanmean(v)),'ci95':np.nanquantile(b,[.025,.975]).tolist(),'people':int(np.isfinite(v).sum()),'valid_bootstrap_replicates':int(np.isfinite(b).sum())}
def historical_integrity():
    state=(ROOT/'docs/RESEARCH_STATE.md').read_bytes();result={}
    for label,folder,count in [('V1.1',BASE,303),('V1.2',OLD,231),('V1.2-D',AUDIT,139),('V1.2-F',FEEDBACK,67)]:
        m=read(folder/'manifest.json');receipt=read(folder/'seal_verification.json')
        assert sha(folder/'manifest.json')==receipt['manifest_sha256'];assert len(m['files'])==count
        for name,b in m['files'].items():assert binding(ROOT/name)==b,name
        prefix=folder.relative_to(ROOT).as_posix()+'/'
        actual={f.relative_to(ROOT).as_posix() for f in folder.rglob('*') if f.is_file() and f not in (folder/'manifest.json',folder/'seal_verification.json')}
        expected={f for f in m['files'] if f.startswith(prefix)}
        extra=sorted(actual-expected);assert not expected-actual
        assert extra==([prefix+'figures.rar'] if label=='V1.2' else []),extra
        sp=m['state_prefix'];assert hashlib.sha256(state[:sp['bytes']]).hexdigest()==sp['sha256']
        result[label]={'bound_files':count,'bound_content':'PASS','strict_directory':'FAIL' if extra else 'PASS',
            'qualification':'PASS_BOUND_CONTENT_WITH_UNSEALED_EXTRA' if extra else 'PASS',
            'extra_files':{f:binding(ROOT/f) for f in extra},'manifest':binding(folder/'manifest.json'),'state_prefix':'PASS'}
    return result
