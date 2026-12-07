"""Isolated V1.5-BF local experiment, preserving every historical implementation."""
from pathlib import Path
import os,sys,time,json,hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts/hvmf_scale_aware'))
import scale_common as prior
from scale_common import *
CODE=Path(__file__).resolve().parent;V14=prior.OUT;OUT=HOME/'gru_mdn_v1_5_behavior_factorized_v1'
DOC=ROOT/'docs/HUMAN_VIEW_MOTION_FOUNDATION_V1_5_BEHAVIOR_FACTORIZED_REPORT.md'
AUTH=Path('UNSHIPPED_RESEARCH_AUTHORIZATION.md')
LABELS=('DECREASE','MAINTAIN','INCREASE');BOOT_SEED=2026112803;REF_BOOT_SEED=2026112807

def save(path,value):
    path=Path(path).resolve();assert path.is_relative_to(OUT.resolve()) and not (OUT/'manifest.json').exists(),path
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(path)

def count(scope,n,label,adapter_rows=0):
    p=OUT/'resource_ledger.json';d=read(p);assert d['active'] is None and d[scope]['rows']+n<=d[scope]['cap']
    d['active']={'scope':scope,'rows':int(n),'adapter_rows':int(adapter_rows),'label':label};save(p,d)
def commit():
    p=OUT/'resource_ledger.json';d=read(p);r=d['active'];assert r is not None;d[r['scope']]['rows']+=r['rows'];d['adapter_evaluations']+=r['adapter_rows'];d['calls'].append(r);d['active']=None;save(p,d)

def frozen_check(admission=True):
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for path,b in p['source_bindings'].items():assert binding(ROOT/path)==b,path
    for path,b in p['local_bindings'].items():assert binding(OUT/path)==b,path
    if admission:assert read(OUT/'technical_admission.json')['status']=='PASS'
    return p

def tensor_hash(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        a=value.detach().cpu().numpy();digest.update(name.encode());digest.update(str(a.dtype).encode());digest.update(str(a.shape).encode());digest.update(a.tobytes())
    return digest.hexdigest()

def labels(history,future):
    v0=np.linalg.norm(history[:,-3:].sum(1),axis=-1)/.3;v1=np.linalg.norm(future[:,-3:].sum(1),axis=-1)/.3;dv=v1-v0
    return np.where(dv<-.025,0,np.where(dv>.025,2,1)).astype(np.int64),v0,dv

def backbone(fold,seed,role,device):
    import torch
    rec=read(OUT/'foundation_checkpoint_manifest.json')[f'fold{fold}_seed{seed}_{role}'];path=ROOT/rec['path'];assert binding(path)==rec['binding']
    ck=torch.load(path,map_location='cpu',weights_only=False);net=original_model.HistoryGRUMDN().to(device);net.load_state_dict(ck['model']);net.eval()
    for p in net.parameters():p.requires_grad_(False)
    assert tensor_hash(net.state_dict())==rec['parameter_hash'];return net,ck['scale'],rec

def encode(net,x,scope,label):
    count(scope,len(x),label)
    h0=x.new_zeros(1,len(x),32);encoded,_=net.gru(x,h0);h=encoded[:,-1];raw=net.head(h).reshape(-1,3,6);commit();return h,raw
