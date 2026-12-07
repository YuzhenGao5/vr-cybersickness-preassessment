"""One S1-initialized joint executor; historical models are read-only."""
from j2common import *
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t2s1'))
spatial=module('T2J2_frozen_spatial_model',ROOT/'scripts/hvmf_stage2_t2s1/model.py')
temporal=module('T2J2_frozen_temporal_model',ROOT/'scripts/hvmf_stage2_ce2t/model.py')
ARMS=('P','I','J');N_INPUT=56;N_PARAMETERS=8978
MASKS={'P':tuple(range(48,56)),'I':(53,54,55),'J':()}
FEATURE_NAMES=spatial.FEATURE_NAMES+temporal.EXTRA_FEATURES
load_frozen=spatial.load_frozen;encode_gt=spatial.encode_gt;causal_speed=spatial.causal_speed
source_nll=spatial.source_nll;hashes=spatial.hashes;causal_interval=temporal.causal_interval


def features(h,joint,phase,speed,g,position,accumulated,lower,upper,lower_open,upper_open,w,consecutive_count,signed_distance=None,ticks_until_window=None):
    old=spatial.features(h,joint,phase,speed,g,position,accumulated)
    n=len(h)
    def t(value):return torch.as_tensor(value,dtype=h.dtype,device=h.device).expand(n)
    lo,hi,rep,v,window=t(lower),t(upper),t(g),t(speed),t(w)
    gap=torch.clamp(lo-v,min=0)-torch.clamp(v-hi,min=0) if signed_distance is None else t(signed_distance)
    until=torch.clamp(7-window-t(phase),min=0) if ticks_until_window is None else t(ticks_until_window)
    extra=torch.stack([lo-rep,hi-rep,gap,t(lower_open),t(upper_open),window/3,until/6,torch.minimum(t(consecutive_count),window)/3],-1)
    return torch.cat([old,extra],-1)


class Adapter(nn.Module):
    def __init__(self,norm,arm='J'):
        super().__init__();assert arm in ARMS;self.arm=arm
        torch.manual_seed(1701);self.first=nn.Linear(56,64);self.second=nn.Linear(64,64);self.last=nn.Linear(64,18)
        self.register_buffer('center',torch.as_tensor(norm['center'],dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(norm['scale'],dtype=torch.float32))
        assert self.center.shape==self.scale.shape==(56,) and (self.scale>0).all()
        assert sum(p.numel() for p in self.parameters())==N_PARAMETERS

    def residual(self,x):
        z=(x-self.center)/self.scale
        if MASKS[self.arm]:z=z.clone();z[:,list(MASKS[self.arm])]=0
        old=F.linear(z[:,:48].contiguous(),self.first.weight[:,:48].contiguous(),self.first.bias)
        new=F.linear(z[:,48:].contiguous(),self.first.weight[:,48:].contiguous(),None)
        return self.last(F.silu(self.second(F.silu(old+new)))).reshape(-1,3,6)

    def forward(self,x,raw):return raw+self.residual(x)


def initialize(fold,arm,device='cpu'):
    norm=read(OUT/'normalization_manifest.json')['folds'][str(fold)]
    old,rec=spatial.load_adapter(fold,'C','cpu');net=Adapter(norm,arm)
    with torch.no_grad():
        net.first.weight[:,:48].copy_(old.first.weight);net.first.weight[:,48:].zero_();net.first.bias.copy_(old.first.bias)
        net.second.load_state_dict(old.second.state_dict());net.last.load_state_dict(old.last.state_dict())
    assert torch.equal(net.center[:48],old.center) and torch.equal(net.scale[:48],old.scale)
    return net.to(device),norm,rec


def load_adapter(fold,arm,device='cpu'):
    if arm=='S':return spatial.load_adapter(fold,'C',device)
    manifest=read(OUT/'adapter_training_manifest.json');assert manifest['status']=='COMPLETE'
    rec=manifest['models'][f'{arm}_fold{int(fold)}'];assert binding(OUT/rec['checkpoint'])==rec['binding']
    ck=torch.load(OUT/rec['checkpoint'],map_location='cpu',weights_only=False)
    net=Adapter(ck['normalization'],arm);net.load_state_dict(ck['adapter']);net.to(device).eval().requires_grad_(False)
    return net,rec


def dataset():
    manifest=read(OUT/'dataset_manifest.json')
    for rec in manifest['files'].values():assert binding(ROOT/rec['path'])==rec['binding']
    meta=archive(ROOT/manifest['files']['temporal']['path'])
    local=archive(ROOT/manifest['files']['blocks']['path'])
    sp=archive(OUT/'joint_spatial_metadata.npz')
    return meta,local,sp


def cache_entry(fold):
    rec=read(OUT/'cache_manifest.json')['entries'][str(fold)];path=ROOT/rec['path']
    assert binding(path)==rec['binding'];return archive(path),rec


def fold_targets(sp,local,part):
    target=sp['actual_position'].copy();train=np.isin(local['person'],part['inner_train'])
    target[train]=sp['training_center_by_fold'][part['fold'],train]
    return target


def view_features(cache,meta,sp,targets,ids=None):
    ids=np.arange(len(meta['view_id'])) if ids is None else np.asarray(ids)
    b=meta['original_block_id'][ids];n=len(ids);h=torch.as_tensor(cache['h'][b].reshape(-1,32),dtype=torch.float32)
    repeat=lambda name:np.repeat(meta[name][ids],6)
    return features(h,repeat('joint'),np.tile(np.arange(6),n),meta['current_speed'][ids].ravel(),repeat('representative_point'),
        np.repeat(targets[b],6,axis=0),sp['cumulative_before'][b].reshape(-1,2),
        repeat('lower'),repeat('upper'),repeat('lower_open'),repeat('upper_open'),repeat('w'),
        meta['consecutive_count'][ids].ravel(),meta['signed_distance'][ids].ravel(),meta['ticks_until_window'][ids].ravel()).reshape(n,6,56)


def historical_bindings():
    out={}
    for path,b in read(OUT/'protocol.json')['source_data'].items():
        assert binding(ROOT/path)==b;out[path]=b
    for f in range(4):
        r=read(S1/'adapter_training_manifest.json')['models'][f'C_fold{f}']
        for key,bkey in [('checkpoint','binding'),('selected_json','selected_json_binding')]:
            p=S1/r[key];assert binding(p)==r[bkey];out[rel(p)]=r[bkey]
        r=read(OUT/'cache_manifest.json')['entries'][str(f)];p=ROOT/r['path'];assert binding(p)==r['binding'];out[rel(p)]=r['binding']
        r=read(OUT/'training_schedule_manifest.json')['folds'][str(f)];p=ROOT/r['path'];assert binding(p)==r['binding'];out[rel(p)]=r['binding']
    return out
