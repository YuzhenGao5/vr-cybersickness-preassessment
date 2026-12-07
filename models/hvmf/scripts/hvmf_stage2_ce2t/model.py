"""CE2-T: one expanded CE1-initialized adapter; no work on import."""
from qcommon import *
import torch
from torch import nn
from torch.nn import functional as F

SEED=1701
N_INPUT=52
N_PARAMETERS=8722
TEMPORAL_COLUMNS=(49,50,51)
NEW_CONTINUOUS_COLUMNS=(44,45,46)
EXTRA_FEATURES=('lower_minus_representative','upper_minus_representative','signed_interval_gap','lower_open','upper_open','required_window_over3','ticks_until_window_over6','consecutive_capped_at_window_over3')
_parent=None

def parent():
    global _parent
    if _parent is None:_parent=module('CE2T_readonly_CE1_model',ROOT/'scripts/hvmf_stage2_ce1/model.py')
    return _parent

def load_frozen(fold,device):return parent().load_frozen(fold,device)
def encode_gt(*args,**kwargs):return parent().encode_gt(*args,**kwargs)
def causal_speed(history):return parent().causal_speed(history)
def source_nll(raw,target,scale):return parent().source_nll(raw,target,scale)

def causal_interval(history,lower,upper,lower_open=False,upper_open=False):
    history=np.asarray(history);v=causal_speed(history)
    lower,upper,lower_open,upper_open=[np.broadcast_to(value,(len(history),)) for value in [lower,upper,lower_open,upper_open]]
    speed=np.stack([np.linalg.norm(history[:,j-2:j+1].sum(1),axis=-1)/.3 for j in range(2,history.shape[1])],axis=1)
    hit=inside(speed,np.asarray(lower)[:,None],np.asarray(upper)[:,None],np.asarray(lower_open)[:,None],np.asarray(upper_open)[:,None]);count=np.cumprod(hit[:,::-1],axis=1).sum(1)
    signed=np.maximum(np.asarray(lower)-v,0)-np.maximum(v-np.asarray(upper),0)
    return v,signed,count

def features(h,joint,phase,speed,representative,lower,upper,lower_open,upper_open,w,consecutive_count,signed_distance=None,ticks_until_window=None):
    old=parent().features(h,joint,phase,speed,representative);n=len(h)
    def t(x):return torch.as_tensor(x,dtype=h.dtype,device=h.device).expand(n)
    g=t(representative);lo=t(lower);hi=t(upper);v=t(speed);window=t(w);phase=t(phase)
    gap=torch.clamp(lo-v,min=0)-torch.clamp(v-hi,min=0) if signed_distance is None else t(signed_distance)
    until=torch.clamp(7-window-phase,min=0) if ticks_until_window is None else t(ticks_until_window)
    extra=torch.stack([lo-g,hi-g,gap,t(lower_open),t(upper_open),window/3,until/6,torch.minimum(t(consecutive_count),window)/3],dim=-1)
    return torch.cat([old,extra],dim=-1)

class Adapter(nn.Module):
    def __init__(self,center=None,scale=None,arm='C'):
        super().__init__();assert arm in ('B','C');self.arm=arm
        torch.manual_seed(SEED);self.first=nn.Linear(N_INPUT,64);self.second=nn.Linear(64,64);self.last=nn.Linear(64,18)
        self.register_buffer('center',torch.as_tensor(np.zeros(N_INPUT) if center is None else center,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(np.ones(N_INPUT) if scale is None else scale,dtype=torch.float32))
        assert self.center.shape==self.scale.shape==(N_INPUT,) and (self.scale>0).all()
        assert sum(p.numel() for p in self.parameters())==N_PARAMETERS

    def residual(self,x):
        z=(x-self.center)/self.scale
        if self.arm=='B':z=z.clone();z[:,49:52]=0
        # This is one expanded first layer, split only to preserve CE1's exact
        # 44-column floating-point operation at zero-new-weight initialization.
        old=F.linear(z[:,:44].contiguous(),self.first.weight[:,:44].contiguous(),self.first.bias)
        new=F.linear(z[:,44:].contiguous(),self.first.weight[:,44:].contiguous(),None)
        return self.last(F.silu(self.second(F.silu(old+new)))).reshape(-1,3,6)

    def forward(self,x,raw):return raw+self.residual(x)

def initialize(fold,normalization,arm,device='cpu'):
    old,rec=parent().load_adapter(fold,'C','cpu');net=Adapter(normalization['center'],normalization['scale'],arm)
    with torch.no_grad():
        net.first.weight[:,:44].copy_(old.first.weight);net.first.weight[:,44:].zero_();net.first.bias.copy_(old.first.bias)
        net.second.load_state_dict(old.second.state_dict());net.last.load_state_dict(old.last.state_dict())
    assert torch.equal(net.center[:44],old.center) and torch.equal(net.scale[:44],old.scale)
    return net.to(device),rec

def load_adapter(fold,arm,device='cpu'):
    if arm=='A':return parent().load_adapter(fold,'C',device)
    manifest=read(OUT/'adapter_training_manifest.json');assert manifest['status']=='COMPLETE'
    rec=manifest['models'][f'{arm}_fold{int(fold)}'];p=OUT/rec['checkpoint'];assert binding(p)==rec['binding']
    ck=torch.load(p,map_location='cpu',weights_only=False);net=Adapter(ck['normalization']['center'],ck['normalization']['scale'],arm);net.load_state_dict(ck['adapter']);net.to(device).eval().requires_grad_(False)
    return net,rec

def view_features(cache,metadata,ids=None):
    ids=np.arange(len(metadata['view_id'])) if ids is None else np.asarray(ids);b=metadata['original_block_id'][ids];n=len(ids);h=torch.as_tensor(cache['h'][b].reshape(-1,32),dtype=torch.float32)
    repeat=lambda key:np.repeat(metadata[key][ids],6)
    return features(h,repeat('joint'),np.tile(np.arange(6),n),metadata['current_speed'][ids].ravel(),repeat('representative_point'),repeat('lower'),repeat('upper'),repeat('lower_open'),repeat('upper_open'),repeat('w'),metadata['consecutive_count'][ids].ravel(),metadata['signed_distance'][ids].ravel(),metadata['ticks_until_window'][ids].ravel()).reshape(n,6,N_INPUT)

def cache_entry(fold):
    manifest=read(OUT/'cache_manifest.json');rec=manifest['entries'][str(fold)];p=ROOT/rec['path'];assert binding(p)==rec['binding'];return archive(p),rec

def historical_bindings():
    manifest=read(CE1/'adapter_training_manifest.json');cache=read(CE1/'cache_manifest.json');out={'CE1_seal_manifest':binding(CE1/'manifest.json'),'CE1_adapter_manifest':binding(CE1/'adapter_training_manifest.json'),'CE1_normalization':binding(CE1/'normalization_manifest.json')}
    for f in range(4):
        r=manifest['models'][f'C_fold{f}'];assert binding(CE1/r['checkpoint'])==r['binding'];out[f'CE1_C_fold{f}']=r['binding'];r=cache['entries'][str(f)];assert binding(CE1/r['path'])==r['binding'];out[f'CE1_cache_fold{f}']=r['binding']
    for f in range(4):
        r=read(I2/'training_manifest.json')['outer_models'][f'GT_fold{f}_seed1701'];assert binding(I2/r['checkpoint'])==r['binding'];out[f'GT_fold{f}']=r['binding'];r=read(BF/'foundation_checkpoint_manifest.json')[f'fold{f}_seed1701_outer'];assert binding(ROOT/r['path'])==r['binding'];out[f'GRU_fold{f}']=r['binding']
    return out
