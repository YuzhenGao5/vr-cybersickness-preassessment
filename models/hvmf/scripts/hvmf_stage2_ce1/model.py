"""CE1 residual on frozen I2-GT raw joint-MDN parameters; no work on import."""
from ccommon import *
import torch
from torch import nn
from torch.nn import functional as F

SEED=1701
N_INPUT=44
N_PARAMETERS=8210
CONTINUOUS_COLUMNS=tuple(range(32))+(40,41,42)
FEATURE_NAMES=tuple(f'frozen_GRU_h{i}' for i in range(32))+('goal_ENTER','goal_HOLD','goal_EXIT','goal_STAY','trend_DECREASE','trend_MAINTAIN','trend_INCREASE','original_phase','current_chord_speed','local_target_speed','local_speed_error','local_remaining_fraction')
_original=None

def original():
    global _original
    if _original is None:_original=module('CE1_readonly_T1_generate',ROOT/'scripts/hvmf_stage2_t1_temporal_organization/generate.py')
    return _original

def load_frozen(fold,device):
    return original().load_frozen(int(fold),SEED,device)

def hashes(net,gt):
    return {'GRU':bf.tensor_hash(net.state_dict()),'GT':bf.tensor_hash(gt.state_dict())}

@torch.inference_mode()
def encode_gt(net,gt,scale,history,joint,phase):
    """Exactly the original T1 operator/batch shape, additionally exposing h32."""
    device=next(net.parameters()).device
    x=torch.as_tensor(np.asarray(history)/scale,dtype=torch.float32,device=device)
    encoded,_=net.gru(x,x.new_zeros(1,len(x),32));h=encoded[:,-1];base=net.head(h).reshape(-1,3,6)
    joint=torch.as_tensor(joint,dtype=torch.long,device=device)
    phase=torch.as_tensor(phase,dtype=torch.float32,device=device).expand(len(x))/5
    raw=gt(h,base,joint//3,phase,joint%3,True)
    return h,raw

def causal_speed(history):
    return np.linalg.norm(np.asarray(history)[:,-3:].sum(1),axis=-1)/.3

def features(h,joint,phase,speed,goal):
    """Raw float32 features; error is desired minus current causal chord speed."""
    device=h.device;n=len(h);joint=torch.as_tensor(joint,dtype=torch.long,device=device).expand(n)
    phase=torch.as_tensor(phase,dtype=h.dtype,device=device).expand(n)
    speed=torch.as_tensor(speed,dtype=h.dtype,device=device).expand(n);goal=torch.as_tensor(goal,dtype=h.dtype,device=device).expand(n)
    return torch.cat([h,F.one_hot(joint//3,4).to(h.dtype),F.one_hot(joint%3,3).to(h.dtype),(phase/5)[:,None],speed[:,None],goal[:,None],(goal-speed)[:,None],((6-phase)/6)[:,None]],dim=-1)

class Adapter(nn.Module):
    def __init__(self,center=None,scale=None,arm='C',seed=SEED):
        super().__init__();assert arm in ['B','C'];self.arm=arm
        torch.manual_seed(seed)
        self.first=nn.Linear(N_INPUT,64);self.second=nn.Linear(64,64);self.last=nn.Linear(64,18)
        nn.init.zeros_(self.last.weight);nn.init.zeros_(self.last.bias)
        self.register_buffer('center',torch.as_tensor(np.zeros(N_INPUT) if center is None else center,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(np.ones(N_INPUT) if scale is None else scale,dtype=torch.float32))
        assert self.center.shape==self.scale.shape==(N_INPUT,) and (self.scale>0).all()
        assert sum(p.numel() for p in self.parameters())==N_PARAMETERS

    def residual(self,x):
        z=(x-self.center)/self.scale
        if self.arm=='B':z=z.clone();z[:,41:43]=0
        return self.last(F.silu(self.second(F.silu(self.first(z))))).reshape(-1,3,6)

    def forward(self,x,raw,enabled=True):
        return raw+self.residual(x) if enabled else raw

def adapted_raw(adapter,h,raw,joint,phase,speed,goal,enabled=True):
    return adapter(features(h,joint,phase,speed,goal),raw,enabled)

def source_nll(raw,target,scale):
    return -bf.original_model.log_density(raw,target)+2*np.log(scale)

def load_adapter(fold,arm,device='cpu'):
    manifest=read(OUT/'adapter_training_manifest.json');assert manifest['status']=='COMPLETE'
    rec=manifest['models'][f'{arm}_fold{int(fold)}'];p=OUT/rec['checkpoint'];assert binding(p)==rec['binding']
    ck=torch.load(p,map_location='cpu',weights_only=False);model=Adapter(ck['normalization']['center'],ck['normalization']['scale'],arm).to(device);model.load_state_dict(ck['adapter']);model.eval().requires_grad_(False)
    return model,rec

def block_features(cache,local):
    """Pure cache-to-feature conversion; all block IDs remain in source order."""
    n=len(local['person']);h=torch.as_tensor(cache['h'].reshape(-1,32),dtype=torch.float32)
    return features(h,np.repeat(local['joint'],6),np.tile(np.arange(6),n),cache['causal_speed'].ravel(),np.repeat(local['local_goal'],6)).reshape(n,6,N_INPUT)
