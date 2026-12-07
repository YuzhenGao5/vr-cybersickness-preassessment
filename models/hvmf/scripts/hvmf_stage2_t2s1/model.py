"""CE1-initialized 48-input residual; four new spatial connections start at zero."""
from scommon import *
import torch
from torch import nn
from torch.nn import functional as F
parent=module('T2S1_readonly_CE1_model',ROOT/'scripts/hvmf_stage2_ce1/model.py')
N_INPUT=48; N_PARAMETERS=8466
FEATURE_NAMES=parent.FEATURE_NAMES+('local_target_dx','local_target_dz','local_remaining_dx','local_remaining_dz')
load_frozen=parent.load_frozen; encode_gt=parent.encode_gt; causal_speed=parent.causal_speed; source_nll=parent.source_nll; hashes=parent.hashes
def features(h,joint,phase,speed,goal,position,accumulated):
    x=parent.features(h,joint,phase,speed,goal)
    p=torch.as_tensor(position,dtype=x.dtype,device=x.device).reshape(-1,2)
    a=torch.as_tensor(accumulated,dtype=x.dtype,device=x.device).reshape(-1,2)
    return torch.cat([x,p,p-a],-1)
class Adapter(nn.Module):
    def __init__(self,norm,arm='C',parent_state=None):
        super().__init__();assert arm in ['B','C'];self.arm=arm
        torch.manual_seed(1701);self.first=nn.Linear(48,64);self.second=nn.Linear(64,64);self.last=nn.Linear(64,18)
        self.register_buffer('center',torch.as_tensor(norm['center'],dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(norm['scale'],dtype=torch.float32))
        if parent_state is not None:
            with torch.no_grad():
                self.first.weight.zero_();self.first.weight[:,:44].copy_(parent_state['first.weight'])
                for name in ['first.bias','second.weight','second.bias','last.weight','last.bias']:
                    layer,field=name.split('.');getattr(getattr(self,layer),field).copy_(parent_state[name])
        assert sum(p.numel() for p in self.parameters())==N_PARAMETERS
    def forward(self,x,raw):
        z=(x-self.center)/self.scale
        if self.arm=='B':z=z.clone();z[:,44:]=0
        return raw+self.last(F.silu(self.second(F.silu(self.first(z))))).reshape(-1,3,6)
def initialize(fold,arm,device='cpu'):
    old,record=parent.load_adapter(fold,'C','cpu')
    spatial=read(OUT/'normalization_spatial.json')['folds'][str(fold)]
    norm={'center':np.r_[old.center.numpy(),spatial['center']], 'scale':np.r_[old.scale.numpy(),spatial['scale']]}
    return Adapter(norm,arm,old.state_dict()).to(device),norm,record
def load_adapter(fold,arm,device='cpu'):
    r=read(OUT/'adapter_training_manifest.json')['models'][f'{arm}_fold{fold}'];assert binding(OUT/r['checkpoint'])==r['binding']
    ck=torch.load(OUT/r['checkpoint'],map_location='cpu',weights_only=False)
    m=Adapter(ck['normalization'],arm).to(device);m.load_state_dict(ck['adapter']);m.eval().requires_grad_(False);return m,r
def block_features(cache,local,targets):
    n=len(local['person']);h=torch.as_tensor(cache['h'].reshape(-1,32),dtype=torch.float32)
    a=np.concatenate([np.zeros((n,1,2)),np.cumsum(local['human'],1)[:,:-1]],1)
    return features(h,np.repeat(local['joint'],6),np.tile(np.arange(6),n),cache['causal_speed'].ravel(),np.repeat(local['local_goal'],6),np.repeat(targets,6,axis=0),a.reshape(-1,2)).reshape(n,6,48)
