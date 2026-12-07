"""Two condition representations, one matched execution-only architecture."""
from icommon import *
import torch
from torch import nn
from torch.nn import functional as F

class Adapter(nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed);self.first=nn.Linear(37,32);self.last=nn.Linear(32,18);nn.init.zeros_(self.last.weight);nn.init.zeros_(self.last.bias)
        assert sum(p.numel() for p in self.parameters())==1810
    def forward(self,h,raw,condition,phase):
        u=torch.cat([h,F.one_hot(condition,4).to(h.dtype),phase[:,None].to(h.dtype)],dim=-1)
        return raw+self.last(F.silu(self.first(u))).reshape(-1,3,6)
    def neutral(self,h,raw):return raw

def losses(net,d,ids,scale):
    ii=d['block_local_histories'][ids];n=len(ids);h=d['h'][ii].reshape(-1,32);raw=d['raw'][ii].reshape(-1,3,6);c=d['condition'][ids,None].expand(n,6).reshape(-1);phase=torch.arange(6,device=h.device,dtype=h.dtype).repeat(n)/5
    pred=net(h,raw,c,phase)
    return (-bf.original_model.log_density(pred,d['target'][ids].reshape(-1,2)).reshape(n,6)+2*np.log(scale)).mean(1)

def load_base(fold,seed,role,device):return bf.backbone(fold,seed,role,device)
def load_legacy(fold,seed,device):
    from bf_model import Heads
    j=read(OUT/'frozen_candidate_manifest.json')['checkpoints'][f'fold{fold}_seed{seed}'];assert binding(ROOT/j['checkpoint'])==j['binding'];ck=torch.load(ROOT/j['checkpoint'],map_location='cpu',weights_only=False);m=Heads(seed).to(device);m.load_state_dict(ck['heads']);m.eval().requires_grad_(False);return m
