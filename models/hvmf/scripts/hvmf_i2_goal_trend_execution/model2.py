"""Matched1906-parameter goal/trend adapters with exact I1 shared initial columns."""
from common2 import *
import torch
from torch import nn
from torch.nn import functional as F
import imodel as i1model
class Adapter(nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed);self.first=nn.Linear(40,32);self.last=nn.Linear(32,18);prior=i1model.Adapter(seed)
        assert bf.tensor_hash(prior.state_dict())==read(I1/'initialization_manifest.json')[str(seed)]['hash']
        with torch.no_grad():self.first.weight[:,:37].copy_(prior.first.weight);self.first.bias.copy_(prior.first.bias);nn.init.zeros_(self.last.weight);nn.init.zeros_(self.last.bias)
        assert sum(p.numel() for p in self.parameters())==1906
    def forward(self,h,raw,g,phase,trend,enabled=True):
        one=F.one_hot(trend,3).to(h.dtype) if enabled else h.new_zeros((len(h),3));u=torch.cat([h,F.one_hot(g,4).to(h.dtype),phase[:,None].to(h.dtype),one],-1);return raw+self.last(F.silu(self.first(u))).reshape(-1,3,6)
def loss(net,d,ids,scale,enabled):
    idx=d['block_local_histories'][ids];n=len(ids);h=d['h'][idx].reshape(-1,32);raw=d['raw'][idx].reshape(-1,3,6);g=d['goal'][ids,None].expand(n,6).reshape(-1);t=d['condition'][ids,None].expand(n,6).reshape(-1);phase=torch.arange(6,device=h.device,dtype=h.dtype).repeat(n)/5;r=net(h,raw,g,phase,t,enabled)
    return (-bf.original_model.log_density(r,d['target'][ids].reshape(-1,2)).reshape(n,6)+2*np.log(scale)).mean(1)
def load_base(fold,seed,device):return bf.backbone(fold,seed,'outer',device)
