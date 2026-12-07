"""Exact conditional affine density adaptation; no sampled-path postprocessing."""
from mcommon import *
import torch
from torch import nn

class Continuity(nn.Module):
 def __init__(self,dynamic):
  super().__init__();self.dynamic=bool(dynamic);torch.manual_seed(1701)
  if dynamic:
   self.net=nn.Sequential(nn.Linear(44,32),nn.Tanh(),nn.Linear(32,3))
   nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
  else:self.calibration=nn.Parameter(torch.zeros(3))
 def forward(self,x):
  r=self.net(x) if self.dynamic else self.calibration.expand(len(x),3)
  return .5*torch.tanh(r[:,0]),r[:,1:]

def inputs(history,raw,scale,decoder):
 p,mu,sigma,rho=decoder.parameters(raw);p=p.exp()
 mean=(p[...,None]*mu).sum(1)
 # Sum of within- and between-component marginal variance. Always positive.
 var=(p[...,None]*(sigma.square()+(mu-mean[:,None]).square())).sum(1)
 h=torch.as_tensor(np.asarray(history)/scale,dtype=raw.dtype,device=raw.device).reshape(len(raw),40)
 return torch.cat([h,mean,torch.sqrt(var)],1)

def nll(model,x,raw,target,decoder):
 a,b=model(x);return -decoder.log_density(raw,(target-b)*torch.exp(-a[:,None]))+2*a

def sample(model,history,raw,scale,u,z,decoder):
 x=inputs(history,raw,scale,decoder);a,b=model(x)
 lp,mu,sd,rho=decoder.parameters(raw)
 # Define the adapted mixture BEFORE drawing; this is the trained conditional density.
 amu=torch.exp(a[:,None,None])*mu+b[:,None,:];asd=torch.exp(a[:,None,None])*sd
 lp,amu,asd,rho=[v.detach().cpu().numpy().astype(np.float64) for v in [lp,amu,asd,rho]]
 p=np.exp(lp);p/=p.sum(1,keepdims=True);k=np.minimum((u[:,None]>p.cumsum(1)).sum(1),2);rows=np.arange(len(k))
 mm,ss,rr=amu[rows,k],asd[rows,k],rho[rows,k]
 y=mm+np.stack([ss[:,0]*z[:,0],ss[:,1]*(rr*z[:,0]+np.sqrt((1-rr)*(1+rr))*z[:,1])],1)
 return y*scale,k,dict(logpi=lp,mu=amu,sigma=asd,rho=rho,affine_logscale=a.detach().cpu().numpy(),affine_shift=b.detach().cpu().numpy(),continuity_features=x.detach().cpu().numpy())

def load(fold,arm,device):
 rec=read(OUT/'training_manifest.json')['models'][f'{arm}_fold{fold}'];p=OUT/rec['checkpoint'];assert binding(p)==rec['binding']
 ck=torch.load(p,map_location='cpu',weights_only=False);model=Continuity('DYNAMIC' in arm).to(device)
 model.load_state_dict(ck['state']);return model.eval().requires_grad_(False)
