"""Conditional joint six-increment GMM; exact12D likelihood and one component/block."""
from m2common import *
import torch
from torch import nn
from torch.nn import functional as F
D=12;K=3;WIDTH=100

def features(m,h,history,scale,joint,g,pos,lo,hi,lop,hip,w,mode):
 n=len(h);mode=np.broadcast_to(mode,(n,)).astype(np.int64);v,gap,count=m.causal_interval(history,lo,hi,lop,hip)
 x=m.features(h,joint,0,v,g,pos,np.zeros((n,2)),lo,hi,lop,hip,w,count,signed_distance=gap).clone()
 mask=torch.as_tensor(mode,device=h.device)
 x[mask==0,41:43]=0
 x[(mask==0)|(mask==1),44:48]=0
 x[(mask==0)|(mask==2),48:56]=0
 hist=torch.as_tensor(np.asarray(history)/scale,dtype=h.dtype,device=h.device).reshape(n,40)
 return torch.cat([x,hist,F.one_hot(mask,4).to(h.dtype)],1)

class JointGMM(nn.Module):
 def __init__(self,center,scale,arm='FULL_FIT',seed=2901):
  super().__init__();self.arm=arm;torch.manual_seed(seed)
  self.net=nn.Sequential(nn.Linear(WIDTH,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,K*(1+D+D*(D+1)//2)))
  self.register_buffer('center',torch.as_tensor(center,dtype=torch.float32));self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
  row,col=torch.tril_indices(D,D);self.register_buffer('row',row);self.register_buffer('col',col)
  mask=torch.ones(len(row)) if arm!='DIAG_FIT' else (row//2==col//2).float();self.register_buffer('covariance_mask',mask)
  last=self.net[-1];nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
  with torch.no_grad():
   for k in range(K):
    start=k*91;nn.init.normal_(last.weight[start:start+13],std=.01)
    for j,(r,c) in enumerate(zip(row.tolist(),col.tolist())):
     if r==c:last.bias[start+13+j]=float(np.log(np.expm1(.5-.01)))
 def forward(self,x):
  raw=self.net((x-self.center)/self.scale).reshape(-1,K,91)
  lp=F.log_softmax(raw[...,0],-1);mu=raw[...,1:13]
  v=raw[...,13:]*self.covariance_mask;diag=self.row==self.col
  v=v.clone();v[...,diag]=.01+F.softplus(v[...,diag]);L=raw.new_zeros(len(x),K,D,D);L[...,self.row,self.col]=v
  return lp,mu,L

def nll(model,x,y):
 if isinstance(model,ConditionalFlow):return model.nll(x,y)
 lp,mu,L=model(x);res=torch.linalg.solve_triangular(L,(y[:,None]-mu)[...,None],upper=False).squeeze(-1)
 terms=lp-.5*D*np.log(2*np.pi)-torch.log(torch.diagonal(L,dim1=-2,dim2=-1)).sum(-1)-.5*res.square().sum(-1)
 return -torch.logsumexp(terms,-1)

@torch.inference_mode()
def draw(model,x,source_scale,uniform,normal):
 if isinstance(model,ConditionalFlow):
  eps=torch.as_tensor(normal.reshape(len(x),D),dtype=x.dtype,device=x.device)
  y,ld,states=model.forward_sample(x,eps,trace=True);value=y.detach().cpu().numpy().astype(np.float64)
  assert np.isfinite(value).all(),'Nonfinite flow sample: no retry or correction'
  return value.reshape(-1,6,2)*source_scale,dict(uniform=uniform,normal=normal.reshape(-1,D),features=x.detach().cpu().numpy(),normalized_draw=value,flow_logdet=ld.cpu().numpy(),flow_states=states.cpu().numpy())
 lp,mu,L=[v.detach().cpu().numpy() for v in model(x)]
 prob=np.exp(lp.astype(np.float64));prob/=prob.sum(1,keepdims=True)
 component=np.minimum((uniform[:,None]>prob.cumsum(1)).sum(1),K-1);i=np.arange(len(x))
 y=mu[i,component].astype(np.float64)+np.einsum('nij,nj->ni',L[i,component].astype(np.float64),normal.reshape(len(x),D))
 assert np.isfinite(y).all() and np.isfinite(L).all(),'Nonfinite joint sample: no retry or correction'
 return y.reshape(-1,6,2)*source_scale,dict(logpi=lp,mu=mu,cholesky=L,component=component,uniform=uniform,normal=normal.reshape(-1,D),features=x.detach().cpu().numpy(),normalized_draw=y)

def load(fold,arm,seed,device='cuda'):
 rec=read(OUT/'training_manifest.json')['models'][f'{arm}_fold{fold}_seed{seed}'];path=OUT/rec['checkpoint'];assert binding(path)==rec['binding']
 ck=torch.load(path,map_location='cpu',weights_only=False);norm=ck['normalization'];model=make(norm,arm,seed).to(device)
 model.load_state_dict(ck['selected_state']);model.eval().requires_grad_(False);return model

class ConditionalFlow(nn.Module):
 """Four fixed alternating affine couplings. Forward maps standard normal to Y."""
 def __init__(self,center,scale,seed=2901):
  super().__init__();torch.manual_seed(seed)
  self.register_buffer('center',torch.as_tensor(center,dtype=torch.float32));self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
  self.context=nn.Sequential(nn.Linear(WIDTH,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh())
  self.layers=nn.ModuleList([nn.Sequential(nn.Linear(134,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,12)) for _ in range(4)])
  for layer in self.layers:nn.init.zeros_(layer[-1].weight);nn.init.zeros_(layer[-1].bias)
  self.register_buffer('evens',torch.arange(0,D,2));self.register_buffer('odds',torch.arange(1,D,2))
 def encode(self,x):return self.context((x-self.center)/self.scale)
 def indexes(self,j):return (self.evens,self.odds) if j%2==0 else (self.odds,self.evens)
 def params(self,j,h,ya):
  v=self.layers[j](torch.cat([h,ya],1));return .5*torch.tanh(v[:,:6]),v[:,6:]
 def forward_sample(self,x,z,trace=False):
  h=self.encode(x);y=z;ld=z.new_zeros(len(z));states=[z]
  for j in range(4):
   a,b=self.indexes(j);s,t=self.params(j,h,y[:,a]);v=y.clone();v[:,b]=y[:,b]*torch.exp(s)+t;y=v;ld=ld+s.sum(1);states.append(y)
  return (y,ld,torch.stack(states,1)) if trace else (y,ld)
 def inverse(self,x,y):
  h=self.encode(x);z=y;ld=y.new_zeros(len(y))
  for j in reversed(range(4)):
   a,b=self.indexes(j);s,t=self.params(j,h,z[:,a]);v=z.clone();v[:,b]=(z[:,b]-t)*torch.exp(-s);z=v;ld=ld-s.sum(1)
  return z,ld
 def nll(self,x,y):
  z,ld=self.inverse(x,y);return .5*z.square().sum(1)+.5*D*np.log(2*np.pi)-ld

def make(norm,arm,seed):return ConditionalFlow(norm['center'],norm['scale'],seed) if arm=='FLOW_FIT' else JointGMM(norm['center'],norm['scale'],arm,seed)
