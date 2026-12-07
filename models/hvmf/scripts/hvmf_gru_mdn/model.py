"""Exactly 20 world X/Z increments, reset-state GRU and correlated bivariate MDN."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import CONFIG,keyseed

class HistoryGRUMDN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(2,32,num_layers=1,batch_first=True,dropout=0)
        self.head=nn.Linear(32,18)
    def forward(self,history):
        if history.ndim!=3 or tuple(history.shape[1:])!=(20,2):raise ValueError('requires [B,20,2] increments only')
        h0=history.new_zeros(1,history.shape[0],32)
        encoded,_=self.gru(history,h0)
        raw=self.head(encoded[:,-1]).reshape(-1,3,6)
        return raw

def parameters(raw):
    logpi=F.log_softmax(raw[...,0],dim=-1)
    mu=raw[...,1:3]
    sigma=.01+F.softplus(raw[...,3:5])
    rho=.995*torch.tanh(raw[...,5])
    return logpi,mu,sigma,rho

def log_density(raw,target):
    logpi,mu,sigma,rho=parameters(raw)
    z=(target[...,None,:]-mu)/sigma
    # Triangular solve for L=[[sx,0],[rho*sz,sz*sqrt(1-rho^2)]].
    root=torch.sqrt((1-rho)*(1+rho))
    e0=z[...,0];e1=(z[...,1]-rho*e0)/root
    comp=-np.log(2*np.pi)-torch.log(sigma).sum(-1)-torch.log(root)-.5*(e0.square()+e1.square())
    return torch.logsumexp(logpi+comp,dim=-1)

def sample_numpy(raw,uniform,normal,mean_only=False):
    logpi,mu,sigma,rho=[x.detach().cpu().numpy().astype(np.float64) for x in parameters(raw)]
    pi=np.exp(logpi);pi=pi/pi.sum(-1,keepdims=True)
    if mean_only:return (pi[...,None]*mu).sum(-2),np.full(len(pi),-1)
    k=np.minimum((uniform[:,None]>np.cumsum(pi,axis=-1)).sum(-1),2)
    rows=np.arange(len(k));m=mu[rows,k];s=sigma[rows,k];r=rho[rows,k]
    d=np.stack((s[:,0]*normal[:,0],s[:,1]*(r*normal[:,0]+np.sqrt((1-r)*(1+r))*normal[:,1])),axis=-1)+m
    return d,k

@torch.inference_mode()
def rollout(net,scale,history,steps,query_ids,seed,members=16,mean_only=False,return_trace=False):
    """No truth/metadata features. Each (seed,query,member) owns a PCG64 stream.

    Step-by-step draw order guarantees horizon-prefix and query-order independence.
    Hidden state is recreated by forward at every step, including first prediction.
    """
    history=np.asarray(history,dtype=np.float64)
    n=len(history);assert history.shape==(n,21,2) and len(query_ids)==n
    assert np.isfinite(scale) and scale>0 and np.isfinite(history).all()
    assert len(set(query_ids))==n, 'query stream identifiers must be unique'
    if mean_only:members=1
    h=np.repeat(np.diff(history,axis=1)[:,None],members,axis=1).reshape(n*members,20,2).copy()
    p=np.repeat(history[:,-1,None],members,axis=1).reshape(-1,2).copy()
    rng=[np.random.Generator(np.random.PCG64(keyseed(f'{seed}/{q}/member/{j}'))) for q in query_ids for j in range(members)]
    paths=[];raws=[];components=[];trace=[]
    device=next(net.parameters()).device
    for t in range(steps):
        if return_trace:trace.append(h.copy())
        raw=net(torch.as_tensor(h/scale,dtype=torch.float32,device=device))
        if mean_only:u=np.zeros(n*members);z=np.zeros((n*members,2))
        else:
            draws=[(r.random(),r.standard_normal(2)) for r in rng]
            u=np.asarray([d[0] for d in draws]);z=np.stack([d[1] for d in draws])
        d,k=sample_numpy(raw,u,z,mean_only);d=d*scale
        if not np.isfinite(d).all():raise FloatingPointError(f'nonfinite rollout step {t}; no replacement')
        p=p+d;h=np.concatenate((h[:,1:],d[:,None]),axis=1)
        if not np.isfinite(p).all():raise FloatingPointError(f'nonfinite integrated position step {t}; no replacement')
        paths.append(p.copy());raws.append(raw.cpu().numpy());components.append(k)
    result={'paths':np.stack(paths,axis=1).reshape(n,members,steps,2),
            'raw':np.stack(raws,axis=1).reshape(n,members,steps,3,6),
            'components':np.stack(components,axis=1).reshape(n,members,steps)}
    if return_trace:result['consumed_history']=np.stack(trace,axis=1).reshape(n,members,steps,20,2)
    return result
