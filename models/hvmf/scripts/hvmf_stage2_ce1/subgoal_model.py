"""CE1 three-component, exactly truncated continuous-subgoal MDN."""
from ccommon import *
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import log_ndtr,ndtri_exp,logsumexp

ARMS=('A','B');CONTINUOUS=(1,2,3,4,5,14,15,16,17);PARAMETERS=6857


def features(go1_features,joint):
    x=np.asarray(go1_features,np.float32);j=np.asarray(joint,int)
    assert x.shape[:-1]==j.shape and x.shape[-1]==20
    return np.concatenate([x,np.eye(12,dtype=np.float32)[j]],axis=-1)


def dataset():
    d=archive(OUT/'macro_to_local_subgoal_metadata.npz');nv=len(d['person']);n=nv*4
    return {'x':features(d['features'],d['target']).reshape(n,32),'target':d['local_goal'].ravel(),
        'speed':d['features'][:,:,1].ravel(),'joint':d['target'].ravel(),
        'person':np.repeat(d['person'],4),'segment':np.repeat(d['segment'],4),
        'fold':np.repeat(d['fold'],4),'macro_id':np.repeat(d['macro_id'],4),
        'goal_view_id':np.repeat(np.arange(nv),4),'phase':np.tile(np.arange(4),nv),
        'goal_type':np.repeat(d['goal_type'],4),'weight':d['per_decision_macro_weight'].ravel(),
        'local_block_id':d['local_block_id'].ravel(),'decision_id':np.arange(n),
        'lower':np.repeat(d['lower'],4),'upper':np.repeat(d['upper'],4),
        'lower_open':np.repeat(d['lower_open'],4),'upper_open':np.repeat(d['upper_open'],4)}


def weights(data,people):
    w=np.zeros(len(data['target']),float)
    for p in people:
        ix=data['person']==p;macros=len(np.unique(data['macro_id'][ix]));assert macros>0
        w[ix]=data['weight'][ix]/(len(people)*macros)
        assert abs(w[ix].sum()-1/len(people))<1e-12
    assert abs(w.sum()-1)<1e-12
    return w


def normalization(data,people):
    w=weights(data,people);x=data['x'].astype(float);center=np.zeros(32);scale=np.ones(32)
    for k in CONTINUOUS:
        center[k]=np.sum(w*x[:,k]);sd=np.sqrt(np.sum(w*(x[:,k]-center[k])**2));scale[k]=sd if sd>=1e-12 else 1.
    mean=np.sum(w*data['target']);target_scale=max(float(np.sqrt(np.sum(w*(data['target']-mean)**2))),1e-6)
    return {'center':center,'scale':scale,'target_scale':target_scale,'target_weighted_mean_diagnostic_only':mean,
        'fit_people':list(people),'continuous_columns':CONTINUOUS,'A_mask_after_normalization':list(range(15,20)),
        'weighting':'Equal participant, equal macro within participant, original inverse-goal-view-count/4 per decision. Inner-train only.',
        'target_coordinates':'g/target_scale, without subtracting the target mean','target_scale_floor':1e-6}


class Head(nn.Module):
    def __init__(self,norm,arm='B',seed=1701):
        super().__init__();assert arm in ARMS;self.arm=arm;self.target_scale=float(norm['target_scale']);torch.manual_seed(seed)
        self.first=nn.Linear(32,64);self.second=nn.Linear(64,64);self.last=nn.Linear(64,9)
        self.register_buffer('center',torch.as_tensor(norm['center'],dtype=torch.float32));self.register_buffer('scale',torch.as_tensor(norm['scale'],dtype=torch.float32))
        assert sum(p.numel() for p in self.parameters())==PARAMETERS
    def forward(self,x):
        z=(x-self.center)/self.scale
        if self.arm=='A':z=z.clone();z[:,15:20]=0
        return self.last(F.silu(self.second(F.silu(self.first(z))))).reshape(-1,3,3)


def bounds(speed,joint):return center_bounds(speed,joint)


def distribution_parameters(raw):
    r=raw.double().reshape(-1,3,3)
    return F.log_softmax(r[:,:,0],dim=-1),r[:,:,1],.01+F.softplus(r[:,:,2])


def logdiff(big,small):return big+torch.log(-torch.expm1(small-big))


def log_normalizer(mu,sigma,lower,upper,target_scale):
    lo=torch.as_tensor(lower,dtype=torch.float64,device=mu.device).reshape(-1,1)/target_scale
    up=torch.as_tensor(upper,dtype=torch.float64,device=mu.device).reshape(-1,1)/target_scale
    finite=torch.isfinite(up);a=(lo-mu)/sigma;b=(torch.where(finite,up,torch.zeros_like(up))-mu)/sigma
    la=torch.special.log_ndtr(a);sa=torch.special.log_ndtr(-a)
    lb=torch.where(finite,torch.special.log_ndtr(b),torch.zeros_like(b))
    sb=torch.where(finite,torch.special.log_ndtr(-b),torch.full_like(b,-float('inf')))
    out=torch.empty_like(mu);right=a>=0
    out[right]=logdiff(sa[right],sb[right]);out[~right]=logdiff(lb[~right],la[~right])
    return out


def source_logprob(raw,target,speed,joint,target_scale):
    lo,hi,lop,hip,ok=bounds(speed,joint);assert ok.all(),'Impossible original class support cannot be passed to the head density.'
    tg=np.asarray(target,float);assert center_legal(np.asarray(speed),np.asarray(joint),tg).all()
    lp,mu,sigma=distribution_parameters(raw);lz=log_normalizer(mu,sigma,lo,hi,target_scale)
    y=torch.as_tensor(tg,dtype=torch.float64,device=raw.device).reshape(-1,1)/target_scale
    comp=lp-.5*((y-mu)/sigma)**2-torch.log(sigma)-.5*np.log(2*np.pi)-lz
    out=torch.logsumexp(comp,dim=-1)-np.log(target_scale)
    assert torch.isfinite(out).all() and torch.isfinite(lz).all()
    return out


def np_logdiff(big,small):
    with np.errstate(divide='ignore',invalid='ignore'):return big+np.log(-np.expm1(small-big))


def numpy_parameters(raw,speed,joint,target_scale):
    r=np.asarray(raw,float).reshape(-1,3,3);lp=r[:,:,0]-logsumexp(r[:,:,0],axis=-1,keepdims=True);mu=r[:,:,1]
    z=r[:,:,2];sigma=.01+np.where(z>20,z,np.logaddexp(0.,z));lo,hi,lop,hip,ok=bounds(np.asarray(speed),np.asarray(joint));assert ok.all()
    a=(lo[:,None]/target_scale-mu)/sigma;b=(hi[:,None]/target_scale-mu)/sigma
    lz=np.empty_like(mu);right=a>=0
    lz[right]=np_logdiff(log_ndtr(-a[right]),log_ndtr(-b[right]));lz[~right]=np_logdiff(log_ndtr(b[~right]),log_ndtr(a[~right]));assert np.isfinite(lz).all()
    return {'logpi':lp,'mu':mu,'sigma':sigma,'lower':lo,'upper':hi,'lower_open':lop,'upper_open':hip,'a':a,'b':b,'logZ':lz,'target_scale':float(target_scale)}


def numpy_logprob(raw,target,speed,joint,target_scale):
    p=numpy_parameters(raw,speed,joint,target_scale);y=np.asarray(target)[:,None]/target_scale
    return logsumexp(p['logpi']-.5*((y-p['mu'])/p['sigma'])**2-np.log(p['sigma'])-.5*np.log(2*np.pi)-p['logZ'],axis=-1)-np.log(target_scale)


def component_cdf(value,p):
    y=np.asarray(value,float);z=(y[...,None]/p['target_scale']-p['mu'])/p['sigma'];a=p['a'];b=p['b'];a,z,b=np.broadcast_arrays(a,z,b);lz=np.broadcast_to(p['logZ'],z.shape)
    out=np.zeros_like(z);out[z>=b]=1.;inside=(z>a)&(z<b);right=inside&(a>=0);left=inside&~(a>=0)
    out[right]=np.exp(np_logdiff(log_ndtr(-a[right]),log_ndtr(-z[right]))-lz[right]);out[left]=np.exp(np_logdiff(log_ndtr(z[left]),log_ndtr(a[left]))-lz[left])
    assert np.isfinite(out).all() and out.min()>=0 and out.max()<=1+2e-10
    return out


def cdf(value,p):return np.sum(np.exp(p['logpi'])*component_cdf(value,p),axis=-1)


def quantiles(raw,speed,joint,target_scale,levels):
    p=numpy_parameters(raw,speed,joint,target_scale);n=len(p['mu']);levels=np.asarray(levels,float);assert ((levels>0)&(levels<1)).all()
    lo=p['lower'].copy();hi=np.where(np.isfinite(p['upper']),p['upper'],np.maximum(lo+target_scale,np.max((p['mu']+8*p['sigma'])*target_scale,axis=-1)))
    for _ in range(50):
        bad=cdf(hi,p)<levels.max()
        if not bad.any():break
        hi[bad]=lo[bad]+2*(hi[bad]-lo[bad])
    else:raise FloatingPointError('Unable to bracket mixture quantile; no clipping.')
    low=np.repeat(lo[None],len(levels),0);high=np.repeat(hi[None],len(levels),0)
    for _ in range(52):
        mid=(low+high)/2;below=cdf(mid,p)<levels[:,None];low=np.where(below,mid,low);high=np.where(below,high,mid)
    answer=((low+high)/2).T;assert np.isfinite(answer).all();return answer


def sample_numpy(raw,speed,joint,target_scale,u_mix,u_trunc):
    p=numpy_parameters(raw,speed,joint,target_scale);u=np.asarray(u_mix,float);q=np.asarray(u_trunc,float)
    assert ((u>=0)&(u<1)).all() and ((q>0)&(q<1)).all(),'Inverse-CDF uniforms must lie strictly inside (0,1); no redraw.'
    pi=np.exp(p['logpi']);k=(u[:,None]>np.cumsum(pi,axis=-1)).sum(-1);assert (k<3).all();ii=np.arange(len(k));a=p['a'][ii,k];b=p['b'][ii,k];z=np.empty(len(k));right=a>=0
    logsf=np.logaddexp(np.log1p(-q[right])+log_ndtr(-a[right]),np.log(q[right])+log_ndtr(-b[right]));z[right]=-ndtri_exp(logsf)
    logf=np.logaddexp(np.log1p(-q[~right])+log_ndtr(a[~right]),np.log(q[~right])+log_ndtr(b[~right]));z[~right]=ndtri_exp(logf)
    value=(p['mu'][ii,k]+p['sigma'][ii,k]*z)*target_scale
    assert center_legal(np.asarray(speed),np.asarray(joint),value).all(),'Inverse-CDF result failed original support; no clamp or redraw.'
    return value,{'component':k,'lower':p['lower'],'upper':p['upper'],'lower_open':p['lower_open'],'upper_open':p['upper_open'],'component_logZ':p['logZ'],'uniform_component':u,'uniform_truncated':q}


def load_head(fold,arm,device='cpu'):
    m=read(OUT/'subgoal_training_manifest.json');assert m['status']=='COMPLETE';r=m['models'][f'{arm}_fold{int(fold)}'];p=OUT/r['checkpoint'];assert binding(p)==r['binding']
    ck=torch.load(p,map_location='cpu',weights_only=False);head=Head(ck['normalization'],arm).to(device);head.load_state_dict(ck['head']);head.eval().requires_grad_(False);return head,r
