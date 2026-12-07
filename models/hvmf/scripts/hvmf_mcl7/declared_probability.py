"""Draft MCL7 human-reference Gaussian algebra. No fitting, draws or I/O.

The extended/pool/conditioned GMM is a declared surrogate. Subsequent DENSE
feedback and nonlinear sampling have their own actual sequential law.
"""
import torch,math

def finite(params):
 for value in params:
  if not bool(torch.isfinite(value).all()):raise FloatingPointError('Nonfinite Gaussian law; no jitter or retry')
 if not bool((torch.diagonal(params[2],dim1=-2,dim2=-1)>0).all()):raise FloatingPointError('Nonpositive Cholesky diagonal')
 return params

def ar_joint(history,horizon,beta,variance):
 """history is normalized displacement [N,>=2,2]; variance normalized/axis."""
 n=len(history);h=history.double();b=h.new_tensor(beta);v=h.new_tensor(variance)
 assert horizon>=2 and v>0 and b.shape==(2,)
 means=[];previous=h[:,-1];older=h[:,-2]
 impulse=h.new_zeros(horizon,horizon)
 for t in range(horizon):
  current=b[0]*previous+b[1]*older;means.append(current);older,previous=previous,current
  if t:impulse[t]+=b[0]*impulse[t-1]
  if t>1:impulse[t]+=b[1]*impulse[t-2]
  impulse[t,t]=1.
 chol=torch.kron(impulse.contiguous(),torch.eye(2,device=h.device,dtype=h.dtype))*torch.sqrt(v)
 return torch.stack(means,1).reshape(n,2*horizon),chol.expand(n,-1,-1)

def component_pool(packet,ar_mean,ar_chol,weight):
 """q ∝ sum_k pi_k N_k^(1-lambda) N_AR^lambda, including product masses."""
 if weight==0:return packet,packet[0].new_zeros(packet[0].shape)
 assert 0<weight<1
 lp,m0,l0=[x.double() for x in packet];m1=ar_mean[:,None];l1=ar_chol[:,None]
 p0=torch.cholesky_inverse(l0);p1=torch.cholesky_inverse(l1)
 precision=(1-weight)*p0+weight*p1;pc=torch.linalg.cholesky(precision)
 covariance=torch.cholesky_inverse(pc);chol=torch.linalg.cholesky(covariance)
 h=(1-weight)*(p0@m0[...,None])+weight*(p1@m1[...,None]);mean=torch.cholesky_solve(h,pc).squeeze(-1)
 delta0=m0-mean;delta1=m1-mean
 energy=(1-weight)*(delta0[...,None,:]@p0@delta0[...,None]).squeeze(-1).squeeze(-1)+weight*(delta1[...,None,:]@p1@delta1[...,None]).squeeze(-1).squeeze(-1)
 ld=lambda c:2*torch.log(torch.diagonal(c,dim1=-2,dim2=-1)).sum(-1)
 log_z=-.5*((1-weight)*ld(l0)+weight*ld(l1)-ld(chol)+energy)
 logits=lp+log_z;logits=logits-torch.logsumexp(logits,-1,keepdim=True)
 return finite((logits,mean,chol)),log_z

def extend(packet,horizon,beta,variance):
 """Affine AR2 suffix; original6 marginal and its cross-covariance retained."""
 lp,mu,L=packet;n,k,d=mu.shape;assert d==12 and 6<=horizon<=24
 if horizon==6:return packet
 b=mu.new_tensor(beta);a=mu.new_zeros(2*horizon,12);a[:12]=torch.eye(12,device=mu.device,dtype=mu.dtype)
 innov=mu.new_zeros(2*horizon,2*(horizon-6));eye=torch.eye(2,device=mu.device,dtype=mu.dtype)
 for t in range(6,horizon):
  a[2*t:2*t+2]=b[0]*a[2*(t-1):2*t]+b[1]*a[2*(t-2):2*(t-1)]
  innov[2*t:2*t+2]=b[0]*innov[2*(t-1):2*t]+b[1]*innov[2*(t-2):2*(t-1)]
  innov[2*t:2*t+2,2*(t-6):2*(t-5)]=eye*math.sqrt(float(variance))
 mean=(a@mu[...,None]).squeeze(-1)
 factor=torch.cat([a@L,innov.expand(n,k,-1,-1)],-1)
 return finite((lp,mean,factor))

def first_six(packet):return finite((packet[0],packet[1][...,:12],packet[2][...,:12,:12]))

def planned_packet(packet,history,beta,variance,weight,horizon,position,lo,hi,window,position_active,velocity_active,position_sigma,source_scale,potential):
 """Two fixed chord-norm linearizations; each pass restarts the same prior.

All inputs are current request/actual history. position is current displacement
remaining, never a future request. The final6 marginal is used by the executor.
"""
 lp,mu,chol=packet;n,k,_=mu.shape;device=mu.device;dtype=mu.dtype
 h=torch.as_tensor(history,device=device,dtype=dtype)/source_scale
 ar_mean,ar_L=ar_joint(h,6,beta,variance/source_scale**2)
 pooled,log_z=component_pool(packet,ar_mean,ar_L,weight)
 extended=extend(pooled,horizon,beta,variance/source_scale**2)
 op=mu.new_zeros(n,k,2+3,2*horizon)
 op[:,:,0,0::2]=1.;op[:,:,1,1::2]=1.
 target=mu.new_zeros(n,k,5);target[:,:,:2]=torch.as_tensor(position,device=device,dtype=dtype)[:,None]/source_scale
 broadcast=lambda value,dt=dtype:torch.broadcast_to(torch.as_tensor(value,device=device,dtype=dt),(n,))
 sigma=mu.new_ones(n,k,5);sigma[:,:,:2]=broadcast(position_sigma)[:,None,None]/source_scale
 low=broadcast(lo);high=broadcast(hi)
 assert bool((torch.isfinite(low)&torch.isfinite(high)&(high>low)).all())
 target[:,:,2:]=(.3*(low+high)/(2*source_scale))[:,None,None]
 sigma[:,:,2:]=(.3*(high-low)/(6*source_scale))[:,None,None]
 act=torch.zeros(n,k,5,device=device,dtype=torch.bool)
 act[:,:,:2]=broadcast(position_active,torch.bool)[:,None,None]
 requested=torch.arange(3,device=device)[None,:]>=(3-broadcast(window,torch.int64)[:,None])
 vmask=broadcast(velocity_active,torch.bool)[:,None,None]&requested[:,None,:]
 # Start from position conditioning; no velocity surrogate has yet been applied.
 current=potential(extended,op,target,sigma,act)
 anchors=[];directions=[];nonzero_masks=[]
 for iteration in range(2):
  mean=current[1].reshape(n,k,horizon,2);anchors.append(mean)
  chord=torch.stack([mean[:,:,t-2:t+1].sum(-2) for t in range(horizon-3,horizon)],-2)
  length=torch.linalg.vector_norm(chord,dim=-1);nonzero=length>0
  unit=chord/torch.where(nonzero,length,torch.ones_like(length))[...,None]
  op[:,:,2:]=0.
  for j,t in enumerate(range(horizon-3,horizon)):
   for s in range(t-2,t+1):op[:,:,2+j,2*s:2*s+2]=unit[:,:,j]
  act[:,:,2:]=vmask&nonzero
  current=potential(extended,op,target,sigma,act)
  directions.append(unit);nonzero_masks.append(nonzero)
 detail=dict(pool_log_mass=log_z,ar_mean=ar_mean,ar_cholesky=ar_L,
  linearization_mean=torch.stack(anchors,1),linearization_direction=torch.stack(directions,1),linearization_nonzero=torch.stack(nonzero_masks,1),
  factor_target=target,factor_sigma=sigma,factor_active=act,horizon=horizon)
 return first_six(current),detail
