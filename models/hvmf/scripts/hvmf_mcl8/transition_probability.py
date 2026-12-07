"""Finite-noise executed-boundary jerk factor for the predefined fallback.

Established linear Gaussian conditioning; zero-jerk preference and empirical
radial99 scale are engineering hypotheses, not a human stochastic law proof.
"""
from m8common import *
import torch
gp=module('MCL8_sealed_gaussian_algebra',M7CODE/'declared_probability.py')

def derivative_operator(history,horizon,scale,components):
    h=history.double()/scale;n=len(h);dim=2*horizon
    single=h.new_zeros(dim,dim);eye=torch.eye(2,dtype=h.dtype,device=h.device)
    for t in range(horizon):
        single[2*t:2*t+2,2*t:2*t+2]=eye
        if t>=1:single[2*t:2*t+2,2*t-2:2*t]=-2*eye
        if t>=2:single[2*t:2*t+2,2*t-4:2*t-2]=eye
    target=h.new_zeros(n,components,dim)
    target[:,:,:2]=(2*h[:,-1]-h[:,-2])[:,None]
    target[:,:,2:4]=-h[:,-1,None]
    return single.expand(n,components,-1,-1),target

def condition_derivative(packet,history,horizon,scale,sigma_native,potential):
    assert sigma_native>0 and scale>0
    op,target=derivative_operator(history,horizon,scale,packet[1].shape[1])
    sigma=target.new_full(target.shape,sigma_native/scale)
    active=torch.ones_like(target,dtype=torch.bool)
    return potential(packet,op,target,sigma,active)

def planned_packet(packet,history,beta,variance,ctx,position_sigma,scale,sigma_native,potential):
    h=torch.as_tensor(history,device=packet[1].device,dtype=torch.float64)
    smoothed=None
    def augmented(extended,op,target,sigma,active):
        nonlocal smoothed
        if smoothed is None:smoothed=condition_derivative(extended,h,ctx['horizon'],scale,sigma_native,potential)
        return potential(smoothed,op,target,sigma,active)
    result,detail=gp.planned_packet(packet,history,beta,variance,0.,ctx['horizon'],ctx['position'],ctx['lo'],ctx['hi'],ctx['window'],ctx['position_active'],ctx['velocity_active'],position_sigma,scale,augmented)
    asarray=lambda v:v.detach().cpu().numpy() if isinstance(v,torch.Tensor) else np.asarray(v)
    anchors=asarray(detail.pop('linearization_mean'));n=len(history);padded=np.zeros((n,2,3,24,2));padded[:,:,:,:ctx['horizon']]=anchors
    detail={k:asarray(v) for k,v in detail.items() if k!='horizon'}
    detail.update(linearization_mean=padded,horizon=np.full(n,ctx['horizon']),position=ctx['position'],lower=ctx['lo'],upper=ctx['hi'],window=ctx['window'],position_active=ctx['position_active'],velocity_active=ctx['velocity_active'],position_sigma=position_sigma,pool_weight=np.zeros(n),beta=np.broadcast_to(beta,(n,2)).copy(),innovation_variance=np.full(n,variance),derivative_sigma_native=np.full(n,sigma_native))
    return result,{'planner_'+k:v for k,v in detail.items()}
