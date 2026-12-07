"""Continuous finite-volume annular law mixed with a frozen 2D GMM.

This is an explicitly normalized surrogate, NOT exact GMM conditioning.
Only supplied u[N], z[N,2] are used; no internal RNG or accept/reject loop.
All parameters/geometry are native source coordinates after `source_scale`.
The optional disk is a constraint on THIS increment, not a global position.
Empty disk/annulus intersections explicitly fall back to annulus-only.
No motion projection, smoothing, clipping or stochastic member selection.

Production API: prepare(...), sample_prepared(...), log_prob_prepared(...),
and sample(params, source_scale, prev2, lo, hi, u, z, **options).
`prev2` is the SUM of the two actual preceding native increments.
`lo`, `hi` are source speed bounds; required annulus radii are .3*lo/hi.
Inactive rows preserve the inherited NumPy GMM sampling arithmetic.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
import torch


@dataclass(frozen=True)
class Config:
    epsilon: float = .01
    angle_bins: int = 64
    area_bins: int = 32
    adaptive_angle: bool = True
    adaptive_area: bool = True
    # Nine deterministic component-specific cuts; never outcome-adapted.
    sigma_offsets: tuple = (-5., -3., -2., -1., 0., 1., 2., 3., 5.)

    def validate(self):
        if not 0. < self.epsilon < 1.:
            raise ValueError('Require a declared positive full-support mixture epsilon below one')
        if self.angle_bins < 4 or self.area_bins < 2:
            raise ValueError('Invalid finite-volume resolution')
        if not all(math.isfinite(float(x)) for x in self.sigma_offsets):
            raise ValueError('Nonfinite deterministic refinement cuts')


def _tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float64, device=device)


def _broadcast(x, n, device, width=None):
    shape=(n,) if width is None else (n,width)
    return torch.broadcast_to(_tensor(x,device),shape)


def _finite(x, label):
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError('Nonfinite '+label+'; no repair or retry')


def _native(params, source_scale):
    lp,mu,L=params
    device=mu.device
    lp,mu,L=[_tensor(x,device) for x in (lp,mu,L)]
    n,k=lp.shape
    if mu.shape!=(n,k,2) or L.shape!=(n,k,2,2):
        raise ValueError('Expected logpi[N,K], mean[N,K,2], cholesky[N,K,2,2]')
    for x,name in [(lp,'log mixture weights'),(mu,'means'),(L,'Cholesky')]:_finite(x,name)
    if not bool((L[...,0,1]==0).all() & (L[...,0,0]>0).all() & (L[...,1,1]>0).all()):
        raise ValueError('Invalid lower-triangular positive conditional Cholesky')
    scale=_broadcast(source_scale,n,device)
    _finite(scale,'source scale')
    if not bool((scale>0).all()):raise ValueError('Nonpositive source scale')
    # Explicit normalization agrees with the categorical law, up to rounding.
    normalized_lp=lp-torch.logsumexp(lp,-1,keepdim=True)
    native=(normalized_lp,mu*scale[:,None,None],L*scale[:,None,None,None])
    return (lp,mu,L),native,scale


def _log_gmm(native, value):
    """value[N,...,2] -> density[N,...], vectorized over every grid cell."""
    lp,mu,L=native
    extra=value.ndim-2
    shape=(len(mu),)+(1,)*extra+(mu.shape[1],)
    dx=value[...,None,0]-mu[...,0].reshape(shape)
    dy=value[...,None,1]-mu[...,1].reshape(shape)
    a=L[...,0,0].reshape(shape);b=L[...,1,0].reshape(shape);c=L[...,1,1].reshape(shape)
    z0=dx/a;z1=(dy-b*z0)/c
    component=lp.reshape(shape)-math.log(2*math.pi)-torch.log(a)-torch.log(c)-.5*(z0.square()+z1.square())
    value=torch.logsumexp(component,-1)
    _finite(value,'reference GMM density')
    return value


def _categorical(log_mass):
    """CDF-cell probabilities are scored as their actual stored differences."""
    total=torch.logsumexp(log_mass,-1)
    _finite(total,'finite-volume normalization')
    p=torch.exp(log_mass-total[...,None])
    cdf=p.cumsum(-1)
    # Normalize the complete accumulated sum before fixing the endpoint.
    # Merely assigning the final entry to one can make a tiny negative last
    # cell when rounded earlier cumulative sums are slightly above one.
    cdf=cdf/cdf[...,-1:]
    zero=torch.zeros_like(cdf[...,:1])
    actual=torch.diff(torch.cat([zero,cdf],-1),dim=-1)
    bad=(actual<0).any(-1)
    if bool(bad.any()):
        # A CUDA parallel prefix reduction can round adjacent positive sums
        # in different orders. Recompute only invalid CDF rows by explicit
        # nonnegative sequential additions, which are monotone in IEEE64.
        # No probability, sample, geometry or observation is clipped/retried.
        # Previously valid CDF rows remain bitwise untouched.
        rows=p[bad];running=rows[...,0];prefix=[running]
        for j in range(1,rows.shape[-1]):
            running=running+rows[...,j];prefix.append(running)
        sequential=torch.stack(prefix,-1)
        sequential=sequential/sequential[...,-1:]
        # Two prefix-sum/normalization orders differ only within their
        # conservative forward-roundoff bound. A material change is a stop.
        neps=p.shape[-1]*torch.finfo(p.dtype).eps
        bound=4.*neps/(1.-neps)
        if not bool(((sequential-cdf[bad]).abs()<=bound).all()):
            raise FloatingPointError('CDF summation discrepancy exceeds roundoff bound')
        cdf=cdf.clone();cdf[bad]=sequential
        actual=torch.diff(torch.cat([zero,cdf],-1),dim=-1)
    if not bool((actual>=0).all()):raise FloatingPointError('Nonmonotone finite-volume CDF')
    logp=torch.where(actual>0,torch.log(actual),torch.full_like(actual,-torch.inf))
    return cdf,logp,total


def _inverse_cell(cdf,u):
    if not bool(((u>=0)&(u<1)&torch.isfinite(u)).all()):
        raise ValueError('CDF uniform must be in [0,1); no resampling')
    cell=(u[...,None]>=cdf).sum(-1)
    right=cdf.gather(-1,cell[...,None]).squeeze(-1)
    left=torch.cat([torch.zeros_like(cdf[...,:1]),cdf[...,:-1]],-1).gather(-1,cell[...,None]).squeeze(-1)
    if not bool((right>left).all()):raise FloatingPointError('Selected zero-probability cell')
    fraction=(u-left)/(right-left)
    return cell,fraction


def _geometry(center,lower,upper,disk_center,disk_radius,disk_mask):
    n=len(center);device=center.device
    requested=disk_mask
    w=disk_center-center
    rho=torch.linalg.vector_norm(w,dim=-1)
    # Positive area, not mere touching of closed sets, is needed for a density.
    possible=(disk_radius>0)&(upper>torch.maximum(torch.zeros_like(rho),rho-disk_radius))&(rho+disk_radius>lower)
    eligible=(~requested)|possible
    enabled=requested&possible
    beta=torch.where(enabled,torch.atan2(w[:,1],w[:,0]),torch.zeros(n,dtype=torch.float64,device=device))
    C=rho.square()-disk_radius.square()
    # At zero inner radius, origin tangency must use the same signed squared
    # distance as the ray equation. Preserve other previously valid arithmetic.
    C=torch.where(lower==0,w.square().sum(-1)-disk_radius.square(),C)
    optimum=torch.where(C>0,torch.sqrt(torch.maximum(C,torch.zeros_like(C))),lower)
    optimum=torch.minimum(torch.maximum(optimum,lower),upper)
    safe_r=torch.where(optimum>0,optimum,torch.ones_like(optimum))
    safe_rho=torch.where(rho>0,rho,torch.ones_like(rho))
    threshold=(safe_r.square()+C)/(2*safe_rho*safe_r)
    # At lower=0, origin-inside disks cover all directions; a disk tangent at
    # the origin covers a half plane. These cases cannot use division by zero.
    threshold=torch.where((lower==0)&(C<0),-torch.ones_like(threshold),threshold)
    threshold=torch.where((lower==0)&(C==0),torch.zeros_like(threshold),threshold)
    threshold=torch.where(rho==0,-torch.ones_like(threshold),threshold)
    delta=torch.acos(torch.clamp(threshold,-1.,1.))
    delta=torch.where(enabled,delta,torch.full_like(delta,math.pi))
    if not bool((delta>0).all()):raise FloatingPointError('Nonempty geometry below angular numeric resolution')
    return dict(center=center,lower=lower,upper=upper,disk_offset=w,disk_radius=disk_radius,
                disk_requested=requested,joint_eligible=eligible,disk_enabled=enabled,
                annulus_only_fallback=requested&~possible,beta=beta,left=beta-delta,right=beta+delta)


def _bounds(geometry,theta):
    extra=theta.ndim-1
    expand=lambda x:x.reshape((len(theta),)+(1,)*extra)
    ux,uy=torch.cos(theta),torch.sin(theta)
    w=geometry['disk_offset'];projection=ux*expand(w[:,0])+uy*expand(w[:,1])
    discriminant=expand(geometry['disk_radius'].square()-w.square().sum(-1))+projection.square()
    # sqrt(max(discriminant,0)) is analytic ray/disk geometry, not output clipping.
    root=torch.sqrt(torch.maximum(discriminant,torch.zeros_like(discriminant)))
    L=expand(geometry['lower']).expand_as(theta)
    U=expand(geometry['upper']).expand_as(theta)
    enabled=expand(geometry['disk_enabled']).expand_as(theta)
    # The two ray roots have product C. Only when subtraction cancels a
    # nonzero near root to exactly zero, recover it from C / far_root. This
    # fixes origin-tangent cancellation while retaining every other existing
    # ray-bound calculation. It is geometry algebra, not sample projection.
    C=expand(w.square().sum(-1)-geometry['disk_radius'].square())
    far=torch.where(projection>=0,projection+root,projection-root)
    near=C/torch.where(far!=0,far,torch.ones_like(far))
    ray_low=projection-root;ray_high=projection+root
    recover=(C!=0)&(far!=0)
    ray_low=torch.where(recover&(projection>=0)&(ray_low==0),near,ray_low)
    ray_high=torch.where(recover&(projection<0)&(ray_high==0),near,ray_high)
    low=torch.where(enabled,torch.maximum(L,ray_low),L)
    high=torch.where(enabled,torch.minimum(U,ray_high),U)
    valid=(high>low)&((~enabled)|(discriminant>=0))
    return low,high,valid


def _angle_edges(native,g,config):
    device=g['center'].device
    unit=torch.linspace(0.,1.,config.angle_bins+1,device=device,dtype=torch.float64)
    edges=g['left'][:,None]+(g['right']-g['left'])[:,None]*unit
    # Store the analytic endpoints exactly. On CUDA, left+(right-left)*1 can
    # round one ULP outside right; merging an adaptive cut equal to right then
    # creates a spurious positive-width cell outside the declared support.
    # These are quadrature grid endpoints, never projected motion samples.
    edges[:,0]=g['left'];edges[:,-1]=g['right']
    if config.adaptive_angle:
        _,mu,L=native;d=mu-g['center'][:,None]
        radius=torch.linalg.vector_norm(d,dim=-1)
        direction=d/torch.where(radius>0,radius,torch.ones_like(radius))[...,None]
        perp=torch.stack([-direction[...,1],direction[...,0]],-1)
        perp=torch.where((radius==0)[...,None],torch.tensor([0.,1.],device=device,dtype=torch.float64),perp)
        projected=torch.einsum('nki,nkij->nkj',perp,L)
        sd=torch.sqrt(projected.square().sum(-1))
        angular_sd=torch.atan2(sd,radius)
        bearing=torch.atan2(d[...,1],d[...,0])
        offsets=torch.tensor(config.sigma_offsets,device=device,dtype=torch.float64)
        cuts=bearing[...,None]+angular_sd[...,None]*offsets
        relative=cuts-g['beta'][:,None,None]
        cuts=g['beta'][:,None,None]+torch.atan2(torch.sin(relative),torch.cos(relative))
        cuts=torch.minimum(torch.maximum(cuts,g['left'][:,None,None]),g['right'][:,None,None])
        edges=torch.cat([edges,cuts.flatten(1)],-1).sort(-1).values
    return edges


def _area_edges(native,center,theta,lower,upper,valid,config):
    """Deterministic cuts in normalized area t; duplicate cuts have zero mass."""
    n=theta.shape[0];device=theta.device
    unit=torch.linspace(0.,1.,config.area_bins+1,device=device,dtype=torch.float64)
    edges=unit.expand(theta.shape+(len(unit),))
    if config.adaptive_area:
        lp,mu,L=native;extra=theta.ndim-1
        shape=(n,)+(1,)*extra+(mu.shape[1],)
        u0=torch.cos(theta)[...,None];u1=torch.sin(theta)[...,None]
        l00=L[...,0,0].reshape(shape);l10=L[...,1,0].reshape(shape);l11=L[...,1,1].reshape(shape)
        v0=u0/l00;v1=(u1-l10*v0)/l11
        displacement=mu-center[:,None]
        e0=displacement[...,0].reshape(shape)/l00
        e1=(displacement[...,1].reshape(shape)-l10*e0)/l11
        precision=v0.square()+v1.square()
        ray_mean=(v0*e0+v1*e1)/precision
        ray_sd=torch.rsqrt(precision)
        offsets=torch.tensor(config.sigma_offsets,device=device,dtype=torch.float64)
        cuts=ray_mean[...,None]+ray_sd[...,None]*offsets
        cuts=torch.minimum(torch.maximum(cuts,lower[...,None,None]),upper[...,None,None])
        span=upper.square()-lower.square();safe_span=torch.where(valid,span,torch.ones_like(span))
        cuts=(cuts.square()-lower[...,None,None].square())/safe_span[...,None,None]
        cuts=torch.where(valid[...,None,None],cuts,torch.zeros_like(cuts))
        edges=torch.cat([edges,cuts.flatten(-2)],-1).sort(-1).values
    return edges


def _radial_law(native,g,theta,config):
    lo,hi,valid=_bounds(g,theta)
    span=hi.square()-lo.square()
    safe_lo=torch.where(valid,lo,torch.zeros_like(lo))
    safe_span=torch.where(valid,span,torch.ones_like(span))
    edges=_area_edges(native,g['center'],theta,safe_lo,
                      torch.where(valid,hi,torch.ones_like(hi)),valid,config)
    width=torch.diff(edges,dim=-1)
    midpoint=(edges[...,:-1]+edges[...,1:])*.5
    r=torch.sqrt(safe_lo[...,None].square()+safe_span[...,None]*midpoint)
    unit=torch.stack([torch.cos(theta),torch.sin(theta)],-1)
    shape=(len(theta),)+(1,)*(theta.ndim-1)+(1,2)
    points=g['center'].reshape(shape)+r[...,None]*unit[...,None,:]
    log_density=_log_gmm(native,points)
    mass=torch.where(width>0,log_density+torch.log(width),torch.full_like(log_density,-torch.inf))
    cdf,cell_logmass,log_integral_t=_categorical(mass)
    return dict(edges=edges,width=width,cdf=cdf,cell_logmass=cell_logmass,
                lower=lo,upper=hi,valid=valid,span=span,log_integral_t=log_integral_t)


def prepare(params,source_scale,prev2,lo,hi,*,disk_center=None,disk_radius=None,
            disk_mask=None,active_mask=None,config=None):
    """Prepare a batched stochastic law without drawing or calling a model."""
    config=Config() if config is None else config;config.validate()
    original,native,scale=_native(params,source_scale)
    n=len(scale);device=scale.device
    active=torch.ones(n,dtype=torch.bool,device=device) if active_mask is None else torch.broadcast_to(torch.as_tensor(active_mask,dtype=torch.bool,device=device),(n,))
    indices=torch.nonzero(active,as_tuple=False).flatten()
    prepared=dict(original=original,native=native,scale=scale,active=active,indices=indices,config=config,n=n)
    if not len(indices):return prepared
    p2=_broadcast(prev2,n,device,2)[indices];_finite(p2,'previous-two sum')
    low=_broadcast(lo,n,device)[indices];high=_broadcast(hi,n,device)[indices]
    _finite(low,'speed lower');_finite(high,'speed upper')
    lower=.3*torch.maximum(low,torch.zeros_like(low));upper=.3*high
    if not bool((upper>lower).all()):raise ValueError('Empty speed annulus; caller must preserve the invalid request, not retry')
    center=-p2
    if disk_center is None:
        dc=torch.zeros_like(center);dr=torch.zeros_like(lower);dm=torch.zeros_like(lower,dtype=torch.bool)
    else:
        if disk_radius is None:raise ValueError('Disk radius missing')
        dc=_broadcast(disk_center,n,device,2)[indices];dr=_broadcast(disk_radius,n,device)[indices]
        dm=torch.ones_like(lower,dtype=torch.bool) if disk_mask is None else torch.broadcast_to(torch.as_tensor(disk_mask,dtype=torch.bool,device=device),(n,))[indices]
        _finite(dc[dm],'active disk center');_finite(dr[dm],'active disk radius')
        dc=torch.where(dm[:,None],dc,torch.zeros_like(dc));dr=torch.where(dm,dr,torch.zeros_like(dr))
    g=_geometry(center,lower,upper,dc,dr,dm)
    subset=tuple(x[indices] for x in native)
    edges=_angle_edges(subset,g,config);width=torch.diff(edges,dim=-1)
    midpoint=(edges[:,:-1]+edges[:,1:])*.5
    radial=_radial_law(subset,g,midpoint,config)
    valid=(width>0)&radial['valid']
    if not bool(((width==0)|radial['valid']).all()):raise FloatingPointError('Invalid positive-width angular support cell')
    log_mass=torch.where(valid,torch.log(width)+torch.log(radial['span'])-math.log(2.)+radial['log_integral_t'],torch.full_like(width,-torch.inf))
    cdf,cell_logmass,normalizer=_categorical(log_mass)
    prepared.update(law=dict(native=subset,geometry=g,angle_edges=edges,angle_width=width,
                    angle_cdf=cdf,angle_cell_logmass=cell_logmass,log_reference_mass_quadrature=normalizer))
    return prepared


def _select_law(law,rows):
    return dict(native=tuple(x[rows] for x in law['native']),
                geometry={k:v[rows] for k,v in law['geometry'].items()},
                **{k:v[rows] for k,v in law.items() if k not in ['native','geometry']})


def _controlled_log_prob(law,value,config):
    g=law['geometry'];difference=value-g['center']
    radius2=difference.square().sum(-1)
    angle=torch.atan2(difference[:,1],difference[:,0])
    relative=angle-g['beta']
    theta=g['beta']+torch.atan2(torch.sin(relative),torch.cos(relative))
    angular_valid=(theta>=g['left'])&(theta<=g['right'])
    cell=(theta[:,None]>=law['angle_edges'][:,1:]).sum(-1)
    cell=torch.minimum(cell,torch.full_like(cell,law['angle_width'].shape[-1]-1))
    aw=law['angle_width'].gather(1,cell[:,None]).squeeze(-1)
    alog=law['angle_cell_logmass'].gather(1,cell[:,None]).squeeze(-1)
    radial=_radial_law(law['native'],g,theta,config)
    span=radial['span'];safe_span=torch.where(radial['valid'],span,torch.ones_like(span))
    area=(radius2-radial['lower'].square())/safe_span
    inside=angular_valid&radial['valid']&(area>=0)&(area<=1)&(aw>0)&torch.isfinite(alog)
    rc=(area[:,None]>=radial['edges'][:,1:]).sum(-1)
    rc=torch.minimum(rc,torch.full_like(rc,radial['width'].shape[-1]-1))
    rw=radial['width'].gather(1,rc[:,None]).squeeze(-1)
    rlog=radial['cell_logmass'].gather(1,rc[:,None]).squeeze(-1)
    inside=inside&(rw>0)&torch.isfinite(rlog)
    result=alog-torch.log(aw)+rlog-torch.log(rw)+math.log(2.)-torch.log(safe_span)
    return torch.where(inside,result,torch.full_like(result,-torch.inf)),inside


def log_prob_prepared(prepared,value,*,return_parts=False):
    value=_tensor(value,prepared['scale'].device)
    if value.shape!=(prepared['n'],2):raise ValueError('Expected observation[N,2]')
    _finite(value,'density observation')
    base=_log_gmm(prepared['native'],value);result=base.clone()
    controlled=torch.zeros_like(base);support=torch.zeros_like(base,dtype=torch.bool)
    indices=prepared['indices']
    if len(indices):
        q,inside=_controlled_log_prob(prepared['law'],value[indices],prepared['config'])
        eps=prepared['config'].epsilon
        mixed=torch.logaddexp(math.log(eps)+base[indices],math.log1p(-eps)+q)
        result[indices]=mixed
        controlled[indices]=torch.where(inside,q,torch.zeros_like(q));support[indices]=inside
    _finite(result,'actual mixture density')
    if return_parts:return result,dict(base_log_density=base,controlled_log_density_or_zero=controlled,controlled_support=support)
    return result


def _base_draw(original,source_scale,u,z,rows):
    """Match inherited NumPy arithmetic for only the actually selected rows."""
    arrays=[x[rows].detach().cpu().numpy().astype(np.float64) for x in original]
    lp,mu,L=arrays
    uu=u[rows].detach().cpu().numpy();zz=z[rows].detach().cpu().numpy()
    scale=source_scale[rows].detach().cpu().numpy()
    weight=np.exp(lp-lp.max(-1,keepdims=True));weight/=weight.sum(-1,keepdims=True)
    cdf=weight.cumsum(-1);cdf[:,-1]=1.
    component=(uu[:,None]>=cdf).sum(-1);ar=np.arange(len(rows))
    normalized=mu[ar,component]+np.einsum('nij,nj->ni',L[ar,component],zz)
    return normalized*scale[:,None],component


def sample_prepared(prepared,u,z):
    """One output per row; exact original tape budget, no internal random calls."""
    n=prepared['n'];device=prepared['scale'].device;config=prepared['config']
    u=_broadcast(u,n,device);z=_broadcast(z,n,device,2)
    _finite(u,'uniform tape');_finite(z,'normal tape')
    if not bool(((u>=0)&(u<1)).all()):raise ValueError('Expected u in [0,1)')
    base_branch=(~prepared['active'])|(u<config.epsilon)
    base_rows=torch.nonzero(base_branch,as_tuple=False).flatten()
    rescaled_u=torch.where(prepared['active'],u/config.epsilon,u)
    y=torch.empty((n,2),device=device,dtype=torch.float64)
    component=torch.full((n,),-1,device=device,dtype=torch.int64)
    if len(base_rows):
        by,bc=_base_draw(prepared['original'],prepared['scale'],rescaled_u,z,base_rows)
        y[base_rows]=_tensor(by,device);component[base_rows]=torch.as_tensor(bc,device=device,dtype=torch.int64)
    selected=torch.nonzero(~base_branch[prepared['indices']],as_tuple=False).flatten()
    global_rows=prepared['indices'][selected]
    angle_cell=torch.full((n,),-1,device=device,dtype=torch.int64)
    area_cell=torch.full_like(angle_cell,-1)
    angle_value=torch.zeros(n,device=device,dtype=torch.float64)
    area_value=torch.zeros_like(angle_value)
    if len(selected):
        law=_select_law(prepared['law'],selected);g=law['geometry']
        uv=torch.special.ndtr(z[global_rows])
        # Extreme finite normals can saturate the float64 CDF. That is an
        # explicit numerical stop, not permission to clamp or redraw a tape.
        if not bool(((uv>0)&(uv<1)).all()):raise FloatingPointError('Normal-CDF saturation; preserve tape and stop')
        ac,af=_inverse_cell(law['angle_cdf'],uv[:,0])
        left=law['angle_edges'].gather(1,ac[:,None]).squeeze(-1)
        width=law['angle_width'].gather(1,ac[:,None]).squeeze(-1)
        theta=left+af*width
        radial=_radial_law(law['native'],g,theta,config)
        if not bool(radial['valid'].all()):raise FloatingPointError('Sampled angle has zero radial support; no retry')
        rc,rf=_inverse_cell(radial['cdf'],uv[:,1])
        tleft=radial['edges'].gather(1,rc[:,None]).squeeze(-1)
        twidth=radial['width'].gather(1,rc[:,None]).squeeze(-1)
        t=tleft+rf*twidth
        r=torch.sqrt(radial['lower'].square()+t*radial['span'])
        value=g['center']+r[:,None]*torch.stack([torch.cos(theta),torch.sin(theta)],-1)
        y[global_rows]=value
        angle_cell[global_rows]=ac;area_cell[global_rows]=rc
        angle_value[global_rows]=theta;area_value[global_rows]=t
    _finite(y,'sampled increment')
    logp,parts=log_prob_prepared(prepared,y,return_parts=True)
    evidence=dict(active=prepared['active'],base_branch=base_branch,component=component,
                  angle_cell=angle_cell,area_cell=area_cell,theta=angle_value,area_coordinate=area_value,**parts)
    for key in ['disk_requested','joint_eligible','annulus_only_fallback']:
        values=torch.zeros(n,device=device,dtype=torch.bool)
        if len(prepared['indices']):values[prepared['indices']]=prepared['law']['geometry'][key]
        evidence[key]=values
    normalizer=torch.zeros(n,device=device,dtype=torch.float64)
    if len(prepared['indices']):normalizer[prepared['indices']]=prepared['law']['log_reference_mass_quadrature']
    evidence['log_reference_mass_quadrature']=normalizer
    evidence['log_density']=logp
    return y,logp,evidence


def sample(params,source_scale,prev2,lo,hi,u,z,**options):
    return sample_prepared(prepare(params,source_scale,prev2,lo,hi,**options),u,z)


def log_prob(params,source_scale,prev2,lo,hi,value,**options):
    return log_prob_prepared(prepare(params,source_scale,prev2,lo,hi,**options),value)


def configuration(config=None):
    value=asdict(Config() if config is None else config)
    value.update(law='continuous finite-volume surrogate, not exact truncated GMM',
                 density='epsilon*p_GMM+(1-epsilon)*q_theta*q_area*2/(upper_radius_squared-lower_radius_squared)',
                 geometry='actual previous-two sum; original speed bounds times0.3; optional increment-space disk; empty intersection annulus-only',
                 random_tape='u branches; base branch component uniform u/epsilon and original z; constrained branch angle Phi(z0), area Phi(z1)',
                 refinement='deterministic GMM bearing/perpendicular SD angular cuts and ray Gaussian mean/SD area cuts; all duplicate cells zero mass')
    return value
