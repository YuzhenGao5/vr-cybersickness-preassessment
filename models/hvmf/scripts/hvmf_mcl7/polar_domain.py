"""MCL7 continuous finite-volume annulus/intersection law with a 2D GMM.

This is an explicitly normalized surrogate, NOT exact GMM conditioning.
Only supplied u[N], z[N,2] are used; no internal RNG or accept/reject loop.
All parameters/geometry are native source coordinates after `source_scale`.
Up to two disks constrain THIS increment, not a global position. The caller
computes a path-cap disk radius from the two separate preceding norms.
Empty or unresolved intersections use the ORIGINAL whole-row GMM and tape.
There is no annulus-only relaxation. Empty-proven and unresolved are distinct.
No motion projection, smoothing, clipping or stochastic member selection.

Production API: prepare(...), sample_prepared(...), log_prob_prepared(...),
and sample(params, source_scale, prev2, lo, hi, u, z, **options).
`prev2` is the SUM of the two actual preceding native increments.
`lo`, `hi` are source speed bounds; required annulus radii are .3*lo/hi.
Inactive rows preserve the inherited NumPy GMM sampling arithmetic.
Inherited source: sealed MCL6 polar_law.py SHA256
5f333a34bc41d15c5d366162a58e81deb938cf097aa8c6dc9062e99d012990b4.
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
    """Certify zero positive area/strict separation, not physical reachability.

    A zero radius or width may retain a point/curve as a set; it cannot support
    the declared two-dimensional continuous density. The historic flag name
    geometry_empty_proven always has this positive-area meaning.
    """
    w=disk_center-center[:,None,:]
    rho=torch.linalg.vector_norm(w,dim=-1)
    magnitude=torch.stack([center.abs().amax(-1),w.abs().flatten(1).amax(-1),
                           disk_radius.abs().amax(-1),lower.abs(),upper.abs()],-1).amax(-1)
    tolerance=64*torch.finfo(center.dtype).eps*torch.maximum(magnitude,torch.full_like(magnitude,torch.finfo(center.dtype).tiny))
    # Strict margins avoid claiming that a nearly tangent float geometry is
    # provably empty. Such ambiguous/no-resolved-area rows are separately flagged.
    separated=(rho-disk_radius>upper[:,None]+tolerance[:,None])|(rho+disk_radius<lower[:,None]-tolerance[:,None])
    empty=(upper<=lower)|((disk_mask&((disk_radius<=0)|separated)).any(-1))
    d12=torch.linalg.vector_norm(w[:,0]-w[:,1],dim=-1)
    empty=empty|(disk_mask.all(-1)&(d12>disk_radius.sum(-1)+tolerance))
    return dict(center=center,lower=lower,upper=upper,disk_offset=w,disk_radius=disk_radius,
                disk_enabled=disk_mask,tolerance=tolerance,empty_proven=empty,
                beta=torch.zeros_like(lower),left=torch.full_like(lower,-math.pi),right=torch.full_like(lower,math.pi))


def _bounds(geometry,theta):
    extra=theta.ndim-1
    expand=lambda x:x.reshape((len(theta),)+(1,)*extra)
    ux,uy=torch.cos(theta),torch.sin(theta)
    low=expand(geometry['lower']).expand_as(theta)
    high=expand(geometry['upper']).expand_as(theta)
    valid=torch.ones_like(theta,dtype=torch.bool)
    # Two fixed disk factors; vectorized across rows and all angle/area cells.
    for j in range(2):
        w=geometry['disk_offset'][:,j];radius=geometry['disk_radius'][:,j]
        enabled=expand(geometry['disk_enabled'][:,j]).expand_as(theta)
        projection=ux*expand(w[:,0])+uy*expand(w[:,1])
        C=expand(w.square().sum(-1)-radius.square())
        discriminant=projection.square()-C
        root=torch.sqrt(torch.maximum(discriminant,torch.zeros_like(discriminant)))
        far=torch.where(projection>=0,projection+root,projection-root)
        near=C/torch.where(far!=0,far,torch.ones_like(far))
        ray_low=projection-root;ray_high=projection+root
        recover=(C!=0)&(far!=0)
        ray_low=torch.where(recover&(projection>=0)&(ray_low==0),near,ray_low)
        ray_high=torch.where(recover&(projection<0)&(ray_high==0),near,ray_high)
        low=torch.where(enabled,torch.maximum(low,ray_low),low)
        high=torch.where(enabled,torch.minimum(high,ray_high),high)
        valid=valid&((~enabled)|(discriminant>=0))
    valid=valid&(high>low)&(low>=0)&torch.isfinite(low)&torch.isfinite(high)
    return low,high,valid


def _circle_intersection_cuts(c1,r1,c2,r2,enabled):
    """Bearings of circle crossings relative to the polar origin.

    The product expression for height avoids subtracting r1^2-a^2 at tangency.
    Coincident/concentric boundaries do not create angular switching points.
    Invalid pairs add duplicate zero cuts and cannot affect mass.
    """
    d=c2-c1;distance=torch.linalg.vector_norm(d,dim=-1)
    valid=enabled&(distance>0)&(r1>0)&(r2>0)&(distance<=r1+r2)&(distance>=torch.abs(r1-r2))
    safe_d=torch.where(valid,distance,torch.ones_like(distance))
    direction=d/safe_d[:,None]
    a=(r1.square()-r2.square()+distance.square())/(2*safe_d)
    height2=((r1+r2).square()-distance.square())*(distance.square()-(r1-r2).square())/(4*safe_d.square())
    h=torch.sqrt(torch.maximum(height2,torch.zeros_like(height2)))
    midpoint=c1+a[:,None]*direction
    perpendicular=torch.stack([-direction[:,1],direction[:,0]],-1)
    points=torch.stack([midpoint+h[:,None]*perpendicular,midpoint-h[:,None]*perpendicular],1)
    cuts=torch.atan2(points[...,1],points[...,0])
    return torch.where(valid[:,None],cuts,torch.zeros_like(cuts))


def _critical_cuts(g):
    """All boundary-order/support changes for an annulus and two closed disks."""
    w=g['disk_offset'];radius=g['disk_radius'];enabled=g['disk_enabled']
    distance=torch.linalg.vector_norm(w,dim=-1)
    bearing=torch.atan2(w[...,1],w[...,0])
    exterior=enabled&(distance>0)&(distance>=radius)&(radius>0)
    safe_distance=torch.where(exterior,distance,torch.ones_like(distance))
    # Clamping a roundoff-level inverse-trig argument is geometric algebra,
    # not clipping motion. Only exterior positive-radius pairs contribute.
    tangent_delta=torch.asin(torch.clamp(radius/safe_distance,-1.,1.))
    tangent=torch.stack([bearing-tangent_delta,bearing+tangent_delta],-1)
    tangent=torch.where(exterior[...,None],tangent,torch.zeros_like(tangent)).flatten(1)
    cuts=[tangent,torch.where(enabled,bearing,torch.zeros_like(bearing))]
    origin=torch.zeros_like(g['center'])
    for bound in [g['lower'],g['upper']]:
        for j in range(2):
            cuts.append(_circle_intersection_cuts(origin,bound,w[:,j],radius[:,j],enabled[:,j]))
    cuts.append(_circle_intersection_cuts(w[:,0],radius[:,0],w[:,1],radius[:,1],enabled.all(-1)))
    result=torch.cat(cuts,-1)
    return torch.atan2(torch.sin(result),torch.cos(result))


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
    # Circle crossings and ray tangencies partition changes of radial support;
    # uniform/GMM cuts alone can miss a thin lens or a disconnected angle arc.
    edges=torch.cat([edges,_critical_cuts(g)],-1).sort(-1).values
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
    valid=valid&(span>0)&torch.isfinite(span)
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


def prepare(params,source_scale,prev2,lo,hi,*,disks_center=None,disks_radius=None,
            disks_mask=None,active_mask=None,config=None):
    """Prepare a batched stochastic law without drawing or calling a model."""
    config=Config() if config is None else config;config.validate()
    original,native,scale=_native(params,source_scale)
    n=len(scale);device=scale.device
    requested=torch.ones(n,dtype=torch.bool,device=device) if active_mask is None else torch.broadcast_to(torch.as_tensor(active_mask,dtype=torch.bool,device=device),(n,))
    indices=torch.nonzero(requested,as_tuple=False).flatten()
    empty=torch.zeros(n,dtype=torch.bool,device=device)
    prepared=dict(original=original,native=native,scale=scale,active=empty.clone(),
                  requested_active=requested,indices=indices,config=config,n=n,
                  geometry_empty_proven=empty.clone(),geometry_unresolved=empty.clone(),
                  no_resolved_positive_area=empty.clone(),domain_fallback=empty.clone(),
                  disk_requested=torch.zeros((n,2),dtype=torch.bool,device=device))
    if not len(indices):return prepared
    p2=_broadcast(prev2,n,device,2)[indices];_finite(p2,'previous-two sum')
    low=_broadcast(lo,n,device)[indices];high=_broadcast(hi,n,device)[indices]
    _finite(low,'speed lower');_finite(high,'speed upper')
    lower=.3*torch.maximum(low,torch.zeros_like(low));upper=.3*high
    center=-p2
    if disks_center is None:
        dc=torch.zeros((len(indices),2,2),dtype=torch.float64,device=device)
        dr=torch.zeros((len(indices),2),dtype=torch.float64,device=device)
        dm=torch.zeros_like(dr,dtype=torch.bool)
    else:
        if disks_radius is None:raise ValueError('Disk radii missing')
        dc=torch.broadcast_to(_tensor(disks_center,device),(n,2,2))[indices]
        dr=torch.broadcast_to(_tensor(disks_radius,device),(n,2))[indices]
        dm=torch.ones_like(dr,dtype=torch.bool) if disks_mask is None else torch.broadcast_to(torch.as_tensor(disks_mask,dtype=torch.bool,device=device),(n,2))[indices]
        _finite(dc[dm],'active disk center');_finite(dr[dm],'active disk radius')
        dc=torch.where(dm[...,None],dc,torch.zeros_like(dc));dr=torch.where(dm,dr,torch.zeros_like(dr))
    prepared['disk_requested'][indices]=dm
    g=_geometry(center,lower,upper,dc,dr,dm)
    proven=g['empty_proven']
    prepared['geometry_empty_proven'][indices]=proven
    prepared['domain_fallback'][indices]=proven
    indices=indices[~proven]
    prepared['indices']=indices
    if not len(indices):return prepared
    g={k:v[~proven] for k,v in g.items()}
    subset=tuple(x[indices] for x in native)
    edges=_angle_edges(subset,g,config);width=torch.diff(edges,dim=-1)
    midpoint=(edges[:,:-1]+edges[:,1:])*.5
    radial=_radial_law(subset,g,midpoint,config)
    valid=(width>0)&radial['valid']
    # Algebraic critical cuts should make support constant in each open cell.
    # These deterministic probes detect unresolved finite-precision partitions;
    # they never resample, select a candidate, or silently remove a whole row.
    q1=edges[:,:-1]+.25*width;q3=edges[:,:-1]+.75*width
    _,_,v1=_bounds(g,q1);_,_,v3=_bounds(g,q3)
    probe_disagreement=(width>0)&((v1!=radial['valid'])|(v3!=radial['valid']))
    no_interior=(width>0)&((midpoint<=edges[:,:-1])|(midpoint>=edges[:,1:]))
    numerical=probe_disagreement.any(-1)|no_interior.any(-1)
    resolved=valid.any(-1)
    eligible=resolved&~numerical
    prepared['no_resolved_positive_area'][indices]=~resolved
    prepared['geometry_unresolved'][indices]=~eligible
    prepared['domain_fallback'][indices]=~eligible
    good_indices=indices[eligible]
    prepared['indices']=good_indices
    prepared['active'][good_indices]=True
    if not len(good_indices):return prepared
    subset=tuple(x[eligible] for x in subset);g={k:v[eligible] for k,v in g.items()}
    edges=edges[eligible];width=width[eligible];valid=valid[eligible]
    radial={k:v[eligible] for k,v in radial.items()}
    log_mass=torch.where(valid,torch.log(width)+torch.log(radial['span'])-math.log(2.)+radial['log_integral_t'],torch.full_like(width,-torch.inf))
    cdf,cell_logmass,normalizer=_categorical(log_mass)
    prepared.update(law=dict(native=subset,geometry=g,angle_edges=edges,angle_width=width,
                    angle_cdf=cdf,angle_cell_logmass=cell_logmass,log_reference_mass_quadrature=normalizer))
    return prepared


def _check_sample_geometry(g,value):
    """Check only; never project a sample to meet a constraint."""
    r=torch.linalg.vector_norm(value-g['center'],dim=-1)
    magnitude=torch.maximum(value.abs().amax(-1),g['tolerance']/(64*torch.finfo(value.dtype).eps))
    tolerance=128*torch.finfo(value.dtype).eps*torch.maximum(magnitude,torch.full_like(magnitude,torch.finfo(value.dtype).tiny))
    ok=(r>=g['lower']-tolerance)&(r<=g['upper']+tolerance)
    d=torch.linalg.vector_norm(value[:,None,:]-(g['center'][:,None,:]+g['disk_offset']),dim=-1)
    ok=ok&((~g['disk_enabled'])|(d<=g['disk_radius']+tolerance[:,None])).all(-1)
    if not bool(ok.all()):
        raise FloatingPointError('Sample violates declared domain beyond IEEE tolerance; preserve tape and stop')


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
        _check_sample_geometry(g,value)
        y[global_rows]=value
        angle_cell[global_rows]=ac;area_cell[global_rows]=rc
        angle_value[global_rows]=theta;area_value[global_rows]=t
    _finite(y,'sampled increment')
    logp,parts=log_prob_prepared(prepared,y,return_parts=True)
    evidence=dict(active=prepared['active'],requested_active=prepared['requested_active'],
                  base_branch=base_branch,component=component,
                  angle_cell=angle_cell,area_cell=area_cell,theta=angle_value,area_coordinate=area_value,**parts)
    for key in ['disk_requested','geometry_empty_proven','geometry_unresolved',
                'no_resolved_positive_area','domain_fallback']:
        evidence[key]=prepared[key]
    evidence['joint_eligible']=prepared['active']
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
                 geometry='actual previous-two sum; original speed bounds times0.3; up to two increment-space disks; empty/unresolved domain uses original whole-row base law',
                 random_tape='u branches; base branch component uniform u/epsilon and original z; constrained branch angle Phi(z0), area Phi(z1)',
                 refinement='uniform/GMM angle cuts plus disk ray tangencies and every annulus-disk/disk-disk circle crossing; ray Gaussian area cuts; duplicate cells have zero mass',
                 geometry_guarantee='proper declared finite-volume surrogate on resolved cells, not exact truncated GMM or physical feasibility certificate',
                 empty_proven_semantics='zero positive 2D area or strict separation, not necessarily set-theoretic emptiness or physical impossibility',
                 fallback='unmodified base law with original u,z on an empty or numerically unresolved whole row; distinct flags and no request exclusion')
    return value
