"""Finite-noise Gaussian goal conditioning; no sampling, clipping or I/O.

Condition the frozen six-tick reference packet, then retain DENSE feedback.
This is not an exact bridge of the resulting adaptive DENSE trajectory law.
All packet coordinates are divided by the inherited source length scale.
"""
import math
import torch
from torch import nn


class Calibrator(nn.Module):
    def __init__(self, arm='POSITION'):
        super().__init__()
        assert arm in ('POSITION', 'JOINT')
        self.arm = arm
        # sigma_position starts at 2 * r6/2. Finite-noise lower bound is fixed.
        self.raw_position = nn.Parameter(torch.full((2,), math.log(math.expm1(1.)), dtype=torch.float64))
        if arm == 'JOINT':
            self.raw_velocity = nn.Parameter(torch.tensor(math.log(math.expm1(3.)), dtype=torch.float64))

    def multipliers(self):
        p = 1. + torch.nn.functional.softplus(self.raw_position)
        v = 1. + torch.nn.functional.softplus(self.raw_velocity) if self.arm == 'JOINT' else None
        return p, v


def gaussian_potential(packet, operator, target, sigma, active=None):
    """Exact normalized component-mixture update by exp(-||Ay-b||²/2sigma²).

    A/target/sigma may be component specific. The weights represent the
    corresponding joint (component, trajectory) potential; no marginal-KL
    identity for a component-independent cost is asserted in that case.
    Inactive rows have precisely zero precision, including zero-direction
    velocity constraints. Positive noise prevents singular conditioning.
    """
    lp, mu, chol = packet
    n, k, d = mu.shape
    assert chol.shape == (n, k, d, d) and operator.shape[:2] == (n, k)
    assert operator.shape[-1] == d and target.shape == operator.shape[:-1]
    sigma = torch.broadcast_to(sigma, target.shape)
    if not bool(torch.isfinite(sigma).all() and (sigma > 0).all()):
        raise FloatingPointError('Invalid observation noise; no jitter or repair')
    precision_root = 1. / sigma
    if active is not None:
        precision_root = precision_root * active.to(mu.dtype)
    b = operator @ chol
    b = b * precision_root[..., None]
    residual = (target - (operator @ mu[..., None]).squeeze(-1)) * precision_root
    m = operator.shape[-2]
    small = torch.eye(m, dtype=mu.dtype, device=mu.device) + b @ b.transpose(-1, -2)
    small_l = torch.linalg.cholesky(small)
    solved = torch.cholesky_solve(residual[..., None], small_l)
    mean = mu + (chol @ b.transpose(-1, -2) @ solved).squeeze(-1)
    precision = torch.eye(d, dtype=mu.dtype, device=mu.device) + b.transpose(-1, -2) @ b
    precision_l = torch.linalg.cholesky(precision)
    factor = torch.linalg.solve_triangular(precision_l, chol.transpose(-1, -2), upper=False).transpose(-1, -2)
    new_l = torch.linalg.cholesky(factor @ factor.transpose(-1, -2))
    log_z = -torch.log(torch.diagonal(small_l, dim1=-2, dim2=-1)).sum(-1)
    log_z = log_z - .5 * (residual[..., None] * solved).sum((-2, -1))
    logits = lp + log_z
    logits = logits - torch.logsumexp(logits, -1, keepdim=True)
    for v in (logits, mean, new_l):
        if not bool(torch.isfinite(v).all()):
            raise FloatingPointError('Nonfinite conditioned packet; no clipping or retry')
    return logits, mean, new_l


def condition_packet(packet, x0, source_scale, radius, calibrator):
    """Existing local target and interval only; no new information contract.

    POSITION: local endpoint potential in modes2/3, with sigma>=r6/2.
    JOINT: additionally soft projected trailing3 displacements at ticks4/5/6
    in mode3. Directions come from the position-conditioned component mean.
    This linear projection is a local approximation to the speed norm, not a
    guarantee of interval membership. A zero predicted direction contributes
    no velocity potential. Modes0/1 return the original packet exactly.
    """
    assert len(packet) == 3 and float(source_scale) > 0 and float(radius) > 0
    mode = x0[:, 96:100].argmax(-1)
    ids = torch.nonzero(mode >= 2, as_tuple=False).flatten()
    if len(ids) == 0:
        return packet
    selected = tuple(v[ids].double() for v in packet)
    x = x0[ids].double()
    n, k, dim = selected[1].shape
    assert dim == 12 and k == 3
    p_mult, v_mult = calibrator.multipliers()
    p_mult = p_mult.to(x.device)
    a = x.new_zeros(n, k, 2, 12)
    a[:, :, 0, 0::2] = 1.
    a[:, :, 1, 1::2] = 1.
    target = (x[:, 44:46] / source_scale)[:, None, :].expand(n, k, 2)
    sigma = (radius / (2 * source_scale)) * p_mult[mode[ids] - 2][:, None, None]
    updated = gaussian_potential(selected, a, target, sigma)
    if calibrator.arm == 'JOINT':
        joint = torch.nonzero(mode[ids] == 3, as_tuple=False).flatten()
        if len(joint):
            q = tuple(v[joint] for v in updated)
            mean = q[1].reshape(len(joint), k, 6, 2)
            chords = torch.stack([mean[:, :, t-2:t+1].sum(-2) for t in (3, 4, 5)], -2)
            length = torch.linalg.vector_norm(chords, dim=-1)
            nonzero = length > 0
            direction = chords / torch.where(nonzero, length, torch.ones_like(length))[..., None]
            # Preserve the original human request: most training rows have w1,
            # although all actual macro/event execution requests have w3.
            window = torch.round(3 * x[joint, 53]).to(torch.int64)
            if not bool(((window == 1) | (window == 3)).all()):
                raise ValueError('Expected inherited temporal window1 or3')
            requested = torch.arange(3, device=x.device)[None, None, :] >= (3-window)[:, None, None]
            active = nonzero & requested
            op = x.new_zeros(len(joint), k, 3, 12)
            for j, t in enumerate((3, 4, 5)):
                for s in range(t-2, t+1):
                    op[:, :, j, 2*s:2*s+2] = direction[:, :, j]
            # Original features store lower-goal and upper-goal, in source speed.
            lo = x[joint, 41] + x[joint, 48]
            hi = x[joint, 41] + x[joint, 49]
            if not bool(torch.isfinite(lo).all() and torch.isfinite(hi).all() and (hi > lo).all()):
                raise ValueError('Invalid inherited temporal interval')
            center = .3 * (lo + hi) / (2 * source_scale)
            target_v = center[:, None, None].expand(len(joint), k, 3)
            sigma_v = .3 * (hi - lo) / (math.sqrt(12) * source_scale) * v_mult.to(x.device)
            q = gaussian_potential(q, op, target_v, sigma_v[:, None, None], active)
            updated = tuple(v.index_copy(0, joint, w) for v, w in zip(updated, q))
    return tuple(v.index_copy(0, ids, w) for v, w in zip(packet, updated))
