"""MCL4 conditional-packet feedback law: draft, no I/O or work on import.

The packet parameters and prefixes use the parent's source-scale-normalized
coordinates. ``conditional`` computes the next two-dimensional law in float64.
The head then changes that conditional law; the executed process is a product
of these adaptive conditionals, with a new categorical draw at every tick.

The parent responsibilities conditioned on the executed prefix are NOT a
posterior for a persistent latent variable in the adapted process. With a zero
head, the chain rule recovers the parent's joint distribution, not necessarily
the same path for a historical one-component-per-packet random tape.

Only compile/static review is authorized for this draft until admission.
"""
from typing import NamedTuple
import math

import numpy as np
import torch
from torch import nn

FEATURES = 100
COMPONENTS = 3
PACKET_DIM = 12
STEP_DIM = 2
LOG_DIAGONAL_BOUND = 1.5


class StepParams(NamedTuple):
    """Normalized current-step law: [N,3], [N,3,2], [N,3,2,2]."""
    logalpha: torch.Tensor
    mean: torch.Tensor
    chol: torch.Tensor


def _finite(value, label):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError('Nonfinite ' + label + '; no clipping or retry')


def _step(params):
    logalpha, mean, chol = params
    if not all(isinstance(v, torch.Tensor) for v in params):
        raise TypeError('Conditional/adapted parameters must be torch tensors')
    n = len(logalpha)
    if logalpha.shape != (n, COMPONENTS) or mean.shape != (n, COMPONENTS, STEP_DIM) or chol.shape != (n, COMPONENTS, STEP_DIM, STEP_DIM):
        raise ValueError('Expected step parameter shapes [N,3], [N,3,2], [N,3,2,2]')
    for v, name in zip(params, ['logalpha', 'mean', 'chol']):
        _finite(v, name)
    if not bool((torch.diagonal(chol, dim1=-2, dim2=-1) > 0).all()):
        raise ValueError('Cholesky diagonal must be strictly positive')
    if not bool((chol[..., 0, 1] == 0).all()):
        raise ValueError('Current-step Cholesky must be lower triangular')
    return StepParams(logalpha, mean, chol)


class FeedbackHead(nn.Module):
    """100 standardized features -> 64 tanh -> 3 * 6 residuals.

    Constructor: FeedbackHead(center[100], scale[100], seed).
    Output order per component: [logit, whitened_dx, whitened_dz, a, b, c].
    ``center`` and ``scale`` are feature normalization, not source length scale.
    The last layer is exactly zero initially. CPU initialization is isolated
    from the caller's global RNG; this constructor does not initialize CUDA.
    """
    def __init__(self, center, scale, seed):
        super().__init__()
        center = torch.as_tensor(center, dtype=torch.float32, device='cpu').clone()
        scale = torch.as_tensor(scale, dtype=torch.float32, device='cpu').clone()
        if center.shape != (FEATURES,) or scale.shape != (FEATURES,):
            raise ValueError('Feature normalization must have shape [100]')
        _finite(center, 'feature center'); _finite(scale, 'feature scale')
        if not bool((scale > 0).all()):
            raise ValueError('Feature scales must be positive')
        self.register_buffer('center', center)
        self.register_buffer('scale', scale)
        self.initialization_seed = int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.initialization_seed)
            self.net = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(),
                                     nn.Linear(64, COMPONENTS * 6))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != FEATURES:
            raise ValueError('Expected current features [N,100]')
        if features.device != self.center.device:
            raise ValueError('Features and head must use the same device')
        x = features.to(dtype=self.center.dtype)
        _finite(x, 'features')
        residual = self.net((x - self.center) / self.scale).reshape(-1, COMPONENTS, 6)
        _finite(residual, 'head residual')
        return residual


def conditional(params, prefix):
    """Exact next-step conditional of the fixed original joint packet.

    params = (logpi[N,3], mu[N,3,12], L[N,3,12,12]); prefix[N,2*t], t=0..5.
    All inputs use normalized source coordinates. Returns StepParams float64.
    For each component: z_p = solve(L_pp, prefix-mu_p),
    mu_t|p = mu_t + L_tp z_p; L_t|p is the current 2x2 diagonal block.
    Prefix log likelihood updates the original packet's mixture weights.
    No covariance inverse, covariance subtraction, floor, jitter or rho cap.
    """
    logpi, mu, chol = params
    if not all(isinstance(v, torch.Tensor) for v in params):
        raise TypeError('Joint packet parameters must be torch tensors')
    n = len(logpi)
    if logpi.shape != (n, COMPONENTS) or mu.shape != (n, COMPONENTS, PACKET_DIM) or chol.shape != (n, COMPONENTS, PACKET_DIM, PACKET_DIM):
        raise ValueError('Expected joint packet shapes [N,3], [N,3,12], [N,3,12,12]')
    if logpi.device != mu.device or chol.device != mu.device:
        raise ValueError('Packet tensors must share a device')
    prefix = torch.as_tensor(prefix, dtype=torch.float64, device=mu.device)
    if prefix.ndim != 2 or prefix.shape[0] != n or prefix.shape[1] % STEP_DIM or not 0 <= prefix.shape[1] < PACKET_DIM:
        raise ValueError('Prefix must have shape [N,0/2/4/6/8/10]')
    logpi, mu, chol = [v.to(dtype=torch.float64) for v in params]
    for v, name in [(logpi, 'packet logpi'), (mu, 'packet mean'), (chol, 'packet Cholesky'), (prefix, 'prefix')]:
        _finite(v, name)
    if not bool((torch.diagonal(chol, dim1=-2, dim2=-1) > 0).all()):
        raise ValueError('Packet Cholesky diagonal must be positive')
    if not bool((torch.triu(chol, diagonal=1) == 0).all()):
        raise ValueError('Packet Cholesky must be lower triangular')
    dim = prefix.shape[1]
    mean = mu[..., dim:dim + STEP_DIM]
    if dim:
        prior_l = chol[..., :dim, :dim]
        error = prefix[:, None, :] - mu[..., :dim]
        z = torch.linalg.solve_triangular(prior_l, error[..., None], upper=False).squeeze(-1)
        mean = mean + (chol[..., dim:dim + STEP_DIM, :dim] @ z[..., None]).squeeze(-1)
        log_density = (-.5 * dim * math.log(2 * math.pi)
                       - torch.log(torch.diagonal(prior_l, dim1=-2, dim2=-1)).sum(-1)
                       - .5 * z.square().sum(-1))
        logpi = logpi + log_density
    logalpha = logpi - torch.logsumexp(logpi, dim=-1, keepdim=True)
    step_l = chol[..., dim:dim + STEP_DIM, dim:dim + STEP_DIM]
    return _step(StepParams(logalpha, mean, step_l))


def adapt(head, features, conditional_params, *, return_residual=False):
    """Apply a trainable affine change in conditional whitened coordinates.

    mu' = mu + L d; L' = L A with
    A = [[exp(1.5*tanh(a)), 0], [b, exp(1.5*tanh(c))]].
    Positive diagonal A guarantees SPD for finite represented parameters.
    b and d are unbounded; nonfinite arithmetic stops rather than repairs.
    The diagonal bounds constrain A's diagonal, not all eigenvalues/stds of
    the final law, since the unbounded shear b can enlarge covariance.
    """
    base = _step(conditional_params)
    residual = head(features).to(dtype=torch.float64)
    logalpha, mean, chol = [v.to(dtype=torch.float64) for v in base]
    if residual.shape != (len(logalpha), COMPONENTS, 6):
        raise ValueError('Head and conditional batches differ')
    if residual.device != mean.device:
        raise ValueError('Head and conditional tensors must share a device')
    delta = residual[..., 0]
    # Subtract the change in log-normalizer: zero residual returns exactly
    # the input logalpha, without detaching or suppressing initial gradients.
    normalizer_change = (torch.logsumexp(logalpha + delta, -1, keepdim=True)
                         - torch.logsumexp(logalpha, -1, keepdim=True))
    new_logalpha = logalpha + delta - normalizer_change
    new_mean = mean + (chol @ residual[..., 1:3, None]).squeeze(-1)
    matrix = torch.zeros_like(chol)
    matrix[..., 0, 0] = torch.exp(LOG_DIAGONAL_BOUND * torch.tanh(residual[..., 3]))
    matrix[..., 1, 0] = residual[..., 4]
    matrix[..., 1, 1] = torch.exp(LOG_DIAGONAL_BOUND * torch.tanh(residual[..., 5]))
    result = _step(StepParams(new_logalpha, new_mean, chol @ matrix))
    return (result, residual) if return_residual else result


def _source_scale(scale, n, dtype, device):
    scale = torch.as_tensor(scale, dtype=dtype, device=device)
    if scale.ndim == 0:
        scale = scale.expand(n)
    if scale.shape != (n,):
        raise ValueError('source_scale must be scalar or [N]')
    _finite(scale, 'source scale')
    if not bool((scale > 0).all()):
        raise ValueError('source_scale must be positive')
    return scale


def mixture_log_prob2(params, value, *, source_scale=None):
    """[N] log density of [N,2] values.

    Without source_scale, values and density are normalized. With an explicit
    positive source_scale, values are in source coordinates and the returned
    log density includes -2*log(source_scale). Packet parameters remain normalized.
    """
    logalpha, mean, chol = _step(params)
    logalpha, mean, chol = [v.to(dtype=torch.float64) for v in (logalpha, mean, chol)]
    value = torch.as_tensor(value, dtype=torch.float64, device=mean.device)
    if value.shape != (len(mean), STEP_DIM):
        raise ValueError('Expected value [N,2]')
    _finite(value, 'density value')
    jacobian = 0.
    if source_scale is not None:
        scale = _source_scale(source_scale, len(mean), mean.dtype, mean.device)
        value = value / scale[:, None]
        jacobian = STEP_DIM * torch.log(scale)
    error = torch.linalg.solve_triangular(chol, (value[:, None] - mean)[..., None], upper=False).squeeze(-1)
    component = (logalpha - math.log(2 * math.pi)
                 - torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
                 - .5 * error.square().sum(-1))
    result = torch.logsumexp(component, -1) - jacobian
    _finite(result, 'log density')
    return result


def draw_numpy(params, uniform, normal, source_scale):
    """Use supplied u[N]/z[N,2]; never obtain random numbers internally.

    Returns (source_increment[N,2], evidence). A categorical component is
    selected for THIS tick, not retained across the six-tick parent packet.
    All density parameters in evidence remain normalized source coordinates.
    """
    def array(v):
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().numpy().astype(np.float64)
        return np.asarray(v, dtype=np.float64)
    logalpha, mean, chol = [array(v) for v in params]
    n = len(logalpha)
    if logalpha.shape != (n, COMPONENTS) or mean.shape != (n, COMPONENTS, STEP_DIM) or chol.shape != (n, COMPONENTS, STEP_DIM, STEP_DIM):
        raise ValueError('Invalid current-step parameter shapes')
    uniform, normal = array(uniform), array(normal)
    scale = np.broadcast_to(array(source_scale), (n,))
    if uniform.shape != (n,) or normal.shape != (n, STEP_DIM):
        raise ValueError('Expected uniform[N], normal[N,2]')
    if not all(np.isfinite(v).all() for v in [logalpha, mean, chol, uniform, normal, scale]):
        raise FloatingPointError('Nonfinite saved draw inputs; no retry')
    if not ((uniform >= 0).all() and (uniform < 1).all() and (scale > 0).all()):
        raise ValueError('Require u in [0,1), source_scale>0')
    if not (np.diagonal(chol, axis1=-2, axis2=-1) > 0).all() or not (chol[..., 0, 1] == 0).all():
        raise ValueError('Invalid conditional Cholesky')
    weight = np.exp(logalpha - logalpha.max(-1, keepdims=True))
    weight /= weight.sum(-1, keepdims=True)
    cumulative = weight.cumsum(-1); cumulative[:, -1] = 1.
    # Right-continuous inverse-CDF convention also skips a zero-weight first
    # component when a supplied test tape contains exactly u=0.
    component = (uniform[:, None] >= cumulative).sum(-1)
    rows = np.arange(n)
    normalized = mean[rows, component] + np.einsum('nij,nj->ni', chol[rows, component], normal)
    source = normalized * scale[:, None]
    if not np.isfinite(source).all():
        raise FloatingPointError('Nonfinite actual increment; retain, no clipping or retry')
    evidence = {'logalpha': logalpha, 'mu': mean, 'cholesky': chol,
                'uniform': uniform, 'normal': normal, 'component': component,
                'normalized_draw': normalized, 'source_scale': scale}
    return source, evidence
