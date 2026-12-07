"""MCL3-L normalized joint distributions and selective function estimators.

Importing this module does not load a checkpoint, instantiate a model, sample,
or write an artifact. All displacement distributions use the frozen FULL_FIT
source scale. Teacher samples are evidence for a distribution, not human labels.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

DIM = 12
COMPONENTS = 3
INPUTS = 100
FLEX_LOG_SCALE_BOUND = 1.5


class AdaptedGMM(nn.Module):
    """Frozen parent plus a zero-output 100 -> 64 tanh residual network."""

    def __init__(self, parent, architecture, seed):
        super().__init__()
        if architecture not in ("SHARED", "FLEX"):
            raise ValueError(architecture)
        self.parent = parent.eval().requires_grad_(False)
        self.architecture = architecture
        self.initialization_seed = int(seed)
        # Restore the process CPU RNG after initialization. Do not reset CUDA
        # streams or let different loss arms consume different initialization.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.adapter = nn.Sequential(
                nn.Linear(INPUTS, 64), nn.Tanh(),
                nn.Linear(64, DIM if architecture == "SHARED" else 75),
            )
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def adapter_parameters(self):
        return self.adapter.parameters()

    def adapter_state(self):
        return {k: v.detach().cpu().clone()
                for k, v in self.adapter.state_dict().items()}

    def forward(self, x):
        if x.shape[-1] != INPUTS:
            raise ValueError(f"Expected 100 features, got {tuple(x.shape)}")
        lp, mu, chol = self.parent(x)
        residual = self.adapter((x - self.parent.center) / self.parent.scale)
        if self.architecture == "SHARED":
            return lp, mu + residual[:, None, :], chol
        residual = residual.reshape(-1, COMPONENTS, 25)
        logits = F.log_softmax(lp + residual[..., 0], dim=-1)
        means = mu + residual[..., 1:13]
        diagonal = torch.exp(FLEX_LOG_SCALE_BOUND * torch.tanh(residual[..., 13:25]))
        # D L, not L D: positive row scaling preserves each component's
        # correlation matrix, while its covariance becomes D Sigma D.
        return logits, means, diagonal[..., :, None] * chol


def mixture_log_prob(params, y):
    """Exact normalized 12D GMM log density with broadcastable leading axes.

    The caller inserts a sample axis into params when y has multiple paths:
    lp[..., None, :], mu[..., None, :, :], L[..., None, :, :, :].
    """
    lp, mu, chol = params
    residual = torch.linalg.solve_triangular(
        chol, (y[..., None, :] - mu)[..., None], upper=False,
    ).squeeze(-1)
    component = (lp - 0.5 * DIM * math.log(2 * math.pi)
                 - torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
                 - 0.5 * residual.square().sum(-1))
    return torch.logsumexp(component, dim=-1)


def joint_nll(model, x, y):
    """Per-path joint NLL; the training objective divides this by 12."""
    return -mixture_log_prob(model(x), y)


def pair_parameters(model, pair_x):
    """[C,2,100] -> three tensors retaining [context, goal, component]."""
    if pair_x.ndim != 3 or pair_x.shape[1:] != (2, INPUTS):
        raise ValueError(f"Invalid goal-pair features: {tuple(pair_x.shape)}")
    size = len(pair_x)
    lp, mu, chol = model(pair_x.reshape(-1, INPUTS))
    return (lp.reshape(size, 2, COMPONENTS),
            mu.reshape(size, 2, COMPONENTS, DIM),
            chol.reshape(size, 2, COMPONENTS, DIM, DIM))


def terminal_chord_speed(normalized_paths):
    """Last three chord speeds in source_scale / 0.1 units, norm first."""
    if normalized_paths.shape[-2:] != (6, 2):
        raise ValueError(tuple(normalized_paths.shape))
    vectors = torch.stack([
        normalized_paths[..., 1:4, :].sum(-2),
        normalized_paths[..., 2:5, :].sum(-2),
        normalized_paths[..., 3:6, :].sum(-2),
    ], dim=-2)
    return torch.linalg.vector_norm(vectors, dim=-1) / 3.0


def functions(normalized_paths):
    """F=[endpoint_XZ/(6s), chord_speed_4:6/(s/0.1)], shape [...,5]."""
    endpoint = normalized_paths.sum(-2) / 6.0
    return torch.cat([endpoint, terminal_chord_speed(normalized_paths)], -1)


def _context_scale(scale, context_count, dtype, device):
    scale = torch.as_tensor(scale, dtype=dtype, device=device)
    if scale.ndim == 0:
        scale = scale.expand(context_count)
    if scale.shape != (context_count,) or not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError("source_scale must be a finite positive scalar or [C]")
    return scale


def teacher_functions(source_paths, source_scale):
    """Source-coordinate [C,2,P,6,2] teacher paths -> [C,2,P,5]."""
    if source_paths.ndim != 5 or source_paths.shape[1] != 2 or source_paths.shape[-2:] != (6, 2):
        raise ValueError(tuple(source_paths.shape))
    scale = _context_scale(source_scale, len(source_paths), source_paths.dtype, source_paths.device)
    return functions(source_paths / scale[:, None, None, None, None])


def enumerated_samples(params, epsilon):
    """Component enumeration with two antithetic pairs per component.

    epsilon is [C,3,2,12]. It has no goal axis, so the two goals use CRN.
    Independent calls for groups A and B must receive independent epsilon.
    No categorical sample or component identification between models is used.
    """
    lp, mu, chol = params
    expected = (len(lp), COMPONENTS, 2, DIM)
    if tuple(epsilon.shape) != expected:
        raise ValueError(f"Expected epsilon {expected}, got {tuple(epsilon.shape)}")
    antithetic = torch.cat([epsilon, -epsilon], dim=-2)
    displacement = torch.einsum("cgkij,cksj->cgksi", chol, antithetic)
    return (mu[..., None, :] + displacement).reshape(len(lp), 2, COMPONENTS, 4, 6, 2)


def expected_functions(params, normalized_samples):
    """Analytic endpoint mean and Monte Carlo expectation of speed norms."""
    lp, mu, _ = params
    weight = lp.exp()
    component_speed = terminal_chord_speed(normalized_samples).mean(dim=-2)
    speed = (weight[..., None] * component_speed).sum(dim=2)
    component_endpoint = mu.reshape(len(mu), 2, COMPONENTS, 6, 2).sum(-2) / 6.0
    endpoint = (weight[..., None] * component_endpoint).sum(dim=2)
    return torch.cat([endpoint, speed], dim=-1)


def path_risks(normalized_paths, target, lower, upper, window, source_scale):
    """Per-path normalized task risks, before averaging over paths/components.

    Paths have shape [C,2,...,6,2]. Targets [C,2,2], bounds/window [C,2]
    are in source coordinates. Open interval boundaries affect success but
    not this continuous distance. These risks are not success probabilities.
    """
    count = len(normalized_paths)
    if target.shape != (count, 2, 2) or lower.shape != (count, 2) or upper.shape != (count, 2) or window.shape != (count, 2):
        raise ValueError("Task arrays must retain [context, two goals]")
    if not bool(((window == 1) | (window == 3)).all()):
        raise ValueError("Only the inherited terminal windows 1 and 3 are supported")
    scale = _context_scale(source_scale, count, normalized_paths.dtype, normalized_paths.device)
    extra = normalized_paths.ndim - 4
    target_scaled = (target / scale[:, None, None]).reshape(count, 2, *([1] * extra), 2)
    endpoint_risk = torch.linalg.vector_norm(normalized_paths.sum(-2) - target_scaled, dim=-1) / 6.0
    speed = terminal_chord_speed(normalized_paths)
    shape = (count, 2, *([1] * extra), 1)
    lo = (lower * 0.1 / scale[:, None]).reshape(shape)
    hi = (upper * 0.1 / scale[:, None]).reshape(shape)
    gap = torch.clamp(lo - speed, min=0) + torch.clamp(speed - hi, min=0)
    phases = torch.arange(3, device=speed.device)
    mask = phases >= (3 - window)[..., None]
    mask = mask.reshape(count, 2, *([1] * extra), 3)
    temporal_risk = (gap * mask).sum(-1) / window.reshape(count, 2, *([1] * extra))
    return endpoint_risk, temporal_risk


def teacher_statistics(source_paths, source_scale, target, lower, upper, window):
    """Fixed finite-MC labels; standard errors use paths, not individual ticks."""
    if source_paths.shape[2] < 2:
        raise ValueError("At least two teacher paths are needed for a sample SE")
    scale = _context_scale(source_scale, len(source_paths), source_paths.dtype, source_paths.device)
    paths = source_paths / scale[:, None, None, None, None]
    means = functions(paths).mean(dim=2)
    spatial, temporal = path_risks(paths, target, lower, upper, window, scale)
    summary = {"function_mean": means, "response_delta": means[:, 1] - means[:, 0]}
    for name, values in (("spatial", spatial), ("temporal", temporal)):
        summary[name + "_mean"] = values.mean(dim=2)
        summary[name + "_se"] = values.std(dim=2, unbiased=True) / math.sqrt(values.shape[2])
    return summary


def selective_estimates(params, epsilon_a, epsilon_b, teacher_delta,
                        target, lower, upper, window, source_scale):
    """Unbiased product estimator conditional on the fixed teacher labels.

    The product can be negative in a minibatch and is deliberately not clipped.
    Independence is required between A/B, not between goals within each group.
    """
    if epsilon_a.data_ptr() == epsilon_b.data_ptr():
        raise ValueError("A/B noise groups must be independent, not the same tensor")
    samples_a = enumerated_samples(params, epsilon_a)
    samples_b = enumerated_samples(params, epsilon_b)
    mean_a = expected_functions(params, samples_a)
    mean_b = expected_functions(params, samples_b)
    delta_a = mean_a[:, 1] - mean_a[:, 0]
    delta_b = mean_b[:, 1] - mean_b[:, 0]
    loss = ((delta_a - teacher_delta) * (delta_b - teacher_delta)).mean()
    weight = params[0].exp()
    risks = []
    for samples in (samples_a, samples_b):
        spatial, temporal = path_risks(samples, target, lower, upper, window, source_scale)
        risks.append(tuple((weight * values.mean(dim=-1)).sum(dim=2)
                           for values in (spatial, temporal)))
    return {"response_loss": loss, "delta_a": delta_a, "delta_b": delta_b,
            "mean_a": mean_a, "mean_b": mean_b,
            "spatial_risk": (risks[0][0] + risks[1][0]) / 2,
            "temporal_risk": (risks[0][1] + risks[1][1]) / 2}
