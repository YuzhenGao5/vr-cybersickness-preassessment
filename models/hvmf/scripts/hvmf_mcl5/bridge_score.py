"""Native human density of the conditioned-packet plus frozen DENSE process.

The same bound original x0 and causal current_features are used. The observed
six increments and every conditional prefix use human_source float64, not the
legacy float32 normalized labels. No model calls or writes occur on import.
"""
from m5common import *
import torch

engine = module('MCL5_bridge_score_engine', CODE/'bridge_engine.py')
prob = engine.prob
bridge = engine.bridge


def human_loss(prior, head, calibrator, real, ids, radius, details=False, ledger=None):
    """Mean native 12D NLL/12; details returns per-row candidate,DENSE NLL.

    Caller owns the bound cache, split authorization and grad/no-grad context.
    This routine never changes module modes, parameters, data or random state.
    Only calibrator parameters can receive gradients; DENSE remains frozen.
    """
    engine.require_frozen(prior, head)
    ids = np.asarray(ids, dtype=np.int64)
    assert ids.ndim == 1 and len(ids) > 0
    scale = float(real['source_scale'])
    assert np.isfinite(scale) and scale > 0 and np.isfinite(radius) and radius > 0
    device = next(prior.parameters()).device
    x = torch.as_tensor(real['x0'][ids], device=device)
    truth = torch.as_tensor(real['human_source'][ids], device=device, dtype=torch.float64)
    assert truth.shape == (len(ids), 6, 2) and real['human_source'].dtype == np.float64
    with torch.no_grad():
        unconditioned = tuple(v.detach().double() for v in prior(x))
    packet = bridge.condition_packet(unconditioned, x, scale, radius, calibrator)
    values = []; dense_values = []
    for phase in range(6):
        prefix = truth[:, :phase].reshape(len(ids), -1)/scale
        conditional = prob.conditional(packet, prefix)
        features = torch.as_tensor(real['current_features'][ids, phase], device=device)
        new, residual = prob.adapt(head, features, conditional, return_residual=True)
        assert not residual.requires_grad
        values.append(prob.mixture_log_prob2(new, truth[:, phase], source_scale=scale))
        if details:
            with torch.no_grad():
                dense_conditional = prob.conditional(unconditioned, prefix)
                dense = prob.adapt(head, features, dense_conditional)
                dense_values.append(prob.mixture_log_prob2(dense, truth[:, phase], source_scale=scale))
    native = -torch.stack(values, 1).sum(1)
    if ledger is not None:
        counts = [('human_prior_forward_rows', len(ids)),
                  ('human_conditioned_packet_rows', int((x[:, 96:100].argmax(-1) >= 2).sum())),
                  ('human_feedback_head_rows', len(ids)*6),
                  ('human_step_density_rows', len(ids)*6),
                  ('human_reference_feedback_head_rows', len(ids)*6 if details else 0),
                  ('human_reference_density_rows', len(ids)*6 if details else 0)]
        for key, count in counts:
            ledger[key] = ledger.get(key, 0)+count
    return (native, -torch.stack(dense_values, 1).sum(1)) if details else native.mean()/12
