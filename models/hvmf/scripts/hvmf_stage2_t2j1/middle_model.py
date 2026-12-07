"""T2-J1 matched spatial-information middle layer; import is read-only."""
from j1common import *
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp

old = module('T2J1_CE1_frozen_speed_model', ROOT/'scripts/hvmf_stage2_ce1/subgoal_model.py')
ARMS = ('B', 'C')
PARAMETERS = 7305
ADDED = ('causal_chord_velocity_x', 'causal_chord_velocity_z', 'macro_target_x',
         'macro_target_z', 'remaining_target_x', 'remaining_target_z',
         'norm_remaining_div_remaining_seconds')
CLASS_CONTINUOUS = tuple(old.CONTINUOUS) + tuple(range(20, 27))
sample_numpy = old.sample_numpy
source_logprob = old.source_logprob
numpy_logprob = old.numpy_logprob
numpy_parameters = old.numpy_parameters
quantiles = old.quantiles
cdf = old.cdf
bounds = old.bounds
weights = old.weights


def extra_features(prefix, macro_target, remaining_target, remaining_ticks):
    h = np.asarray(prefix, float)
    assert h.ndim >= 2 and h.shape[-1] == 2 and h.shape[-2] >= 3
    shape = h.shape[:-2]
    vel = h[..., -3:, :].sum(axis=-2) / .3
    goal = np.broadcast_to(np.asarray(macro_target, float), shape + (2,))
    remaining = np.broadcast_to(np.asarray(remaining_target, float), shape + (2,))
    ticks = np.broadcast_to(np.asarray(remaining_ticks, float), shape)
    assert np.all(ticks > 0)
    demand = np.linalg.norm(remaining, axis=-1) / (.1 * ticks)
    out = np.concatenate([vel, goal, remaining, demand[..., None]], axis=-1)
    assert np.isfinite(out).all() and out.shape[-1] == 7
    return out


def organizer_features(x20, extra):
    x, ex = np.asarray(x20, float), np.asarray(extra, float)
    assert x.shape[-1] == 20 and ex.shape == x.shape[:-1] + (7,)
    return np.concatenate([x, ex], axis=-1)


def speed_features(x20, joint, extra):
    x = old.features(x20, joint)
    ex = np.asarray(extra, np.float32)
    assert ex.shape == x.shape[:-1] + (7,)
    return np.concatenate([x, ex], axis=-1)


def dataset():
    data = old.dataset()
    d = archive(CE1/'macro_to_local_subgoal_metadata.npz')
    spatial = archive(S1/'spatial_macro_metadata.npz')
    local = archive(CE1/'local_block_manifest.npz')
    mid, bid = data['macro_id'], data['local_block_id']
    phase = data['phase']
    assert np.array_equal(spatial['local_block_id'][mid, phase], bid)
    assert np.array_equal(local['joint'][bid], data['joint'])
    goal = spatial['actual_position'][mid]
    remain = spatial['remaining_before'][mid, phase]
    ticks = 24 - 6 * phase
    ex = extra_features(local['history'][bid, -3:], goal, remain, ticks)
    x20 = d['features'].reshape(-1, 20)
    data.update(x20=x20, extra=ex, x27=organizer_features(x20, ex),
                x39=speed_features(x20, data['joint'], ex), macro_target=goal,
                remaining_target=remain, remaining_ticks=ticks)
    assert len(data['target']) == 171784
    assert np.array_equal(data['x'], data['x39'][:, :32])
    return data


def class_normalization(data, people):
    w = weights(data, people)
    x = data['x27']
    center, scale = np.zeros(27), np.ones(27)
    for k in CLASS_CONTINUOUS:
        center[k] = np.sum(w*x[:, k])
        sd = np.sqrt(np.sum(w*(x[:, k]-center[k])**2))
        scale[k] = sd if sd > 1e-12 else 1.
    keep = w > 0
    return dict(center=center, scale=scale, fit_people=list(people),
                continuous_columns=CLASS_CONTINUOUS, blind_mask_after_normalization=list(range(22,27)),
                train_min=x[keep].min(0), train_max=x[keep].max(0))


def speed_normalization(data, part):
    f = part['fold']
    prior = read(CE1/'subgoal_normalization.json')['folds'][str(f)]
    center = np.r_[prior['center'], np.zeros(7)]
    scale = np.r_[prior['scale'], np.ones(7)]
    w = weights(data, part['inner_train'])
    x = data['x39'].astype(float)
    for k in range(32,39):
        center[k] = np.sum(w*x[:,k])
        sd = np.sqrt(np.sum(w*(x[:,k]-center[k])**2))
        scale[k] = sd if sd > 1e-12 else 1.
    keep = w > 0
    return dict(center=center, scale=scale, target_scale=prior['target_scale'],
                fit_people=part['inner_train'], old32_normalization_exact=True,
                blind_mask_after_normalization=list(range(34,39)),
                train_min=x[keep].min(0), train_max=x[keep].max(0),
                historical_normalization=binding(CE1/'subgoal_normalization.json'))


class Head(nn.Module):
    def __init__(self, norm, arm='C'):
        super().__init__()
        assert arm in ARMS
        self.arm, self.target_scale = arm, float(norm['target_scale'])
        torch.manual_seed(1701)
        self.first = nn.Linear(39,64)
        self.second = nn.Linear(64,64)
        self.last = nn.Linear(64,9)
        self.register_buffer('center', torch.as_tensor(norm['center'],dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(norm['scale'],dtype=torch.float32))
        assert sum(p.numel() for p in self.parameters()) == PARAMETERS

    def forward(self, x):
        z = (x-self.center)/self.scale
        if self.arm == 'B':
            z = z.clone(); z[:,34:39] = 0
        # Separate old/new affines preserve the old 32-column GEMM at zero extension.
        a = F.linear(z[:,:32],self.first.weight[:,:32],self.first.bias)
        a = a + F.linear(z[:,32:],self.first.weight[:,32:])
        return self.last(F.silu(self.second(F.silu(a)))).reshape(-1,3,3)


def initialized_head(fold, norm, arm):
    parent, rec = old.load_head(fold,'B','cpu')
    head = Head(norm,arm)
    with torch.no_grad():
        head.first.weight.zero_(); head.first.weight[:,:32].copy_(parent.first.weight)
        head.first.bias.copy_(parent.first.bias)
        head.second.load_state_dict(parent.second.state_dict())
        head.last.load_state_dict(parent.last.state_dict())
    assert torch.equal(head.center[:32],parent.center) and torch.equal(head.scale[:32],parent.scale)
    assert head.target_scale == parent.target_scale
    return head, parent, rec


@lru_cache(maxsize=8)
def class_parameters(fold,arm):
    m = read(OUT/'middle_training_manifest.json')
    assert m['status'] == 'COMPLETE'
    rec = m['classifiers'][f'{arm}_fold{int(fold)}']
    assert binding(OUT/rec['path']) == rec['binding']
    return read(OUT/rec['path'])


def probabilities_from_parameters(params, arm, x27):
    xx = np.asarray(x27,float)
    assert xx.ndim == 2 and xx.shape[1] == 27 and arm in ARMS
    out = np.zeros((len(xx),12))
    for state in (0,1):
        ids = np.flatnonzero(xx[:,0] == state)
        if not len(ids):continue
        p = params[str(state)]
        z = (xx[ids]-np.asarray(p['center']))/np.asarray(p['scale'])
        if arm == 'B':z[:,22:27] = 0
        logits = z@np.asarray(p['W']).T + np.asarray(p['intercept'])
        out[np.ix_(ids,p['classes'])] = np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
    assert np.isfinite(out).all() and np.allclose(out.sum(1),1,atol=1e-12,rtol=0)
    return out


def probabilities(fold,arm,x27):
    return probabilities_from_parameters(class_parameters(int(fold),arm),arm,x27)


def load_head(fold,arm,device='cpu'):
    m = read(OUT/'middle_training_manifest.json')
    assert m['status'] == 'COMPLETE'
    rec = m['speed_heads'][f'{arm}_fold{int(fold)}']
    assert binding(OUT/rec['checkpoint']) == rec['binding']
    ck = torch.load(OUT/rec['checkpoint'],map_location='cpu',weights_only=False)
    head = Head(ck['normalization'],arm).to(device)
    head.load_state_dict(ck['head']); head.eval().requires_grad_(False)
    return head,rec
