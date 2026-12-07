"""Read-only process scoring for HVMF V1.2; never trains or changes V1.1.

``evaluate`` retains V1.1 under ``base`` and returns only additional feature
columns under ``features``. NaN denotes unavailable, never a fabricated zero.
Participant aggregation and paired uncertainty are the caller's responsibility;
the frozen JSON protocol specifies support and inference rules.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[2]
BASE_FILE = ROOT / 'results/human_view_motion_foundation/v2/evidence/score_features.py'
# Compile directly: importing this module must not write __pycache__ into a seal.
import types
base = types.ModuleType('hvmf_v11_readonly_score_features')
base.__file__ = str(BASE_FILE)
exec(compile(BASE_FILE.read_text(encoding='utf-8-sig'), str(BASE_FILE), 'exec'), base.__dict__)
BASE_SHA256 = hashlib.sha256(BASE_FILE.read_bytes()).hexdigest()
fair_path = base.fair_path
DT = .1
LOW = .05
TURN_RATE = np.pi / 6
REVERSAL_ANGLE = 5 * np.pi / 6
LAGS = (1, 3, 6, 12)
INTERVALS = ((0, 6), (6, 12), (12, 24), (24, 36), (36, 100))
PROFILE_OFFSETS = np.arange(-6, 7)


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _mean(x, axis=-1):
    return base.finite_mean(x, axis=axis)


def _runs(labels):
    """Maximal nonzero constant-label runs; zeros split runs."""
    labels = np.asarray(labels)
    if not len(labels):
        return []
    changes = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1], True])
    return [(int(a), int(b), int(labels[a])) for a, b in zip(changes[:-1], changes[1:]) if labels[a] != 0]


def _weighted_quantiles(x, weight, levels):
    order = np.argsort(x, kind='stable')
    x, weight = x[order], weight[order]
    cum = np.cumsum(weight)
    # The inverse weighted empirical CDF, with no invented interpolation.
    return x[np.minimum(np.searchsorted(cum, np.asarray(levels) * cum[-1], side='left'), len(x)-1)]


def fit_speed_bins(paths_by_person: Mapping[str, Sequence[np.ndarray]]):
    """Train-only bin fit; metadata is explicit so the caller can freeze provenance.

    Caller must provide exactly an outer-training partition, never held-out
    trajectories. An ndarray value is interpreted as one trajectory.
    """
    values, weights, support = [], [], {}
    for person in sorted(paths_by_person):
        paths = paths_by_person[person]
        if isinstance(paths, np.ndarray):
            paths = [paths]
        blocks = []
        for path in paths:
            p = np.asarray(path, dtype=float)
            if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
                raise ValueError('Speed bins require finite source-world XZ paths only')
            speed = np.linalg.norm(p[3:] - p[:-3], axis=1) / (3*DT)
            blocks.append(speed[speed > LOW])
        x = np.concatenate(blocks) if blocks else np.empty(0)
        support[str(person)] = int(len(x))
        if len(x):
            values.append(x)
            weights.append(np.full(len(x), 1. / len(x)))
    if not values:
        return {'edges': None, 'status': 'INSUFFICIENT_TRAINING_DIRECTION_SUPPORT',
                'persons': sorted(paths_by_person), 'valid_chord_counts': support,
                'quantile_definition': 'inverse participant-balanced empirical CDF'}
    q = _weighted_quantiles(np.concatenate(values), np.concatenate(weights), [1/3, 2/3])
    return {'edges': [LOW, float(q[0]), float(q[1]), None], 'status': 'FITTED_TRAINING_ONLY',
            'persons': sorted(paths_by_person), 'valid_chord_counts': support,
            'persons_with_valid_chords': len(values),
            'quantile_definition': 'inverse participant-balanced empirical CDF; None upper edge is infinity'}


def _resolve_bins(speed_bins):
    if speed_bins is None:
        return None
    if isinstance(speed_bins, dict):
        speed_bins = speed_bins.get('edges')
    if speed_bins is None:
        return None
    edges = np.array([np.inf if x is None else x for x in speed_bins], dtype=float)
    if edges.shape != (4,) or edges[0] != LOW or not np.isposinf(edges[-1]) or np.any(np.diff(edges) < 0):
        raise ValueError('Expected training-fitted [0.05, q1, q2, infinity] edges')
    return edges


def evaluate(history, future, speed_bins=None):
    history, future = np.asarray(history, float), np.asarray(future, float)
    if future.ndim != 4 or future.shape[-1] != 2 or future.shape[2] < 1:
        raise ValueError('future must have shape [queries,members,horizon,2]')
    n, m, h, _ = future.shape
    if history.shape != (n, 21, 2):
        raise ValueError('history must have shape [queries,21,2]')
    bins = _resolve_bins(speed_bins)
    old = base.derive(history, future)
    full = np.concatenate((np.broadcast_to(history[:, None], (n, m, 21, 2)), future), axis=2)
    chord = (full[:, :, 3:] - full[:, :, :-3]) / (3*DT)
    cs = np.linalg.norm(chord, axis=-1)
    valid_all = np.isfinite(cs) & (cs > LOW)
    theta_all = np.where(valid_all, np.arctan2(chord[..., 1], chord[..., 0]), np.nan)
    delta_all = wrap_angle(theta_all[:, :, 1:] - theta_all[:, :, :-1])
    # chord index17 is anchor,18 is first future; delta index17 is first future.
    theta, csp, valid = theta_all[:, :, 18:], cs[:, :, 18:], valid_all[:, :, 18:]
    delta = delta_all[:, :, 17:]
    rate = delta / DT
    rate_abs = np.abs(rate)
    pairvalid = np.isfinite(delta)
    average_chord_speed = (cs[:, :, 17:-1] + csp) / 2
    curvature = np.divide(np.abs(delta), average_chord_speed * DT,
                          out=np.full(delta.shape, np.nan), where=pairvalid)
    unit = np.divide(chord[:, :, 18:], csp[..., None], out=np.full((n, m, h, 2), np.nan),
                     where=valid[..., None])
    a = old['signals']['a']
    lateral = unit[..., 0] * a[..., 1] - unit[..., 1] * a[..., 0]
    speed, accel, jerk, tang = (old['signals'][k] for k in ('speed', 'acceleration', 'jerk', 'tangential_acceleration'))
    feats = {}
    def put(name, value):
        arr = np.asarray(value, float)
        if arr.shape != (n, m):
            raise ValueError((name, arr.shape, (n, m)))
        feats[name] = arr
    for name, value in [
        ('chord_direction_valid_fraction', valid.mean(axis=2)),
        ('chord_direction_pair_valid_fraction', pairvalid.mean(axis=2)),
        ('chord_direction_change_signed_mean', _mean(delta)),
        ('chord_direction_change_abs_mean', _mean(np.abs(delta))),
        ('chord_direction_rate_abs_mean', _mean(rate_abs)),
        ('chord_direction_rate_abs_q95', base.finite_quantile(rate_abs, .95)),
        ('chord_curvature_mean', _mean(curvature)),
        ('lateral_acceleration_signed_mean', _mean(lateral)),
        ('lateral_acceleration_abs_mean', _mean(np.abs(lateral))),
        ('seam_acceleration', accel[:, :, 0]),
        ('interior_acceleration_mean', _mean(accel[:, :, 1:])),
        ('interior_jerk_mean', _mean(jerk[:, :, 1:])),
        ('chord_direction_world_cos', _mean(np.cos(theta))),
        ('chord_direction_world_sin', _mean(np.sin(theta))),
    ]:
        put(name, value)
    corr_support = {}
    for lag in LAGS:
        corr = np.full((n, m), np.nan)
        count = np.zeros((n, m), dtype=int)
        if h >= max(12, 2*lag+1):
            vals = np.cos(wrap_angle(theta[:, :, lag:] - theta[:, :, :-lag]))
            count = np.isfinite(vals).sum(axis=2)
            corr = np.where(count >= 6, _mean(vals), np.nan)
        put(f'chord_direction_corr_lag{lag}', corr)
        corr_support[f'lag{lag}'] = count
    world_counts = np.zeros((n, m, 12), dtype=int)
    for k in range(12):
        lo, hi = -np.pi + k*np.pi/6, -np.pi + (k+1)*np.pi/6
        inbin = valid & (theta >= lo) & ((theta < hi) if k < 11 else (theta <= hi))
        world_counts[..., k] = inbin.sum(axis=2)
    world_prob = np.divide(world_counts, world_counts.sum(axis=2, keepdims=True),
                           out=np.full((n, m, 12), np.nan), where=world_counts.sum(axis=2, keepdims=True)>0)
    joint_counts = np.zeros((n, m, 3, 3), dtype=int)
    joint_prob = np.full((n, m, 3, 3), np.nan)
    bin_support = {}
    for b in range(3):
        mask = np.zeros(pairvalid.shape, bool)
        # Bin fitting uses chord speed; use current chord here (the conditioning speed).
        if bins is not None:
            mask = pairvalid & (csp >= bins[b]) & (csp < bins[b+1])
        put(f'direction_rate_abs_speed_bin{b}', _mean(np.where(mask, rate_abs, np.nan)))
        bin_support[f'speed_bin{b}'] = mask.sum(axis=2)
        for k, (lo, hi) in enumerate(((0., np.pi/6), (np.pi/6, np.pi/2), (np.pi/2, np.inf))):
            joint_counts[:, :, b, k] = (mask & (rate_abs >= lo) & (rate_abs < hi)).sum(axis=2)
    total = joint_counts.sum(axis=(2, 3), keepdims=True)
    joint_prob = np.divide(joint_counts, total, out=joint_prob, where=total>0)
    for b, (lo, hi) in enumerate(((0., np.pi/6), (np.pi/6, np.pi/2), (np.pi/2, np.inf))):
        mask = pairvalid & (rate_abs >= lo) & (rate_abs < hi)
        put(f'chord_speed_direction_rate_bin{b}', _mean(np.where(mask, csp, np.nan)))
        bin_support[f'direction_rate_bin{b}'] = mask.sum(axis=2)

    # Geometric turns and reversals are evaluation events, never inputs.
    turnlabels = np.where(np.isfinite(delta_all) & (np.abs(delta_all/DT) >= TURN_RATE), np.sign(np.nan_to_num(delta_all)), 0).astype(np.int8)
    rev_all = np.abs(wrap_angle(theta_all[:, :, 3:] - theta_all[:, :, :-3])) >= REVERSAL_ANGLE
    rev_future = rev_all[:, :, 15:]  # chord18 minus chord15 is first generated point.
    v_all = np.diff(full, axis=2) / DT
    speed_all = np.linalg.norm(v_all, axis=-1)
    tang_all = np.diff(speed_all, axis=2) / DT
    coord_scale = np.maximum(1., np.max(np.abs(full), axis=(2, 3)))
    roundoff = 128*np.finfo(float).eps*coord_scale/(DT*DT)
    acceleration_labels = np.where(tang_all > roundoff[..., None], 1,
                                    np.where(tang_all < -roundoff[..., None], -1, 0)).astype(np.int8)
    current_acc_labels = acceleration_labels[:, :, 19:]
    signpairs = (current_acc_labels[:, :, 1:] != 0) & (current_acc_labels[:, :, :-1] != 0)
    switches = current_acc_labels[:, :, 1:] != current_acc_labels[:, :, :-1]
    put('acceleration_sign_switch_fraction', _mean(np.where(signpairs, switches, np.nan)))
    event_feature_names = (
        'turn_complete_duration_mean', 'turn_complete_count', 'turn_event_count', 'turn_onset_count',
        'turn_right_censored_count', 'turn_anchor_continuing_count', 'reversal_events_per_second',
        'reversal_anchor_continuing_count',
        'reversal_event_count', 'acceleration_complete_duration_mean', 'deceleration_complete_duration_mean',
        'acceleration_complete_count', 'deceleration_complete_count', 'low_entry_during_future_count',
        'low_anchor_continuing_count', 'low_right_censored_count', 'low_complete_count',
        'direction_change_across_low_abs', 'direction_change_across_low_count',
        'turn_profile_speed_change', 'reversal_profile_speed_change',
        'turn_profile_count', 'reversal_profile_count')
    for name in event_feature_names:
        put(name, np.zeros((n, m)) if name.endswith('count') or name.endswith('per_second') else np.full((n, m), np.nan))
    turns, reversals, acc_runs, low_directions = [], [], [], []
    profile_values = {'turn_speed': [], 'turn_tangential_acceleration': [], 'reversal_speed': [], 'reversal_tangential_acceleration': []}
    profile_ids = {'turn': [], 'reversal': []}
    low_by_member = {}
    for row in old['events']:
        low_by_member.setdefault((int(row[0]), int(row[1])), []).append(row)
    for qi in range(n):
        for mi in range(m):
            if not old['supported'][qi, mi]:
                continue
            td = []
            turn_speeds, rev_speeds = [], []
            labels = turnlabels[qi, mi, 17:]
            prior = int(turnlabels[qi, mi, 16])
            for start, end, sign in _runs(labels):
                previous_ticks = 0
                if start == 0 and prior == sign:
                    for old_label in turnlabels[qi, mi, :17][::-1]:
                        if old_label != sign:
                            break
                        previous_ticks += 1
                if end-start+previous_ticks < 3:
                    continue
                onset = (start > 0) or prior != sign
                right = end == h
                complete = onset and not right
                turns.append((qi, mi, start, end, end-start, int(complete), int(onset), int(right), sign))
                feats['turn_event_count'][qi, mi] += 1
                feats['turn_onset_count'][qi, mi] += int(onset)
                feats['turn_right_censored_count'][qi, mi] += int(right)
                feats['turn_anchor_continuing_count'][qi, mi] += int(not onset)
                if complete:
                    td.append((end-start)*DT)
                if onset and start >= 6 and start+6 < h:
                    sl = start+PROFILE_OFFSETS
                    profile_values['turn_speed'].append(speed[qi, mi, sl])
                    profile_values['turn_tangential_acceleration'].append(tang[qi, mi, sl])
                    profile_ids['turn'].append((qi, mi, start))
                    turn_speeds.append(speed[qi, mi, start+6]-speed[qi, mi, start-6])
            if td:
                feats['turn_complete_duration_mean'][qi, mi] = np.mean(td)
            feats['turn_complete_count'][qi, mi] = len(td)
            for start, end, _ in _runs(rev_future[qi, mi].astype(np.int8)):
                if start == 0 and rev_all[qi, mi, 14]:
                    # Its first detection preceded the anchor: not a new reversal.
                    feats['reversal_anchor_continuing_count'][qi, mi] += 1
                    continue
                reversals.append((qi, mi, start, end))
                feats['reversal_event_count'][qi, mi] += 1
                if start >= 6 and start+6 < h:
                    sl = start+PROFILE_OFFSETS
                    profile_values['reversal_speed'].append(speed[qi, mi, sl])
                    profile_values['reversal_tangential_acceleration'].append(tang[qi, mi, sl])
                    profile_ids['reversal'].append((qi, mi, start))
                    rev_speeds.append(speed[qi, mi, start+6]-speed[qi, mi, start-6])
            feats['reversal_events_per_second'][qi, mi] = feats['reversal_event_count'][qi, mi]/(h*DT)
            feats['turn_profile_count'][qi, mi] = len(turn_speeds)
            feats['reversal_profile_count'][qi, mi] = len(rev_speeds)
            if turn_speeds:
                feats['turn_profile_speed_change'][qi, mi] = np.mean(turn_speeds)
            if rev_speeds:
                feats['reversal_profile_speed_change'][qi, mi] = np.mean(rev_speeds)
            ad = {1: [], -1: []}
            for start, end, sign in _runs(current_acc_labels[qi, mi]):
                onset = start > 0 or int(acceleration_labels[qi, mi, 18]) != sign
                complete = onset and end < h
                acc_runs.append((qi, mi, start, end, sign, int(complete), int(onset), int(end==h)))
                if complete:
                    ad[sign].append((end-start)*DT)
            for sign, label in ((1, 'acceleration'), (-1, 'deceleration')):
                feats[f'{label}_complete_count'][qi, mi] = len(ad[sign])
                if ad[sign]:
                    feats[f'{label}_complete_duration_mean'][qi, mi] = np.mean(ad[sign])
            dl = []
            for row in low_by_member.get((qi, mi), []):
                _, _, start, end, _, complete, onset, right = row
                feats['low_entry_during_future_count'][qi, mi] += int(onset)
                feats['low_anchor_continuing_count'][qi, mi] += int(not onset)
                feats['low_right_censored_count'][qi, mi] += int(right)
                feats['low_complete_count'][qi, mi] += int(complete)
                if onset and end < h:
                    before, after = theta_all[qi, mi, 17+start], theta_all[qi, mi, 18+end]
                    angle = wrap_angle(after-before)
                    if np.isfinite(angle):
                        low_directions.append((qi, mi, start, end, angle))
                        dl.append(abs(angle))
            feats['direction_change_across_low_count'][qi, mi] = len(dl)
            if dl:
                feats['direction_change_across_low_abs'][qi, mi] = np.mean(dl)

    for start, end in INTERVALS:
        for label, arr in (('speed', speed), ('acceleration', accel), ('jerk', jerk),
                           ('low_fraction', old['low']), ('direction_valid_fraction', valid.astype(float))):
            put(f'drift_{start:03d}_{end:03d}_{label}',
                _mean(arr[:, :, start:end]) if h >= end else np.full((n, m), np.nan))
    for label, arr in (('speed', speed), ('acceleration', accel), ('jerk', jerk), ('low_fraction', old['low'])):
        put('fully_generated_history_'+label,
            _mean(arr[:, :, 20:]) if h > 20 else np.full((n, m), np.nan))
    tang_freq, tang_psd = np.empty(0), np.empty((n, m, 0))
    fraction, power = np.full((n, m), np.nan), np.full((n, m), np.nan)
    if h >= 36:
        tang_freq, tang_psd = welch(tang, fs=10, nperseg=min(32, h), noverlap=min(32, h)//2,
                                   axis=2, detrend='constant', scaling='density')
        df = tang_freq[1]-tang_freq[0]
        power = tang_psd.sum(axis=2)*df
        high = tang_psd[:, :, tang_freq>2].sum(axis=2)*df
        fraction = np.divide(high, power, out=np.full((n, m), np.nan), where=power>roundoff**2)
    put('tangential_psd_total', power)
    put('tangential_psd_above2hz_fraction', fraction)
    names = list(feats)
    features = np.stack([feats[name] for name in names], axis=-1)
    features[~old['supported']] = np.nan
    signals = {'chord_speed': csp, 'chord_direction': theta, 'chord_direction_change': delta,
               'chord_direction_rate': rate, 'chord_direction_rate_abs': rate_abs,
               'chord_curvature': curvature, 'lateral_acceleration': lateral,
               'lateral_acceleration_abs': np.abs(lateral),
               'interior_acceleration': accel[:, :, 1:], 'interior_jerk': jerk[:, :, 1:]}
    for arr in signals.values():
        arr[~old['supported']] = np.nan
    world_prob[~old['supported']] = np.nan
    joint_prob[~old['supported']] = np.nan
    return {
        'features': features, 'feature_names': names, 'signals': signals,
        'base': old, 'base_feature_names': list(base.FEATURE_NAMES), 'base_source_sha256': BASE_SHA256,
        'direction_world_counts': world_counts, 'direction_world_probability': world_prob,
        'speed_direction_joint_counts': joint_counts, 'speed_direction_joint_probability': joint_prob,
        'speed_bins': bins,
        'events': {'turn': np.asarray(turns, dtype=np.int64).reshape(-1, 9),
                   'reversal': np.asarray(reversals, dtype=np.int64).reshape(-1, 4),
                   'acceleration_runs': np.asarray(acc_runs, dtype=np.int64).reshape(-1, 8),
                   'low': old['events'],
                   'low_direction': np.asarray(low_directions, dtype=float).reshape(-1, 5)},
        'event_columns': {
            'turn': ['query', 'member', 'start', 'end_exclusive', 'ticks', 'complete', 'onset_in_future', 'right_censored', 'sign'],
            'reversal': ['query', 'member', 'first_detection', 'end_exclusive'],
            'acceleration_runs': ['query', 'member', 'start', 'end_exclusive', 'sign', 'complete', 'onset_in_future', 'right_censored'],
            'low': ['query', 'member', 'start', 'end_exclusive', 'ticks', 'complete', 'onset_in_future', 'right_censored'],
            'low_direction': ['query', 'member', 'low_start', 'low_end_exclusive', 'signed_circular_difference']},
        'profiles': {**{k: np.asarray(v, dtype=float).reshape(-1, 13) for k, v in profile_values.items()},
                     **{k+'_ids': np.asarray(v, dtype=np.int64).reshape(-1, 3) for k, v in profile_ids.items()},
                     'offset_steps': PROFILE_OFFSETS.copy()},
        'tangential_psd_frequency': tang_freq, 'tangential_psd': tang_psd,
        'support': {'trajectory_finite': old['supported'], 'direction_valid_ticks': valid.sum(axis=2),
                    'direction_valid_pairs': pairvalid.sum(axis=2), 'direction_correlation_pairs': corr_support,
                    'speed_direction_bins': bin_support, 'joint_bins_fitted': bins is not None,
                    'event_minimum_rule': '>=5 events from >=3 distinct queries/person; >=12 paired persons for group evidence'},
    }


def feature_map(result, include_base=True):
    """Convenience name -> [N,M] mapping; names are collision checked."""
    out = {name: result['features'][..., i] for i, name in enumerate(result['feature_names'])}
    if include_base:
        for i, name in enumerate(result['base_feature_names']):
            if name in out:
                raise ValueError('Feature collision: '+name)
            out[name] = result['base']['features'][..., i]
    return out


def classify_family(key_comparisons):
    """Apply the predeclared conservative descriptive family rule.

    Input each required key: {'supported':bool, 'ci95':[lower,upper]}.
    These are CIs of GRU-minus-AR2 discrepancies from human, so lower is better.
    """
    if not key_comparisons or any(not row.get('supported', False) for row in key_comparisons.values()):
        return 'INSUFFICIENT_SUPPORT'
    cis = np.array([row['ci95'] for row in key_comparisons.values()], dtype=float)
    if cis.shape[1:] != (2,) or not np.isfinite(cis).all():
        return 'INSUFFICIENT_SUPPORT'
    better, worse = np.any(cis[:, 1] < 0), np.any(cis[:, 0] > 0)
    if better and worse:
        return 'MIXED'
    if worse:
        return 'DEGRADATION'
    if better:
        return 'SUPPORTED_IMPROVEMENT'
    return 'UNRESOLVED'
