"""Frozen DENSE feedback after finite-noise packet conditioning.

Only the packet conditioning scalars are learnable. Request loops, six-tick
deadlines, current-history features and supplied random tapes are inherited.
Importing this module performs no model loading, generation or file writes.
"""
from m5common import *
import torch

m4 = module('MCL5_readonly_MCL4_bridge_engine', M4CODE/'engine.py')
bridge = module('MCL5_packet_conditioning', CODE/'bridge.py')
prob = m4.prob
numpy = m4.numpy
Evidence = m4.Evidence


def require_frozen(prior, head):
    if prior is None or head is None:
        raise ValueError('Both the matched frozen packet prior and DENSE head are required')
    for name, net in [('packet prior', prior), ('DENSE head', head)]:
        if any(p.requires_grad for p in net.parameters()) or net.training:
            raise ValueError(name+' must be eval() and requires_grad_(False)')


def calibrator_evidence(calibrator, size, radius):
    """Numeric, row-aligned state and actual noise multipliers, without draws."""
    with torch.no_grad():
        position, velocity = calibrator.multipliers()
        out = dict(calibrator_arm_code=np.full(size, {'POSITION': 0, 'JOINT': 1}[calibrator.arm], np.int8),
                   calibrator_radius=np.full(size, float(radius)),
                   calibrator_position_multiplier=np.broadcast_to(numpy(position), (size, 2)).copy())
        if velocity is not None:
            out['calibrator_velocity_multiplier'] = np.full(size, float(numpy(velocity)))
        for name, value in calibrator.state_dict().items():
            raw = numpy(value)
            out['calibrator_state_'+name.replace('.', '__')] = np.broadcast_to(raw, (size,)+raw.shape).copy()
    return out


class Runner(m4.Runner):
    def __init__(self, method, training=False, namespace=None, radius=None):
        super().__init__(method, training=training, namespace=namespace)
        self.radius = None if radius is None else float(radius)
        self._radius_override = radius is not None

    def load_parents(self, fold):
        parents, scale = super().load_parents(fold)
        if not self._radius_override:
            path = BASE/'hvmf_stage2_t2s1_spatial_goal_v1/spatial_local_metadata.npz'
            self.radius = float(arrays(path, ['radii'])['radii'][fold])
        return parents, scale

    def _draw(self, evidence, model, parents, scale, history, classes, goal,
              position, lo, hi, lop, hip, window, mode, uniform, normal, start):
        prior, head, calibrator = model
        require_frozen(prior, head)
        if self.radius is None or not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError('Load fold parents first or supply a positive explicit radius')
        h0 = history[:, -20:].copy(); history = h0.copy(); n = len(history)
        assert uniform.shape == (n, 6) and normal.shape == (n, 6, 2)
        mode = np.broadcast_to(mode, (n,)).astype(np.int64)
        acc = np.zeros((n, 2)); outputs = []; step = {}
        evidence.last_attempt = dict(history=h0, uniform=uniform, normal=normal,
            start_tick=np.array(start), goal=np.asarray(goal), position=np.asarray(position),
            lower=np.asarray(lo), upper=np.asarray(hi), mode=mode, classes=np.asarray(classes),
            window=np.asarray(window), lower_open=np.asarray(lop), upper_open=np.asarray(hip))
        with torch.no_grad():
            h, _ = self.m.encode_gt(parents['net'], parents['gt'], scale, history, classes, 0)
            self.charge('encoder_rows', n)
            x0 = m4.old.sequence.features(self.m, h, history, scale, classes,
                np.asarray(goal), np.asarray(position), lo, hi, lop, hip, window, mode)
            unconditioned = tuple(v.detach().to(torch.float64) for v in prior(x0))
            self.charge('packet_forward_rows', n)
        evidence.last_attempt['features'] = numpy(x0)
        for key, value in zip(['logpi', 'mu', 'cholesky'], unconditioned):
            evidence.last_attempt['unconditionedpacket_'+key] = numpy(value)
        calibration = calibrator_evidence(calibrator, n, self.radius)
        evidence.last_attempt.update(calibration)
        with torch.set_grad_enabled(self.training):
            packet = bridge.condition_packet(unconditioned, x0, scale, self.radius, calibrator)
        self.charge('conditioned_packet_rows', int((mode >= 2).sum()))
        for key, value in zip(['logpi', 'mu', 'cholesky'], packet):
            evidence.last_attempt['packet_'+key] = numpy(value)
        for phase in range(6):
            for key in ['actual_draw', 'logpi', 'mu', 'cholesky']:
                evidence.last_attempt.pop(key, None)
            evidence.last_attempt.update(phase=np.array(phase), history=history[:, -20:].copy(),
                completed_prefix=np.stack(outputs, 1) if outputs else np.empty((n, 0, 2)),
                current_uniform=uniform[:, phase].copy(), current_normal=normal[:, phase].copy())
            with torch.no_grad():
                if phase:
                    h, _ = self.m.encode_gt(parents['net'], parents['gt'], scale,
                                           history[:, -20:], classes, phase)
                    self.charge('encoder_rows', n)
                f = m4.live_features(self.m, h, history, scale, classes, phase,
                                    goal, position, acc, lo, hi, lop, hip, window, mode)
            prefix = np.stack(outputs, 1).reshape(n, -1)/scale if outputs else np.empty((n, 0))
            with torch.set_grad_enabled(self.training):
                # Do not detach the conditioned packet or conditional: scalar
                # gradients must survive both the chain rule and frozen head.
                cond = prob.conditional(packet, torch.as_tensor(prefix, device=h.device, dtype=torch.float64))
                params, residual = prob.adapt(head, f, cond, return_residual=True)
                assert not residual.requires_grad
                self.charge('feedback_head_rows', n)
                evidence.last_attempt.update(features=numpy(f), logpi=numpy(params[0]),
                    mu=numpy(params[1]), cholesky=numpy(params[2]), uniform=uniform[:, phase].copy(),
                    normal=normal[:, phase].copy(), source_scale=np.array(scale))
                self.charge('attempted_motion_ticks', n)
                y, draw = prob.draw_numpy(params, uniform[:, phase], normal[:, phase], scale)
                self.charge('actual_generated_motion_ticks', n)
                evidence.last_attempt['actual_draw'] = y.copy()
                observed = torch.as_tensor(y, device=h.device, dtype=torch.float64)
                logp = prob.mixture_log_prob2(params, observed, source_scale=scale)
                assert bool(torch.isfinite(logp).all()) and np.isfinite(y).all()
                if self.training:
                    self.scores.append(logp)
            for key, value in zip(['logpi', 'mu', 'cholesky'], params):
                step.setdefault(key, []).append(numpy(value))
            for key, value in zip(['reference_logpi', 'reference_mu', 'reference_cholesky'], cond):
                step.setdefault(key, []).append(numpy(value))
            step.setdefault('features', []).append(numpy(f))
            step.setdefault('log_density', []).append(numpy(logp))
            step.setdefault('component', []).append(draw['component'])
            step.setdefault('residual', []).append(numpy(residual))
            outputs.append(y); acc += y
            history = np.concatenate([history, y[:, None]], 1)[:, -20:]
        result = np.stack(outputs, 1)
        detail = {f'step_{key}': np.stack(value, 1) for key, value in step.items()}
        detail.update(uniform=uniform, normal=normal, features=numpy(x0),
            goal=np.broadcast_to(goal, (n,)), position=np.broadcast_to(position, (n, 2)),
            lower=np.broadcast_to(lo, (n,)), upper=np.broadcast_to(hi, (n,)),
            lower_open=np.broadcast_to(lop, (n,)), upper_open=np.broadcast_to(hip, (n,)),
            window=np.broadcast_to(window, (n,)), mode=mode, classes=np.asarray(classes), **calibration)
        for label, values in [('packet_', packet), ('unconditionedpacket_', unconditioned)]:
            for key, value in zip(['logpi', 'mu', 'cholesky'], values):
                detail[label+key] = numpy(value)
        evidence.block_sample(detail, h0, start, result)
        self.charge('joint_block_draw_rows', n)
        return result, detail
