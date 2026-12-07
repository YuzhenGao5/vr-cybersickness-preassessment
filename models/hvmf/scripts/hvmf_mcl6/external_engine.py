"""Frozen EVENT/DENSE/POSITION execution for exogenous request schedules.

Only request replacement at the predeclared tick12 and final target metadata
differ from the sealed MCL4 macro loop. No witness or recorded future input.
"""
from m6common import *
import torch
m5=module('MCL6_frozen_position_engine',M5CODE/'bridge_engine.py')
m4=m5.m4
loader=module('MCL6_frozen_position_loader',M5CODE/'execute_candidate.py')
numpy=m4.numpy;Evidence=m4.Evidence;MEMBERS=8;macro_tapes=m4.macro_tapes

def load_model(variant,fold,seed):
    if variant=='EVENT':return (None,None),dict(variant='EVENT',frozen=True)
    if variant=='DENSE':return loader.cal.loader.load_model('DENSE',fold,seed),dict(variant='DENSE',frozen=True)
    assert variant=='POSITION'
    return loader.load_selected(fold,seed)

class Runner(m5.Runner):
    def __init__(self,variant,namespace):
        assert variant in ['EVENT','DENSE','POSITION']
        super().__init__(variant,False,namespace)
    def _draw(self,*args,**kwargs):
        if self.method in ['EVENT','DENSE']:return m4.Runner._draw(self,*args,**kwargs)
        return super()._draw(*args,**kwargs)

    @torch.inference_mode()
    def macro_run(self, c, ids, fold, parents, scale, model):
        g, m = self.g, self.m
        n, N = len(ids), len(ids)*MEMBERS
        rep = lambda key: np.repeat(c[key][ids], MEMBERS, axis=0)
        prefix = rep('history').copy(); target = rep('macro_target')
        lo, hi, lop, hip = [rep(k) for k in ['lower', 'upper', 'lower_open', 'upper_open']]
        uniform, normal, cat, su, pu, pn = self.macro.tapes(g, c['query_id'][ids], False) if self.namespace is None else macro_tapes(g, c['query_id'][ids], self.namespace)
        evidence = self.pending = Evidence(n, 24)
        blocks = []
        for k in range(4):
            self.resource.check(torch)
            # Predetermined world-space target changes at tick12, never success dependent.
            if 'request_targets' in c:
                index = np.where(6*k >= rep('switch_tick'), 1, 0)
                target = rep('request_targets')[np.arange(N), index]
                lo = rep('request_lower')[np.arange(N), index]
                hi = rep('request_upper')[np.arange(N), index]
                lop = np.zeros(N, bool); hip = np.zeros(N, bool)
            x = g.go.features(prefix, lo, hi, 24-6*k, lop, hip); velocity = m.causal_speed(prefix)
            total = prefix[:, 20:].sum(1); remaining = target-total
            extra = g.mid.extra_features(prefix, target, remaining, 24-6*k)
            ox = g.mid.organizer_features(x, extra)
            p0 = g.old.old.oldgen.maskprob(g.mid.probabilities(fold, 'C', ox), x[:, 0], fold)
            self.charge('organizer_rows', N)
            p = p0.copy(); feasible = np.ones((N, 12), bool); mass = np.ones(N); fallback = np.zeros(N, bool)
            if k == 3:
                feasible = g.compatible_interval(velocity[:, None], np.arange(12)[None, :], lo[:, None], hi[:, None], lop[:, None], hip[:, None])[4]
                p = np.where(feasible, p, 0); mass = p.sum(1); fallback = mass <= 0
                p[~fallback] /= mass[~fallback, None]; p[fallback] = p0[fallback]
            classes = (cat[:, k, None] > p.cumsum(1)).sum(1); assert (classes < 12).all()
            legal = g.sgen.center_bounds(velocity, classes)[4]
            sx = g.mid.speed_features(x, classes, extra); assert np.isfinite(sx).all()
            raw_speed = parents['speedhead'](torch.as_tensor(sx, dtype=torch.float32, device=self.device))
            self.charge('speed_head_rows', N); speedraw = numpy(raw_speed)
            sr = np.full((N, 3, 3), np.nan); sr[legal] = speedraw[legal]
            goal = np.full(N, np.nan); sc = np.full(N, -1, int)
            if legal.any():
                goal[legal], detail = g.old.sm.sample_numpy(sr[legal], velocity[legal], classes[legal],
                    parents['speedhead'].target_scale, su[legal, k, 0], su[legal, k, 1])
                sc[legal] = detail['component']
            learned = goal.copy(); active = np.zeros(N, bool)
            if k == 3:
                *_, valid, representative = g.compatible_interval(velocity, classes, lo, hi, lop, hip)
                active = valid & ~fallback; goal[active] = representative[active]; fallback |= ~valid
            assert g.sgen.center_legal(velocity[legal], classes[legal], goal[legal]).all()
            hx = g.sp.features(x, classes, np.where(legal, goal, 0), target, remaining); assert np.isfinite(hx).all()
            raw_space = parents['sphead'](torch.as_tensor(hx, device=self.device))
            self.charge('spatial_head_rows', N); spraw = numpy(raw_space)
            predict = legal & ~active; position = np.full((N, 2), np.nan)
            hr = np.full((N, 3, 6), np.nan); pc = np.full(N, -1, int)
            if predict.any():
                hr[predict] = spraw[predict]
                y, component = g.bf.original_model.sample_numpy(raw_space[predict], pu[predict, k], pn[predict, k])
                position[predict] = y*parents['sphead'].target_scale; pc[predict] = component
            position[active] = remaining[active]
            assert np.isfinite(goal[legal]).all() and np.isfinite(position[legal]).all()
            initial = prefix[:, -20:].copy(); accumulated = np.zeros((N, 2))
            mode = np.where(legal, 2 if k < 3 else 3, 0).astype(np.int64)
            block, detail = self.draw(evidence, model, parents, scale, prefix, classes,
                np.where(legal, goal, 0), np.where(legal[:, None], position, 0), lo, hi, lop, hip, 3,
                mode, uniform[:, 6*k:6*k+6], normal[:, 6*k:6*k+6], 6*k)
            for phase in range(6):
                tick = 6*k+phase; y = block[:, phase].copy(); before = accumulated.copy()
                accumulated += y; prefix = np.concatenate([prefix, y[:, None]], 1)
                self.charge('selected_sample_rows', N)
                values = dict(increments=y, uniform=uniform[:, tick], normal=normal[:, tick], iid_normal=normal[:, tick],
                    chord_speed=m.causal_speed(prefix), local_accumulated_before=before,
                    request_lower=lo, request_upper=hi, request_lower_open=lop, request_upper_open=hip,
                    local_target=np.where(legal[:, None], position, 0), global_target=target,
                    joint=classes, sequence_mode=mode, phase=np.full(N, phase, np.int8))
                if 'component' in detail: values['component'] = detail['component']
                evidence.add('tick', values)
            realized = g.legacy.goal(initial, block)[:, 0]*3+g.bf.labels(initial, block)[0]
            blocks.append(dict(features=x, extra_features=extra, organizer_features=ox, original_probabilities=p0,
                probabilities=p, categorical_uniform=cat[:, k], original_class=(cat[:, k, None] > p0.cumsum(1)).sum(1),
                executed_class=classes, realized_class=realized, target_center=goal, learned_speed_target=learned,
                spatial_target=position, empty_endpoint_fallback=~legal, terminal_inheritance_active=active,
                compatibility_mask=feasible, masked_probability_mass=1-mass, terminal_compatibility_fallback=fallback,
                speed_head_features=sx, speed_head_raw=sr, speed_head_raw_full=speedraw,
                subgoal_uniform=su[:, k], subgoal_component=sc, spatial_head_features=hx, spatial_head_raw=hr,
                spatial_head_raw_full=spraw, spatial_uniform=pu[:, k], spatial_normal=pn[:, k], spatial_component=pc,
                macro_accumulated_before=total, macro_remaining_before=remaining, block_initial_speed=velocity,
                actual_local_displacement=accumulated.copy(), used_spatial_adapter=legal & (k < 3),
                used_joint_adapter=legal & (k == 3)))
        out = evidence.output()
        out.update({key: np.stack([b[key] for b in blocks], 1).reshape((n, MEMBERS, 4)+blocks[0][key].shape[1:]) for key in blocks[0]})
        out.update(self.metadata(c, ids, fold, scale)); out['macro_target'] = (c['target_final'] if 'target_final' in c else c['macro_target'])[ids]
        return out

