"""MCL2 bounded execution. Import/compile does not load weights or sample models.

Sequence arms draw exactly once per six-tick block. Historical EVENT/J1 request
logic and random tapes are reused read-only. No clipping, averaging or retry.
"""
from m2common import *
import argparse
import gc
import traceback
import torch
import sequence_model as sequence

MEMBERS = 8
SAMPLE_CAP = 8_000_000
BASELINES = ('EVENT_IID', 'DYNAMIC_FIT', 'DYNAMIC_MIX')


def numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def variant(arm, seed):
    return arm if seed is None else f'{arm}_seed{seed}'


def select(cohort, ids):
    return {key: value[ids] for key, value in cohort.items()}


def save_new(name, **values):
    assert not (OUT/name).exists(), f'Historical or completed output exists: {name}'
    npz(name, **values)


def keep_cohort(name, cohort):
    """Fallback can verify a shared initial-phase cohort, never rewrite it."""
    if (OUT/name).exists():
        previous = arrays(OUT/name)
        assert previous.keys() == cohort.keys(), name
        for key, value in cohort.items():
            left = previous[key]
            assert left.shape == value.shape and left.dtype == value.dtype, (name, key)
            equal = np.array_equal(left, value, equal_nan=True) if value.dtype.kind in 'fc' else np.array_equal(left, value)
            assert equal, (name, key)
    else:
        save_new(name, **cohort)


def event_tapes(family, cohort, ticks):
    """Exact historical namespace and per-tick uniform-then-normal draw order."""
    n = len(cohort['person'])
    uniform = np.empty((n*MEMBERS, ticks))
    normal = np.empty((n*MEMBERS, ticks, 2))
    for q in range(n):
        for member in range(MEMBERS):
            key = f'HVMF-BVA3-AC-v1/{family}/{cohort["query_id"][q]}/{cohort["view_id"][q]}/1701/member/{member}'
            rng = np.random.Generator(np.random.PCG64(keyseed(key)))
            for tick in range(ticks):
                uniform[q*MEMBERS+member, tick] = rng.random()
                normal[q*MEMBERS+member, tick] = rng.standard_normal(2)
    return uniform, normal


def long_cohort(cohort):
    chosen = []
    for person in sorted(np.unique(cohort['person']).tolist()):
        ids = np.flatnonzero(cohort['person'] == person)
        chosen.extend(sorted(ids.tolist(), key=lambda i: (str(cohort['query_id'][i]), i))[:2])
    ids = np.asarray(chosen, dtype=np.int64)
    result = select(cohort, ids)
    result['source_index'] = ids
    return result


def verify_event_tapes(family, fold, ids, uniform, normal, cohort):
    historical = B3/f'actual/{family}/EVENT_IID/fold{fold}.npz'
    old = arrays(historical, ['indices', 'uniform', 'normal'])
    mapping = {int(q): i for i, q in enumerate(old['indices'])}
    rows = [mapping[int(q)] for q in ids]
    assert np.array_equal(uniform.reshape(len(ids), MEMBERS, -1)[:, :, :84], old['uniform'][rows])
    assert np.array_equal(normal.reshape(len(ids), MEMBERS, -1, 2)[:, :, :84], old['normal'][rows])
    assert len(cohort['person']) == len(ids)


class Evidence:
    def __init__(self, queries, ticks):
        self.queries = queries
        self.ticks_expected = ticks
        self.tick = {}
        self.block = {}
        self.last_attempt = {}

    def add(self, kind, values):
        target = self.tick if kind == 'tick' else self.block
        for key, value in values.items():
            target.setdefault(key, []).append(numpy(value).copy())

    def block_sample(self, detail, history, start, draw):
        n = len(history)
        values = {f'b_{key}': value for key, value in detail.items()}
        values.update(b_history=history, b_start_tick=np.full(n, start, np.int16), b_draw=draw)
        self.add('block', values)

    def output(self, complete=True):
        out = {}
        for fields, expected in [(self.tick, self.ticks_expected), (self.block, self.ticks_expected//6)]:
            for key, values in fields.items():
                if complete:
                    assert len(values) == expected, (key, len(values), expected)
                out[key] = np.stack(values, 1).reshape((self.queries, MEMBERS, len(values))+values[0].shape[1:])
        return out


class Runner:
    def __init__(self, phase):
        self.phase = phase
        self.resource = Resource(cpu=1800, wall=2700, rss=6*2**30, gpu=4*2**30)
        self.records = []
        self.weights = []
        self.ledger = dict(selected_sample_rows=0, joint_block_draw_rows=0,
                           encoder_rows=0, organizer_rows=0, speed_head_rows=0,
                           spatial_head_rows=0, legacy_step_density_rows=0,
                           optimizer_updates=0)
        self.previous_rows = 0
        self.previous_resources = dict(cpu_seconds=0.0, wall_seconds=0.0)
        if phase == 'fallback':
            previous = read(OUT/'execution_initial_manifest.json')
            assert previous['status'] == 'COMPLETE'
            self.previous_rows = previous['ledger']['selected_sample_rows']
            self.previous_resources = {key: previous['resources'][key] for key in self.previous_resources}
            for key, consumed in self.previous_resources.items():
                self.resource.caps[key] -= consumed
                assert self.resource.caps[key] > 0, f'Generation budget exhausted before fallback: {key}'
        self.pending = None
        self.pending_label = None
        self.event = module('MCL2_readonly_MCL1_event', ROOT/'scripts/hvmf_mcl1/event_execute.py')
        self.macro = module('MCL2_readonly_MCL1_macro', ROOT/'scripts/hvmf_mcl1/macro_execute.py')
        self.g = self.macro.module()
        self.m = self.g.m
        self.cm = module('MCL2_readonly_MCL1_continuity', ROOT/'scripts/hvmf_mcl1/continuity_model.py')
        self.device = 'cuda'
        self.started = now()
        self.provenance = dict(protocol=binding(OUT/'protocol.json'),
                               execution_code=binding(Path(__file__)),
                               sequence_code=binding(CODE/'sequence_model.py'),
                               training=binding(OUT/'training_manifest.json'),
                               historical_execution={str(p.relative_to(ROOT)): binding(p) for p in [
                                   ROOT/'scripts/hvmf_mcl1/event_execute.py',
                                   ROOT/'scripts/hvmf_mcl1/macro_execute.py',
                                   ROOT/'scripts/hvmf_mcl1/cross_source.py',
                                   ROOT/'scripts/hvmf_mcl1/continuity_model.py',
                                   ROOT/'scripts/hvmf_bva3/fixed_operator.py']})

    def charge(self, key, rows):
        self.ledger[key] += int(rows)
        assert self.previous_rows+self.ledger['selected_sample_rows'] <= SAMPLE_CAP

    def snapshot(self, status, **extra):
        return dict(status=status, phase=self.phase, started_at=self.started, records=self.records,
                    ledger=self.ledger, previous_phase_sample_rows=self.previous_rows,
                    cumulative_sample_cap=SAMPLE_CAP, weights=self.weights,
                    resources=self.resource.snapshot(torch),
                    previous_phase_resources=self.previous_resources, provenance=self.provenance,
                    unchanged_reference_roots=dict(EVENT_IID=str(B3), DYNAMIC_FIT=str(M1), DYNAMIC_MIX=str(M1),
                                                   Bremer_all_references=str(M1/'cross_source')),
                    schema='hvmf_mcl2_block_execution_v1',
                    random_semantics='Historical per-tick u/z retained; sequence selects component using u at block start and consumes all six 2D normal rows once.',
                    strict_event_alias='Strict EVENT State is the executed policy; strict_* arrays are explicit identical copies.',
                    long_semantics='Original event deadlines unchanged; after completion or failure requests continue. Human continuation is original available horizon, not 240 ticks.',
                    **extra)

    def manifest(self, status, **extra):
        save(f'execution_{self.phase}_manifest.json', self.snapshot(status, **extra))

    def load_parents(self, fold):
        g, m = self.g, self.m
        net, gt, scale, _ = m.load_frozen(fold, self.device)
        models = dict(net=net, gt=gt,
                      ce2=m.temporal.load_adapter(fold, 'C', self.device)[0],
                      joint=m.load_adapter(fold, 'J', self.device)[0],
                      speedhead=g.mid.load_head(fold, 'C', self.device)[0],
                      sphead=g.sp.load_head(fold, 'B', self.device)[0])
        for model in models.values():
            model.eval().requires_grad_(False)
        return models, scale

    def hashes(self, models):
        return {key: self.m.bf.tensor_hash(model.state_dict()) for key, model in models.items()}

    def draw(self, evidence, model, parents, scale, history, classes, goal, position,
             lo, hi, lop, hip, window, mode, uniform, normal, start):
        history = history[:, -20:].copy()
        h, _ = self.m.encode_gt(parents['net'], parents['gt'], scale, history, classes, 0)
        self.charge('encoder_rows', len(history))
        x = sequence.features(self.m, h, history, scale, classes,
                              np.asarray(goal), np.asarray(position), lo, hi, lop, hip, window, mode)
        assert torch.isfinite(x).all(), 'Nonfinite active sequence input; no correction'
        evidence.last_attempt = dict(history=history, features=numpy(x), uniform=uniform,
                                     normal=normal, start_tick=np.array(start))
        draw, detail = sequence.draw(model, x, scale, uniform, normal)
        assert draw.shape == (len(history), 6, 2) and np.isfinite(draw).all()
        evidence.block_sample(detail, history, start, draw)
        self.charge('joint_block_draw_rows', len(history))
        return draw, detail

    def metadata(self, cohort, ids, fold, scale):
        out = {key: cohort[key][ids] for key in ['query_id', 'person', 'segment', 'history', 'human',
               'original_block_id', 'view_id', 'source_index', 'recording'] if key in cohort}
        out.update(indices=np.asarray(ids), fold=np.full(len(ids), fold, np.int8), scale=np.array(scale))
        return out

    def store(self, path, output, kind, family, arm, seed, fold, ids, ticks, offset=None):
        save_new(path, **output)
        self.records.append(dict(kind=kind, family=family, arm=arm, training_seed=seed,
                                 variant=variant(arm, seed), fold=fold, offset=offset,
                                 path=path, binding=binding(OUT/path), indices=np.asarray(ids).tolist(),
                                 queries=len(ids), members=MEMBERS, ticks=ticks))
        self.pending = None
        self.resource.check(torch)
        self.manifest('RUNNING')

    @torch.inference_mode()
    def event_run(self, family, cohort, ids, fold, parents, scale, model, arm, seed, ticks=84):
        c = select(cohort, ids)
        n, N = len(ids), len(ids)*MEMBERS
        prefix = np.repeat(c['history'], MEMBERS, axis=0).copy()
        uniform, normal = event_tapes(family, c, ticks)
        source_ids = c['source_index'] if ticks == 240 else ids
        verify_event_tapes(family, fold, source_ids, uniform, normal, c)
        state = self.event.State(N, family, 'EVENT')
        total = np.zeros((N, 2)); accumulated = np.zeros_like(total)
        hits = []
        evidence = self.pending = Evidence(n, ticks)
        legacy = seed is None
        continuity = None if arm == 'EVENT_IID' or not legacy else self.cm.load(fold, arm, self.device)
        try:
            for tick in range(ticks):
                phase, t = tick % 6, tick+1
                if phase == 0:
                    self.resource.check(torch)
                    lo, hi, lop, hip, goal, target, oldmode = self.event.requests(family, c, state, total)
                    classes = self.event.goal_class(self.event.speed(prefix), goal)
                    position = target-total
                    accumulated = np.zeros_like(total)
                    assert self.m.temporal.compatible_interval(self.event.speed(prefix), classes, lo, hi, lop, hip)[4].all()
                    mode = np.where(oldmode == 2, 3, 1).astype(np.int64)
                    if not legacy:
                        block, detail = self.draw(evidence, model, parents, scale, prefix, classes,
                            goal, position, lo, hi, lop, hip, 3, mode,
                            uniform[:, tick], normal[:, tick:tick+6], tick)
                before = accumulated.copy(); stage = state.stage.copy(); stage_start = state.start.copy()
                if legacy:
                    op = self.event.operator(self.m, parents['net'], parents['gt'], parents['ce2'], parents['joint'],
                        scale, prefix, classes, phase, goal, position, accumulated, lo, hi, lop, hip, 3, oldmode)
                    raw = op['raw']; decoder = self.m.bf.original_model
                    evidence.last_attempt = dict(history=prefix[:, -20:].copy(), uniform=uniform[:, tick], normal=normal[:, tick], raw=numpy(raw))
                    if continuity is None:
                        y, component = decoder.sample_numpy(raw, uniform[:, tick], normal[:, tick]); y *= scale
                        lp, mu, sd, rho = decoder.parameters(raw)
                        distribution = {k: numpy(v).astype(np.float64) for k, v in zip(['logpi', 'mu', 'sigma', 'rho'], [lp, mu, sd, rho])}
                    else:
                        y, component, distribution = self.cm.sample(continuity, prefix[:, -20:], raw, scale,
                            uniform[:, tick], normal[:, tick], decoder)
                    assert np.isfinite(y).all() and torch.isfinite(raw).all()
                    evidence.add('tick', dict(raw=numpy(raw), GT_raw=numpy(op['GT_raw']), features=numpy(op['features']),
                                             component=component, **distribution))
                    self.charge('legacy_step_density_rows', N); self.charge('encoder_rows', N)
                else:
                    y = block[:, phase].copy()
                    if 'component' in detail:
                        evidence.add('tick', dict(component=detail['component']))
                prefix = np.concatenate([prefix, y[:, None]], 1)
                total += y; accumulated += y
                velocity = self.event.speed(prefix)
                hit = self.event.inside(velocity, lo, hi, lop, hip); hits.append(hit)
                position_ok = np.linalg.norm(total-target, axis=-1) <= np.repeat(c['radius'], MEMBERS) if family == 'JOINT_RETURN' else np.ones(N, bool)
                state.step(t, np.stack(hits, 1), position_ok)
                self.charge('selected_sample_rows', N)
                evidence.add('tick', dict(increments=y, chord_speed=velocity, lower=lo, upper=hi,
                    lower_open=lop, upper_open=hip, global_target=target, local_target=position,
                    local_accumulated_before=before, joint=classes, mode=oldmode, sequence_mode=mode,
                    stage_before=stage, stage_after=state.stage.copy(), failure_code=state.failed.copy(),
                    stage_start_before=stage_start, current_request_hit=hit, position_hit=position_ok,
                    completed_ticks=state.complete.copy(), strict_stage_after=state.stage.copy(),
                    strict_failure=state.failed.copy(), strict_completed_ticks=state.complete.copy(),
                    uniform=uniform[:, tick], normal=normal[:, tick], phase=np.full(N, phase, np.int8)))
            out = evidence.output(complete=not legacy)
            # Legacy rows have no block distribution; tick evidence must still be complete.
            if legacy:
                assert all(len(v) == ticks for v in evidence.tick.values())
            out.update(self.metadata(cohort, ids, fold, scale))
            out.update(final_completion=state.complete.reshape(n, MEMBERS, 3),
                       final_failure=state.failed.reshape(n, MEMBERS), failure_tick=state.failure_tick.reshape(n, MEMBERS),
                       strict_final_completion=state.complete.reshape(n, MEMBERS, 3).copy(),
                       strict_final_failure=state.failed.reshape(n, MEMBERS).copy(),
                       strict_failure_tick=state.failure_tick.reshape(n, MEMBERS).copy())
            return out
        finally:
            del continuity

    @torch.inference_mode()
    def macro_run(self, c, ids, fold, parents, scale, model):
        g, m = self.g, self.m
        n, N = len(ids), len(ids)*MEMBERS
        rep = lambda key: np.repeat(c[key][ids], MEMBERS, axis=0)
        prefix = rep('history').copy(); target = rep('macro_target')
        lo, hi, lop, hip = [rep(k) for k in ['lower', 'upper', 'lower_open', 'upper_open']]
        uniform, normal, cat, su, pu, pn = self.macro.tapes(g, c['query_id'][ids], False)
        evidence = self.pending = Evidence(n, 24)
        blocks = []
        for k in range(4):
            self.resource.check(torch)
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
                mode, uniform[:, 6*k], normal[:, 6*k:6*k+6], 6*k)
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
        out.update(self.metadata(c, ids, fold, scale)); out['macro_target'] = c['macro_target'][ids]
        return out

    @torch.inference_mode()
    def cross_run(self, c, ids, fold, tapes, parents, scale, model):
        n, N = len(ids), len(ids)*MEMBERS
        prefix = np.repeat(c['history_mapped'][ids], MEMBERS, axis=0).copy()
        human = np.repeat(c['human_mapped'][ids], MEMBERS, axis=0)
        combined = np.concatenate([prefix, human], 1)
        human_chord = np.linalg.norm(combined[:, 20:]+combined[:, 19:-1]+combined[:, 18:-2], axis=-1)/.3
        human_path = np.cumsum(human, 1)
        uniform = tapes['uniform'][ids].reshape(N, 24); normal = tapes['normal'][ids].reshape(N, 24, 2)
        ratios = np.repeat(c['ratio'][ids], MEMBERS); total = np.zeros((N, 2))
        evidence = self.pending = Evidence(n, 24)
        for k in range(4):
            self.resource.check(torch)
            end = 6*(k+1)-1; terminal = human_chord[:, end]
            lo = np.maximum(0, terminal-.025); hi = terminal+.025
            w = np.where(((human_chord[:, end-2:end+1] >= lo[:, None]) & (human_chord[:, end-2:end+1] <= hi[:, None])).all(1), 3, 1)
            midpoint = (lo+hi)/2; anchor_speed = self.m.causal_speed(prefix)
            classes = self.event.goal_class(anchor_speed, midpoint)
            clo, chi, clop, chip, valid, goal = self.m.temporal.compatible_interval(anchor_speed, classes, lo, hi, False, False)
            assert valid.all() and np.isfinite(goal).all()
            target = human_path[:, end]; position = target-total; accumulated = np.zeros((N, 2))
            mode = np.full(N, 3, np.int64)
            block, detail = self.draw(evidence, model, parents, scale, prefix, classes, goal, position,
                lo, hi, False, False, w, mode, uniform[:, 6*k], normal[:, 6*k:6*k+6], 6*k)
            for phase in range(6):
                tick = k*6+phase; y = block[:, phase].copy()
                values = dict(increments=y, increments_mapped=y, increments_native=y/ratios[:, None],
                    history_mapped_before=prefix[:, -20:].copy(), uniform=uniform[:, tick], normal=normal[:, tick],
                    request_lo=lo, request_hi=hi, request_g=goal, request_w=w, request_class=classes,
                    interval_midpoint_requested=midpoint, class_anchor_speed=anchor_speed,
                    compatible_lo=clo, compatible_hi=chi, compatible_lower_open=clop, compatible_upper_open=chip,
                    block_target=position, global_target=target, local_acc=accumulated.copy(), global_acc=total.copy(),
                    current_speed=self.m.causal_speed(prefix), phase=np.full(N, phase, np.int8),
                    mode=np.full(N, 2, np.int8), sequence_mode=mode)
                prefix = np.concatenate([prefix, y[:, None]], 1); total += y; accumulated += y
                values['chord_speed'] = self.m.causal_speed(prefix)
                if 'component' in detail: values['component'] = detail['component']
                evidence.add('tick', values); self.charge('selected_sample_rows', N)
        out = evidence.output(); out.update(self.metadata(c, ids, fold, scale))
        out.update(query_index=ids, ratio=c['ratio'][ids], history_mapped=c['history_mapped'][ids],
                   human_mapped=c['human_mapped'][ids], history_native=c['history_native'][ids], human_native=c['human_native'][ids])
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True, choices=['initial', 'fallback'])
    args = parser.parse_args()
    check()
    assert not (OUT/f'execution_{args.phase}_manifest.json').exists(), 'No overwrite or silent repeat of a generation phase'
    training = read(OUT/'training_manifest.json'); assert training['status'] == 'COMPLETE'
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    runner = Runner(args.phase)
    arms = ARMS if args.phase == 'initial' else ['FLOW_FIT']
    variants = [(arm, seed) for arm in arms for seed in SEEDS]
    cs = {family: arrays(M1/f'cohorts/{family}.npz') for family in ['SPEED_RETURN', 'JOINT_RETURN', 'LOW_CYCLE']}
    assert sum(len(c['person']) for c in cs.values()) == 969
    macro = runner.macro.cohort(); assert len(macro['person']) == 379
    cross = arrays(M1/'cross_source/cohorts.npz'); tapes = arrays(M1/'cross_source/tapes.npz')
    assert len(cross['person']) == 160
    frozen_cross = read(M1/'cross_source/freeze.json')
    assert binding(M1/'cross_source/freeze.json')['sha256'] == (M1/'cross_source/freeze.sha256').read_text().strip()
    for path in [M1/'cross_source/cohorts.npz', M1/'cross_source/tapes.npz']:
        assert binding(path) == frozen_cross['bindings'][path.relative_to(ROOT).as_posix()]
    long = long_cohort(cs['LOW_CYCLE'])
    for family, c in cs.items(): keep_cohort(f'cohorts/{family}.npz', c)
    keep_cohort('cohorts/MACRO.npz', macro)
    keep_cohort('cohorts/LONG_LOW_CYCLE.npz', long)
    keep_cohort('cross_source/cohorts.npz', cross)
    keep_cohort('cross_source/tapes.npz', tapes)
    planned = len(variants)*(969*MEMBERS*84+379*MEMBERS*24+160*MEMBERS*24+len(long['person'])*MEMBERS*240)
    if args.phase == 'initial': planned += len(BASELINES)*len(long['person'])*MEMBERS*240
    assert planned+runner.previous_rows <= SAMPLE_CAP
    runner.manifest('RUNNING', planned_sample_rows=planned, protocol=binding(OUT/'protocol.json'),
                    code=binding(Path(__file__)), training=binding(OUT/'training_manifest.json'))
    try:
        for fold in range(4):
            parents, scale = runner.load_parents(fold); before = runner.hashes(parents)
            for arm, seed in variants:
                model = sequence.load(fold, arm, seed, runner.device)
                for family, c in cs.items():
                    ids = np.flatnonzero(c['fold'] == fold)
                    runner.pending_label = dict(kind='event', family=family, arm=arm, seed=seed, fold=fold)
                    out = runner.event_run(family, c, ids, fold, parents, scale, model, arm, seed)
                    runner.store(f'actual/{family}/{variant(arm, seed)}/fold{fold}.npz', out,
                                 'event', family, arm, seed, fold, ids, 84)
                    del out
                macro_ids = np.flatnonzero(macro['fold'] == fold)
                for offset in range(0, len(macro_ids), 32):
                    ids = macro_ids[offset:offset+32]
                    runner.pending_label = dict(kind='macro', arm=arm, seed=seed, fold=fold, offset=offset)
                    out = runner.macro_run(macro, ids, fold, parents, scale, model)
                    old = arrays(B3/f'macro_actual/IID/fold{fold}_batch{offset}.npz',
                                 ['uniform', 'normal', 'categorical_uniform', 'subgoal_uniform', 'spatial_uniform', 'spatial_normal'])
                    for key in old: assert np.array_equal(out[key], old[key]), key
                    runner.store(f'macro_actual/{variant(arm, seed)}/fold{fold}_batch{offset}.npz',
                                 out, 'macro', 'MACRO', arm, seed, fold, ids, 24, offset)
                    del out, old
                ids = np.flatnonzero(cross['fold'] == fold)
                assert np.all(cross['scale'][ids] == scale)
                runner.pending_label = dict(kind='cross', arm=arm, seed=seed, fold=fold)
                out = runner.cross_run(cross, ids, fold, tapes, parents, scale, model)
                runner.store(f'cross_source/{variant(arm, seed)}_fold{fold}.npz', out,
                             'cross', 'BREMER', arm, seed, fold, ids, 24)
                del out
                ids = np.flatnonzero(long['fold'] == fold)
                runner.pending_label = dict(kind='long', arm=arm, seed=seed, fold=fold)
                out = runner.event_run('LOW_CYCLE', long, ids, fold, parents, scale, model, arm, seed, 240)
                runner.store(f'long_actual/LOW_CYCLE/{variant(arm, seed)}/fold{fold}.npz', out,
                             'long', 'LOW_CYCLE', arm, seed, fold, ids, 240)
                del out, model; gc.collect()
            if args.phase == 'initial':
                ids = np.flatnonzero(long['fold'] == fold)
                for arm in BASELINES:
                    runner.pending_label = dict(kind='long', arm=arm, seed=None, fold=fold)
                    out = runner.event_run('LOW_CYCLE', long, ids, fold, parents, scale, None, arm, None, 240)
                    runner.store(f'long_actual/LOW_CYCLE/{arm}/fold{fold}.npz', out,
                                 'long', 'LOW_CYCLE', arm, None, fold, ids, 240)
                    del out
            after = runner.hashes(parents); assert before == after
            runner.weights.append(dict(fold=fold, before=before, after=after))
            del parents; gc.collect(); torch.cuda.empty_cache()
            print(json.dumps(dict(phase=args.phase, fold=fold, rows=runner.ledger['selected_sample_rows'],
                                  resources=runner.resource.check(torch))), flush=True)
        assert runner.ledger['selected_sample_rows'] == planned
        runner.manifest('COMPLETE', finished_at=now(), planned_sample_rows=planned,
                        all_paths_retained=True, frozen_parent_weights_unchanged=True,
                        protocol=binding(OUT/'protocol.json'), code=binding(Path(__file__)))
    except BaseException as error:
        if runner.pending is not None:
            payload = runner.pending.output(complete=False)
            payload.update({f'last_attempt_{key}': value for key, value in runner.pending.last_attempt.items()})
            if payload: save_new(f'execution_{args.phase}_failed_partial.npz', **payload)
        runner.manifest('FAILED_STOPPED_NO_RETRY', error=repr(error), traceback=traceback.format_exc(),
                        failed_context=runner.pending_label, planned_sample_rows=planned, finished_at=now())
        raise


if __name__ == '__main__':
    main()
