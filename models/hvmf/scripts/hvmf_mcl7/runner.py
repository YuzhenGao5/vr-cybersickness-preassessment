"""MCL7 current-request horizon execution; sealed parent loops kept as evidence."""
from m7common import *
import torch
base=module('MCL7_frozen_external_loop',M6CODE/'external_engine.py')
m5=base.m5;m4=base.m4;bridge=m5.bridge;prob=m5.prob
numpy=m5.numpy;Evidence=m5.Evidence;MEMBERS=8;macro_tapes=m4.macro_tapes
require_frozen=m5.require_frozen;calibrator_evidence=m5.calibrator_evidence
gp=module('MCL7_declared_probability',CODE/'declared_probability.py')
hr=module('MCL7_human_reference',CODE/'human_reference.py')
legacy_polar=module('MCL7_frozen_annulus',M6CODE/'polar_law.py')
ARMS=['LOCAL_DYN_ANNULUS','HORIZON_POSITION','HORIZON_JOINT','HORIZON_VALID','HORIZON_VALID_UNPOOLED','HORIZON_VALID_NOFEEDBACK']

class Runner(base.Runner):
    def __init__(self,arm,stage='outer',namespace=None):
        super().__init__('POSITION',namespace)
        assert arm in ARMS and stage in ['inner','outer'];self.arm=arm;self.stage=stage
        self.plan_context=None;self.last_plan_context=None;self.role=stage+'_train'
        self.pool_weight=0. if arm=='HORIZON_VALID_UNPOOLED' else .5
        self.no_feedback=arm=='HORIZON_VALID_NOFEEDBACK'
        self.domain=None
    def load_parents(self,fold):
        parents,scale=super().load_parents(fold)
        self.dynamics=read(OUT/f'dynamics/fold{fold}_{self.role}.json')
        self.human_reference=read(OUT/'human_reference/thresholds.json')['references'][self.stage][str(fold)]
        self.macro_radius=float(read(M4/'reference_manifest.json')['folds'][str(fold)]['radii']['macro'])
        return parents,scale
    def event_run(self,*args,**kwargs):
        self.plan_context=None
        return m4.Runner.event_run(self,*args,**kwargs)
    def plan(self,unconditioned,history,position,lo,hi,window,mode,calibrator,scale):
        n=len(history);mode=np.broadcast_to(mode,(n,));local=self.arm=='LOCAL_DYN_ANNULUS' or self.plan_context is None
        ctx=dict(horizon=6,position=np.asarray(position),lo=np.broadcast_to(lo,(n,)),hi=np.broadcast_to(hi,(n,)),window=np.broadcast_to(window,(n,)),position_active=mode>=2,velocity_active=np.isin(mode,[1,3]),radius=np.full(n,self.radius)) if local else self.plan_context
        ctx={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in ctx.items()}
        ctx['velocity_active']=ctx['velocity_active'] & (self.arm not in ['LOCAL_DYN_ANNULUS','HORIZON_POSITION'])
        multipliers,_=calibrator.multipliers();p=numpy(multipliers)
        sigma=np.full(n,self.radius/2*p[1]) if not local else self.radius/2*p[np.maximum(mode-2,0)]
        packet,detail=gp.planned_packet(unconditioned,history,self.dynamics['beta'],self.dynamics['innovation_variance_native'],self.pool_weight,ctx['horizon'],ctx['position'],ctx['lo'],ctx['hi'],ctx['window'],ctx['position_active'],ctx['velocity_active'],sigma,scale,bridge.gaussian_potential)
        self.last_plan_context=ctx
        anchors=numpy(detail.pop('linearization_mean'));padded=np.zeros((n,2,3,24,2));padded[:,:,:,:ctx['horizon']]=anchors
        detail={k:numpy(v) for k,v in detail.items() if k!='horizon'}
        detail.update(linearization_mean=padded,horizon=np.full(n,ctx['horizon']),position=ctx['position'],lower=ctx['lo'],upper=ctx['hi'],window=ctx['window'],position_active=ctx['position_active'],velocity_active=ctx['velocity_active'],position_sigma=sigma,pool_weight=np.full(n,self.pool_weight),beta=np.broadcast_to(self.dynamics['beta'],(n,2)).copy(),innovation_variance=np.full(n,self.dynamics['innovation_variance_native']),stage_code=np.full(n,0 if self.stage=='inner' else 1))
        return packet,{'planner_'+k:v for k,v in detail.items()}
    def sample(self,params,u,z,scale,history,position,acc,lo,hi,window,mode,phase):
        n=len(history);mode=np.broadcast_to(mode,(n,));win=np.broadcast_to(window,(n,))
        if self.arm=='LOCAL_DYN_ANNULUS':
            active=np.isin(mode,[1,3])&(phase>=6-win)
            y,lp,detail=legacy_polar.sample(params,scale,history[:,-2:].sum(1),lo,hi,u,z,active_mask=active)
            return numpy(y),dict(component=numpy(detail['component'])),lp,detail
        if self.arm.startswith('HORIZON_VALID'):
            if self.domain is None:self.domain=module('MCL7_current_polar_domain',CODE/'polar_domain.py')
            ctx=self.last_plan_context;low,high=ctx['lo'],ctx['hi']
            active=ctx['velocity_active']&(ctx['horizon']==6)&(phase>=6-ctx['window'])
            gap,bins=hr.threshold_values(self.human_reference,(low+high)/2)
            path_radius=.3*(high+gap)-np.linalg.norm(history[:,-2:],axis=-1).sum(-1)
            centers=np.stack([np.zeros((n,2)),ctx['position']-acc],1)
            radii=np.stack([path_radius,ctx['radius']],1)
            masks=np.stack([active,active&ctx['position_active']&(phase==5)],1)
            y,lp,detail=self.domain.sample(params,scale,history[:,-2:].sum(1),low,high,u,z,disks_center=centers,disks_radius=radii,disks_mask=masks,active_mask=active)
            detail.update(path_gap_tolerance=torch.as_tensor(gap,device=lp.device),path_gap_bin=torch.as_tensor(bins,device=lp.device),path_disk_radius=torch.as_tensor(path_radius,device=lp.device))
            return numpy(y),dict(component=numpy(detail['component'])),lp,detail
        y,draw=prob.draw_numpy(params,u,z,scale)
        lp=prob.mixture_log_prob2(params,torch.as_tensor(y,device=params[0].device,dtype=torch.float64),source_scale=scale)
        return y,draw,lp,{}
    def score_step(self,params,value,scale,history,position,acc,lo,hi,window,mode,phase):
        n=len(history);mode=np.broadcast_to(mode,(n,));win=np.broadcast_to(window,(n,))
        if self.arm=='LOCAL_DYN_ANNULUS':
            active=np.isin(mode,[1,3])&(phase>=6-win)
            return legacy_polar.log_prob(params,scale,history[:,-2:].sum(1),lo,hi,value,active_mask=active)
        if self.arm.startswith('HORIZON_VALID'):
            if self.domain is None:self.domain=module('MCL7_current_polar_domain',CODE/'polar_domain.py')
            ctx=self.last_plan_context;low,high=ctx['lo'],ctx['hi']
            active=ctx['velocity_active']&(ctx['horizon']==6)&(phase>=6-ctx['window'])
            gap,bins=hr.threshold_values(self.human_reference,(low+high)/2)
            path_radius=.3*(high+gap)-np.linalg.norm(history[:,-2:],axis=-1).sum(-1)
            centers=np.stack([np.zeros((n,2)),ctx['position']-acc],1)
            radii=np.stack([path_radius,ctx['radius']],1)
            masks=np.stack([active,active&ctx['position_active']&(phase==5)],1)
            return self.domain.log_prob(params,scale,history[:,-2:].sum(1),low,high,value,disks_center=centers,disks_radius=radii,disks_mask=masks,active_mask=active)
        return prob.mixture_log_prob2(params,value,source_scale=scale)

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
            packet, planner_detail = self.plan(unconditioned, h0, position, lo, hi, window, mode, calibrator, scale)
        evidence.last_attempt.update(planner_detail)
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
                if self.no_feedback:
                    params=cond;residual=torch.zeros((n,3,6),device=h.device,dtype=torch.float64)
                else:
                    params, residual = prob.adapt(head, f, cond, return_residual=True)
                assert not residual.requires_grad
                self.charge('feedback_head_rows', 0 if self.no_feedback else n)
                evidence.last_attempt.update(features=numpy(f), logpi=numpy(params[0]),
                    mu=numpy(params[1]), cholesky=numpy(params[2]), uniform=uniform[:, phase].copy(),
                    normal=normal[:, phase].copy(), source_scale=np.array(scale))
                self.charge('attempted_motion_ticks', n)
                y,draw,logp,control_detail=self.sample(params,uniform[:,phase],normal[:,phase],scale,history,position,acc,lo,hi,window,mode,phase)
                for key,value in control_detail.items():step.setdefault('control_'+key,[]).append(numpy(value))
                self.charge('actual_generated_motion_ticks', n)
                evidence.last_attempt['actual_draw'] = y.copy()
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
        detail.update(planner_detail)
        evidence.block_sample(detail, h0, start, result)
        self.charge('joint_block_draw_rows', n)
        return result, detail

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
            self.plan_context=dict(horizon=24-6*k,position=remaining.copy(),lo=lo.copy(),hi=hi.copy(),window=np.full(N,3),position_active=np.ones(N,bool),velocity_active=np.ones(N,bool),radius=np.full(N,self.macro_radius))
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
