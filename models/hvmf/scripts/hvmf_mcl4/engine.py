"""Causal within-packet feedback under the inherited upper-level request loops.

The macro/event loops below are copied from sealed MCL2, with only tape routing,
phasewise uniforms, and tick/component evidence changed. A packet is executed
sequentially inside draw: every sampled increment enters the next tick history.
Upper-level requests still refresh every six ticks, with original deadlines.
"""
from m4common import *
import torch
old=module('MCL4_readonly_MCL2_execution',ROOT/'scripts/hvmf_mcl2/execute.py')
prior_api=module('MCL4_readonly_MCL3L_execution',ROOT/'scripts/hvmf_mcl3l/execute.py')
prob=module('MCL4_probability',CODE/'model.py')
numpy=old.numpy;Evidence=old.Evidence;MEMBERS=8;select=old.select

def live_features(m,h,history,scale,classes,phase,goal,position,acc,lo,hi,lop,hip,window,mode):
    n=len(h);mode=np.broadcast_to(mode,(n,)).astype(np.int64)
    v,gap,count=m.causal_interval(history,lo,hi,lop,hip)
    x=m.features(h,classes,phase,v,goal,position,acc,lo,hi,lop,hip,window,count,signed_distance=gap).clone()
    mask=torch.as_tensor(mode,device=h.device)
    x[mask==0,41:43]=0
    x[(mask==0)|(mask==1),44:48]=0
    x[(mask==0)|(mask==2),48:56]=0
    history=torch.as_tensor(np.asarray(history)[:,-20:]/scale,dtype=h.dtype,device=h.device).reshape(n,40)
    return torch.cat([x,history,torch.nn.functional.one_hot(mask,4).to(h.dtype)],-1)

def event_tapes(family,c,ticks,namespace=None):
    if namespace is None:return old.event_tapes(family,c,ticks)
    uniform=np.empty((len(c['person'])*8,ticks));normal=np.empty(uniform.shape+(2,))
    for q in range(len(c['person'])):
        for member in range(8):
            rng=np.random.default_rng(keyseed(f'HVMF-MCL4/{namespace}/{family}/row{q}/{c["query_id"][q]}/member{member}'))
            for t in range(ticks):
                uniform[8*q+member,t]=rng.random();normal[8*q+member,t]=rng.standard_normal(2)
    return uniform,normal

def macro_tapes(g,query,namespace=None):
    if namespace is None:return old.Runner('initial').macro.tapes(g,query,False)
    # Separate independent member streams; matched across candidate objectives.
    n=len(query)*8;u=np.empty((n,24));z=np.empty((n,24,2))
    cat=np.empty((n,4));su=np.empty((n,4,2));pu=np.empty((n,4));pn=np.empty((n,4,2))
    for q in range(len(query)):
        for member in range(8):
            row=q*8+member
            key=f'HVMF-MCL4/{namespace}/MACRO/row{q}/{query[q]}/member{member}'
            rng=np.random.default_rng(keyseed(key+'/executor'))
            for t in range(24):u[row,t]=rng.random();z[row,t]=rng.standard_normal(2)
            cat[row]=np.random.default_rng(keyseed(key+'/organizer')).random(4)
            su[row]=np.random.default_rng(keyseed(key+'/speed')).random((4,2))
            rng=np.random.default_rng(keyseed(key+'/space'));pu[row]=rng.random(4);pn[row]=rng.standard_normal((4,2))
    return u,z,cat,su,pu,pn

class Runner(old.Runner):
    def __init__(self,method,training=False,namespace=None):
        super().__init__('initial')
        self.method=method;self.training=training;self.namespace=namespace
        self.scores=[];self.ledger={'actual_generated_motion_ticks':0,'attempted_motion_ticks':0,'selected_sample_rows':0,'joint_block_draw_rows':0,
          'encoder_rows':0,'organizer_rows':0,'speed_head_rows':0,'spatial_head_rows':0,'legacy_step_density_rows':0,
          'packet_forward_rows':0,'feedback_head_rows':0,'optimizer_updates':0}
        self.resource=Resource(cpu=10800,wall=18000,rss=8*2**30,gpu=6*2**30)
    def charge(self,key,rows):
        self.ledger[key]=self.ledger.get(key,0)+int(rows)
        assert self.ledger['attempted_motion_ticks']<=26_000_000
    def load_parents(self,fold):
        parents,scale=super().load_parents(fold)
        parents['blind']=self.g.sgen.m.parent.load_adapter(fold,'B','cuda')[0]
        parents['spatial']=self.g.sgen.m.load_adapter(fold,'C','cuda')[0]
        for model in parents.values():model.eval().requires_grad_(False)
        return parents,scale
    def load_prior(self,fold,seed):return prior_api.load_model('FLEX','SELECTIVE',fold,seed)[0]
    def draw(self,evidence,model,parents,scale,history,classes,goal,position,lo,hi,lop,hip,window,mode,uniform,normal,start):
        # The caller may be in the inherited inference-mode request loop. Enable
        # graph construction only for the new head and its observed-action score.
        with torch.inference_mode(False):
            return self._draw(evidence,model,parents,scale,history,classes,goal,position,lo,hi,lop,hip,window,mode,uniform,normal,start)
    def _draw(self,evidence,model,parents,scale,history,classes,goal,position,lo,hi,lop,hip,window,mode,uniform,normal,start):
        prior,head=model;h0=history[:,-20:].copy();history=h0.copy();n=len(history)
        assert uniform.shape==(n,6) and normal.shape==(n,6,2)
        mode=np.broadcast_to(mode,(n,)).astype(np.int64);acc=np.zeros((n,2));outputs=[];step={}
        evidence.last_attempt=dict(history=h0,uniform=uniform,normal=normal,start_tick=np.array(start),
            goal=np.asarray(goal),position=np.asarray(position),lower=np.asarray(lo),upper=np.asarray(hi),mode=mode,
            classes=np.asarray(classes),window=np.asarray(window),lower_open=np.asarray(lop),upper_open=np.asarray(hip))
        with torch.no_grad():
            h,_=self.m.encode_gt(parents['net'],parents['gt'],scale,history,classes,0);self.charge('encoder_rows',n)
            x0=old.sequence.features(self.m,h,history,scale,classes,np.asarray(goal),np.asarray(position),lo,hi,lop,hip,window,mode)
            packet=None if self.method=='EVENT' else tuple(v.detach().to(torch.float64) for v in prior(x0))
            if packet is not None:self.charge('packet_forward_rows',n)
        evidence.last_attempt['features']=numpy(x0)
        if packet is not None:
            for key,value in zip(['packet_logpi','packet_mu','packet_cholesky'],packet):evidence.last_attempt[key]=numpy(value)
        details=[]
        for phase in range(6):
            for key in ['actual_draw','logpi','mu','cholesky','teacher_raw']:
                evidence.last_attempt.pop(key,None)
            evidence.last_attempt.update(phase=np.array(phase),history=history[:,-20:].copy(),
                completed_prefix=np.stack(outputs,1) if outputs else np.empty((n,0,2)),
                current_uniform=uniform[:,phase].copy(),current_normal=normal[:,phase].copy())
            with torch.no_grad():
                if phase:
                    h,_=self.m.encode_gt(parents['net'],parents['gt'],scale,history[:,-20:],classes,phase);self.charge('encoder_rows',n)
                f=live_features(self.m,h,history,scale,classes,phase,goal,position,acc,lo,hi,lop,hip,window,mode)
                if self.method=='EVENT':
                    hh,base=self.m.encode_gt(parents['net'],parents['gt'],scale,history[:,-20:],classes,phase);self.charge('encoder_rows',n)
                    v,gap,count=self.m.causal_interval(history,lo,hi,lop,hip)
                    rawf=self.m.features(hh,classes,phase,v,goal,position,acc,lo,hi,lop,hip,window,count,signed_distance=gap)
                    raws=[parents['blind'](rawf[:,:44],base),parents['ce2'](torch.cat([rawf[:,:44],rawf[:,48:]],1),base),parents['spatial'](rawf[:,:48],base),parents['joint'](rawf,base)]
                    raw=torch.stack(raws,1)[torch.arange(n,device=h.device),torch.as_tensor(mode,device=h.device)]
                    lp,mu,sd,rho=self.m.bf.original_model.parameters(raw)
                    lp,mu,sd,rho=[v.double() for v in [lp,mu,sd,rho]]
                    chol=sd.new_zeros(n,3,2,2);chol[...,0,0]=sd[...,0];chol[...,1,0]=sd[...,1]*rho;chol[...,1,1]=sd[...,1]*torch.sqrt(1-rho*rho)
                    cond=prob.StepParams(lp.double(),mu.double(),chol.double());self.charge('legacy_step_density_rows',n)
                elif self.method=='REPLAN1':
                    if phase:
                        # Explicit naive receding-six-horizon comparator: the
                        # current remaining local target is assigned to a fresh
                        # six-step prediction; actual task deadlines never move.
                        xx=old.sequence.features(self.m,h,history[:,-20:],scale,classes,np.asarray(goal),np.asarray(position)-acc,lo,hi,lop,hip,window,mode)
                        fresh=tuple(v.detach().double() for v in prior(xx));self.charge('packet_forward_rows',n)
                    else:fresh=packet
                    cond=prob.conditional(fresh,torch.empty((n,0),device=h.device,dtype=torch.float64))
                    for key,value in zip(['replan_logpi','replan_mu','replan_cholesky'],fresh):step.setdefault(key,[]).append(numpy(value))
                else:
                    prefix=np.stack(outputs,1).reshape(n,-1)/scale if outputs else np.empty((n,0))
                    cond=prob.conditional(packet,torch.as_tensor(prefix,device=h.device,dtype=torch.float64))
            evidence.last_attempt.update(history=history[:,-20:].copy(),features=numpy(f),phase=np.array(phase),
                completed_prefix=np.stack(outputs,1) if outputs else np.empty((n,0,2)))
            with torch.set_grad_enabled(self.training and head is not None):
                params,residual=prob.adapt(head,f,cond,return_residual=True) if head is not None else (cond,None)
                if head is not None:self.charge('feedback_head_rows',n)
                evidence.last_attempt.update(history=history[:,-20:].copy(),features=numpy(f),
                    logpi=numpy(params[0]),mu=numpy(params[1]),cholesky=numpy(params[2]),
                    uniform=uniform[:,phase].copy(),normal=normal[:,phase].copy(),
                    start_tick=np.array(start),phase=np.array(phase),source_scale=np.array(scale),
                    completed_prefix=np.stack(outputs,1) if outputs else np.empty((n,0,2)))
                self.charge('attempted_motion_ticks',n)
                if self.method=='EVENT':
                    evidence.last_attempt['teacher_raw']=numpy(raw)
                    y,component=self.m.bf.original_model.sample_numpy(raw,uniform[:,phase],normal[:,phase]);y*=scale
                    draw=dict(component=component);step.setdefault('teacher_raw',[]).append(numpy(raw))
                else:y,draw=prob.draw_numpy(params,uniform[:,phase],normal[:,phase],scale)
                self.charge('actual_generated_motion_ticks',n)
                evidence.last_attempt['actual_draw']=y.copy()
                observed=torch.as_tensor(y,device=h.device,dtype=torch.float64)
                logp=prob.mixture_log_prob2(params,observed,source_scale=scale)
                assert bool(torch.isfinite(logp).all()) and np.isfinite(y).all()
                if self.training:self.scores.append(logp)
            for key,value in zip(['logpi','mu','cholesky'],params):step.setdefault(key,[]).append(numpy(value))
            for key,value in zip(['reference_logpi','reference_mu','reference_cholesky'],cond):step.setdefault(key,[]).append(numpy(value))
            step.setdefault('features',[]).append(numpy(f));step.setdefault('log_density',[]).append(numpy(logp))
            step.setdefault('component',[]).append(draw['component'])
            if residual is not None:step.setdefault('residual',[]).append(numpy(residual))
            outputs.append(y);acc+=y;history=np.concatenate([history,y[:,None]],1)[:,-20:]
        result=np.stack(outputs,1)
        detail={f'step_{k}':np.stack(v,1) for k,v in step.items()}
        detail.update(uniform=uniform,normal=normal,features=numpy(x0),
            goal=np.broadcast_to(goal,(n,)),position=np.broadcast_to(position,(n,2)),lower=np.broadcast_to(lo,(n,)),upper=np.broadcast_to(hi,(n,)),
            lower_open=np.broadcast_to(lop,(n,)),upper_open=np.broadcast_to(hip,(n,)),window=np.broadcast_to(window,(n,)),mode=mode,classes=np.asarray(classes))
        if packet is not None:
            for key,value in zip(['logpi','mu','cholesky'],packet):detail['packet_'+key]=numpy(value)
        evidence.block_sample(detail,h0,start,result);self.charge('joint_block_draw_rows',n)
        return result,detail

    # The inherited outer loops follow below. Their event state machine and
    # organizer/speed/spatial request formulas are unchanged.

    @torch.inference_mode()
    def event_run(self, family, cohort, ids, fold, parents, scale, model, arm, seed, ticks=84):
        c = select(cohort, ids)
        n, N = len(ids), len(ids)*MEMBERS
        prefix = np.repeat(c['history'], MEMBERS, axis=0).copy()
        uniform, normal = event_tapes(family, c, ticks, self.namespace)
        source_ids = c['source_index'] if ticks == 240 else ids
        if self.namespace is None:old.verify_event_tapes(family, fold, source_ids, uniform, normal, c)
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
                            uniform[:, tick:tick+6], normal[:, tick:tick+6], tick)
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
        uniform, normal, cat, su, pu, pn = self.macro.tapes(g, c['query_id'][ids], False) if self.namespace is None else macro_tapes(g, c['query_id'][ids], self.namespace)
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
        out.update(self.metadata(c, ids, fold, scale)); out['macro_target'] = c['macro_target'][ids]
        return out

