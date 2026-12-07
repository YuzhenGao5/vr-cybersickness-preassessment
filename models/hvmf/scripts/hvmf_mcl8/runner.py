"""MCL8 request-lifecycle adapter over the sealed MCL7 stochastic executor.

Only current executed state and already-visible request enter the law. Initial
arms leave macro/external/native-local sampling exactly inherited from MCL7.
"""
from m8common import *
import torch
from transition_state import event_context
parent=module('MCL8_sealed_MCL7_runner',M7CODE/'runner.py')
numpy=parent.numpy;Evidence=parent.Evidence;MEMBERS=8
ARMS=['TASK_HORIZON','CONTINUOUS_HORIZON','STATE_BRIDGE']

class Runner(parent.Runner):
    def __init__(self,variant,stage='outer',namespace=None):
        assert variant in ARMS
        super().__init__('HORIZON_VALID_UNPOOLED',stage,namespace)
        self.variant=variant;self.derivative_sigma=None;self.transition_math=None
    def load_parents(self,fold):
        result=super().load_parents(fold)
        if self.variant=='STATE_BRIDGE':
            scales=read(OUT/'derivative_reference.json')
            self.derivative_sigma=float(scales['folds'][str(fold)]['increment_second_difference_sigma'])
        return result
    def plan(self,unconditioned,history,position,lo,hi,window,mode,calibrator,scale):
        ctx=self.plan_context
        if self.variant!='STATE_BRIDGE' and (ctx is None or not ctx.get('m8_context',False)):
            return super().plan(unconditioned,history,position,lo,hi,window,mode,calibrator,scale)
        if ctx is None:
            mode=np.broadcast_to(mode,(len(history),))
            ctx=dict(horizon=6,position=np.asarray(position),lo=np.broadcast_to(lo,(len(history),)),hi=np.broadcast_to(hi,(len(history),)),window=np.broadcast_to(window,(len(history),)),position_active=mode>=2,velocity_active=np.isin(mode,[1,3]),radius=np.full(len(history),self.radius),native_local=True)
        n=len(history);horizon=np.broadcast_to(ctx['horizon'],(n,));packets=None;details={}
        original=self.plan_context
        for horizon_value in np.unique(horizon):
            ids=np.flatnonzero(horizon==horizon_value);sub={k:(v[ids].copy() if isinstance(v,np.ndarray) and len(v)==n else v) for k,v in ctx.items()}
            sub['horizon']=int(horizon_value);self.plan_context=sub
            up=tuple(v[ids] for v in unconditioned)
            if self.variant=='STATE_BRIDGE':
                packet,detail=self.bridge_plan(up,history[ids],np.asarray(position)[ids],np.broadcast_to(lo,(n,))[ids],np.broadcast_to(hi,(n,))[ids],np.broadcast_to(window,(n,))[ids],np.broadcast_to(mode,(n,))[ids],calibrator,scale)
            else:
                packet,detail=super().plan(up,history[ids],np.asarray(position)[ids],np.broadcast_to(lo,(n,))[ids],np.broadcast_to(hi,(n,))[ids],np.broadcast_to(window,(n,))[ids],np.broadcast_to(mode,(n,))[ids],calibrator,scale)
            if packets is None:packets=[v.new_empty((n,)+v.shape[1:]) for v in packet]
            for dest,v in zip(packets,packet):dest[ids]=v
            for key,value in detail.items():
                if key not in details:details[key]=np.empty((n,)+value.shape[1:],dtype=value.dtype)
                details[key][ids]=value
        self.plan_context=original
        self.last_plan_context={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in ctx.items()}
        self.last_plan_context['horizon']=horizon.copy()
        for key in ['original_deadline_tick','original_deadline_active','original_stage','original_failed','request_expired','expired_spatial_released','global_tick']:
            if key in ctx:details['transition_'+key]=ctx[key].copy()
        return tuple(packets),details
    def bridge_plan(self,unconditioned,history,position,lo,hi,window,mode,calibrator,scale):
        if self.transition_math is None:self.transition_math=module('MCL8_derivative_probability',CODE/'transition_probability.py')
        math_api=self.transition_math
        ctx=self.plan_context;n=len(history);multipliers,_=calibrator.multipliers()
        p=numpy(multipliers)
        sigma=self.radius/2*p[np.maximum(np.broadcast_to(mode,(n,))-2,0)] if ctx.get('native_local',False) else np.full(n,self.radius/2*p[1])
        packet,detail=math_api.planned_packet(unconditioned,history,self.dynamics['beta'],self.dynamics['innovation_variance_native'],ctx, sigma,scale,self.derivative_sigma,parent.bridge.gaussian_potential)
        detail['planner_stage_code']=np.full(n,0 if self.stage=='inner' else 1)
        return packet,detail
    @torch.inference_mode()
    def event_run(self,family,cohort,ids,fold,parents,scale,model,arm,seed,ticks=84):
        assert seed in SEEDS and ticks==84
        c=parent.m4.select(cohort,ids);n=len(ids);N=n*8
        prefix=np.repeat(c['history'],8,axis=0).copy();uniform,normal=parent.m4.event_tapes(family,c,ticks,self.namespace)
        if self.namespace is None:parent.m4.old.verify_event_tapes(family,fold,ids,uniform,normal,c)
        state=self.event.State(N,family,'EVENT');total=np.zeros((N,2));acc=np.zeros_like(total);hits=[]
        evidence=self.pending=Evidence(n,ticks)
        for tick in range(ticks):
            phase=tick%6;t=tick+1
            if phase==0:
                self.resource.check(torch)
                lo,hi,lop,hip,goal,target,oldmode=self.event.requests(family,c,state,total)
                classes=self.event.goal_class(self.event.speed(prefix),goal);position=target-total;acc=np.zeros_like(total)
                assert self.m.temporal.compatible_interval(self.event.speed(prefix),classes,lo,hi,lop,hip)[4].all()
                mode=np.where(oldmode==2,3,1).astype(np.int64)
                ctx=event_context(state.stage,state.start,state.failed,tick,position,lo,hi,self.radius,self.variant!='TASK_HORIZON')
                ctx['position_active'] &= oldmode==2
                ctx['expired_spatial_released'] &= oldmode==2
                mode=np.where(ctx['expired_spatial_released']&(oldmode==2),1,mode)
                self.plan_context=ctx
                block,detail=self.draw(evidence,model,parents,scale,prefix,classes,goal,position,lo,hi,lop,hip,3,mode,uniform[:,tick:tick+6],normal[:,tick:tick+6],tick)
            before=acc.copy();stage=state.stage.copy();start=state.start.copy();y=block[:,phase].copy()
            prefix=np.concatenate([prefix,y[:,None]],1);total+=y;acc+=y
            speed=self.event.speed(prefix);hit=self.event.inside(speed,lo,hi,lop,hip);hits.append(hit)
            position_ok=np.linalg.norm(total-target,axis=-1)<=np.repeat(c['radius'],8) if family=='JOINT_RETURN' else np.ones(N,bool)
            state.step(t,np.stack(hits,1),position_ok)
            self.charge('selected_sample_rows',N)
            evidence.add('tick',dict(increments=y,chord_speed=speed,lower=lo,upper=hi,lower_open=lop,upper_open=hip,global_target=target,local_target=position,local_accumulated_before=before,joint=classes,mode=oldmode,sequence_mode=mode,
                stage_before=stage,stage_after=state.stage.copy(),failure_code=state.failed.copy(),stage_start_before=start,current_request_hit=hit,position_hit=position_ok,completed_ticks=state.complete.copy(),strict_stage_after=state.stage.copy(),strict_failure=state.failed.copy(),strict_completed_ticks=state.complete.copy(),uniform=uniform[:,tick],normal=normal[:,tick],phase=np.full(N,phase,np.int8),
                transition_horizon=ctx['horizon'],original_deadline_tick=ctx['original_deadline_tick'],original_deadline_active=ctx['original_deadline_active'],expired_spatial_released=ctx['expired_spatial_released'],execution_position_active=ctx['position_active']))
        out=evidence.output(complete=True);out.update(self.metadata(cohort,ids,fold,scale))
        out.update(final_completion=state.complete.reshape(n,8,3),final_failure=state.failed.reshape(n,8),failure_tick=state.failure_tick.reshape(n,8),strict_final_completion=state.complete.reshape(n,8,3).copy(),strict_final_failure=state.failed.reshape(n,8).copy(),strict_failure_tick=state.failure_tick.reshape(n,8).copy())
        self.plan_context=None
        return out
