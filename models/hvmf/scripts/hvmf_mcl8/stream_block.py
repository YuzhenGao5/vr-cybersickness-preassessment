"""One current-request block in a persistent stream; no future schedule access.

The learned organizer and native sampling algebra follow sealed MCL7. Origin
is the actual world position at the current task's start, retained on revisions.
"""
from m8common import *
import torch
from transition_state import MotionState

@torch.inference_mode()
def advance_block(runner,evidence,model,parents,scale,state,request_origin,noise,task_index,revision):
    assert isinstance(state,MotionState)
    runner.resource.check(torch);g,m=runner.g,runner.m;n=len(state.history)
    ctx=state.context(runner.macro_radius);H=ctx['horizon'];history=state.history.copy();world_before=state.position.copy()
    target=state.request['target']-np.asarray(request_origin);remaining=ctx['position']
    lo,hi=ctx['lo'],ctx['hi'];lop=hip=np.zeros(n,bool)
    x=g.go.features(history,lo,hi,H,lop,hip);velocity=m.causal_speed(history)
    extra=g.mid.extra_features(history,target,remaining,H);ox=g.mid.organizer_features(x,extra)
    p0=g.old.old.oldgen.maskprob(g.mid.probabilities(runner.execution_fold,'C',ox),x[:,0],runner.execution_fold)
    runner.charge('organizer_rows',n);p=p0.copy();feasible=np.ones((n,12),bool);mass=np.ones(n);fallback=np.zeros(n,bool)
    if H==6:
        feasible=g.compatible_interval(velocity[:,None],np.arange(12)[None,:],lo[:,None],hi[:,None],lop[:,None],hip[:,None])[4]
        p=np.where(feasible,p,0);mass=p.sum(1);fallback=mass<=0;p[~fallback]/=mass[~fallback,None];p[fallback]=p0[fallback]
    classes=(noise['categorical'][:,None]>p.cumsum(1)).sum(1);assert (classes<12).all()
    legal=g.sgen.center_bounds(velocity,classes)[4];sx=g.mid.speed_features(x,classes,extra)
    raw_speed=parents['speedhead'](torch.as_tensor(sx,dtype=torch.float32,device=runner.device));runner.charge('speed_head_rows',n)
    raw=raw_speed.detach().cpu().numpy();goal=np.full(n,np.nan)
    if legal.any():goal[legal],_=g.old.sm.sample_numpy(raw[legal],velocity[legal],classes[legal],parents['speedhead'].target_scale,noise['speed'][legal,0],noise['speed'][legal,1])
    active=np.zeros(n,bool)
    if H==6:
        *_,valid,representative=g.compatible_interval(velocity,classes,lo,hi,lop,hip);active=valid&~fallback;goal[active]=representative[active];fallback|=~valid
    assert g.sgen.center_legal(velocity[legal],classes[legal],goal[legal]).all()
    hx=g.sp.features(x,classes,np.where(legal,goal,0),target,remaining);raw_space=parents['sphead'](torch.as_tensor(hx,device=runner.device));runner.charge('spatial_head_rows',n)
    local=np.full((n,2),np.nan);predict=legal&~active
    if predict.any():
        sample,_=g.bf.original_model.sample_numpy(raw_space[predict],noise['spatial_uniform'][predict],noise['spatial_normal'][predict]);local[predict]=sample*parents['sphead'].target_scale
    local[active]=remaining[active];mode=np.where(legal,3 if H==6 else 2,0).astype(np.int64)
    runner.plan_context=ctx
    block,detail=runner.draw(evidence,model,parents,scale,history,classes,np.where(legal,goal,0),np.where(legal[:,None],local,0),lo,hi,lop,hip,3,mode,noise['uniform'],noise['normal'],state.global_tick)
    actual_world=world_before[:,None]+np.cumsum(block,axis=1)
    for phase in range(6):
        current=np.concatenate([history,block[:,:phase+1]],1)
        evidence.add('tick',dict(increments=block[:,phase],world_position=actual_world[:,phase],chord_speed=m.causal_speed(current),request_lower=lo,request_upper=hi,global_target=state.request['target'],request_deadline=np.full(n,state.request['deadline_tick']),task_index=np.full(n,task_index),revision=np.full(n,revision),phase=np.full(n,phase),uniform=noise['uniform'][:,phase],normal=noise['normal'][:,phase],sequence_mode=mode,joint=classes))
    runner.charge('selected_sample_rows',n*6)
    state.advance(block)
    return dict(history=history,world_before=world_before,request_origin=np.asarray(request_origin).copy(),task_index=np.full(n,task_index),revision=np.full(n,revision),deadline=np.full(n,state.request['deadline_tick']),horizon=np.full(n,H),global_tick=np.full(n,state.global_tick-6),random_cursor_before=np.full(n,state.random_cursor-6),velocity_before=history[:,-1]/.1,acceleration_before=(history[:,-1]-history[:,-2])/.01,
        categorical_uniform=noise['categorical'],speed_uniform=noise['speed'],spatial_uniform=noise['spatial_uniform'],spatial_normal=noise['spatial_normal'],organizer_original_probability=p0,organizer_probability=p,classes=classes,learned_speed_goal=goal,local_spatial_goal=local,mode=mode)
