"""Causal10Hz request/state contract. No neural model or synthetic motion."""
import numpy as np

class MotionState:
    """One persistent execution stream per member; requests never reset history."""
    def __init__(self,history,position=None):
        self.history=np.asarray(history,dtype=np.float64).copy()
        assert self.history.ndim==3 and self.history.shape[1:]==(20,2) and np.isfinite(self.history).all()
        self.position=np.zeros((len(history),2),np.float64) if position is None else np.asarray(position,np.float64).copy()
        assert self.position.shape==(len(history),2) and np.isfinite(self.position).all()
        self.global_tick=0;self.random_cursor=0;self.request=None;self.request_log=[]
    @property
    def velocity(self):return self.history[:,-1]/.1
    @property
    def acceleration(self):return (self.history[:,-1]-self.history[:,-2])/.01
    def install(self,request_id,target,lower,upper,deadline_tick,*,visible_tick,position_active=True,replacement=False):
        assert visible_tick==self.global_tick,'Future requests cannot enter current context'
        assert self.global_tick%6==0,'This native6 interface accepts requests at execution-block boundaries'
        assert int(deadline_tick)==deadline_tick and deadline_tick>self.global_tick and deadline_tick%6==0
        if replacement:
            assert self.request is not None and self.request['deadline_tick']==deadline_tick,'Replacement retains declared true deadline'
        else:
            assert self.request is None or self.global_tick>=self.request['deadline_tick'],'An unexpired request requires explicit same-deadline replacement'
        n=len(self.history);target=np.broadcast_to(np.asarray(target,np.float64),(n,2)).copy()
        lower=np.broadcast_to(np.asarray(lower,np.float64),(n,)).copy();upper=np.broadcast_to(np.asarray(upper,np.float64),(n,)).copy()
        assert np.isfinite(target).all() and np.isfinite(lower).all() and np.isfinite(upper).all() and np.all((lower>=0)&(upper>lower))
        self.request=dict(request_id=str(request_id),target=target,lower=lower,upper=upper,deadline_tick=int(deadline_tick),visible_tick=int(visible_tick),position_active=bool(position_active))
        self.request_log.append(dict(request_id=str(request_id),visible_tick=int(visible_tick),deadline_tick=int(deadline_tick),replacement=bool(replacement),state_tick=self.global_tick,random_cursor=self.random_cursor))
    def context(self,radius):
        assert self.request is not None
        q=self.request;remaining=q['deadline_tick']-self.global_tick
        assert 6<=remaining<=24 and remaining%6==0,'Explicit24tick request API; expired requests require explicit lifecycle handling'
        n=len(self.history)
        return dict(horizon=remaining,position=q['target']-self.position,lo=q['lower'].copy(),hi=q['upper'].copy(),window=np.full(n,3),position_active=np.full(n,q['position_active']),velocity_active=np.ones(n,bool),radius=np.full(n,radius))
    def advance(self,increments):
        y=np.asarray(increments,np.float64);assert y.shape==(len(self.history),6,2) and np.isfinite(y).all()
        self.position+=y.sum(1);self.history=np.concatenate([self.history,y],1)[:,-20:]
        self.global_tick+=6;self.random_cursor+=6
    def snapshot(self):
        return dict(history=self.history.copy(),position=self.position.copy(),velocity=self.velocity.copy(),acceleration=self.acceleration.copy(),global_tick=self.global_tick,random_cursor=self.random_cursor)

def event_context(stage,start,failed,tick,target_remaining,lo,hi,radius,release_expired):
    """Original EVENT predicates unchanged. Only execution planning context differs."""
    stage=np.asarray(stage);start=np.asarray(start);failed=np.asarray(failed);n=len(stage)
    pending=np.isin(stage,[0,2]);deadline=np.where(stage==1,start+12,start+24);deadline=np.where(stage==3,-1,deadline);expired=failed!=0
    horizon=np.where(pending,np.maximum(6,deadline-tick),6).astype(np.int64)
    assert np.all(np.isin(horizon,[6,12,18,24]))
    released=expired & release_expired
    active_position=(stage!=3)&~released
    horizon=np.where(released,6,horizon)
    return dict(horizon=horizon,position=np.asarray(target_remaining).copy(),lo=np.asarray(lo).copy(),hi=np.asarray(hi).copy(),window=np.full(n,3),position_active=active_position,velocity_active=np.ones(n,bool),radius=np.full(n,radius),m8_context=True,
        original_deadline_tick=deadline,original_deadline_active=stage!=3,original_stage=stage.copy(),original_failed=failed.copy(),request_expired=expired,expired_spatial_released=released,global_tick=np.full(n,tick))
