"""Bounded real closed-loop frozen CE2/J2 execution with matched absolute-time noise."""
from mcommon import *
legacy_common=old();STAGES=legacy_common.STAGES
speed=legacy_common.speed;goal_class=legacy_common.goal_class;inside=legacy_common.inside
load_models_module=legacy_common.load_models_module
sys.path.insert(0,str(ROOT/'scripts/hvmf_bva3'))
from continuity_model import sample as continuity_sample,load as load_continuity

from fixed_operator import operator
from resource import Resource
import torch

class State:
 def __init__(self,n,family,arm):
  self.family=family;self.arm=arm;self.stage=np.zeros(n,np.int8);self.start=np.zeros(n,np.int16)
  self.failed=np.zeros(n,np.int8);self.complete=np.full((n,3),-1,np.int16);self.failure_tick=np.full(n,-1,np.int16)
 def step(self,t,hits,position_ok):
  # Called after actually sampling tick t (one based). No hypothetical state transition.
  valid=self.failed==0;stage=self.stage.copy();age=t-self.start
  bad=valid&(stage==1)&~hits[:,-1]
  self.failed[bad]=2;self.failure_tick[bad]=t
  if t%6:return
  valid=self.failed==0
  current=hits[:,-3:].all(1)&(age>=3)&position_ok
  due=(age==24) if self.arm=='FIXED' else (age%6==0)
  for s in [0,2]:
   eligible=valid&(stage==s);yes=eligible&due&current
   self.complete[yes,s]=t;self.stage[yes]=(2 if self.family=='JOINT_RETURN' else 1) if s==0 else 3;self.start[yes]=t
   no=eligible&~yes&(age>=24);self.failed[no]=1 if s==0 else 3;self.failure_tick[no]=t
  yes=(self.failed==0)&(stage==1)&(age==12)
  self.complete[yes,1]=t;self.stage[yes]=2;self.start[yes]=t

def cohorts():
 local=arrays(BASE/STAGES['CE2']/'evidence/local_reference.npz');ix=np.flatnonzero(local['w']==3)
 keep=['query_id','person','segment','fold','original_block_id','view_id','history','human','lower','upper','lower_open','upper_open']
 c={k:local[k][ix] for k in keep};c['source_index']=ix;c['initial_speed']=speed(c['history'])
 r=arrays(BASE/STAGES['S1']/'spatial_local_metadata.npz',['radii'])['radii'];c['radius']=r[c['fold']];c['target']=c['human'].sum(1)
 macro=arrays(BASE/STAGES['S1']/'evidence/joint_reference.npz');d={k:macro[k] for k in ['query_id','person','segment','fold','history','human']};n=len(d['person'])
 d.update(original_block_id=d['query_id'].copy(),view_id=np.arange(n,dtype=np.int32),source_index=np.arange(n),initial_speed=speed(d['history']),lower=np.zeros(n),upper=np.full(n,.05),lower_open=np.zeros(n,bool),upper_open=np.zeros(n,bool),radius=np.full(n,np.nan),target=np.zeros((n,2)))
 return {'SPEED_RETURN':c,'JOINT_RETURN':c,'LOW_CYCLE':d}

def tapes(family,c):
 n=len(c['person']);u=np.empty((n*8,84));z=np.empty((n*8,84,2))
 for q in range(n):
  for j in range(8):
   key=f'HVMF-BVA3-AC-v1/{family}/{c["query_id"][q]}/{c["view_id"][q]}/1701/member/{j}'
   seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little');r=np.random.Generator(np.random.PCG64(seed))
   for t in range(84):u[q*8+j,t]=r.random();z[q*8+j,t]=r.standard_normal(2)
 return u,z

def requests(family,c,state,total):
 repeat=lambda k:np.repeat(c[k],8,axis=0);returning=state.stage>=2
 firstlo,firsthi=repeat('lower'),repeat('upper')
 if family=='LOW_CYCLE':rlo=np.full(len(total),.10);rhi=np.full(len(total),.20)
 else:rlo=np.maximum(0,repeat('initial_speed')-.025);rhi=repeat('initial_speed')+.025
 lo=np.where(returning,rlo,firstlo);hi=np.where(returning,rhi,firsthi)
 lop=np.where(returning,False,repeat('lower_open'));hip=np.where(returning,False,repeat('upper_open'))
 g=(lo+hi)/2;target=np.where(returning[:,None],0,repeat('target'))
 mode=np.where((family=='JOINT_RETURN')&(state.stage!=3),2,1).astype(np.int8)
 return lo,hi,lop,hip,g,target,mode

class RobustState(State):
 def __init__(self,n,family,arm):
  super().__init__(n,family,arm);self.run=np.zeros(n,np.int16);self.bad_run=np.zeros(n,np.int16);self.episodes=np.zeros(n,np.int8)
 def step(self,t,hits,position_ok):
  stage=self.stage.copy();valid=self.failed==0;age=t-self.start;hit=hits[:,-1]
  holding=valid&(stage==1)
  self.episodes[holding&~hit&(self.bad_run==0)]+=1
  self.bad_run=np.where(holding&~hit,self.bad_run+1,0)
  self.run=np.where(holding&hit,self.run+1,0)
  bad=holding&((self.bad_run>=3)|(self.episodes>1))
  self.failed[bad]=2;self.failure_tick[bad]=t
  if t%6:return
  valid=self.failed==0
  current=hits[:,-6:].all(1)&(age>=6)&position_ok
  for st in [0,2]:
   eligible=valid&(stage==st);yes=eligible&current
   self.complete[yes,st]=t;self.stage[yes]=(2 if self.family=='JOINT_RETURN' else 1) if st==0 else 3;self.start[yes]=t
   no=eligible&~yes&(age>=24);self.failed[no]=1 if st==0 else 3;self.failure_tick[no]=t
  yes=(self.failed==0)&(stage==1)&(self.run>=12)
  self.complete[yes,1]=t;self.stage[yes]=2;self.start[yes]=t
  no=(self.failed==0)&(stage==1)&~yes&(age>=24);self.failed[no]=2;self.failure_tick[no]=t

def analytic_admission():
 for cls in [State,RobustState]:
  s=cls(1,'LOW_CYCLE','EVENT')
  for t in range(1,85):s.step(t,np.ones((1,t),bool),np.ones(1,bool))
  assert s.complete[0].tolist()==[6,18,24] and s.failed[0]==0
 s=RobustState(1,'LOW_CYCLE','ROBUST_IID');hits=[]
 for t in range(1,85):
  hits.append(t!=8);s.step(t,np.array([hits]),np.ones(1,bool))
 assert s.complete[0].tolist()==[6,24,30] and s.failed[0]==0
 for misses in [{8,9,10},{8,10}]:
  s=RobustState(1,'LOW_CYCLE','ROBUST_IID');hits=[]
  for t in range(1,85):
   hits.append(t not in misses);s.step(t,np.array([hits]),np.ones(1,bool))
  assert s.failed[0]==2 and s.complete[0,2]==-1
 s=State(1,'LOW_CYCLE','EVENT')
 for t in range(1,85):s.step(t,np.full((1,t),t!=8,bool),np.ones(1,bool))
 assert s.failed[0]==2 and s.failure_tick[0]==8
 return {'status':'PASS','checks':['unchanged_strict_single_miss_failure','allhit_both_policies','bounded_one_excursion_recovery','sustained_departure_failure','second_excursion_failure'],'neural_calls':0}

@torch.inference_mode()
def run(family,arm,c,m,net,gt,ce2,joint,scale,u,z,ledger,start_wall):
 n=len(c['person']);N=n*8;prefix=np.repeat(c['history'],8,axis=0).copy();state=(RobustState(N,family,arm) if arm=='ROBUST_IID' else State(N,family,'EVENT'));strict=State(N,family,'EVENT');strict_hits=[];total=np.zeros((N,2));acc=np.zeros((N,2))
 keys=['increments','raw','GT_raw','features','component','chord_speed','lower','upper','lower_open','upper_open','global_target','local_target','local_accumulated_before','joint','mode','stage_before','stage_after','failure_code','stage_start_before','current_request_hit','position_hit','completed_ticks','strict_stage_after','strict_failure','strict_completed_ticks']
 vals={k:[] for k in keys};activehits=[];digests=[]
 for tick in range(84):
  phase=tick%6;t=tick+1
  if phase==0:
   lo,hi,lop,hip,g,target,mode=requests(family,c,state,total);a=goal_class(speed(prefix),g);pos=target-total;acc=np.zeros_like(total)
   bounds=m.temporal.compatible_interval(speed(prefix),a,lo,hi,lop,hip)
   assert bounds[4].all(),'No silent impossible coarse condition'
  st=state.stage.copy();ststart=state.start.copy();before=acc.copy();hist=prefix[:,-20:];digests.append(hashlib.sha256(np.ascontiguousarray(hist).tobytes()).hexdigest())
  op=operator(m,net,gt,ce2,joint,scale,prefix,a,phase,g,pos,acc,lo,hi,lop,hip,3,mode)
  base=op['GT_raw'];raw=op['raw'];x=op['features'].cpu().numpy()
  # Save float32 decoded distribution parameters to permit exact model-free sampling replay.
  y,comp,adapted=continuity_sample(continuity,prefix[:,-20:],raw,scale,u[:,tick],z[:,tick],m.spatial.bf.original_model)
  decoded=[torch.as_tensor(adapted[k]) for k in ['logpi','mu','sigma','rho']]
  ledger['selected_sample_rows']+=N
  for opkey in ['encoder_GT_rows','CE2_adapter_rows','J2_adapter_rows']:ledger[opkey]+=N
  if not torch.isfinite(raw).all() or not np.isfinite(y).all():
   npz('failure_payload.npz',history=prefix,raw=raw.cpu().numpy(),increments=y,uniform=u[:,tick],normal=z[:,tick],tick=np.array(t))
   save('generation_failure.json',{'family':family,'arm':arm,'tick':t,'no_retry':True});raise FloatingPointError('Nonfinite actualmotion retained; no retry')
  prefix=np.concatenate([prefix,y[:,None]],1);total+=y;acc+=y;vnew=speed(prefix)
  hit=inside(vnew,lo,hi,lop,hip);activehits.append(hit)
  spaceok=np.linalg.norm(total-target,axis=-1)<=np.repeat(c['radius'],8) if family=='JOINT_RETURN' else np.ones(N,bool)
  state.step(t,np.stack(activehits,1),spaceok)
  slo,shi,slop,ship,sg,starget,smode=requests(family,c,strict,total)
  strict_hits.append(inside(vnew,slo,shi,slop,ship))
  sspace=np.linalg.norm(total-starget,axis=-1)<=np.repeat(c['radius'],8) if family=='JOINT_RETURN' else np.ones(N,bool)
  strict.step(t,np.stack(strict_hits,1),sspace)
  data=[y,raw.cpu().numpy(),base.cpu().numpy(),x,comp,vnew,lo,hi,lop,hip,target,pos,before,a,mode,st,state.stage.copy(),state.failed.copy(),ststart,hit,spaceok,state.complete.copy(),strict.stage.copy(),strict.failed.copy(),strict.complete.copy()]
  for k,vv in zip(keys,data):vals[k].append(vv.copy())
  for k,vv in zip(['logpi','mu','sigma','rho'],decoded):vals.setdefault(k,[]).append(vv.cpu().numpy().copy())
  for k in ['affine_logscale','affine_shift','continuity_features']:vals.setdefault(k,[]).append(adapted[k].copy())
  assert ledger['selected_sample_rows']<=check_budget['planned_sample_rows']
  resource.check(torch)
 if arm!='ROBUST_IID':
  assert np.array_equal(state.complete,strict.complete) and np.array_equal(state.failed,strict.failed),'Strict shadow must exactly reproduce unchanged EVENT semantics'
 out={k:np.stack(vv,1).reshape((n,8,84)+vv[0].shape[1:]) for k,vv in vals.items()}
 out.update(uniform=u.reshape(n,8,84),normal=z.reshape(n,8,84,2),history_digest=np.array(digests),scale=np.array(scale),final_completion=state.complete.reshape(n,8,3),final_failure=state.failed.reshape(n,8),failure_tick=state.failure_tick.reshape(n,8),strict_final_completion=strict.complete.reshape(n,8,3),strict_final_failure=strict.failed.reshape(n,8),strict_failure_tick=strict.failure_tick.reshape(n,8))
 return out

def main():
 global check_budget,resource,continuity
 check();assert read(OUT/'training_manifest.json')['status']=='COMPLETE'
 assert not (OUT/'rollout_manifest.json').exists()
 check_budget={'planned_sample_rows':4*969*8*84};resource=Resource(1200,1800,4*2**30,3*2**30)
 torch.set_num_threads(1);m=load_models_module();device='cuda';cs=cohorts()
 for family,c in cs.items():npz('cohorts/'+family+'.npz',**c)
 ledger={k:0 for k in ['selected_sample_rows','encoder_GT_rows','CE2_adapter_rows','J2_adapter_rows','optimizer_updates']}
 records=[];weights=[];start=time.perf_counter()
 save('generation_started.json',{'protocol':binding(OUT/'protocol.json'),'time':now(),'code':{str(p.relative_to(ROOT)):binding(p) for p in CODE.glob('*.py')},'training':binding(OUT/'training_manifest.json'),'baseline':str(BVA3)})
 for fold in range(4):
  net,gt,scale,before=m.load_frozen(fold,device);ce2=m.temporal.load_adapter(fold,'C',device)[0];joint=m.load_adapter(fold,'J',device)[0]
  hashes=lambda:{'base':m.hashes(net,gt),'CE2':m.bf.tensor_hash(ce2.state_dict()),'J2':m.bf.tensor_hash(joint.state_dict())}
  prior=hashes()
  for family,c in cs.items():
   ids=np.flatnonzero(c['fold']==fold);batch={k:v[ids] for k,v in c.items()};u,z=tapes(family,batch)
   oldz=arrays(BVA3/f'actual/{family}/EVENT_IID/fold{fold}.npz')
   assert np.array_equal(u.reshape(oldz['uniform'].shape),oldz['uniform']) and np.array_equal(z.reshape(oldz['normal'].shape),oldz['normal'])
   del oldz
   for arm in ARMS:
    continuity=load_continuity(fold,arm,device)
    out=run(family,arm,batch,m,net,gt,ce2,joint,scale,u,z,ledger,start);out['innovation']=z.reshape(len(ids),8,84,2);out['indices']=ids
    path=f'actual/{family}/{arm}/fold{fold}.npz';npz(path,**out)
    records.append(dict(family=family,arm=arm,fold=fold,path=path,queries=len(ids),members=8,ticks=84,binding=binding(OUT/path)))
    save('rollout_manifest.json',dict(status='RUNNING',records=records,ledger=ledger,weights=weights,baseline_root=str(BVA3)))
  assert hashes()==prior;weights.append(dict(fold=fold,before=prior,after=hashes()))
  print(json.dumps({'event_fold':fold,'rows':ledger['selected_sample_rows'],'resources':resource.check(torch)}),flush=True)
 assert ledger['selected_sample_rows']==check_budget['planned_sample_rows']
 save('rollout_manifest.json',dict(status='COMPLETE',records=records,ledger=ledger,weights=weights,baseline_root=str(BVA3),resources=resource.check(torch),all_paths_retained=True))
if __name__=='__main__':main()
