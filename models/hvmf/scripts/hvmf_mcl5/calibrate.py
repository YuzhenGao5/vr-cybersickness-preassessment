"""Bounded local human-likelihood calibration of two/three goal-noise scalars."""
from m5common import *
import argparse,gc,traceback
import torch
score=module('MCL5_calibration_score',CODE/'bridge_score.py')
engine=score.engine
loader=module('MCL5_frozen_DENSE_loader',M4CODE/'execute.py')
UPDATES=400
SCOPES=['MACRO']+FAMILIES

def thash(net):
 h=hashlib.sha256()
 for k,v in sorted(net.state_dict().items()):
  a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
 return h.hexdigest()

def implementation():
 return {n:binding(CODE/n) for n in ['bridge.py','bridge_engine.py','bridge_score.py','calibrate.py','m5common.py']}

def model(arm,fold,seed):
 prior,head=loader.load_model('DENSE',fold,seed)
 calibration=engine.bridge.Calibrator(arm).cuda()
 if arm=='JOINT':
  rec=read(OUT/'calibration_POSITION_manifest.json')['models'][f'POSITION_fold{fold}_seed{seed}']
  assert binding(OUT/rec['checkpoint'])==rec['binding']
  ck=torch.load(OUT/rec['checkpoint'],map_location='cpu',weights_only=False)
  with torch.no_grad():calibration.raw_position.copy_(ck['state']['raw_position'])
 return prior,head,calibration

def schedule(real,fold,seed):
 path=f'schedules/fold{fold}_seed{seed}.npz'
 if not (OUT/path).exists():
  eligible=np.flatnonzero((real['role']==0)&(real['mode']>=2))
  people=np.unique(real['person'][eligible]);rng=np.random.default_rng(keyseed(f'calibration/v1/fold{fold}/seed{seed}'))
  choices=rng.integers(len(people),size=(UPDATES,256));indices=np.empty_like(choices)
  for i,p in enumerate(people):
   pool=eligible[real['person'][eligible]==p];mask=choices==i
   indices[mask]=pool[rng.integers(len(pool),size=int(mask.sum()))]
  npz(path,indices=indices,people=people)
 z=arrays(OUT/path);ids=z['indices']
 assert ids.shape==(UPDATES,256) and (real['role'][ids]==0).all() and (real['mode'][ids]>=2).all()
 return ids,dict(path=path,binding=binding(OUT/path))

def validate(arm,fold,seed,real,net,runner,parents,cohorts,split,guard):
 prior,head,calibration=net;ids=np.flatnonzero(real['role']==1);a=[];b=[]
 with torch.no_grad():
  for off in range(0,len(ids),512):
   x,y=score.human_loss(*net,real,ids[off:off+512],runner.radius,details=True,ledger=runner.ledger)
   a.append(engine.numpy(x));b.append(engine.numpy(y));guard()
 values=np.concatenate(a);dense=np.concatenate(b)
 name=f'validation/{arm}_fold{fold}_seed{seed}_human.npz'
 npz(name,indices=ids,person=real['person'][ids],window=real['window'][ids],mode=real['mode'][ids],source_jointNLL=values,dense_source_jointNLL=dense)
 baseline=arrays(M4/f'validation/DENSE_fold{fold}_seed{seed}_human.npz')
 assert np.array_equal(baseline['indices'],ids) and np.array_equal(baseline['person'],real['person'][ids])
 np.testing.assert_allclose(dense,baseline['source_jointNLL'],rtol=0,atol=1e-9)
 identity=real['mode'][ids]<2
 assert np.array_equal(values[identity],dense[identity]),'Modes0/1 must have exact unchanged native NLL'
 result={'human':dict(path=name,binding=binding(OUT/name),rows=len(ids),mode01_bitwise_dense=True)}
 for scope,c0 in cohorts.items():
  c=dict(c0)
  if 'radius' in c:c['radius']=np.full_like(c['radius'],runner.radius)
  selected=[]
  for person in sorted(split['inner_validation']):
   pool=np.flatnonzero(c['person']==person);selected.extend(sorted(pool,key=lambda i:str(c['query_id'][i]))[:2])
  selected=np.array(selected,dtype=np.int64);assert len(selected)<=6
  guard(len(selected)*8*(24 if scope=='MACRO' else 84))
  runner.namespace=f'validation/v1/fold{fold}/seed{seed}/{scope}'
  runner.training=False
  z=runner.macro_run(c,selected,fold,parents,float(real['source_scale']),net) if scope=='MACRO' else runner.event_run(scope,c,selected,fold,parents,float(real['source_scale']),net,arm,seed)
  old=arrays(M4/f'validation/DENSE_fold{fold}_seed{seed}_{scope}.npz',['increments','uniform','normal'])
  assert np.array_equal(z['uniform'],old['uniform']) and np.array_equal(z['normal'],old['normal'])
  unchanged=scope in ['SPEED_RETURN','LOW_CYCLE']
  if unchanged:assert np.array_equal(z['increments'],old['increments']),'Mode1 event identity broken'
  name=f'validation/{arm}_fold{fold}_seed{seed}_{scope}.npz';npz(name,**z)
  result[scope]=dict(path=name,binding=binding(OUT/name),indices=selected,actual_ticks=z['increments'].shape[0]*8*z['increments'].shape[2],bitwise_dense=unchanged)
  runner.pending=None;guard()
 return result

def run(arm):
 p=read(OUT/'protocol.json');assert binding(OUT/'protocol.json')['sha256']==(OUT/'protocol.sha256').read_text().strip()
 admission=read(OUT/'calibration_admission.json');assert admission['status']=='PASS' and admission['run_authorized'] is True and admission['implementation']==implementation()
 assert admission['protocol']==binding(OUT/'protocol.json') and admission['contract_addendum']==binding(OUT/'protocol_contract_addendum.json')
 assert arm in ['POSITION','JOINT'];name=f'calibration_{arm}_manifest.json';assert not (OUT/name).exists()
 if arm=='JOINT':assert read(OUT/'fallback_decision.json')['run_fallback'] is True
 previous={path.name:read(path) for path in OUT.glob('calibration_*_manifest.json')}
 assert all(v['status']=='COMPLETE' for v in previous.values())
 cpu=sum(v['resources']['cpu_seconds'] for v in previous.values());wall=sum(v['resources']['wall_seconds'] for v in previous.values())
 caps=p['budget']['calibration'];resource=Resource(cpu=caps['cpu_seconds']-cpu,wall=caps['wall_seconds']-wall)
 assert min(resource.caps['cpu_seconds'],resource.caps['wall_seconds'])>0
 for rel,bb in admission['protected_inputs'].items():assert binding(ROOT/rel)==bb,('Protected input changed',rel)
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 dataset=read(M4/'data/feedback_dataset_manifest.json');splits=read(M2/'dataset_splits.json')['Fit22']
 cohorts={s:arrays(L3/f'cohorts/{s}.npz') for s in SCOPES}
 records={};ledger={};runner=None;fit=None;net=None;optimizer=None;logs=[];snapshots=[]
 rec=dict(status='RUNNING',at=now(),arm=arm,protocol=binding(OUT/'protocol.json'),contract_addendum=binding(OUT/'protocol_contract_addendum.json'),admission=binding(OUT/'calibration_admission.json'),implementation=implementation(),models=records,previous_resources={k:v['resources'] for k,v in previous.items()})
 def totalledger():
  out=dict(ledger)
  if runner:
   for k,v in runner.ledger.items():out[k]=out.get(k,0)+v
  return out
 def persist(status,**extra):
  rec.update(status=status,updated_at=now(),current_fit=fit,models=records,ledger=totalledger(),resources=resource.snapshot(torch),cumulative_calibration_cpu_seconds=cpu+resource.snapshot(torch)['cpu_seconds'],**extra)
  save(name,rec,exclusive=False)
 def guard(planned=0):
  prior_ticks=sum(v['ledger'].get('attempted_motion_ticks',0) for v in previous.values())
  assert prior_ticks+totalledger().get('attempted_motion_ticks',0)+planned<=211968
  resource.check(torch)
 save(name,rec)
 try:
  for fold in range(4):
   entry=dataset['folds'][str(fold)];path=M4/entry['path'];assert binding(path)==entry['binding'];real=arrays(path)
   for seed in SEEDS:
    fit=f'{arm}_fold{fold}_seed{seed}';logs=[];snapshots=[]
    runner=engine.Runner(arm,False);runner.resource=resource
    parents,scale=runner.load_parents(fold);assert scale==float(real['source_scale'])
    assert runner.radius==read(M4/'reference_manifest.json')['folds'][str(fold)]['radii']['local']
    net=model(arm,fold,seed);prior,head,calibration=net
    parents_before=runner.hashes(parents);prior_before=thash(prior);head_before=thash(head)
    ids,schedule_record=schedule(real,fold,seed)
    parameters=list(calibration.parameters());assert sum(x.numel() for x in parameters)==(2 if arm=='POSITION' else 3)
    optimizer=torch.optim.Adam(parameters,lr=.03)
    checkpoint_dir=OUT/f'checkpoints/{fit}';checkpoint_dir.mkdir(parents=True,exist_ok=False)
    initial=f'checkpoints/{fit}/initial.pt';torch.save(dict(state=calibration.state_dict(),arm=arm,fold=fold,seed=seed,step=0),OUT/initial)
    for step in range(UPDATES):
     guard();optimizer.zero_grad(set_to_none=True)
     loss=score.human_loss(*net,real,ids[step],runner.radius,ledger=runner.ledger)
     assert torch.isfinite(loss)
     loss.backward();gn=torch.nn.utils.clip_grad_norm_(parameters,10.,error_if_nonfinite=True)
     optimizer.step();runner.charge('optimizer_updates',1)
     assert all(torch.isfinite(v).all() for v in calibration.state_dict().values())
     pm,vm=calibration.multipliers()
     logs.append(dict(step=step+1,nll_per_dimension=float(loss.detach()),gradient_norm_before_clip=float(gn),position_multipliers=engine.numpy(pm),velocity_multiplier=None if vm is None else float(vm.detach())))
     if (step+1)%100==0:
      cp=f'checkpoints/{fit}/step{step+1:04d}.pt'
      torch.save(dict(state=calibration.state_dict(),optimizer_state=optimizer.state_dict(),arm=arm,fold=fold,seed=seed,step=step+1,protocol=binding(OUT/'protocol.json'),schedule=schedule_record,prior_tensor_sha256=prior_before,head_tensor_sha256=head_before),OUT/cp)
      snapshots.append(dict(step=step+1,path=cp,binding=binding(OUT/cp)))
      save(f'training_logs/{fit}.json',dict(status='RUNNING',records=logs,snapshots=snapshots),exclusive=False)
      persist('RUNNING');print(json.dumps(clean(dict(stage='calibration',fit=fit,step=step+1,loss=float(loss.detach()),position_multipliers=engine.numpy(pm),resources=resource.snapshot(torch)))),flush=True)
    calibration.eval().requires_grad_(False)
    validation=validate(arm,fold,seed,real,net,runner,parents,cohorts,splits[fold],guard)
    assert thash(prior)==prior_before and thash(head)==head_before and runner.hashes(parents)==parents_before
    assert all(q.grad is None for q in list(prior.parameters())+list(head.parameters()))
    record=dict(checkpoint=cp,binding=binding(OUT/cp),selected_step=400,updates=400,trainable_parameters=sum(x.numel() for x in parameters),initial=initial,initial_binding=binding(OUT/initial),snapshots=snapshots,schedule=schedule_record,source_cache=dict(path=str(path.relative_to(ROOT)),binding=entry['binding']),parent=loader.model_record('DENSE',fold,seed),prior_tensor_sha256=prior_before,head_tensor_sha256=head_before,parents_tensor_sha256=parents_before,parents_unchanged=True,validation=validation,train_people=splits[fold]['inner_train'],validation_people=splits[fold]['inner_validation'],radius=runner.radius)
    records[fit]=record;save(f'training_logs/{fit}.json',dict(status='COMPLETE',records=logs,snapshots=snapshots,validation=validation),exclusive=False)
    for k,v in runner.ledger.items():ledger[k]=ledger.get(k,0)+v
    runner=None;persist('RUNNING');del prior,head,calibration,parents,parameters;net=None;optimizer=None;gc.collect();torch.cuda.empty_cache()
   del real;gc.collect()
  assert len(records)==8 and ledger['optimizer_updates']==3200 and ledger['attempted_motion_ticks']==105984
  assert implementation()==rec['implementation']
  for rel,bb in admission['protected_inputs'].items():assert binding(ROOT/rel)==bb,('Protected input changed',rel)
  guard();persist('COMPLETE',completed_at=now())
 except BaseException as exc:
  partial={}
  if net is not None:
   cp=f'failure/{arm}_partial.pt';(OUT/cp).parent.mkdir(parents=True,exist_ok=True)
   torch.save(dict(state=net[2].state_dict(),optimizer_state=optimizer.state_dict() if optimizer else None,fit=fit,logs=logs),OUT/cp);partial=dict(checkpoint=cp,binding=binding(OUT/cp))
  if runner and runner.pending:
   try:
    z=runner.pending.output(complete=False);z.update({f'last_attempt_{k}':engine.numpy(v) for k,v in runner.pending.last_attempt.items()});npz(f'failure/{arm}_partial_motion.npz',**z)
   except BaseException as ee:partial['motion_preservation_error']=repr(ee)
  persist('FAILED_STOPPED',error=repr(exc),traceback=traceback.format_exc(),partial=partial,automatic_retry=False);raise

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--arm',choices=['POSITION','JOINT'],required=True);run(a.parse_args().arm)
