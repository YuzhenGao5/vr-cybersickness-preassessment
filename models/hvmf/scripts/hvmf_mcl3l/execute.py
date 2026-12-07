"""New unified laws in unchanged historical macro and event request loops."""
from m3lcommon import *
import torch,argparse,gc,traceback
old=module('MCL3L_readonly_MCL2_execute',ROOT/'scripts/hvmf_mcl2/execute.py')
model_api=module('MCL3L_execution_adaptation',CODE/'model.py')

def load_model(architecture,arm,fold,seed):
 name=f'{architecture}_{arm}_fold{fold}_seed{seed}';rec=read(OUT/f'training_{architecture}_manifest.json')['models'][name]
 path=OUT/rec['checkpoint'];assert binding(path)==rec['binding'];ck=torch.load(path,map_location='cpu',weights_only=False)
 norm=ck['parent_normalization'];parent=old.sequence.JointGMM(norm['center'],norm['scale'],'FULL_FIT',seed)
 parent.load_state_dict(ck['parent_state']);model=model_api.AdaptedGMM(parent,architecture,seed)
 model.adapter.load_state_dict(ck['selected_state']);return model.cuda().eval().requires_grad_(False),rec

class Runner(old.Runner):
 def __init__(self,architecture,scope):
  super().__init__('initial');self.architecture=architecture;self.scope=scope;self.hooks=[];self.forward_rows={}
  self.ledger.update(actual_generated_motion_ticks=0)
  self.resource=Resource(cpu=3600,wall=5400,rss=8*2**30,gpu=6*2**30)
  self.filename=f'{"technical_execution" if scope=="technical" else "execution"}_{architecture}_manifest.json'
  self.provenance=dict(protocol=binding(OUT/'protocol.json'),training=binding(OUT/f'training_{architecture}_manifest.json'),
   implementation={n:binding(CODE/n) for n in ['execute.py','model.py','m3lcommon.py']},original_execution=binding(ROOT/'scripts/hvmf_mcl2/execute.py'))
  previous=[]
  for name in ['technical_execution_SHARED_manifest.json','execution_SHARED_manifest.json','technical_execution_FLEX_manifest.json','execution_FLEX_manifest.json']:
   if (OUT/name).exists():
    record=read(OUT/name);assert record['status']=='COMPLETE';previous.append(record)
  data=read(OUT/'data/dataset_manifest.json')
  self.previously_generated=data['teacher_actual_ticks']+data['anchor_history_actual_ticks']+sum(r['ledger']['actual_generated_motion_ticks'] for r in previous)
  self.previous_resources=dict(cpu_seconds=sum(r['resources']['cpu_seconds'] for r in previous),wall_seconds=sum(r['resources']['wall_seconds'] for r in previous))
  self.resource.caps['cpu_seconds']-=self.previous_resources['cpu_seconds'];self.resource.caps['wall_seconds']-=self.previous_resources['wall_seconds']
 def charge(self,key,n):
  self.ledger[key]=self.ledger.get(key,0)+int(n)
  assert self.ledger['actual_generated_motion_ticks']<=(20736 if self.scope=='technical' else 4343616)
  assert self.previously_generated+self.ledger['actual_generated_motion_ticks']<=15000000
 def hook(self,name,model):
  def count(mod,args,out):self.forward_rows[name]=self.forward_rows.get(name,0)+len(args[0])
  self.hooks.append(model.register_forward_hook(count))
 def load_parents(self,fold):
  parents,scale=super().load_parents(fold)
  for name,model in parents.items():self.hook(name,model)
  self.hook('net.gru',parents['net'].gru);return parents,scale
 def persist(self,status,**extra):
  save(self.filename,dict(status=status,at=now(),architecture=self.architecture,scope=self.scope,records=self.records,
   ledger=self.ledger,forward_rows=self.forward_rows,weights=self.weights,resources=self.resource.snapshot(torch),
   previous_resources=self.previous_resources,previous_actual_ticks=self.previously_generated,provenance=self.provenance,**extra))
 @torch.inference_mode()
 def draw(self,evidence,model,parents,scale,history,classes,goal,position,lo,hi,lop,hip,window,mode,uniform,normal,start):
  h0=history[:,-20:].copy();n=len(h0)
  h,_=self.m.encode_gt(parents['net'],parents['gt'],scale,h0,classes,0);self.charge('encoder_rows',n)
  x=old.sequence.features(self.m,h,h0,scale,classes,np.asarray(goal),np.asarray(position),lo,hi,lop,hip,window,mode)
  assert torch.isfinite(x).all()
  lp,mu,L=[old.numpy(v) for v in model(x)];plp,pmu,pL=[old.numpy(v) for v in model.parent(x)]
  residual=old.numpy(model.adapter((x-model.parent.center)/model.parent.scale))
  evidence.last_attempt=dict(history=h0,features=old.numpy(x),logpi=lp,mu=mu,cholesky=L,uniform=uniform,normal=normal,start_tick=np.array(start))
  assert np.isfinite(lp).all() and np.isfinite(mu).all() and np.isfinite(L).all()
  probability=np.exp(lp.astype(np.float64));probability/=probability.sum(1,keepdims=True)
  component=np.minimum((uniform[:,None]>probability.cumsum(1)).sum(1),2);row=np.arange(n)
  y=mu[row,component].astype(np.float64)+np.einsum('nij,nj->ni',L[row,component].astype(np.float64),normal.reshape(n,12))
  draw=y.reshape(n,6,2)*scale;self.charge('actual_generated_motion_ticks',n*6);evidence.last_attempt['attempted_draw']=draw
  assert np.isfinite(draw).all(),'Nonfinite actual joint draw: retain, no retry or correction'
  detail=dict(logpi=lp,mu=mu,cholesky=L,component=component,uniform=uniform,normal=normal.reshape(n,12),features=old.numpy(x),normalized_draw=y,
   parent_logpi=plp,parent_mu=pmu,parent_cholesky=pL,adapter_output=residual,
   goal=np.broadcast_to(goal,(n,)),position=np.broadcast_to(position,(n,2)),lower=np.broadcast_to(lo,(n,)),upper=np.broadcast_to(hi,(n,)),
   lower_open=np.broadcast_to(lop,(n,)),upper_open=np.broadcast_to(hip,(n,)),window=np.broadcast_to(window,(n,)),mode=np.broadcast_to(mode,(n,)),classes=np.asarray(classes))
  evidence.block_sample(detail,h0,start,draw);self.charge('joint_block_draw_rows',n);return draw,detail
 def store(self,path,z,kind,family,arm,seed,fold,ids,ticks,offset=None):
  npz(path,**z);self.records.append(dict(kind=kind,family=family,arm=arm,architecture=self.architecture,training_seed=seed,
   variant=f'{arm}_seed{seed}',fold=fold,offset=offset,path=path,binding=binding(OUT/path),indices=np.asarray(ids).tolist(),queries=len(ids),members=8,ticks=ticks))
  self.pending=None;self.resource.check(torch);self.persist('RUNNING')

def run(architecture,scope):
 p=check();assert read(OUT/f'training_{architecture}_manifest.json')['status']=='COMPLETE'
 receipt=OUT/f'{"technical_execution" if scope=="technical" else "execution"}_{architecture}_manifest.json';assert not receipt.exists()
 implementation=read(OUT/'execution_implementation_manifest.json')
 for n,bb in implementation['files'].items():assert binding(CODE/n)==bb,n
 if scope=='principal':assert read(OUT/f'execution_admission_{architecture}.json')['status']=='PASS'
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 r=Runner(architecture,scope);r.persist('RUNNING');cohorts={f:arrays(E3/f'cohorts/{f}.npz') for f in ['MACRO']+FAMILIES}
 for name,c in cohorts.items():
  path=OUT/f'cohorts/{name}.npz'
  if not path.exists():npz(f'cohorts/{name}.npz',**c)
  else:
   before=arrays(path)
   assert before.keys()==c.keys()
   for key in c:assert np.array_equal(before[key],c[key],equal_nan=True) if c[key].dtype.kind in 'fc' else np.array_equal(before[key],c[key])
 try:
  for fold in range(4):
   parents,scale=r.load_parents(fold);before=r.hashes(parents)
   for seed in SEEDS:
    for loss_arm in ARMS:
     arm=f'{architecture}_{loss_arm}';model,record=load_model(architecture,loss_arm,fold,seed)
     r.hook(arm,model);r.hook(arm+'.parent',model.parent);r.hook(arm+'.adapter',model.adapter)
     mhash=r.m.bf.tensor_hash(model.state_dict());fams=[FAMILIES[fold%3]] if scope=='technical' else FAMILIES
     for family in fams:
      c=cohorts[family];ids=np.flatnonzero(c['fold']==fold)
      if scope=='technical':ids=ids[:1]
      r.pending_label=dict(fold=fold,seed=seed,arm=arm,family=family)
      z=r.event_run(family,c,ids,fold,parents,scale,model,arm,seed)
      path=f'{"technical/" if scope=="technical" else ""}actual/{family}/{arm}_seed{seed}/fold{fold}.npz'
      r.store(path,z,'event',family,arm,seed,fold,ids,84);del z
     c=cohorts['MACRO'];ids0=np.flatnonzero(c['fold']==fold)
     if scope=='technical':ids0=ids0[:1]
     for offset in range(0,len(ids0),32):
      ids=ids0[offset:offset+32];r.pending_label=dict(fold=fold,seed=seed,arm=arm,family='MACRO',offset=offset)
      z=r.macro_run(c,ids,fold,parents,scale,model)
      path=f'{"technical/" if scope=="technical" else ""}macro_actual/{arm}_seed{seed}/fold{fold}_batch{offset}.npz'
      r.store(path,z,'macro','MACRO',arm,seed,fold,ids,24,offset);del z
     assert mhash==r.m.bf.tensor_hash(model.state_dict());del model;gc.collect()
   after=r.hashes(parents);assert before==after;r.weights.append(dict(fold=fold,before=before,after=after))
   del parents;gc.collect();torch.cuda.empty_cache()
   print(json.dumps(clean(dict(stage='execute',architecture=architecture,scope=scope,fold=fold,ledger=r.ledger,resources=r.resource.check(torch)))),flush=True)
  planned=20736 if scope=='technical' else 4343616
  assert r.ledger['actual_generated_motion_ticks']==r.ledger['selected_sample_rows']==planned
  r.persist('COMPLETE',all_paths_retained=True)
 except BaseException as err:
  if r.pending:
   payload=r.pending.output(complete=False);payload.update({'last_attempt_'+k:v for k,v in r.pending.last_attempt.items()})
   if payload:npz(f'failed/{architecture}_{scope}_partial.npz',**payload)
  r.persist('FAILED_STOPPED',error=repr(err),traceback=traceback.format_exc(),failed_context=getattr(r,'pending_label',None));raise

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--architecture',choices=ARCHITECTURES,required=True);parser.add_argument('--scope',choices=['technical','principal'],required=True)
 args=parser.parse_args();run(args.architecture,args.scope)
