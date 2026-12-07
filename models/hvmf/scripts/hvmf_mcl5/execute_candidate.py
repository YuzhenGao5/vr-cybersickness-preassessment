"""One selected study-level law, original cohorts/tapes/deadlines, all members."""
from m5common import *
import gc,traceback
import torch
cal=module('MCL5_selected_calibration',CODE/'calibrate.py')

def implementation():
 return dict(cal.implementation(),**{'execute_candidate.py':binding(Path(__file__))})

def load_selected(fold,seed):
 selection=read(OUT/'selection.json');assert selection['status']=='FROZEN_BEFORE_NEW_OUTER'
 arm=selection['selected_arm'];manifest_path=OUT/f'calibration_{arm}_manifest.json'
 assert binding(manifest_path)==selection['selected_calibration_manifest']['binding']
 manifest=read(manifest_path);assert manifest['status']=='COMPLETE'
 rec=manifest['models'][f'{arm}_fold{fold}_seed{seed}'];assert rec['selected_step']==400
 assert binding(OUT/rec['checkpoint'])==rec['binding']
 prior,head=cal.loader.load_model('DENSE',fold,seed)
 ck=torch.load(OUT/rec['checkpoint'],map_location='cpu',weights_only=False)
 calibration=cal.engine.bridge.Calibrator(arm);calibration.load_state_dict(ck['state']);calibration=calibration.cuda().eval().requires_grad_(False)
 return (prior,head,calibration),rec

def check_protected():
 a=read(OUT/'calibration_admission.json')
 for rel,bb in a['protected_inputs'].items():assert binding(ROOT/rel)==bb,rel
 selection=read(OUT/'selection.json');record=selection['selected_calibration_manifest']
 assert binding(OUT/record['path'])==record['binding']
 manifest=read(OUT/record['path'])
 for record in manifest['models'].values():assert binding(OUT/record['checkpoint'])==record['binding']

def run():
 name='execution_CANDIDATE_manifest.json';assert not (OUT/name).exists()
 p=read(OUT/'protocol.json');assert binding(OUT/'protocol.json')['sha256']==(OUT/'protocol.sha256').read_text().strip()
 selection=read(OUT/'selection.json');assert selection['status']=='FROZEN_BEFORE_NEW_OUTER'
 admission=read(OUT/'execution_admission.json');assert admission['status']=='PASS' and admission['run_authorized'] is True
 assert admission['implementation']==implementation() and admission['selection']==binding(OUT/'selection.json')
 assert admission['protocol']==binding(OUT/'protocol.json') and admission['contract_addendum']==binding(OUT/'protocol_contract_addendum.json')
 resource=Resource(cpu=900,wall=1800);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 check_protected();arm=selection['selected_arm'];runner=cal.engine.Runner(arm,False,namespace=None);runner.resource=resource
 records=[];weights=[];current={};cohorts={s:arrays(L3/f'cohorts/{s}.npz') for s in ['MACRO']+FAMILIES}
 used_ticks=read(OUT/'technical_bridge_receipt.json')['ledger']['attempted_motion_ticks']
 used_ticks+=sum(read(path)['ledger']['attempted_motion_ticks'] for path in OUT.glob('calibration_*_manifest.json'))
 assert used_ticks+1447872<=p['budget']['total_post_diagnostic_motion_ticks_cap']
 rec=dict(status='RUNNING',at=now(),arm='CANDIDATE',selected_arm=arm,protocol=binding(OUT/'protocol.json'),contract_addendum=binding(OUT/'protocol_contract_addendum.json'),selection=binding(OUT/'selection.json'),admission=binding(OUT/'execution_admission.json'),implementation=implementation(),records=records,weights=weights,
  cohorts={s:dict(path=str((L3/f'cohorts/{s}.npz').relative_to(ROOT)),binding=binding(L3/f'cohorts/{s}.npz')) for s in cohorts},previous_post_diagnostic_ticks=used_ticks,expected_actual_ticks=1447872)
 def persist(status,**extra):
  rec.update(status=status,updated_at=now(),current=current,ledger=runner.ledger,resources=resource.snapshot(torch),**extra);save(name,rec,exclusive=False)
 save(name,rec)
 try:
  for fold in range(4):
   parents,scale=runner.load_parents(fold);parent_hash=runner.hashes(parents)
   assert runner.radius==read(M4/'reference_manifest.json')['folds'][str(fold)]['radii']['local']
   for seed in SEEDS:
    net,model_record=load_selected(fold,seed);before=[cal.thash(x) for x in net]
    for family,c in cohorts.items():
     selected=np.flatnonzero(c['fold']==fold)
     for off in range(0,len(selected),16):
      ids=selected[off:off+16];current=dict(fold=fold,seed=seed,family=family,offset=off,indices=ids)
      planned=len(ids)*8*(24 if family=='MACRO' else 84)
      assert runner.ledger['attempted_motion_ticks']+planned<=1447872
      resource.check(torch)
      z=runner.macro_run(c,ids,fold,parents,scale,net) if family=='MACRO' else runner.event_run(family,c,ids,fold,parents,scale,net,'CANDIDATE',seed)
      directory='macro_actual' if family=='MACRO' else f'actual/{family}'
      path=f'{directory}/CANDIDATE_seed{seed}/fold{fold}_batch{off}.npz';npz(path,**z)
      records.append(dict(kind='macro' if family=='MACRO' else 'event',family=family,arm='CANDIDATE',training_seed=seed,variant=f'CANDIDATE_seed{seed}',fold=fold,indices=ids,offset=off,queries=len(ids),members=8,ticks=z['increments'].shape[2],path=path,binding=binding(OUT/path)))
      runner.pending=None;persist('RUNNING');del z
    assert before==[cal.thash(x) for x in net]
    weights.append(dict(fold=fold,seed=seed,model=model_record,tensor_hashes=before,unchanged=True))
    del net;gc.collect()
   assert parent_hash==runner.hashes(parents);weights.append(dict(fold=fold,original_parent_hashes=parent_hash,unchanged=True))
   del parents;gc.collect();torch.cuda.empty_cache();resource.check(torch)
   print(json.dumps(clean(dict(stage='outer_execution',fold=fold,ledger=runner.ledger,resources=resource.snapshot(torch)))),flush=True)
  for key in ['attempted_motion_ticks','actual_generated_motion_ticks','selected_sample_rows']:assert runner.ledger[key]==1447872
  assert runner.ledger['optimizer_updates']==0 and implementation()==rec['implementation'];check_protected()
  assert binding(OUT/'selection.json')==rec['selection']
  resource.check(torch);persist('COMPLETE',all_paths_retained=True,all_weights_unchanged=True)
 except BaseException as exc:
  partial={}
  if runner.pending is not None:
   try:
    z=runner.pending.output(complete=False);z.update({f'last_attempt_{k}':cal.engine.numpy(v) for k,v in runner.pending.last_attempt.items()});path='failure/outer_partial.npz';npz(path,**z);partial=dict(path=path,binding=binding(OUT/path))
   except BaseException as ee:partial['preservation_error']=repr(ee)
  persist('FAILED_STOPPED',error=repr(exc),traceback=traceback.format_exc(),partial=partial,automatic_retry=False);raise

if __name__=='__main__':run()
