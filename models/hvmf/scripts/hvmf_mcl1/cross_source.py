"""Frozen Bremer outer-person conditional transfer, with complete sampling evidence.

Retrospective human chunk goals; not autonomous behaviour or human instruction
response. Native/mapped coordinates are both retained. No output postprocessing.
"""
from mcommon import *
import argparse
import gc
import traceback
import torch
import data_audit
import continuity_model as cm

sys.path.insert(0,str(ROOT/'scripts/hvmf_bva3'))
from fixed_operator import operator
from resource import Resource

CROSS=OUT/'cross_source'
CROSS_ARMS=['EVENT_IID']+ARMS
MEMBERS=8
TICKS=24
S1=BASE/'hvmf_stage2_t2s1_spatial_goal_v1'
SCOPES={'all24':list(range(24)),'prefix18':list(range(18)),'tail6':list(range(18,24)),
        'boundary2':[6,7,12,13,18,19],'inside4':[8,9,10,11,14,15,16,17,20,21,22,23]}
CONTRASTS={'DYNAMIC_FIT_minus_STATIC_FIT':[0,-1,1,0,0],
           'DYNAMIC_MIX_minus_STATIC_MIX':[0,0,0,-1,1],
           'STATIC_MIX_minus_STATIC_FIT':[0,-1,0,1,0],
           'DYNAMIC_MIX_minus_DYNAMIC_FIT':[0,0,-1,0,1],
           'interaction':[0,1,-1,-1,1]}
BOOT={}


def select_queries():
 split=read(OUT/'dataset_admission_splits.json')['BremerFit8']
 cache=read(OUT/'cache_manifest.json');assert cache['status']=='COMPLETE'
 foldof={p:f['fold'] for f in split for p in f['outer_test']}
 assert len(foldof)==8
 candidate=[]
 for s in data_audit.load_segments():
  if s['source']!='BremerFit8':continue
  assert s['person'] in foldof
  for anchor in range(20,len(s['d'])-23,24):
   key=f"HVMF-MCL1/crossquery/v1/{s['person']}/{s['segment']}/{anchor}"
   candidate.append(dict(person=s['person'],recording=s['recording'],segment=s['segment'],anchor=anchor,
                        fold=foldof[s['person']],selection_sha256=hashlib.sha256(key.encode()).hexdigest(),
                        history_native=s['d'][anchor-20:anchor],human_native=s['d'][anchor:anchor+24]))
 selected=[];counts={}
 for person in sorted(foldof):
  pool=sorted([r for r in candidate if r['person']==person],key=lambda r:(r['selection_sha256'],r['segment'],r['anchor']))
  chosen=pool[:20];assert chosen
  counts[person]={'eligible_queries':len(pool),'selected_queries':len(chosen),'fold':foldof[person]}
  for rank,r in enumerate(chosen):
   entry=cache['entries'][str(r['fold'])];ratio=float(entry['Bremer_mapping_ratio'])
   assert ratio>0 and ratio==entry['source_inner_train_medians']['Fit22']/entry['source_inner_train_medians']['BremerFit8']
   selected.append(r|dict(selection_rank=rank,ratio=ratio,scale=float(entry['scale']),
                         query_id=f"BREMER_{person}_{r['segment']}_{r['anchor']}"))
 b={k:np.array([r[k] for r in selected]) for k in selected[0]}
 b['source']=np.array(['BremerFit8']*len(selected));b['original_block_id']=np.arange(len(selected),dtype=np.int64)
 b['history_mapped']=b['history_native']*b['ratio'][:,None,None]
 b['human_mapped']=b['human_native']*b['ratio'][:,None,None]
 b['history']=b['history_mapped'];b['human']=b['human_mapped']
 local=arrays(S1/'spatial_local_metadata.npz');r6=local.get('radii',local.get('r6'))
 assert np.shape(r6)==(4,)
 r24=arrays(S1/'spatial_macro_metadata.npz')['radii']
 b['spatial_radius6_mapped']=r6[b['fold']];b['spatial_radius24_mapped']=r24[b['fold']]
 return b,counts


def make_tapes(b):
 u=np.empty((len(b['person']),MEMBERS,TICKS),np.float64)
 z=np.empty(u.shape+(2,),np.float64)
 for i in range(len(u)):
  for member in range(MEMBERS):
   namespace=f"HVMF-MCL1/crosssource/v1/{b['person'][i]}/{b['segment'][i]}/{b['anchor'][i]}/{member}"
   rng=np.random.Generator(np.random.PCG64(keyseed(namespace)))
   for tick in range(TICKS):u[i,member,tick]=rng.random();z[i,member,tick]=rng.standard_normal(2)
 return {'uniform':u,'normal':z}


def freeze():
 check();assert not (CROSS/'freeze.json').exists()
 training=read(OUT/'training_manifest.json');assert training['status']=='COMPLETE'
 b,counts=select_queries();tapes=make_tapes(b)
 assert len(b['person'])<=160 and len(b['person'])*MEMBERS*TICKS*len(CROSS_ARMS)<=153600
 npz('cross_source/cohorts.npz',**b);npz('cross_source/tapes.npz',**tapes)
 paths=[Path(__file__),CODE/'mcommon.py',CODE/'continuity_model.py',CODE/'data_audit.py',
        ROOT/'scripts/hvmf_bva3/fixed_operator.py',ROOT/'scripts/hvmf_bva3/b3common.py',
        OUT/'protocol.json',OUT/'training_manifest.json',OUT/'cache_manifest.json',
        OUT/'dataset_admission_splits.json',CROSS/'cohorts.npz',CROSS/'tapes.npz',
        S1/'spatial_local_metadata.npz',S1/'spatial_macro_metadata.npz']
 paths += [OUT/r['checkpoint'] for r in training['models'].values()]
 paths += [ROOT/r['path'] for r in read(OUT/'data_audit_protocol.json')['inputs']]
 p=dict(schema='hvmf_mcl1_crosssource_v1',status='FROZEN_BEFORE_CROSS_SOURCE_MODEL_RUN',frozen_at=now(),
        selection=counts,query_rule="Per person lowest20SHA256('HVMF-MCL1/crossquery/v1/'+person+'/'+segment+'/'+anchor), anchors20,44,... withcomplete20history24future; tiessegmentthenanchor.",
        arms=CROSS_ARMS,members=MEMBERS,ticks=TICKS,queries=len(b['person']),
        random_rule="PCG64 first8SHA256byteslittleendian HVMF-MCL1/crosssource/v1/{person}/{segment}/{anchor}/{member}; eachtick uniform thenstandard_normal2; allarms exactsame.",
        batch_geometry='One complete fold query-major/member-minor batch for all24ticks ofeacharm. Both parentheads evaluatefullbatch, then MODE2 selectsJ2; no mode/finishedmask reducesbatch.',
        requests='At each6tickboundary compute truehuman terminal3-chord interval[max(0,v-.025),v+.025] inMAPPEDcoordinates. w3 ifftruehuman final3chordsallinside, else1. Generatedcurrentchord +requestedintervalmidpoint determineBVA3goal_class; compatible_interval returnsrepresentative. Originalinterval,w,class,representativefixedfor6ticks. Spatialtarget=truehumancumulativeblockend minuscurrentgeneratedtotal; perblockaccumulationstarts0, updatedeachstep. All4chunksrunregardlesssuccess.',
        semantics='Retrospective coarsechunkgoals andsource-normalizedcoordinates; notautonomoushumanresponse, native0.05lowequivalence, or physicalcalibration.',
        analysis={'coordinates':['native','mapped'],'thresholds':'Mappedlow/direction0.05, localspatialr6/macrofinalr24 inheritedS1foldradii; native threshold/radius= correspondingmappedvalue/ratio. No newsourcephysicalcalibration.',
          'motion':'Member-wise equal-sample W1 perquery versus matchinghuman, thenmeanmembers/queries/people; common directionalvalidmaskacross5arms+human atmatchedmember/tick. Mean,p95,max andalignedMAE, all24/prefix18/tail6/boundary2/inside4; boundary2excludesfirstchunkstartup.',
          'goals':'Four6tickhindsightchunks: terminalrequestedw andterminal3, localspatialradiusr6 andjoint; final24endpointusesr24; allfourchunkjointsequence. Originalhuman outcomesexplicitlycomputed. Brier usesmemberfrequencyandobservedhumanconstraintoutcome; hindsighttautologiesnotcausalcalibration.',
          'probability':'Cartesianpathandchordspeedpathfit/halfoffdiagonalspread/fairES; descriptive8member5th/95thmarginalcoverage; endpointpairdistanceandRMSspread.',
          'dynamics':'Future24lowfraction/longestrun/transitionentryexitcounts andcompletecensoredlowruns; perpathspeed,chord,directionangle lag1,6,12 correlationswithatleast3finitepairs.',
          'aggregation':'Paired5armcommonfinitepeople, reportanyfiniteparticipantmeans AND strict>=5queryblocks>=2segments. n<=8; no12personpopulationpass. PCG64HVMF-MCL1/bootstrap/v1 10000pairedparticipantdraws, descriptive intervals only.',
          'contrasts':CONTRASTS,'source_NLL':'Reference rootteacher_evaluation/results.json; no extra model calls.',
          'budget':'Separate CPUanalysis<=180s/wall300s/RSS2GiB; chargedwithinrootaggregateanalysisbudget.'},
        density='EVENT_IID exactfrozenJ2mixture. Otherarms trainedaffinemixedensitybeforeIIDsampling. Saveactualdecodedfloat64parametersobtainedfromfloat32decoder; nativepositions=mapped/ratio onlyunitconversion.',
        budget={'sampled_rows':153600,'each_parent_head_rows':153600,'cpu_seconds':180,'wall_seconds':300,'peak_RSS_bytes':2*2**30,'GPU_reserved_bytes':2**30},
        evidence_schema={'cohorts.npz':'Q axis; identifiers, selectionhash/rank, mappingratio, originalfoldscale, native/mappedhistory20 andhuman24.',
                         '{arm}_fold{f}.npz':'Query axislocalfold; query_index mapsglobalQ. Arraysquery,member,tick,...; includesnative/mappedincrements,uniform,normal,component,decodedmixture,rawparentheads,allaffinefeatures/values,actualrequests,targetsandstatebeforeeachstep.',
                         'manifest.json':'Perfilebindings,rows,resources,frozeninputchecksandfailure receipts; notglobalmodelmanifest.'},
        bindings={str(x.relative_to(ROOT)).replace('\\','/'):binding(x) for x in paths})
 save('cross_source/freeze.json',p)
 textfile('cross_source/freeze.sha256',binding(CROSS/'freeze.json')['sha256']+'\n')
 print(json.dumps({'status':'FROZEN','queries':len(b['person']),'sampled_rows':len(b['person'])*MEMBERS*TICKS*5,'counts':counts,'freeze':binding(CROSS/'freeze.json')}))


def verify_freeze():
 p=read(CROSS/'freeze.json')
 assert binding(CROSS/'freeze.json')['sha256']==(CROSS/'freeze.sha256').read_text().strip()
 for path,expected in p['bindings'].items():assert binding(ROOT/path)==expected,path
 return p


def to_numpy(x):
 return x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)


@torch.inference_mode()
def run():
 p=verify_freeze();assert not (CROSS/'manifest.json').exists()
 assert read(OUT/'training_manifest.json')['status']=='COMPLETE'
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 resource=Resource(180,300,2*2**30,2**30)
 legacy=old();m=legacy.load_models_module();decoder=m.bf.original_model
 b=arrays(CROSS/'cohorts.npz');tapes=arrays(CROSS/'tapes.npz')
 rec={'status':'RUNNING','arms':CROSS_ARMS,'files':{},'sampled_rows':0,'each_parent_head_rows':0,'adapted_density_rows':0,'started_at':now(),'freeze':binding(CROSS/'freeze.json')}
 save('cross_source/manifest.json',rec)
 try:
  for fold in range(4):
   ids=np.flatnonzero(b['fold']==fold);q=len(ids);N=q*MEMBERS;assert N>0
   net,gt,scale,before=m.load_frozen(fold,'cuda')
   ce2=m.temporal.load_adapter(fold,'C','cuda')[0];joint=m.load_adapter(fold,'J','cuda')[0]
   for model in [net,gt,ce2,joint]:model.eval().requires_grad_(False)
   assert np.all(b['scale'][ids]==scale)
   original=np.repeat(b['history_mapped'][ids],MEMBERS,axis=0)
   human=np.repeat(b['human_mapped'][ids],MEMBERS,axis=0)
   fullhuman=np.concatenate([original,human],1)
   human_chord=np.linalg.norm(fullhuman[:,20:]+fullhuman[:,19:-1]+fullhuman[:,18:-2],axis=-1)/.3
   human_path=np.cumsum(human,axis=1)
   un=tapes['uniform'][ids].reshape(N,TICKS);normal=tapes['normal'][ids].reshape(N,TICKS,2)
   ratios=np.repeat(b['ratio'][ids],MEMBERS)
   for arm in CROSS_ARMS:
    adapter=None if arm=='EVENT_IID' else cm.load(fold,arm,'cuda')
    history=original.copy();total=np.zeros((N,2),np.float64);output={}
    def keep(name,value):output.setdefault(name,[]).append(to_numpy(value).copy())
    for tick in range(TICKS):
     phase=tick%6;block=tick//6
     if phase==0:
      end=6*(block+1)-1;true_terminal=human_chord[:,end]
      lo=np.maximum(0,true_terminal-.025);hi=true_terminal+.025
      w=np.where(((human_chord[:,end-2:end+1]>=lo[:,None])&(human_chord[:,end-2:end+1]<=hi[:,None])).all(1),3,1)
      requested_mid=(lo+hi)/2;anchor_speed=m.causal_speed(history)
      a=legacy.goal_class(anchor_speed,requested_mid)
      clo,chi,clop,chip,valid,g=m.temporal.compatible_interval(anchor_speed,a,lo,hi,False,False)
      assert valid.all() and np.isfinite(g).all()
      global_target=human_path[:,end];target=global_target-total;acc=np.zeros((N,2),np.float64)
     mode=np.full(N,2,np.int64)
     op=operator(m,net,gt,ce2,joint,scale,history,a,phase,g,target,acc,lo,hi,False,False,w,mode)
     raw=op['raw'];rec['each_parent_head_rows']+=N
     if adapter is None:
      y,component=decoder.sample_numpy(raw,un[:,tick],normal[:,tick]);y*=scale
      lp,mu,sd,rho=decoder.parameters(raw)
      detail={k:to_numpy(v).astype(np.float64) for k,v in zip(['logpi','mu','sigma','rho'],[lp,mu,sd,rho])}
      detail.update(affine_logscale=np.zeros(N,np.float32),affine_shift=np.zeros((N,2),np.float32),
                    continuity_features=to_numpy(cm.inputs(history,raw,scale,decoder)))
     else:
      y,component,detail=cm.sample(adapter,history,raw,scale,un[:,tick],normal[:,tick],decoder)
      rec['adapted_density_rows']+=N
     rec['sampled_rows']+=N
     for name,value in detail.items():keep(name,value)
     for name,value in op.items():keep(name,value)
     keep('raw_base',raw)
     for name,value in dict(increments=y,increments_mapped=y,increments_native=y/ratios[:,None],
         history_mapped_before=history,uniform=un[:,tick],normal=normal[:,tick],component=component,
         request_lo=lo,request_hi=hi,request_g=g,request_w=w,request_class=a,
         interval_midpoint_requested=requested_mid,class_anchor_speed=anchor_speed,
         compatible_lo=clo,compatible_hi=chi,compatible_lower_open=clop,compatible_upper_open=chip,
         block_target=target,global_target=global_target,local_acc=acc,global_acc=total,
         current_speed=m.causal_speed(history),phase=np.full(N,phase),mode=mode).items():keep(name,value)
     finite=all(np.isfinite(to_numpy(v)).all() for v in list(detail.values())+list(op.values())+[y])
     if not finite:raise FloatingPointError(f'Nonfinite {arm} fold{fold} tick{tick}; allsampledevidence preserved, no retry.')
     assert rec['sampled_rows']<=153600 and rec['each_parent_head_rows']<=153600
     history=np.concatenate([history[:,1:],y[:,None]],axis=1);total+=y;acc+=y
     if phase==5:resource.check(torch)
    arrays_out={k:np.stack(v,axis=1).reshape(q,MEMBERS,TICKS,*v[0].shape[1:]) for k,v in output.items()}
    arrays_out.update(query_index=ids,person=b['person'][ids],recording=b['recording'][ids],segment=b['segment'][ids],
                      fold=np.full(q,fold),ratio=b['ratio'][ids],scale=b['scale'][ids],query_id=b['query_id'][ids])
    name=f'{arm}_fold{fold}.npz';npz('cross_source/'+name,**arrays_out)
    rec['files'][f'{arm}_fold{fold}']={'path':'cross_source/'+name,'binding':binding(CROSS/name),'queries':q,'members':MEMBERS,'ticks':TICKS,'rows':N*TICKS}
    rec['resources']=resource.check(torch);save('cross_source/manifest.json',rec)
    print(json.dumps({'cross_source':arm,'fold':fold,'rows':N*TICKS,'total_rows':rec['sampled_rows']}),flush=True)
    del adapter,output,arrays_out;gc.collect()
   assert before==m.hashes(net,gt)
   del net,gt,ce2,joint;gc.collect();torch.cuda.empty_cache()
  assert rec['sampled_rows']==len(b['person'])*MEMBERS*TICKS*len(CROSS_ARMS)
  assert rec['sampled_rows']==rec['each_parent_head_rows']
  verify_freeze();rec.update(status='COMPLETE',finished_at=now(),resources=resource.check(torch),frozen_inputs_unchanged=True)
  save('cross_source/manifest.json',rec)
 except BaseException as error:
  if 'output' in locals() and output:
   partial={k:np.stack(v,axis=1) for k,v in output.items()}
   npz('cross_source/failed_partial.npz',**partial)
  rec.update(status='FAILED_STOPPED_NO_RETRY',error=repr(error),traceback=traceback.format_exc(),resources=resource.snapshot(torch))
  save('cross_source/manifest.json',rec);raise


def nmean(v,axis=None):
 v=np.asarray(v,float);count=np.isfinite(v).sum(axis=axis)
 return np.divide(np.nansum(v,axis=axis),count,out=np.full(np.shape(count),np.nan),where=count>0)


def motion(history,y,threshold):
 full=np.concatenate([np.broadcast_to(history,y.shape[:-2]+history.shape[-2:]),y],-2)
 prev=full[...,19:-1,:];prev2=full[...,18:-2,:]
 speed=np.linalg.norm(y,axis=-1)/.1;old_speed=np.linalg.norm(prev,axis=-1)/.1
 den=np.linalg.norm(y,axis=-1)*np.linalg.norm(prev,axis=-1)
 cos=np.divide((y*prev).sum(-1),den,out=np.zeros_like(den),where=den>0)
 angle=np.where((speed>threshold)&(old_speed>threshold),np.arccos(np.clip(cos,-1,1)),np.nan)
 return dict(speed=speed,chord_speed=np.linalg.norm(y+prev+prev2,axis=-1)/.3,
             acceleration=np.linalg.norm(y-prev,axis=-1)/.01,
             jerk=np.linalg.norm(y-2*prev+prev2,axis=-1)/.001,turning_angle=angle)


def fair(sample,truth):
 fit=np.sqrt(np.sum((sample-truth[:,None])**2,-1).mean(-1)).mean(1)
 distance=np.sqrt(np.sum((sample[:,:,None]-sample[:,None,:])**2,-1).mean(-1))
 half=distance.sum((1,2))/(2*MEMBERS*(MEMBERS-1))
 return fit,half,fit-half


def lag(v,offset):
 left,right=v[...,:-offset],v[...,offset:];valid=np.isfinite(left)&np.isfinite(right)
 a=np.where(valid,left-nmean(np.where(valid,left,np.nan),-1)[...,None],0)
 b=np.where(valid,right-nmean(np.where(valid,right,np.nan),-1)[...,None],0)
 den=np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
 return np.divide((a*b).sum(-1),den,out=np.full(den.shape,np.nan),where=(den>0)&(valid.sum(-1)>=3))


def lowruns(hit):
 n=int(np.prod(hit.shape[:-1]));flat=hit.reshape(n,TICKS);longest=np.zeros(n);complete=np.zeros(n);censored=np.zeros(n);durations=np.zeros(n);completed=np.zeros(n)
 for i,mask in enumerate(flat):
  edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
  for left,right in zip(edges[::2],edges[1::2]):
   length=right-left;longest[i]=max(longest[i],length)
   if left==0 or right==TICKS:censored[i]+=1
   else:complete[i]+=1;durations[i]+=length;completed[i]+=1
 shape=hit.shape[:-1]
 return {'LOW_longest_seconds':longest.reshape(shape)*.1,'LOW_complete_runs':complete.reshape(shape),
         'LOW_censored_runs':censored.reshape(shape),
         'LOW_complete_mean_duration_seconds':np.divide(durations*.1,completed,out=np.full(n,np.nan),where=completed>0).reshape(shape)}


def aggregate(v,c):
 v=np.asarray(v,float)
 while v.ndim>1:v=nmean(v,-1)
 people=np.unique(c['person']);out=np.full(len(people),np.nan);strict=out.copy();counts=[]
 for j,person in enumerate(people):
  ids=np.flatnonzero((c['person']==person)&np.isfinite(v));nb=len(ids);ns=len(np.unique(c['segment'][ids]));counts.append([nb,ns])
  if nb:out[j]=v[ids].mean()
  if nb>=5 and ns>=2:strict[j]=out[j]
 return out,strict,np.array(counts)


def descriptive(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)];n=len(v)
 if not n:return dict(mean=None,ci95=None,people=0,population_supported=False)
 if n not in BOOT:
  rng=np.random.Generator(np.random.PCG64(keyseed('HVMF-MCL1/bootstrap/v1')));BOOT[n]=rng.integers(n,size=(10000,n))
 return dict(mean=float(v.mean()),ci95=np.quantile(v[BOOT[n]].mean(1),[.025,.975]).tolist(),people=n,
             population_supported=False,role='N8_SOURCE_TRANSFER_DESCRIPTIVE_ONLY')


def contrasts(values):
 common=np.isfinite(values).all(0);v=np.where(common[None],values,np.nan)
 out={arm:descriptive(v[i]) for i,arm in enumerate(CROSS_ARMS)}
 out.update({arm+'_minus_EVENT_IID':descriptive(v[i]-v[0]) for i,arm in enumerate(CROSS_ARMS) if i})
 for name,coef in CONTRASTS.items():out[name]=descriptive(np.einsum('i,ij->j',coef,v))
 return out


def assemble():
 manifest=read(CROSS/'manifest.json');assert manifest['status']=='COMPLETE'
 c=arrays(CROSS/'cohorts.npz');Q=len(c['person']);ys=np.empty((5,Q,MEMBERS,TICKS,2));fields={};seen=np.zeros((5,Q),int)
 for ai,arm in enumerate(CROSS_ARMS):
  for fold in range(4):
   entry=manifest['files'][f'{arm}_fold{fold}'];path=OUT/entry['path'];assert binding(path)==entry['binding']
   with np.load(path,allow_pickle=False) as z:
    ids=z['query_index'];assert np.array_equal(z['query_id'],c['query_id'][ids]);seen[ai,ids]+=1;ys[ai,ids]=z['increments_mapped']
    for key in ['request_lo','request_hi','request_w','request_g','request_class','global_target']:
     value=z[key]
     if key not in fields:fields[key]=np.empty((5,Q)+value.shape[1:],value.dtype)
     fields[key][ai,ids]=value
 assert (seen==1).all() and np.isfinite(ys).all()
 return c,ys,fields


def analyze():
 import warnings
 verify_freeze();assert not (CROSS/'analysis/results.json').exists()
 resource=Resource(180,300,2*2**30,2**30)
 c,mapped,fields=assemble();Q=len(c['person']);names=[];qvalues=[];pvalues=[];strictvalues=[];allcounts=[];rows=[];directions={};humanrows=[]
 for space in ['mapped','native']:
  factor=np.ones(Q) if space=='mapped' else 1/c['ratio']
  yy=mapped*factor[None,:,None,None,None];hh=c['history_mapped']*factor[:,None,None];truth=c['human_mapped']*factor[:,None,None]
  y=np.concatenate([yy,np.broadcast_to(truth[None,:,None],(1,Q,MEMBERS,TICKS,2))])
  threshold=(.05*factor)[None,:,None,None];s=motion(hh[None,:,None],y,threshold)
  metrics={};source={}
  for scope,ids in SCOPES.items():
   for name,value in s.items():
    v=value[...,ids];common=np.isfinite(v).all(0)
    if name=='turning_angle':
     directions[f'{space}/{scope}']={'common_valid_ticks':int(common.sum()),'possible_member_ticks':int(common.size),
          'per_arm_valid_ticks':{a:int(np.isfinite(v[i]).sum()) for i,a in enumerate(CROSS_ARMS+['HUMAN'])},
          'paths_without_common_direction':int((~common.any(-1)).sum())}
     v=np.where(common[None],v,np.nan)
    source[f'{scope}/{name}/mean']=nmean(v,-1)
    source[f'{scope}/{name}/aligned_human_MAE']=nmean(abs(v-v[5:]),-1)
    with warnings.catch_warnings():
     warnings.simplefilter('ignore',RuntimeWarning)
     source[f'{scope}/{name}/p95']=np.nanquantile(v,.95,axis=-1)
     source[f'{scope}/{name}/max']=np.nanmax(v,axis=-1)
    ordered=np.sort(v,axis=-1);metrics[f'{scope}/{name}/W1_to_source_human']=nmean(abs(ordered[:5]-ordered[5:]),-1)
  for name in s:
   source[f'boundary_minus_inside/{name}/mean']=source[f'boundary2/{name}/mean']-source[f'inside4/{name}/mean']
  # Hindsight goals are identical across arms; actual class/representative can
  # differ because their causal generated state differs at each block boundary.
  assert np.array_equal(fields['request_lo'],np.broadcast_to(fields['request_lo'][:1],fields['request_lo'].shape))
  assert np.array_equal(fields['request_hi'],np.broadcast_to(fields['request_hi'][:1],fields['request_hi'].shape))
  lo=fields['request_lo'][:1]*factor[None,:,None,None];hi=fields['request_hi'][:1]*factor[None,:,None,None]
  hit=(s['chord_speed']>=lo)&(s['chord_speed']<=hi)
  gap=np.maximum(np.maximum(lo-s['chord_speed'],s['chord_speed']-hi),0)
  w=fields['request_w'][0,:,:,::6]
  terminal3=np.stack([hit[...,j-2:j+1].all(-1) for j in [5,11,17,23]],-1)
  last=np.stack([hit[...,j] for j in [5,11,17,23]],-1)
  terminalw=np.where(w[None]==3,terminal3,last)
  path=np.cumsum(y,-2);truepath=np.cumsum(truth,1)
  errors=np.linalg.norm(path[..., [5,11,17,23],:]-truepath[None,:,None,[5,11,17,23],:],axis=-1)
  r6=(c['spatial_radius6_mapped']*factor)[None,:,None,None]
  spatial=errors<=r6;joint=spatial&terminalw
  final_error=errors[...,-1];final_spatial=final_error<=(c['spatial_radius24_mapped']*factor)[None,:,None]
  goals={'chunk_spatial_success':spatial,'chunk_terminal_w_success':terminalw,'chunk_terminal3_success':terminal3,
         'chunk_joint_success':joint,'all4_chunk_joint_sequence_success':joint.all(-1),
         'final24_spatial_success':final_spatial,'final24_joint_requestedw_success':final_spatial&terminalw[...,-1]}
  for name,value in goals.items():
   source['goal/'+name]=value.astype(float).mean(-1) if value.ndim==4 else value.astype(float)
   predicted=value[:5].mean(2);actual=value[5,:,0].astype(float)
   brier=(predicted-actual[None])**2
   metrics['probability/'+name+'/Brier']=brier.mean(-1) if brier.ndim==3 else brier
  source.update({'goal/final_endpoint_error':final_error,'goal/chunk_endpoint_error_mean':errors.mean(-1),
                 'goal/interval_occupancy':hit.mean(-1),'goal/mean_speed_interval_gap':gap.mean(-1)})
  low=s['chord_speed']<=threshold
  source.update({'dynamics/'+k:v for k,v in lowruns(low).items()})
  source['dynamics/LOW_fraction']=low.mean(-1)
  source['dynamics/LOW_transitions']=(low[...,1:]!=low[...,:-1]).sum(-1).astype(float)
  source['dynamics/LOW_entries']=(low[...,1:]&~low[...,:-1]).sum(-1).astype(float)
  source['dynamics/LOW_exits']=(~low[...,1:]&low[...,:-1]).sum(-1).astype(float)
  common=np.isfinite(s['turning_angle']).all(0)
  for name,value in [('speed',s['speed']),('chord_speed',s['chord_speed']),('turning_angle',np.where(common[None],s['turning_angle'],np.nan))]:
   for offset in [1,6,12]:source[f'dynamics/{name}/lag{offset}']=lag(value,offset)
  for name,sample,actual in [('Cartesian_path',np.cumsum(yy,-2),np.cumsum(truth,1)),
                            ('chord_speed_path',s['chord_speed'][:5,...,None],s['chord_speed'][5,:,0,:,None])]:
   vv=np.array([fair(a,actual) for a in sample])
   for ki,key in enumerate(['fit','halfspread','fair_ES']):metrics[f'probability/{name}/{key}']=vv[:,ki]
   quant=np.quantile(sample,[.05,.95],axis=2)
   metrics[f'probability/{name}/empirical90_marginal_coverage']=((actual[None]>=quant[0])&(actual[None]<=quant[1])).mean((-1,-2))
   metrics[f'diversity/{name}/pairwise_RMS']=2*vv[:,1]
  ends=yy.sum(-2);distance=np.linalg.norm(ends[:,:,:,None]-ends[:,:,None,:],axis=-1)
  metrics['diversity/endpoint_pair_distance']=distance.sum((-1,-2))/(MEMBERS*(MEMBERS-1))
  metrics['diversity/endpoint_RMS_spread']=np.sqrt(((ends-ends.mean(2,keepdims=True))**2).sum(-1).mean(2))
  for name,value in source.items():
   metrics['source_level/'+name]=value[:5]
   hp,hs,hc=aggregate(value[5],c)
   humanrows.append({'metric':f'{space}/'+name,'anyfinite':descriptive(hp),'strict':descriptive(hs),'support_counts':hc})
  for name,value in metrics.items():
   qv=value if value.ndim==2 else nmean(value,-1)
   pv=[];sv=[];ct=[]
   for armvalue in qv:
    ap,sp,cc=aggregate(armvalue,c);pv.append(ap);sv.append(sp);ct.append(cc)
   pv=np.array(pv);sv=np.array(sv);ct=np.array(ct);label=f'{space}/{name}'
   names.append(label);qvalues.append(qv);pvalues.append(pv);strictvalues.append(sv);allcounts.append(ct)
   rows.append({'metric':label,'anyfinite_descriptive':contrasts(pv),'strict_support_descriptive':contrasts(sv),'support_counts':ct})
  resource.check()
 npz('cross_source/analysis/results.npz',names=np.array(names),query_values=np.array(qvalues),participant_values=np.array(pvalues),
     participant_strict_values=np.array(strictvalues),support_counts=np.array(allcounts),people=np.unique(c['person']),arms=np.array(CROSS_ARMS),
     query_id=c['query_id'],query_index=np.arange(Q),person=c['person'],segment=c['segment'],fold=c['fold'])
 result={'status':'COMPLETE','space':['mapped','native'],'queries':Q,'people':8,'arms':CROSS_ARMS,'metrics':rows,
         'human_levels':humanrows,'direction_common_support':directions,'resources':resource.check(),
         'teacher_NLL_reference':'teacher_evaluation/results.json','population_gate_pass':False,
         'limits':['Eight sourceparticipants, developmentonly; allintervalsdescriptive andnopopulationacceptance.',
                   'Source-specific scalar mapping is notphysicalcalibration. Native0.05thresholdnotused; native threshold=mapped0.05/ratio.',
                   'Goals are retrospective truehuman endpoints/chords; somehumanconstraintoutcomes truebyconstruction. Brier doesnotvalidatehumanresponseorintentcalibration.',
                   'Marginal8member5th/95thcoverageisdescriptive, not90percentjointcoverage.',
                   'No sourceNLL neuralrerun; rootteacher evaluation remainsauthoritative.']}
 save('cross_source/analysis/results.json',result)
 print(json.dumps({'cross_source_analysis':'COMPLETE','metrics':len(names),'queries':Q,'people':8,'resources':result['resources']}))


if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['freeze','run','analyze']);args=parser.parse_args()
 globals()[args.mode]()
