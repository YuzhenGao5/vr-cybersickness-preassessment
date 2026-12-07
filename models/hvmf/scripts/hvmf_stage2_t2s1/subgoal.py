"""Gated T2-S1 spatial subgoal MDN. Import is read-only; no GT forward calls."""
from scommon import *
import math, traceback
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('A','B')
N_INPUT=37
N_PARAMETERS=7762
CONTINUOUS=(1,2,3,4,5,14,15,16,17,32,33,34,35,36)


def features(go1_features,joint,speedgoal,macro_position,remaining_position):
    x=np.asarray(go1_features,np.float32);j=np.asarray(joint,int)
    assert x.shape[:-1]==j.shape and x.shape[-1]==20
    speed=np.broadcast_to(np.asarray(speedgoal,np.float32),j.shape)
    pos=np.broadcast_to(np.asarray(macro_position,np.float32),(*j.shape,2))
    remaining=np.broadcast_to(np.asarray(remaining_position,np.float32),(*j.shape,2))
    out=np.concatenate([x,np.eye(12,dtype=np.float32)[j],speed[...,None],pos,remaining],axis=-1)
    assert out.shape[-1]==37 and np.isfinite(out).all()
    return out


def dataset():
    d=archive(CE1/'macro_to_local_subgoal_metadata.npz')
    macro=archive(OUT/'spatial_macro_metadata.npz');local=archive(OUT/'spatial_local_metadata.npz')
    mid=d['macro_id'];ids=d['local_block_id'];nv=len(mid);n=nv*4
    pos=np.broadcast_to(macro['actual_position'][mid,None],(nv,4,2))
    remaining=macro['remaining_before'][mid]
    return {'x':features(d['features'],d['target'],d['local_goal'],pos,remaining).reshape(n,37),
      'target':local['actual_position'][ids].reshape(n,2),'local_block_id':ids.ravel(),
      'joint':d['target'].ravel(),'speedgoal':d['local_goal'].ravel(),
      'person':np.repeat(d['person'],4),'segment':np.repeat(d['segment'],4),'fold':np.repeat(d['fold'],4),
      'macro_id':np.repeat(mid,4),'goal_view_id':np.repeat(d['goal_view_id'],4),
      'phase':np.tile(np.arange(4),nv),'goal_type':np.repeat(d['goal_type'],4),
      'weight':d['per_decision_macro_weight'].ravel(),'decision_id':np.arange(n)}


def weights(data,people):
    """Exact CE1 participant/macro/goal-view/decision weighting."""
    w=np.zeros(len(data['target']),float)
    for p in people:
        ids=data['person']==p;macros=len(np.unique(data['macro_id'][ids]));assert macros>0
        w[ids]=data['weight'][ids]/(len(people)*macros)
        assert abs(w[ids].sum()-1/len(people))<1e-12
    assert abs(w.sum()-1)<1e-12
    return w


def fold_targets(data,part):
    target=data['target'].copy();train=np.isin(data['person'],part['inner_train'])
    local=archive(OUT/'spatial_local_metadata.npz')
    target[train]=local['training_center_by_fold'][part['fold'],data['local_block_id'][train]]
    return target


def normalization(data,part):
    w=weights(data,part['inner_train']);x=data['x'].astype(float)
    center=np.zeros(37);scale=np.ones(37)
    for k in CONTINUOUS:
        center[k]=np.sum(w*x[:,k]);sd=float(np.sqrt(np.sum(w*(x[:,k]-center[k])**2)))
        scale[k]=sd if sd>=1e-12 else 1.
    target=fold_targets(data,part)
    ts=max(float(np.sqrt(np.sum(w*np.square(target).sum(-1))/2)),1e-6)
    return {'center':center,'scale':scale,'target_scale':ts,'inner_train_people':part['inner_train'],
      'continuous_columns':CONTINUOUS,'A_mask_after_normalization':[33,34,35,36],
      'weighting':'Exact CE1 equal participant, equal macro, original per-view/decision weight.',
      'target_scale_definition':'sqrt(weighted E(dx^2+dz^2)/2), inner-training jittered targets only; floor1e-6.',
      'target_mean_subtraction':False,'target_units':'source X/Z displacement / single isotropic scale'}


class Head(nn.Module):
    def __init__(self,norm,arm='B',seed=1701):
        super().__init__();assert arm in ARMS;self.arm=arm;self.target_scale=float(norm['target_scale'])
        torch.manual_seed(seed);self.first=nn.Linear(37,64);self.second=nn.Linear(64,64);self.last=nn.Linear(64,18)
        self.register_buffer('center',torch.as_tensor(norm['center'],dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(norm['scale'],dtype=torch.float32))
        assert sum(p.numel() for p in self.parameters())==N_PARAMETERS
    def forward(self,x):
        z=(x-self.center)/self.scale
        if self.arm=='A':z=z.clone();z[:,33:37]=0
        return self.last(F.silu(self.second(F.silu(self.first(z))))).reshape(-1,3,6)


def source_nll(raw,target,target_scale):
    y=torch.as_tensor(np.asarray(target)/target_scale,dtype=raw.dtype,device=raw.device)
    return -bf.original_model.log_density(raw,y)+2*np.log(target_scale)


def load_head(fold,arm,device='cpu'):
    m=read(OUT/'subgoal_training_manifest.json');assert m['status']=='COMPLETE'
    r=m['models'][f'{arm}_fold{int(fold)}'];p=OUT/r['checkpoint'];assert binding(p)==r['binding']
    ck=torch.load(p,map_location='cpu',weights_only=False);head=Head(ck['normalization'],arm).to(device)
    head.load_state_dict(ck['head']);head.eval().requires_grad_(False);return head,r


def require_gate():
    check();assert read(OUT/'adapter_stage_decision.json')['part_B_admitted'],'Part B scientific admission is required.'


def fixed_bindings():
    out={}
    for f in range(4):
        p=GO1/f'organizer_parameters/C_fold{f}.json';out[rel(p)]=binding(p)
        for folder,manifest,tag in [(CE1,'adapter_training_manifest.json',f'C_fold{f}'),
          (CE1,'subgoal_training_manifest.json',f'B_fold{f}'),
          (OUT,'adapter_training_manifest.json',f'B_fold{f}'),(OUT,'adapter_training_manifest.json',f'C_fold{f}')]:
            r=read(folder/manifest)['models'][tag];p=folder/r['checkpoint'];assert binding(p)==r['binding'];out[rel(p)]=r['binding']
        r=read(I2/'training_manifest.json')['outer_models'][f'GT_fold{f}_seed1701'];p=I2/r['checkpoint'];assert binding(p)==r['binding'];out[rel(p)]=r['binding']
    return out


def admit():
    require_gate();assert not (OUT/'subgoal_admission.json').exists()
    data=dataset();assert len(data['target'])==171784;parts=read(CE1/'train_test_fold_manifest.json')['folds']
    norms={};records=[];before=fixed_bindings();rows=0
    for part in parts:
        f=part['fold'];norm=normalization(data,part);norms[str(f)]=norm
        a=Head(norm,'A');b=Head(norm,'B');assert bf.tensor_hash(a.state_dict())==bf.tensor_hash(b.state_dict())
        ids=np.flatnonzero(np.isin(data['person'],part['inner_train']))[:32];x=torch.as_tensor(data['x'][ids]);changed=x.clone();changed[:,33:]+=10
        with torch.inference_mode():
            ra=a(x);rr=a(changed);rb=b(x);assert torch.equal(ra,rr);assert torch.isfinite(rb).all();rows+=96
            lp,mu,sigma,rho=bf.original_model.parameters(rb);assert (sigma>0).all() and (abs(rho)<1).all()
            u=np.linspace(.01,.99,len(ids));z=np.column_stack([np.linspace(-1,1,len(ids)),np.linspace(.8,-.7,len(ids))])
            draw,k=bf.original_model.sample_numpy(rb,u,z);assert np.isfinite(draw).all()
        target=fold_targets(data,part)[ids];b.zero_grad(set_to_none=True);loss=source_nll(b(x),target,b.target_scale).mean()
        assert torch.isfinite(loss);loss.backward();assert all(torch.isfinite(p.grad).all() for p in b.parameters());rows+=32
        records.append({'fold':f,'paired_initial_hash':bf.tensor_hash(a.state_dict()),'mask_invariance_bitwise':True,
          'covariance_positive':True,'density_gradient_finite':True,'joint_draw_finite':True,'target_scale':norm['target_scale']})
    assert before==fixed_bindings()
    save('subgoal_normalization.json',{'folds':norms,'input_dimension':37,'parameters_each':N_PARAMETERS,
      'same_A_B':True,'inner_train_only':True,'data_binding':binding(CE1/'macro_to_local_subgoal_metadata.npz')})
    save('subgoal_admission.json',{'status':'PASS','time':now(),'folds':records,'records':171784,
      'technical_head_forward_rows':rows,'GT_forward_rows':0,'optimizer_updates':0,
      'code':binding(Path(__file__)),'normalization':binding(OUT/'subgoal_normalization.json'),
      'frozen_dependencies':before,'protocol':sha(OUT/'protocol.json')})
    print(json.dumps({'subgoal_admission':'PASS','technical_head_rows':rows}),flush=True)


def schedule(part,data):
    # CE1 uses exactly the same flattened GO1 decision indices and weights.
    old=read(CE1/'subgoal_training_manifest.json')['schedules'][str(part['fold'])]
    path=CE1/old['path'];assert binding(path)==old['binding'];a=archive(path)['decision_ids']
    assert a.shape[0]==30 and a.shape[2]==256 and a.shape[1]==math.ceil(np.isin(data['person'],part['inner_train']).sum()/256)
    assert np.isin(data['person'][a.ravel()],part['inner_train']).all()
    assert hashlib.sha256(a.tobytes()).hexdigest()==old['raw_int32_sha256']
    return a,{'source_path':rel(path),'binding':binding(path),'raw_int32_sha256':old['raw_int32_sha256'],
      'shape':list(a.shape),'source':'Exact CE1 PCG64 seed1701 participant/macro/view/phase schedule, same original rows.'}


@torch.inference_mode()
def validation(head,x,data,people):
    w=weights(data,people);ids=np.flatnonzero(w>0);values=np.empty(len(ids))
    for start in range(0,len(ids),2048):
        ii=ids[start:start+2048];v=source_nll(head(x[ii]),data['target'][ii],head.target_scale)
        values[start:start+len(ii)]=v.cpu().numpy()
    assert np.isfinite(values).all()
    return float(np.sum(w[ids]*values)),len(ids),{p:float(np.sum(w[ids][data['person'][ids]==p]*values[data['person'][ids]==p])*len(people)) for p in people}


def train():
    require_gate();adm=read(OUT/'subgoal_admission.json');assert adm['status']=='PASS'
    assert binding(Path(__file__))==adm['code'];assert binding(OUT/'subgoal_normalization.json')==adm['normalization']
    assert not (OUT/'subgoal_training_manifest.json').exists(),'No repeated or additional fitting.'
    start=time.perf_counter();device=bf.original_common.backend();torch.set_num_threads(1)
    before=fixed_bindings();data=dataset();x=torch.as_tensor(data['x'],device=device)
    parts=read(CE1/'train_test_fold_manifest.json')['folds'];norms=read(OUT/'subgoal_normalization.json')['folds']
    models={};fits=[];schedules={};totalupdates=0
    save('subgoal_training_manifest.json',{'status':'STARTED','expected_fits':8,'code':binding(Path(__file__)),'time':now()})
    for part in parts:
        fold=part['fold'];norm=norms[str(fold)];target=fold_targets(data,part);sched,rec=schedule(part,data);schedules[str(fold)]=rec;pair=[]
        for arm in ARMS:
            tag=f'{arm}_fold{fold}';head=Head(norm,arm).to(device);initial=bf.tensor_hash(head.state_dict())
            opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001);best=float('inf');selected=None;logs=[];updates=0;valrows=0;consumed=hashlib.sha256();epoch=0
            def state(status):
                return {'status':status,'fold':fold,'arm':arm,'head':head.state_dict(),'optimizer':opt.state_dict(),
                  'normalization':norm,'epoch':epoch,'updates':updates,'selected_epoch':selected,'best_validation_NLL':best,
                  'records':logs,'initial_hash':initial,'protocol':sha(OUT/'protocol.json'),'schedule':rec,
                  'training_people':part['inner_train'],'validation_people':part['inner_validation'],'outer_test_people':part['outer_test'],
                  'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
            checkpoint(f'subgoal_checkpoints/{tag}_initial.pt',state('INITIAL'))
            try:
                for epoch in range(1,31):
                    head.train();losses=[];gns=[]
                    for row in sched[epoch-1]:
                        ix=torch.as_tensor(row.astype(np.int64),device=device);opt.zero_grad(set_to_none=True)
                        loss=source_nll(head(x[ix]),target[row],head.target_scale).mean();assert torch.isfinite(loss);loss.backward()
                        gn=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True).cpu())
                        if arm=='A':assert torch.count_nonzero(head.first.weight.grad[:,33:37])==0
                        opt.step();updates+=1;totalupdates+=1;consumed.update(row.tobytes());losses.append(float(loss.detach().cpu()));gns.append(gn)
                    head.eval();v,vr,per=validation(head,x,data,part['inner_validation']);valrows+=vr;improved=v<best
                    if improved:best=v;selected=epoch
                    assert all(torch.isfinite(p).all() for p in head.parameters())
                    logs.append({'epoch':epoch,'updates':updates,'train_NLL':float(np.mean(losses)),'validation_NLL':v,
                      'validation_per_person':per,'selected_epoch':selected,'max_preclip_gradient':max(gns),'improved':improved})
                    if improved:checkpoint(f'subgoal_checkpoints/{tag}_best.pt',state('INNER_VALIDATION_SELECTED'))
                    checkpoint(f'subgoal_checkpoints/{tag}_resume.pt',state('EPOCH_BOUNDARY'))
                    save(f'subgoal_training_logs/{tag}.json',{'status':'RUNNING','records':logs,'updates':updates,'selected_epoch':selected})
                    print(json.dumps({'subgoal':tag,'epoch':epoch,'validation_NLL':v,'selected_epoch':selected}),flush=True)
                assert epoch==30 and consumed.hexdigest()==rec['raw_int32_sha256'];checkpoint(f'subgoal_checkpoints/{tag}_complete.pt',state('COMPLETE'))
                cp=f'subgoal_checkpoints/{tag}_best.pt';ck=torch.load(OUT/cp,map_location='cpu',weights_only=False)
                portable=f'subgoal_checkpoints/{tag}_selected.json'
                save(portable,{'state_dict':{k:v.numpy() for k,v in ck['head'].items()},'normalization':norm,'target_scale':head.target_scale,
                  'arm':arm,'fold':fold,'selected_epoch':selected,'raw_order':['logit','mean_x','mean_z','sigma_x_raw','sigma_z_raw','rho_raw'],
                  'shape':[3,6],'source_checkpoint':binding(OUT/cp)})
                result={'arm':arm,'fold':fold,'epochs':30,'updates':updates,'selected_epoch':selected,'best_validation_NLL':best,
                  'initial_hash':initial,'consumed_schedule_sha256':consumed.hexdigest(),'checkpoint':cp,'binding':binding(OUT/cp),
                  'portable':portable,'portable_binding':binding(OUT/portable),'target_scale':head.target_scale,
                  'training_people':part['inner_train'],'validation_people':part['inner_validation'],'outer_test_people':part['outer_test'],
                  'training_forward_rows':updates*256,'validation_forward_rows':valrows,'normalization':norm}
                fits.append(result);pair.append(result);models[tag]=result
                save(f'subgoal_training_logs/{tag}.json',{'status':'COMPLETE',**result,'records':logs})
                save('subgoal_training_manifest.json',{'status':'RUNNING','models':models,'fits':fits,'schedules':schedules})
            except Exception:
                checkpoint(f'subgoal_checkpoints/{tag}_failure.pt',state('FAILED'))
                save('subgoal_failure.json',{'status':'INCOMPLETE','tag':tag,'epoch':epoch,'updates':updates,'traceback':traceback.format_exc(),'automatic_retry':False});raise
        assert pair[0]['initial_hash']==pair[1]['initial_hash'] and pair[0]['updates']==pair[1]['updates']
        assert pair[0]['consumed_schedule_sha256']==pair[1]['consumed_schedule_sha256']
    assert len(fits)==8 and before==fixed_bindings()
    save('subgoal_training_manifest.json',{'status':'COMPLETE','models':models,'fits':fits,'schedules':schedules,
      'actual_fits':8,'optimizer_updates':totalupdates,'exact30epochs_each':True,'paired_initialization_schedule_budget':True,
      'outer_test_used_for_selection':False,'historical_optimizer_updates':0,'frozen_dependencies':before,
      'protocol':sha(OUT/'protocol.json'),'code':binding(Path(__file__))})
    save('subgoal_models_frozen.json',{'time':now(),'models':{k:v['binding'] for k,v in models.items()},
      'portable':{k:v['portable_binding'] for k,v in models.items()},'normalization':binding(OUT/'subgoal_normalization.json'),
      'training_manifest':binding(OUT/'subgoal_training_manifest.json'),'protocol':sha(OUT/'protocol.json'),'evaluation_after_all8_frozen':True})
    save('subgoal_training_runtime.json',{'status':'COMPLETE','seconds':time.perf_counter()-start,'fits':8,
      'optimizer_updates':totalupdates,'training_head_forward_rows':sum(r['training_forward_rows'] for r in fits),
      'validation_head_forward_rows':sum(r['validation_forward_rows'] for r in fits),'technical_head_forward_rows':adm['technical_head_forward_rows'],
      'GT_forward_rows':0,'closed_loop_rows':0})
    print(json.dumps({'subgoal_training':'COMPLETE','fits':8,'optimizer_updates':totalupdates}),flush=True)


def safe_ci(value):
    value=np.asarray(value,float)
    return ci(value) if np.isfinite(value).any() else {'mean':None,'ci95':[None,None],'ci97_5':[None,None],'people':0}


def aggregate(value,data,mask=None):
    """Collapse repeated views within macro before participant-level inference."""
    value=np.asarray(value,float);assert value.shape==(2,len(data['target']))
    if mask is None:mask=np.ones(value.shape[1],bool)
    mid=data['macro_id'];nm=int(mid.max())+1;w=data['weight']*mask*np.isfinite(value).all(0)
    den=np.bincount(mid,weights=w,minlength=nm);keep=den>0;macro=np.full((2,nm),np.nan)
    for ai in range(2):macro[ai,keep]=np.bincount(mid,weights=np.where(np.isfinite(value[ai]),value[ai],0)*w,minlength=nm)[keep]/den[keep]
    meta=archive(CE1/'macro_episode_manifest.npz');out=np.full((2,22),np.nan);qual=[]
    for j,p in enumerate(PEOPLE):
        ids=keep&(meta['person']==p);n=int(ids.sum());ns=len(set(meta['segment'][ids]));qual.append({'person':p,'macros':n,'segments':ns})
        if n>=5 and ns>=2:out[:,j]=macro[:,ids].mean(1)
    return out,qual


@torch.inference_mode()
def evaluate():
    require_gate();assert not (OUT/'subgoal_heldout_results.json').exists()
    frozen=read(OUT/'subgoal_models_frozen.json');assert binding(OUT/'subgoal_training_manifest.json')==frozen['training_manifest']
    assert binding(Path(__file__))==read(OUT/'subgoal_training_manifest.json')['code']
    start=time.perf_counter();device=bf.original_common.backend();data=dataset();n=len(data['target']);allmetrics={};files={};rows=0
    prob=module('T2S1_mid_readonly_probability',CODE/'evaluate.py').probability
    eps=archive(OUT/'spatial_local_metadata.npz')['direction_epsilon'];parts=read(CE1/'train_test_fold_manifest.json')['folds']
    for part in parts:
        f=part['fold'];ids=np.flatnonzero(data['fold']==f);x=torch.as_tensor(data['x'][ids],device=device)
        rng=np.random.Generator(np.random.PCG64(keyseed(f'HVMF-T2S1/mid-teacher/1701/fold{f}')))
        uniform=rng.random((len(ids),8));normal=rng.standard_normal((len(ids),8,2))
        tape=f'subgoal_teacher_predictions/tapes_fold{f}.npz';npz(tape,decision_id=ids,uniform=uniform,normal=normal);files[tape]=binding(OUT/tape)
        for ai,arm in enumerate(ARMS):
            head,rec=load_head(f,arm,device);raw=np.empty((len(ids),3,6),np.float32);draw=np.empty((len(ids),8,2));torch_nll=np.empty(len(ids))
            for starti in range(0,len(ids),1024):
                end=min(len(ids),starti+1024);rr=head(x[starti:end]);raw[starti:end]=rr.cpu().numpy();rows+=end-starti
                torch_nll[starti:end]=source_nll(rr,data['target'][ids[starti:end]],head.target_scale).cpu().numpy()
                for member in range(8):draw[starti:end,member]=bf.original_model.sample_numpy(rr,uniform[starti:end,member],normal[starti:end,member])[0]*head.target_scale
            target=data['target'][ids];p=prob(raw,target,head.target_scale);fit=np.linalg.norm(draw-target[:,None],axis=-1).mean(1)
            pair=np.zeros(len(ids))
            for a in range(8):
                for b in range(a):pair+=np.linalg.norm(draw[:,a]-draw[:,b],axis=-1)
            # Fair U-statistic halfspread, excluding diagonal self-pairs.
            spread=pair/(8*7);mean=p['mean'];td=np.linalg.norm(target,axis=-1);md=np.linalg.norm(mean,axis=-1)
            valid=(td>eps[f])&(md>eps[f]);angle=np.full(len(ids),np.nan)
            angle[valid]=np.abs(np.arctan2(np.sin(np.arctan2(mean[valid,1],mean[valid,0])-np.arctan2(target[valid,1],target[valid,0])),np.cos(np.arctan2(mean[valid,1],mean[valid,0])-np.arctan2(target[valid,1],target[valid,0]))))
            vals={'NLL':p['source_NLL'],'Energy_Score':fit-spread,'ES_fit':fit,'ES_halfspread':spread,
              'vector_mean_error':np.linalg.norm(mean-target,axis=-1),'distance_mean_error':abs(md-td),'valid_direction_error':angle,
              'direction_defined':valid.astype(float),'target_valid_generated_mean_nearzero':((td>eps[f])&(md<=eps[f])).astype(float),
              'joint_coverage80':p['joint_Rosenblatt_coverage80'].astype(float),'joint_coverage90':p['joint_Rosenblatt_coverage90'].astype(float),
              'marginal_x_coverage90':p['marginal_x_coverage90'].astype(float),'marginal_z_coverage90':p['marginal_z_coverage90'].astype(float),
              'trace_variance':p['trace_variance'],'mixture_entropy':p['mixture_entropy']}
            for key,v in vals.items():
                if key not in allmetrics:allmetrics[key]=np.full((2,n),np.nan)
                allmetrics[key][ai,ids]=v
            path=f'subgoal_teacher_predictions/{arm}_fold{f}.npz'
            npz(path,decision_id=ids,raw=raw,target=target,draws=draw,target_scale=np.array(head.target_scale),torch_NLL=torch_nll,
              source_NLL=p['source_NLL'],mean=mean,covariance=p['covariance'],pit_x=p['pit_x'],pit_z=p['pit_z'],pit_z_given_x=p['pit_z_given_x'],**{k:v for k,v in vals.items() if k!='NLL'})
            files[path]=binding(OUT/path)
    results={};persons={};strata={'all':np.ones(n,bool),**{f'phase_{k+1}':data['phase']==k for k in range(4)},
      **{f'goal_type_{k}':data['goal_type']==k for k in range(3)}}
    for scope,mask in strata.items():
        results[scope]={}
        for metric,value in allmetrics.items():
            person,qualification=aggregate(value,data,mask);effect=safe_ci(person[1]-person[0]);effect['status']='INSUFFICIENT_SUPPORT' if effect['people']<12 else 'LOWER' if effect['ci95'][1]<0 else 'HIGHER' if effect['ci95'][0]>0 else 'UNRESOLVED'
            results[scope][metric]={'A':safe_ci(person[0]),'B':safe_ci(person[1]),'B_minus_A':effect,'qualification':qualification}
            if scope=='all':persons[metric]=person
    primary=results['all']['NLL']['B_minus_A'];benefit=primary['people']>=12 and primary['ci95'][1]<0
    npz('evidence/subgoal_person_metrics.npz',metrics=np.array(list(persons)),values=np.stack(list(persons.values()),axis=-1),people=PEOPLE,arms=ARMS)
    save('subgoal_heldout_results.json',{'status':'COMPLETE','results':results,'B_minus_A_NLL':primary,
      'organization_learning_supported':benefit,'scientific_status':'SPATIAL_SUBGOAL_ORGANIZATION_BENEFIT_SUPPORTED' if benefit else 'NO_DEMONSTRATED_ADDITIONAL_BENEFIT',
      'prediction_bindings':files,'all_models_frozen_before_evaluation':True,'teacher_conditions':'Corresponding human local class and CE1 speed target; autonomous sampled conditions are a different information set.',
      'ES_definition':'8 fixed paired MDN draws; fit minus fair U-statistic halfspread; no trajectories generated.',
      'multiple_secondary_metrics':'Diagnostic, no multiplicity-adjusted benefit claims.'})
    save('subgoal_evaluation_runtime.json',{'status':'COMPLETE','teacher_head_forward_rows':rows,'GT_forward_rows':0,'closed_loop_rows':0,'seconds':time.perf_counter()-start})
    print(json.dumps(bf.clean({'subgoal_evaluation':'COMPLETE','NLL_B_minus_A':primary,'learning':benefit})),flush=True)


@torch.inference_mode()
def response():
    require_gate();assert (OUT/'subgoal_models_frozen.json').exists();assert not (OUT/'subgoal_response_results.json').exists()
    data=dataset();manifest=read(OUT/'external_spatial_manifest.json');cases=[c for c in manifest['cases'] if c['status']=='SUPPORTED']
    device=bf.original_common.backend();raw_all=[];means=[];records=[];rows=0
    for case in cases:
        mid=case['macro_id'];ids=np.flatnonzero((data['macro_id']==mid)&(data['phase']==0)&(data['goal_type']==0));assert len(ids)==1
        i=int(ids[0]);positions=np.asarray(case['targets']);x=np.repeat(data['x'][i:i+1],4,axis=0);x[:,33:35]=positions;x[:,35:37]=positions
        armraw=[];armmean=[]
        for arm in ARMS:
            head,_=load_head(case['fold'],arm,device);raw=head(torch.as_tensor(x,device=device));lp,mu,_,_=bf.original_model.parameters(raw)
            mean=(lp.exp()[...,None]*mu).sum(1).cpu().numpy()*head.target_scale
            armraw.append(raw.cpu().numpy());armmean.append(mean);rows+=4
        assert np.array_equal(armraw[0][0],armraw[0][1]) and np.array_equal(armraw[0][0],armraw[0][2]) and np.array_equal(armraw[0][0],armraw[0][3])
        raw_all.append(armraw);means.append(armmean);records.append({'person':case['person'],'fold':case['fold'],'decision_id':i,'macro_id':mid,'targets':positions})
    means=np.asarray(means);raw_all=np.asarray(raw_all);results=[]
    for name,a,b in [('direction',0,1),('distance',2,3)]:
        for ai,arm in enumerate(ARMS):
            person=np.full(22,np.nan)
            for j,c in enumerate(cases):
                delta=np.asarray(c['targets'])[b]-np.asarray(c['targets'])[a]
                person[PEOPLE.index(c['person'])]=float(np.dot(means[j,ai,b]-means[j,ai,a],delta)/np.dot(delta,delta))
            results.append({'pair':name,'arm':arm,'normalized_mean_response':safe_ci(person),'positive_person_fraction':float(np.mean(person[np.isfinite(person)]>0)),
              'engineering_one_history_per_person':True})
    npz('evidence/subgoal_response.npz',raw=raw_all,means=means,targets=np.array([c['targets'] for c in cases]),people=np.array([c['person'] for c in cases]),arms=ARMS)
    save('subgoal_response_results.json',{'status':'COMPLETE','cases':records,'results':results,'head_forward_rows':rows,'GT_forward_rows':0,
      'A_spatial_invariance_exact':True,'same_class_speed_history_time':True,'not_human_counterfactual_evidence':True})
    print(json.dumps({'subgoal_response':'COMPLETE','people':len(cases),'head_rows':rows}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--admit',action='store_true');g.add_argument('--train',action='store_true');g.add_argument('--evaluate',action='store_true');g.add_argument('--response',action='store_true');args=p.parse_args()
    if args.admit:admit()
    elif args.train:train()
    elif args.evaluate:evaluate()
    elif args.response:response()
    else:print('Read-only import. All work requires an explicit flag and Part B admission.')
