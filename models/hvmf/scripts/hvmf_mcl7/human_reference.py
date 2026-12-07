"""Train-person human reference and saved MCL6 inner diagnosis; never models.

--freeze precedes numeric investigation. --build fixes all train-only thresholds
and readable6/24tick human caches. --diagnose only reads sealed saved outcomes.
"""
import time
IMPORT_CPU=time.process_time();IMPORT_WALL=time.perf_counter()
from m7common import *
import argparse,traceback
from collections import defaultdict

CE1=BASE/'hvmf_stage2_ce1_continuous_execution_v1'
DIR='human_reference';DT=.1;BUCKET='preparation_and_human_diagnostics'
PROBS=np.array([.01,.05,.25,.5,.75,.95,.99]);ARMS=['EARLY','ANNULUS','REGION','COORD','JOINT_SOFT']
PLAN=f'{DIR}/analysis_plan.json';MANIFEST=f'{DIR}/manifest.json';THRESHOLDS=f'{DIR}/thresholds.json'
INPUTS={};HASH_CACHE={}

def source(p,expected=None):
    p=Path(p).resolve();assert p.is_relative_to(ROOT.resolve())
    stamp=(p.stat().st_size,p.stat().st_mtime_ns)
    if str(p) not in HASH_CACHE or HASH_CACHE[str(p)][0]!=stamp:HASH_CACHE[str(p)]=(stamp,binding(p))
    bb=HASH_CACHE[str(p)][1]
    if expected is not None:assert bb==expected,('Changed source',p)
    rel=p.relative_to(ROOT).as_posix()
    if rel in INPUTS:assert INPUTS[rel]==bb
    INPUTS[rel]=bb;return p

def inputs():
    return [CE1/'evidence/source_motion_cache.npz',CE1/'source_segment_manifest.json',
        CE1/'local_block_manifest.npz',CE1/'macro_episode_manifest.npz',CE1/'train_test_fold_manifest.json',
        M2/'dataset_splits.json',M2/'diagnostic_thresholds.json',M4/'reference_manifest.json',
        M4/'training_DENSE_manifest.json',M5/'calibration_POSITION_manifest.json',L3/'cohorts/MACRO.npz',
        M6/'external_execution_inner_manifest.json',M6/'data/external_inner.npz',M6/'data/external_support_inner.npz',
        *[M6/f'inner_execution_{arm}_manifest.json' for arm in ARMS]]

def specification():
    return dict(status='FROZEN_BEFORE_NEW_HUMAN_STATISTICS_AND_SAVED_MCL6_DIAGNOSIS',
        primary='human-calibrated path-speed consistency; operational velocity proxy, not established biological or external-response validity',
        native_units='Source-world horizontal XZ increments,10Hz; L not certified metres. No smoothing/clipping/interpolation added.',
        signals={'instantaneous':'s_t=norm(d_t)/.1','chord':'c3_t=norm(d_t+d_(t-1)+d_(t-2))/.3, historical unchanged',
            'path':'p3_t=(norm(d_t)+norm(d_(t-1))+norm(d_(t-2)))/.3',
            'gap':'g3_t=p3_t-c3_t>=0 by triangle inequality; absolute additive gap primary',
            'fraction':'(p3-c3)/p3 if p3>0, zero at exact rest; bounded descriptive only',
            'window':'G_t=max(g3_(t-2),g3_(t-1),g3_t); requires five real increments. Window context is mean of its three c3 values.'},
        thresholds={'source':'Every valid continuous CE1 Fit22 source segment, no cross-segment windows and no repeated macro/goal views.',
            'roles':'Fit separate inner_train and outer_train reference for every fold before MCL7 candidates. Inner heldout=inner_validation; outer heldout=outer_test. No validation data fits its own reference.',
            'bins':'Two equal-person weighted1/3,2/3 quantiles of training point c3, including exact rest. searchsorted(side=right); duplicate boundaries retain explicit empty bins.',
            'weights':'Within each selected bin every contributing training person has equal total mass; each valid source point/window within person equal. Left-inverse empirical weighted CDF.',
            'gap_quantiles':[.95,.99],
            'primary':'Per-bin Q95 of terminal3-window G_t. Choose bin from requested original interval centre, independent of generated outcome.',
            'sensitivity':['Per-bin pointwise g3 Q95 applied to all3 terminal windows','Per-bin terminal3-window G_t Q99'],
            'support':'Report samples/person count and per-person samples in every bin. Conditional estimate requires >=8 contributing train people and >=100total samples; otherwise use predeclared pooled train-person quantile with explicit SPARSE_BIN_POOLED_FALLBACK. No failures dropped.',
            'interpretation':'Q95/Q99 are empirical reference descriptions, never physical boundaries, conformal guarantees or perceptual authenticity certificates.'},
        success='Original terminal3 chord success AND p3_t<=original_upper+train_window_gap_Q95 for each of final3 ticks. Original open/closed chord limits, deadline24, spatial radius, target switches and all24gates unchanged.',
        human_coverage='Heldout continuous-window G coverage and pointwise/window sensitivities at unchanged train boundaries/thresholds. Reference context uses observed human c3 only for descriptive offline comparison, not an inferred command. No threshold adaptation after coverage.',
        robust_diagnostics='Unconditional and1D speed-state equal-person quantiles of s,p3,c3,g3,fraction,acceleration,jerk; qualified turn angle,120degree reversal,oscillation>=2 reversals/5ticks; no high-dimensional conditional quantile model.',
        directions='Reuse MCL2 reversal angle>=120deg and both adjacent step speeds>=.5train positive-speed median; qualified curvature=angle/mean adjacent step length. Report qualification fraction; no zero-speed direction or universal1/3power law.',
        persistence='Continuous-segment observed LOW=c3<=.05; maximal runs with explicit left/right censoring, durations at3/6/12/24ticks. Six-tick c3 and path changes with inherited.025 deadband. Speed ACF lags1/3/6/12 never crosses a segment. Observational transitions are not instruction response latency.',
        historical_diagnosis='Saved MCL6 inner MACRO/EXTERNAL for allfive arms; matching DENSE/POSITION original inner and frozen EVENT/DENSE/POSITION external inner. Allmembers/allseeds; original and external separate, support and stress retained. No new outer candidate/statistics selection.',
        human_caches='Lossless native float64 human6[34058,6,2],human24[31703,24,2],history20 and exact original person/recording/segment/anchor/fold/query IDs. One row per original block/macro, no4mode duplication. load_human(fold,role,horizon) filters participant roles and adds person-equal row weights.',
        accounting={'own_all_workers_cpu_cap':300,'shared_preparation_cpu_cap':1000,'worker_wall_cap':600,'RSS_cap':4*2**30,'GPU':0,'resource_bucket':BUCKET},
        limitations=['Fit22 and historical evaluations are exposed development evidence, not untouched confirmation.',
            'Native10Hz statistics omit within-sample head motion; no rotation/VR perceptual or cybersickness inference.',
            'Narrow chord interval is never interpreted as rigid instantaneous speed limit.',
            'Lower jerk alone is not human authenticity; natural reversals and abrupt transitions remain in reference.',
            'External requests have no matched human counterfactual; no invented response trajectory/NLL/ES.'])

def prior_resources():
    own=[];shared=[]
    for p in OUT.rglob('*.json'):
        if any(x in p.parts for x in ['REVIEW_HANDOFF','review_extracted_verification']):continue
        z=read(p);r=z.get('resources',{}) if isinstance(z,dict) else {}
        if z.get('resource_bucket')!=BUCKET or 'cpu_seconds' not in r:continue
        assert z.get('status')!='RUNNING',('Concurrent preparation worker',p)
        row=dict(path=p.relative_to(OUT).as_posix(),binding=binding(p),cpu_seconds=r['cpu_seconds'])
        shared.append(row)
        if p.is_relative_to(OUT/DIR):own.append(row)
    return own,shared

def resource():
    budget=read(OUT/'resource_budget.json');assert budget['stage_caps_cpu_seconds'][BUCKET]==1000
    own,shared=prior_resources();cap=min(300-sum(x['cpu_seconds'] for x in own),1000-sum(x['cpu_seconds'] for x in shared));assert cap>0
    r=Resource(cpu=cap,wall=600,rss=4*2**30,gpu=0);r.cpu=IMPORT_CPU;r.start=IMPORT_WALL
    return r,dict(own=own,shared=shared)

def freeze():
    r,prior=resource();plan=specification();plan.update(at=now(),implementation=binding(Path(__file__)),common=binding(CODE/'m7common.py'),resource_budget=binding(OUT/'resource_budget.json'),
        input_bindings={p.relative_to(ROOT).as_posix():binding(p) for p in inputs()},literature=[
            dict(title='On the analysis of movement smoothness',authors='Balasubramanian et al.',publication='J Neuroeng Rehabil12:112(2015)',doi='10.1186/s12984-015-0090-9',url='https://pmc.ncbi.nlm.nih.gov/articles/PMC4674971/',implementation='https://github.com/siva82kb/SPARC',access='Primary full text verified; no external implementation executed.',role='Task/amplitude/duration/noise affect smoothness interpretation; no short10Hz SPARC gate introduced.'),
            dict(title='Velocity and curvature in human locomotion along complex curved paths: a comparison with hand movements',authors='Hicheur et al.',publication='Exp Brain Res162(2):145–154(2005)',doi='10.1007/s00221-004-2122-8',url='https://pubmed.ncbi.nlm.nih.gov/15586276/',access='Bibliography/abstract checked by literature agent; this worker browser returned no abstract; full text not claimed.',role='Motivates descriptive curvature-speed context, not a prescribed universal power law.')])
    save(PLAN,plan);save(f'{DIR}/freeze_receipt.json',dict(status='COMPLETE',at=now(),plan=binding(OUT/PLAN),resources=r.check(),prior=prior,resource_bucket=BUCKET,new_model_calls=0,new_motion_samples=0,optimizer_updates=0))
    print('HUMAN_REFERENCE_PLAN_FROZEN',flush=True)

def check_plan():
    plan=read(OUT/PLAN);assert plan['implementation']==binding(Path(__file__)) and plan['common']==binding(CODE/'m7common.py')
    assert plan['resource_budget']==binding(OUT/'resource_budget.json')
    for p,bb in plan['input_bindings'].items():source(ROOT/p,bb)
    return plan

def weighted_quantile(values,people,probs=PROBS):
    x=np.asarray(values,float).reshape(-1);p=np.asarray(people).reshape(-1);assert x.shape==p.shape and np.isfinite(x).all()
    if not len(x):return [None for _ in probs]
    unique,inv,count=np.unique(p,return_inverse=True,return_counts=True);w=1./(len(unique)*count[inv]);order=np.argsort(x,kind='stable')
    cdf=np.cumsum(w[order]);idx=np.searchsorted(cdf,np.asarray(probs)*cdf[-1],side='left');idx=np.minimum(idx,len(x)-1)
    return x[order[idx]].tolist()

def equal_person_mean(x,person):
    x=np.asarray(x,float);p=np.asarray(person);out={str(k):float(x[p==k].mean()) for k in np.unique(p)}
    return dict(mean=float(np.mean(list(out.values()))) if out else None,people=len(out),per_person=out,samples=int(len(x)))

def distribution(x,person):
    x=np.asarray(x,float);p=np.asarray(person);finite=np.isfinite(x)
    out=equal_person_mean(x[finite],p[finite]);out.update(probabilities=PROBS.tolist(),quantiles=weighted_quantile(x[finite],p[finite]),defined_samples=int(finite.sum()),all_samples=int(len(x)))
    return out

def signal(history,y):
    y=np.asarray(y,np.float64);h=np.broadcast_to(np.asarray(history,np.float64),y.shape[:-2]+(20,2))
    d=np.concatenate([h[...,-2:,:],y],axis=-2);n=np.linalg.norm(d,axis=-1)
    instant=n[...,2:]/DT;c=np.linalg.norm(d[...,2:,:]+d[...,1:-1,:]+d[...,:-2,:],axis=-1)/.3
    p=(n[...,2:]+n[...,1:-1]+n[...,:-2])/.3;g=p-c
    assert np.min(g)>=-1e-12 and np.isfinite(y).all();g=np.maximum(g,0.)
    prev=d[...,1:-1,:];angle=np.arctan2(np.abs(y[...,0]*prev[...,1]-y[...,1]*prev[...,0]),(y*prev).sum(-1))
    valid=(n[...,2:]>0)&(n[...,1:-1]>0);angle=np.where(valid,angle,np.nan)
    return dict(instantaneous_speed=instant,chord_speed=c,path_speed=p,gap=g,
        cancellation_fraction=np.divide(g,p,out=np.zeros_like(g),where=p>0),
        acceleration=np.linalg.norm(d[...,2:,:]-d[...,1:-1,:],axis=-1)/.01,
        jerk=np.linalg.norm(d[...,2:,:]-2*d[...,1:-1,:]+d[...,:-2,:],axis=-1)/.001,
        turn_angle=angle,minimum_adjacent_speed=np.minimum(n[...,2:],n[...,1:-1])/DT,
        adjacent_mean_length=(n[...,2:]+n[...,1:-1])/2)

def segments():
    meta=read(source(CE1/'source_segment_manifest.json'))['segments'];cache=arrays(source(CE1/'evidence/source_motion_cache.npz'),['increments','offsets'])
    assert len(cache['offsets'])==len(meta)+1
    return [dict(person=x['person'],recording=x['recording'],segment=x['segment'],fold=x['fold'],
        d=cache['increments'][int(cache['offsets'][i]):int(cache['offsets'][i+1])].astype(np.float64)) for i,x in enumerate(meta)]

def continuous_rows(ss):
    parts=defaultdict(list);wins=defaultdict(list)
    for row in ss:
        d=row['d']
        if len(d)<3:continue
        h=np.zeros((20,2));h[-2:]=d[:2];v=signal(h,d[2:]);n=len(v['gap'])
        for k,x in v.items():parts[k].append(x)
        for k in ['person','segment']:parts[k].append(np.repeat(row[k],n))
        if n>=3:
            windows=np.lib.stride_tricks.sliding_window_view(v['gap'],3)
            wins['gap_max'].append(windows.max(-1));wins['chord_context'].append(np.lib.stride_tricks.sliding_window_view(v['chord_speed'],3).mean(-1))
            wins['pointwise_gap_max'].append(windows.max(-1))
            for k in ['person','segment']:wins[k].append(np.repeat(row[k],n-2))
    return {k:np.concatenate(v) for k,v in parts.items()},{k:np.concatenate(v) for k,v in wins.items()}

def quantile_cell(x,p):
    counts={str(k):int((p==k).sum()) for k in np.unique(p)}
    return dict(samples=int(len(x)),people=len(counts),samples_per_person=counts,q95=weighted_quantile(x,p,[.95])[0],q99=weighted_quantile(x,p,[.99])[0])

def fit_thresholds(points,windows,people):
    ip=np.isin(points['person'],people);iw=np.isin(windows['person'],people)
    edges=weighted_quantile(points['chord_speed'][ip],points['person'][ip],[1/3,2/3]);edge=np.array(edges)
    pb=np.searchsorted(edge,points['chord_speed'],side='right');wb=np.searchsorted(edge,windows['chord_context'],side='right')
    pooled_p=quantile_cell(points['gap'][ip],points['person'][ip]);pooled_w=quantile_cell(windows['gap_max'][iw],windows['person'][iw])
    cells={}
    for b in range(3):
        pp=ip&(pb==b);ww=iw&(wb==b);pc=quantile_cell(points['gap'][pp],points['person'][pp]);wc=quantile_cell(windows['gap_max'][ww],windows['person'][ww])
        supported=pc['people']>=8 and wc['people']>=8 and pc['samples']>=100 and wc['samples']>=100
        usedp=pc if supported else pooled_p;usedw=wc if supported else pooled_w
        cells[str(b)]=dict(pointwise=pc,terminal3_window=wc,status='SUPPORTED_COARSE_BIN' if supported else 'SPARSE_BIN_POOLED_FALLBACK',
            gap_point_q95=usedp['q95'],gap_window_q95=usedw['q95'],gap_window_q99=usedw['q99'])
    speed=points['instantaneous_speed'][ip];p=points['person'][ip];positive=speed>0
    median=weighted_quantile(speed[positive],p[positive],[.5])[0]
    return dict(training_people=sorted(people),chord_tertile_edges=edges,cells=cells,pooled_point=pooled_p,pooled_window=pooled_w,
        reversal_speed_floor=.5*median,positive_instantaneous_speed_median=median,
        acceleration_q99=weighted_quantile(points['acceleration'][ip],p,[.99])[0],jerk_q99=weighted_quantile(points['jerk'][ip],p,[.99])[0])

def threshold_values(reference,requested_center,key='gap_window_q95'):
    bins=np.searchsorted(reference['chord_tertile_edges'],np.asarray(requested_center),side='right')
    values=np.array([reference['cells'][str(b)][key] for b in range(3)])
    return values[bins],bins

def coverage(points,windows,people,reference):
    ip=np.isin(points['person'],people);iw=np.isin(windows['person'],people);out={}
    for name,key in [('window_Q95','gap_window_q95'),('pointwise_Q95_all3','gap_point_q95'),('window_Q99','gap_window_q99')]:
        threshold,bins=threshold_values(reference,windows['chord_context'][iw],key);x=windows['gap_max'][iw]<=threshold;p=windows['person'][iw]
        out[name]={'all':equal_person_mean(x,p),'bins':{str(b):equal_person_mean(x[bins==b],p[bins==b]) for b in range(3)}}
    out['pointwise_Q95']=equal_person_mean(points['gap'][ip]<=threshold_values(reference,points['chord_speed'][ip],'gap_point_q95')[0],points['person'][ip])
    out['interpretation']='Heldout observed motion coverage, not human response-to-command success or distribution-free guarantee.'
    return out

def human_dynamics(points,ss,people,reference):
    ix=np.isin(points['person'],people);p=points['person'][ix];out={k:distribution(points[k][ix],p) for k in ['instantaneous_speed','chord_speed','path_speed','gap','cancellation_fraction','acceleration','jerk']}
    valid=np.isfinite(points['turn_angle'][ix])&(points['minimum_adjacent_speed'][ix]>=reference['reversal_speed_floor'])
    angle=points['turn_angle'][ix];rev=valid&(angle>=2*np.pi/3)
    out['direction_qualified_fraction']=equal_person_mean(valid,p);out['large_reversal_per_tick']=equal_person_mean(rev,p)
    out['qualified_turn_angle']=distribution(angle[valid],p[valid])
    out['qualified_curvature']=distribution(angle[valid]/points['adjacent_mean_length'][ix][valid],p[valid])
    transitions=defaultdict(list);lowruns=[];acf=defaultdict(lambda:defaultdict(list))
    for row in ss:
        if row['person'] not in people or len(row['d'])<3:continue
        h=np.zeros((20,2));h[-2:]=row['d'][:2];v=signal(h,row['d'][2:]);c=v['chord_speed'];path=v['path_speed'];n=len(c);low=c<=.05
        starts=np.flatnonzero(low&~np.r_[False,low[:-1]]);ends=np.flatnonzero(low&~np.r_[low[1:],False])+1
        for l,r in zip(starts,ends):lowruns.append(dict(person=row['person'],segment=row['segment'],ticks=int(r-l),left_censored=bool(l==0),right_censored=bool(r==n)))
        if n>6:
            transitions['chord_delta6'].append(c[6:]-c[:-6]);transitions['path_delta6'].append(path[6:]-path[:-6]);transitions['person'].append(np.repeat(row['person'],n-6))
        for lag in [1,3,6,12]:
            if n>lag:acf[row['person']][lag].append(np.stack([path[:-lag],path[lag:]],-1))
    if transitions:
        tp=np.concatenate(transitions['person']);out['six_tick_observed_transition']={k:distribution(np.concatenate(transitions[k]),tp) for k in ['chord_delta6','path_delta6']}
        delta=np.concatenate(transitions['chord_delta6']);out['six_tick_observed_transition']['state_fraction']={name:equal_person_mean(mask,tp) for name,mask in [('decrease',delta<-.025),('maintain',abs(delta)<=.025),('increase',delta>.025)]}
    byperson={}
    for person,lagrows in acf.items():
        byperson[person]={}
        for lag,parts in lagrows.items():
            a,b=np.concatenate(parts).T;den=np.std(a)*np.std(b)
            byperson[person][str(lag)]=None if den==0 else float(np.mean((a-a.mean())*(b-b.mean()))/den)
    out['path_speed_ACF_per_person']=byperson
    out['observational_LOW_runs']=dict(total=len(lowruns),complete=sum(not(r['left_censored']or r['right_censored']) for r in lowruns),
        censored=sum(r['left_censored']or r['right_censored'] for r in lowruns),
        survival={str(t):{'all_runs':equal_person_mean(np.array([r['ticks']>=t for r in lowruns]),np.array([r['person'] for r in lowruns])),
            'complete_runs':equal_person_mean(np.array([r['ticks']>=t for r in lowruns if not(r['left_censored']or r['right_censored'])]),np.array([r['person'] for r in lowruns if not(r['left_censored']or r['right_censored'])]))} for t in [3,6,12,24]},
        note='Observed LOW runs, censoring retained; not measured waiting instructions or command reaction time.')
    return out

def build_caches():
    local=arrays(source(CE1/'local_block_manifest.npz'));macro=arrays(source(CE1/'macro_episode_manifest.npz'))
    assert local['human'].shape==(34058,6,2) and local['history'].shape==(34058,20,2)
    fields=['person','recording','segment','segment_index','anchor_index','query_id','fold','history','human','original_block_id']
    c6={k:local[k] for k in fields};c6['original_row']=np.arange(34058)
    links=macro['original_block_rows'];assert links.shape==(31703,4)
    assert np.array_equal(local['anchor_index'][links],macro['anchor_index'][:,None]+np.arange(4)*6)
    assert np.array_equal(local['person'][links],np.repeat(macro['person'][:,None],4,1))
    c24={k:macro[k] for k in ['person','recording','segment_index','anchor_index','query_id','fold']}
    c24.update(segment=local['segment'][links[:,0]],history=local['history'][links[:,0]],human=local['human'][links].reshape(31703,24,2),original_block_rows=links,original_row=np.arange(31703))
    outputs={}
    for horizon,c in [(6,c6),(24,c24)]:
        assert c['history'].dtype==c['human'].dtype==np.float64 and np.isfinite(c['human']).all()
        name=f'{DIR}/human{horizon}.npz';npz(name,**c);outputs[name]=binding(OUT/name)
    return outputs

def load_human(fold,role='inner_train',horizon=6):
    """Read-only identity API. Filter first, return person-equal row weights."""
    assert int(fold) in range(4) and role in ['inner_train','inner_validation','outer_train','outer_test'] and horizon in [6,24]
    manifest=read(OUT/MANIFEST);assert manifest['status']=='COMPLETE'
    path=f'{DIR}/human{horizon}.npz';source(OUT/path,manifest['outputs'][path]);allrows=arrays(OUT/path)
    people=manifest['splits'][int(fold)][role];ix=np.flatnonzero(np.isin(allrows['person'],people))
    result={k:v[ix] for k,v in allrows.items()};names,inv,count=np.unique(result['person'],return_inverse=True,return_counts=True)
    result['sample_weight']=1./(len(names)*count[inv]);result['execution_fold']=np.full(len(ix),int(fold),int)
    assert set(names)==set(people) and np.isclose(result['sample_weight'].sum(),1)
    return result

def execute(stage,fn):
    check_plan();r,prior=resource();name=f'{DIR}/{stage}_receipt.json';assert not(OUT/name).exists()
    receipt=dict(status='RUNNING',at=now(),plan=binding(OUT/PLAN),implementation=binding(Path(__file__)),resource_bucket=BUCKET,prior_resources=prior,
        resources=r.snapshot(),new_model_calls=0,new_motion_samples=0,optimizer_updates=0);save(name,receipt);error=None
    try:
        receipt.update(fn(r));r.check();assert 'torch' not in sys.modules
        for p,bb in INPUTS.items():assert binding(ROOT/p)==bb,('Input changed',p)
        receipt['status']='COMPLETE'
    except BaseException as exc:error=exc;receipt.update(status='FAILED_STOPPED',error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False)
    receipt.update(resources=r.snapshot(),source_bindings=INPUTS,measurement='Process CPU including imports. Prior shell editing/inspection and final serialization outside timers UNKNOWN, not zero.')
    save(name,receipt,exclusive=False);print(json.dumps(dict(stage=stage,status=receipt['status'],resources=receipt['resources'])),flush=True)
    if error:raise error

def build(r):
    ss=segments();points,windows=continuous_rows(ss);parts=read(source(M2/'dataset_splits.json'))['Fit22'];ce=read(source(CE1/'train_test_fold_manifest.json'))['folds']
    for i in range(4):
        for role in ['inner_train','inner_validation','outer_train','outer_test']:assert set(parts[i][role])==set(ce[i][role])
    refs={};heldout={};human={}
    # All training references are computed and frozen before any validation or
    # saved candidate metric. Outer_train/inner_train never borrow across roles.
    for group,train in [('inner','inner_train'),('outer','outer_train')]:
        refs[group]={}
        for fold in range(4):refs[group][str(fold)]=fit_thresholds(points,windows,parts[fold][train]);r.check()
    save(THRESHOLDS,dict(status='FROZEN_TRAIN_ONLY_BEFORE_HELDOUT_AND_SAVED_CANDIDATES',plan=binding(OUT/PLAN),references=refs,
        sources={p:bb for p,bb in INPUTS.items()},no_candidate_outcomes_used=True))
    for group,role in [('inner','inner_validation'),('outer','outer_test')]:
        heldout[group]={};human[group]={}
        for fold in range(4):
            ref=refs[group][str(fold)];people=parts[fold][role];assert not set(people)&set(ref['training_people'])
            heldout[group][str(fold)]=coverage(points,windows,people,ref)
            human[group][str(fold)]=human_dynamics(points,ss,people,ref);r.check()
    save(f'{DIR}/heldout_coverage.json',dict(status='COMPLETE_FIXED_THRESHOLDS',thresholds=binding(OUT/THRESHOLDS),coverage=heldout,no_threshold_revision=True))
    save(f'{DIR}/human_dynamics.json',dict(status='COMPLETE_OBSERVATIONAL_REFERENCE',thresholds=binding(OUT/THRESHOLDS),statistics=human))
    outputs=build_caches();outputs[THRESHOLDS]=binding(OUT/THRESHOLDS)
    for name in ['heldout_coverage.json','human_dynamics.json']:outputs[f'{DIR}/{name}']=binding(OUT/DIR/name)
    save(MANIFEST,dict(status='COMPLETE',at=now(),plan=binding(OUT/PLAN),outputs=outputs,splits=parts,source_bindings=INPUTS,
        source_segments=len(ss),continuous_point_samples=len(points['person']),continuous_terminal3_windows=len(windows['person']),
        no_training_or_generation=True,cache_API='load_human(fold, role=inner_train, horizon=6|24)',
        future_role='Human future is recorded supervised reference only; never a generated-history counterfactual or model execution input.'))
    return dict(manifest=binding(OUT/MANIFEST),thresholds=binding(OUT/THRESHOLDS),outputs=outputs)

def path_values(history,y,lo,hi,reference,lower_open=False,upper_open=False):
    v=signal(history[:,None],y);c=v['chord_speed'];p=v['path_speed'];lo=np.asarray(lo);hi=np.asarray(hi)
    if lo.ndim==1:lo=lo[:,None];hi=hi[:,None]
    low=lo[:,None,:];high=hi[:,None,:];lop=np.asarray(lower_open);hip=np.asarray(upper_open)
    if lop.ndim==1:lop=lop[:,None,None]
    if hip.ndim==1:hip=hip[:,None,None]
    hit=np.where(lop,c>low,c>=low)&np.where(hip,c<high,c<=high)
    terminal=hit[...,-3:].all(-1);center=(lo[:,-1]+hi[:,-1])/2
    result={'historical_terminal3_chord':terminal.astype(float)}
    for name,key in [('path_consistency_Q95','gap_window_q95'),('point_Q95_sensitivity','gap_point_q95'),('window_Q99_sensitivity','gap_window_q99')]:
        threshold,bins=threshold_values(reference,center,key);good=(p[...,-3:]<=high[...,-3:]+threshold[:,None,None]).all(-1)
        result[name]=(terminal&good).astype(float)
    for k in ['instantaneous_speed','chord_speed','path_speed','gap','cancellation_fraction','acceleration','jerk']:
        result[k+'_mean']=v[k].mean(-1);result[k+'_p95']=np.quantile(v[k],.95,axis=-1);result[k+'_max']=v[k].max(-1)
    valid=np.isfinite(v['turn_angle'])&(v['minimum_adjacent_speed']>=reference['reversal_speed_floor']);rev=valid&(v['turn_angle']>=2*np.pi/3)
    result['qualified_turn_fraction']=valid.mean(-1);result['large_reversal_rate_per_second']=rev.mean(-1)/DT
    osc=np.zeros_like(rev)
    for t in range(rev.shape[-1]):osc[...,t]=rev[...,max(0,t-4):t+1].sum(-1)>=2
    result['oscillation_fraction']=osc.mean(-1)
    result['terminal_gap_max']=v['gap'][...,-3:].max(-1)
    return result

def diagnose(r):
    man=read(source(OUT/MANIFEST));assert man['status']=='COMPLETE';refs=read(source(OUT/THRESHOLDS))['references']['inner']
    original=arrays(source(L3/'cohorts/MACRO.npz'));external=arrays(source(M6/'data/external_inner.npz'));support=arrays(source(M6/'data/external_support_inner.npz'),['witness_supported','query_id'])
    assert np.array_equal(external['query_id'],support['query_id']);radius=read(source(M4/'reference_manifest.json'))['folds']
    records=[]
    for arm in ARMS:
        z=read(source(M6/f'inner_execution_{arm}_manifest.json'));assert z['status']=='COMPLETE'
        for rec in z['records']:
            if rec['scope'] in ['MACRO','EXTERNAL']:records.append((arm,M6,rec))
    for label,base,file in [('DENSE',M4,'training_DENSE_manifest.json'),('POSITION',M5,'calibration_POSITION_manifest.json')]:
        z=read(source(base/file))
        for fold in range(4):
            for seed in SEEDS:
                rec=dict(z['models'][f'{label}_fold{fold}_seed{seed}']['validation']['MACRO']);rec.update(scope='MACRO',fold=fold,training_seed=seed)
                records.append((label,base,rec))
    z=read(source(M6/'external_execution_inner_manifest.json'));assert z['status']=='COMPLETE'
    for rec in z['records']:
        rr=dict(rec,scope='EXTERNAL');label='EVENT_IID' if rec['variant']=='EVENT_IID' else rec['engine_variant'];records.append((label,M6,rr))
    rows=[];sources=[]
    for label,base,rec in records:
        p=source(base/rec['path'],rec['binding']);z=arrays(p,['indices','query_id','history','person','increments'])
        ids=z['indices'];fold=int(rec['fold']);scope=rec['scope'];c=original if scope=='MACRO' else external
        assert np.array_equal(c['person'][ids],z['person']) and np.array_equal(c['query_id'][ids],z['query_id'])
        if scope=='MACRO':
            lo=c['lower'][ids];hi=c['upper'][ids];lop=c['lower_open'][ids];hip=c['upper_open'][ids];target=c['macro_target'][ids];rad=float(radius[str(fold)]['radii']['macro']);sup=np.ones(len(ids),bool)
        else:
            stage=(np.arange(24)[None]>=c['switch_tick'][ids,None]).astype(int)
            lo=c['request_lower'][ids[:,None],stage];hi=c['request_upper'][ids[:,None],stage];lop=False;hip=False
            target=c['target_final'][ids];rad=c['radius'][ids,None];sup=support['witness_supported'][ids]
        values=path_values(z['history'],z['increments'],lo,hi,refs[str(fold)],lop,hip)
        spatial=np.linalg.norm(z['increments'].sum(-2)-target[:,None],axis=-1)<=rad
        values['spatial_success']=spatial.astype(float);values['human_calibrated_joint']=(spatial&(values['path_consistency_Q95']>0)).astype(float)
        for i,person in enumerate(z['person']):
            for member in range(z['increments'].shape[1]):rows.append(dict(arm=label,scope=scope,fold=fold,seed=rec.get('training_seed'),person=str(person),query_id=str(z['query_id'][i]),member=member,supported=bool(sup[i]),metrics={k:float(v[i,member]) for k,v in values.items()}))
        sources.append(dict(path=p.relative_to(ROOT).as_posix(),binding=binding(p),scope=scope,arm=label,fold=fold,seed=rec.get('training_seed'),queries=len(ids),members=z['increments'].shape[1]));r.check()
    summary={}
    for scope in ['MACRO','EXTERNAL']:
        summary[scope]={}
        for group in ['all','supported','stress'] if scope=='EXTERNAL' else ['all']:
            summary[scope][group]={}
            for arm in sorted({x['arm'] for x in rows}):
                selected=[x for x in rows if x['scope']==scope and x['arm']==arm and (group=='all' or x['supported']==(group=='supported'))]
                if not selected:summary[scope][group][arm]=dict(people=0,metrics={});continue
                byfit=defaultdict(list)
                for row in selected:byfit[(row['person'],row['fold'],row['seed'])].append(row)
                out={}
                for key in selected[0]['metrics']:
                    people=defaultdict(list)
                    for (person,fold,seed),rr in byfit.items():people[person].append(np.mean([x['metrics'][key] for x in rr]))
                    vals={person:float(np.mean(x)) for person,x in people.items()}
                    out[key]=dict(mean=float(np.mean(list(vals.values()))),per_person=vals,people=len(vals))
                summary[scope][group][arm]=dict(paths=len(selected),people=len({x['person'] for x in selected}),metrics=out)
    save(f'{DIR}/saved_MCL6_inner_per_path.json',dict(rows=rows,thresholds=binding(OUT/THRESHOLDS),statistical_unit='Persons; members/query/fold/seed are nested repeated evidence, not new independent people.'))
    save(f'{DIR}/saved_MCL6_inner_summary.json',dict(status='COMPLETE_SAVED_ONLY_DIAGNOSTIC',summary=summary,records=sources,
        plan=binding(OUT/PLAN),thresholds=binding(OUT/THRESHOLDS),old24gates_changed=False,no_new_samples=True,
        interpretation='Human-calibrated path-speed consistency is an operational proxy only. Native instant/turn/acceleration/jerk and original fidelity gates remain necessary. External responses not validated against counterfactual humans.'))
    return dict(paths=len(rows),records=len(records),outputs={name:binding(OUT/DIR/name) for name in ['saved_MCL6_inner_per_path.json','saved_MCL6_inner_summary.json']})

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--freeze',action='store_true');g.add_argument('--build',action='store_true');g.add_argument('--diagnose',action='store_true');a=p.parse_args()
    if a.freeze:freeze()
    elif a.build:execute('build',build)
    elif a.diagnose:execute('diagnosis',diagnose)
    else:print(json.dumps(specification(),ensure_ascii=False))
