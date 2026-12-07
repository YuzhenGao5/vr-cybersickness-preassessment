"""CE1 frozen four-block joint execution. No candidate trajectories or corrections."""
from ccommon import *
import torch,shutil
model=module('CE1_joint_adapter',CODE/'model.py')
oldgen=module('CE1_GO1_actual',ROOT/'scripts/hvmf_stage2_go1/generate.py')

def subgoal_uniform(seed,queries,members,k):
    return np.array([np.random.Generator(np.random.PCG64(keyseed(f'HVMF-CE1/subgoal/{seed}/{q}/member/{m}/block{k}'))).random(2) for q in queries for m in range(members)])

def support(fold,joint,v,g):
    manifest=read(OUT/'continuous_goal_support.json');rows=manifest['rows'];out=np.zeros(len(v),bool);outside=np.zeros(len(v),bool)
    for i,a in enumerate(joint):
        cuts=next(r['initial_speed_cuts'] for r in manifest['bins'] if r['fold']==fold and r['class']==int(a));b=np.digitize(v[i],cuts)
        r=next((r for r in rows if r['fold']==fold and r['class']==int(a) and r['scope']==f'initial_speed_bin{b}'),None)
        out[i]=bool(r and r.get('supported',False));q=[] if r is None else r.get('target_quantiles',[]);outside[i]=bool(q and np.isfinite(g[i]) and (g[i]<q[0] or g[i]>q[-1]))
    return out,outside

@torch.inference_mode()
def run(net,gt,lb,lc,heads,scale,c,ids,seed,members,arm,params,fold,hm):
    n=len(ids);N=n*members;queries=c['query_id'][ids].tolist();initial=c['history'][ids];prefix=np.repeat(initial,members,0).copy();repeat=lambda k:np.repeat(c[k][ids],members);lo=repeat('lower');hi=repeat('upper');lop=repeat('lower_open');hip=repeat('upper_open');rng=oldgen.tapes(seed,queries,members)
    tickkeys=['increments','raw','GT_raw','adapter_features','uniform','normal','component','chord_speed'];blockkeys=['features','probabilities','categorical_uniform','requested_class','executed_class','realized_class','invalid_human_request','weak_request','decision_seconds','target_center','requested_target','human_condition_legal','human_target_legal','empty_endpoint_fallback','used_continuous_adapter','head_features','head_raw','subgoal_uniform','subgoal_component','center_lower','center_upper','center_lower_open','center_upper_open','continuous_training_supported','target_outside_training_range','block_initial_speed','human_training_supported','human_target_outside_training_range']
    values={k:[] for k in tickkeys};blocks={k:[] for k in blockkeys};digests=[];records=read(GO1/'condition_support.json')['original_GT_support'];available=np.array([next(r['available'] for r in records if int(r['fold'])==fold and r['class']==a) for a in range(12)]);weak=np.array([next(r['weak'] for r in records if int(r['fold'])==fold and r['class']==a) for a in range(12)])
    for k in range(4):
        start=time.perf_counter();x=go.features(prefix,lo,hi,24-6*k,lop,hip);p=oldgen.maskprob(go.probabilities(params,x,'C'),x[:,0],fold);u=oldgen.category(seed,queries,members,k);selected=(u[:,None]>p.cumsum(1)).sum(1);assert (selected<12).all();v=model.causal_speed(prefix);request=selected.copy();g=np.full(N,np.nan);requestedg=g.copy();invalid=np.zeros(N,bool);humancl=np.ones(N,bool);humang=np.ones(N,bool)
        if arm=='E':
            request=np.repeat(c['human_condition'][ids,k],members);requestedg=np.repeat(c['local_goal'][ids,k],members);humancl=np.array([a in t1.CLASSES[int(s)] and available[a] for a,s in zip(request,x[:,0])]);humang=center_legal(v,request,requestedg);invalid=~(humancl&humang);selected[~invalid]=request[~invalid];g[~invalid]=requestedg[~invalid]
        lower,upper,loweropen,upperopen,legal=center_bounds(v,selected);empty=(~legal)&(arm!='B');use=(legal&(arm!='B'));hx=np.column_stack([x,np.eye(12)[selected]]).astype(np.float32);hr=np.full((N,3,3),np.nan);su=subgoal_uniform(seed,queries,members,k);sc=np.full(N,-1,int)
        headmask=use&((invalid) if arm=='E' else True)
        if headmask.any():
            head=heads['A' if arm=='C' else 'B'];raw=head(torch.as_tensor(hx[headmask],dtype=torch.float32,device=next(head.parameters()).device));hr[headmask]=raw.cpu().numpy();sample,details=hm.sample_numpy(hr[headmask],v[headmask],selected[headmask],float(head.target_scale),su[headmask,0],su[headmask,1]);g[headmask]=sample;sc[headmask]=details['component']
        assert center_legal(v[use],selected[use],g[use]).all();supported,outside=support(fold,selected,v,g);human_supported,human_outside=support(fold,request,v,requestedg) if arm=='E' else (np.zeros(N,bool),np.zeros(N,bool));dt=time.perf_counter()-start;begin=prefix.shape[1];bh=prefix[:,-20:].copy()
        for phase in range(6):
            hist=prefix[:,-20:];digests.append(hashlib.sha256(np.ascontiguousarray(hist).tobytes()).hexdigest());h,base=model.encode_gt(net,gt,scale,hist,selected,phase);feat=model.features(h,selected,phase,model.causal_speed(hist),np.where(use,g,0));raw=lb(feat,base)
            if use.any():raw[use]=lc(feat[use],base[use])
            charge('joint_rows' if members==8 else 'external_rows',N);draws=[(r.random(),r.standard_normal(2)) for r in rng];un=np.array([d[0] for d in draws]);normal=np.array([d[1] for d in draws]);y,comp=bf.original_model.sample_numpy(raw,un,normal);y*=scale
            if not torch.isfinite(raw).all() or not np.isfinite(y).all():
                npz('joint_failure_payload.npz',prefix=prefix,raw=raw.cpu().numpy(),increments=y,requested=request,executed=selected,target=g,uniform=un,normal=normal);save('joint_generation_failure.json',{'arm':arm,'fold':fold,'seed':seed,'indices':ids,'block':k,'phase':phase,'random_states':[r.bit_generator.state for r in rng],'no_retry':True});raise FloatingPointError('Saved actual failure; no retry')
            prefix=np.concatenate([prefix,y[:,None]],1)
            for key,val in [('increments',y),('raw',raw.cpu().numpy()),('GT_raw',base.cpu().numpy()),('adapter_features',feat.cpu().numpy()),('uniform',un),('normal',normal),('component',comp),('chord_speed',model.causal_speed(prefix))]:values[key].append(val)
        real=legacy.goal(bh,prefix[:,begin:])[:,0]*3+bf.labels(bh,prefix[:,begin:])[0]
        blockvals=[x,p,u,request,selected,real,invalid,weak[selected],np.full(N,dt/N),g,requestedg,humancl,humang,empty,use,hx,hr,su,sc,lower,upper,loweropen,upperopen,supported,outside,v,human_supported,human_outside]
        for key,val in zip(blockkeys,blockvals):blocks[key].append(val.copy())
    out={k:np.stack(v,1).reshape((n,members,24)+v[0].shape[1:]) for k,v in values.items()};out.update({k:np.stack(v,1).reshape((n,members,4)+v[0].shape[1:]) for k,v in blocks.items()});out.update(indices=ids,query_id=c['query_id'][ids],history_digest=np.array(digests),scale=np.array(scale));return out

def prepare_reuse():
    """Exact original baseline files, with explicit provenance; no regeneration."""
    frozen=[]
    for src in [GO1/f'organizer_parameters/C_fold{f}.json' for f in range(4)]+[GO1/'condition_support.json',GO1/'goal_range_coverage.json']:
        dest=OUT/'evidence/frozen_GO1'/src.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);assert binding(src)==binding(dest);frozen.append({'source':rel(src),'copy':str(dest.relative_to(OUT)).replace('\\','/'),'binding':binding(src)})
    save('frozen_GO1_interface_manifest.json',{'files':frozen,'read_only_originals':True})
    c=archive(GO1/'evidence/reference.npz');mac=archive(OUT/'macro_episode_manifest.npz');local=archive(OUT/'local_block_manifest.npz');c['local_goal']=local['local_goal'][mac['original_block_rows'][c['macro_id']]];npz('evidence/joint_reference.npz',**c)
    for task in [0,1]:shutil.copy2(GO1/f'evidence/external_task{task}.npz',OUT/f'evidence/external_task{task}.npz')
    records=[]
    for r in read(GO1/'rollout_manifest.json')['completed']:
        if r['arm']!='C':continue
        dest='historical_GO1/'+r['path'];(OUT/dest).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(GO1/r['path'],OUT/dest);assert binding(OUT/dest)==binding(GO1/r['path']);records.append({**r,'arm':'A','path':dest,'original_path':rel(GO1/r['path']),'reused_exact':True})
    save('joint_baseline_reuse.json',{'source_GO1_C':True,'records':records,'original_checkpoint_seed':1701,'all_history_goals_horizons_predicates_and_random_tapes_identical':True,'new_GT_rows':0})

def main():
    check();assert read(OUT/'adapter_stage_decision.json')['part_B_admitted'];assert read(OUT/'subgoal_training_manifest.json')['status']=='COMPLETE';assert not (OUT/'joint_generation_started.json').exists();hm=module('CE1_joint_head',CODE/'subgoal_model.py');prepare_reuse();save('joint_generation_started.json',{'time':now(),'code':binding(Path(__file__)),'model_code':binding(CODE/'model.py'),'head_code':binding(CODE/'subgoal_model.py'),'analysis_code_before_execution':binding(CODE/'analyze_joint.py'),'teacher_case_rule':binding(OUT/'joint_diagnostic_case_rule.json'),'improvement_cost_case_rule':binding(OUT/'joint_extra_case_rule.json'),'protocol':binding(OUT/'protocol.json'),'admission':binding(OUT/'adapter_stage_decision.json'),'adapter_models':binding(OUT/'adapter_models_frozen.json'),'subgoal_models':binding(OUT/'subgoal_models_frozen.json')});start=time.perf_counter();device=bf.original_common.backend();records=[];weights=[]
    for kind in ['reference','external_task0','external_task1']:
        c=archive(OUT/('evidence/joint_reference.npz' if kind=='reference' else f'evidence/{kind}.npz'));members=8 if kind=='reference' else 1;batch=32 if kind=='reference' else 1;arms=['B','C','D','E'] if kind=='reference' else ['B','D'];seeds=[1701] if kind=='reference' else [1701,1702]
        for fold in range(4):
            net,gt,scale,before=model.load_frozen(fold,device);lb=model.load_adapter(fold,'B',device)[0];lc=model.load_adapter(fold,'C',device)[0];heads={a:hm.load_head(fold,a,device)[0] for a in ['A','B']};params=read(GO1/f'organizer_parameters/C_fold{fold}.json');ids0=np.flatnonzero(c['fold']==fold)
            for arm in arms:
                for seed in seeds:
                    for off in range(0,len(ids0),batch):
                        ids=ids0[off:off+batch];st=time.perf_counter();z=run(net,gt,lb,lc,heads,scale,c,ids,seed,members,arm,params,fold,hm);name=f'actual/joint/{kind}/{arm}/seed{seed}_fold{fold}_batch{off}.npz';npz(name,**z);records.append({'kind':kind,'arm':arm,'seed':seed,'fold':fold,'offset':off,'path':name,'queries':len(ids),'members':members,'ticks':24,'seconds':time.perf_counter()-st,'binding':binding(OUT/name)});save('joint_rollout_manifest.json',{'status':'RUNNING','completed':records,'weights':weights})
                print(json.dumps({'joint_generated':kind,'fold':fold,'arm':arm,'closed_rows':read(OUT/'resource_ledger.json')['closed_loop_rows']}),flush=True)
            after=model.hashes(net,gt);assert before==after;weights.append({'kind':kind,'fold':fold,'before':before,'after':after})
    save('joint_rollout_manifest.json',{'status':'COMPLETE','completed':records,'weights':weights,'all_actual_paths_retained':True,'no_rejection_or_smoothing':True,'no_candidate_forecasts':True});timing('joint_actual_generation',start)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');a=p.parse_args()
    if a.generate:main()
