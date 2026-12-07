"""Five-arm 24-tick hierarchical execution, gated and without trajectory correction."""
from scommon import *
import torch, shutil
m=module('T2S1_joint_local_model',CODE/'model.py')
sp=module('T2S1_joint_spatial_head',CODE/'subgoal.py')
old=module('T2S1_CE1_joint_readonly',ROOT/'scripts/hvmf_stage2_ce1/generate_joint.py')
speedmodel=module('T2S1_CE1_speed_head_readonly',ROOT/'scripts/hvmf_stage2_ce1/subgoal_model.py')
def spatial_support(fold,joint,v,g,pos):
    d=read(OUT/'spatial_support.json');bins={r['joint']:r for r in d['bins'] if r['fold']==fold};cells={tuple(r['cell']):r for r in d['cells'] if r['fold']==fold};summary=d['fold_summaries'][fold]
    supported=np.zeros(len(v),bool);outside=np.ones(len(v),bool)
    for i in range(len(v)):
        if not np.isfinite(pos[i]).all() or not np.isfinite(g[i]) or int(joint[i]) not in bins:continue
        b=bins[int(joint[i])];dist=float(np.linalg.norm(pos[i]));angle=float(np.arctan2(pos[i,1],pos[i,0]));direction=-1 if dist<=summary['direction_epsilon'] else int(np.floor(((angle+np.pi)%(2*np.pi))/(np.pi/4)))
        key=(int(joint[i]),int(v[i]>b['initial_speed_cut']),int(g[i]>b['local_speed_target_cut']),direction,int(dist>summary['distance_cut']));c=cells.get(key)
        if c:
            supported[i]=c['supported'];outside[i]=not(c['distance_range'][0]<=dist<=c['distance_range'][1] and c['initial_speed_range'][0]<=v[i]<=c['initial_speed_range'][1] and c['speed_target_range'][0]<=g[i]<=c['speed_target_range'][1])
    return supported,outside
def spatial_tape(queries,members,k):
    out=[]
    for q in queries:
        for j in range(members):
            r=np.random.Generator(np.random.PCG64(keyseed(f'HVMF-T2S1/spatial-head/1701/{q}/member/{j}/block{k}')));out.append((r.random(),r.standard_normal(2)))
    return np.array([v[0] for v in out]),np.array([v[1] for v in out])
@torch.inference_mode()
def run(net,gt,adapters,heads,speedhead,scale,c,ids,macropos,arm,params,fold,kind):
    members=8;n=len(ids);N=n*members;query=c['query_id'][ids];hist=c['history'][ids];prefix=np.repeat(hist,members,0).copy();repeat=lambda key:np.repeat(c[key][ids],members)
    lo=repeat('lower');hi=repeat('upper');lop=repeat('lower_open');hip=repeat('upper_open');G=np.repeat(macropos,members,axis=0);rng=old.oldgen.tapes(1701,query.tolist(),members)
    tickkeys=['increments','raw','GT_raw','adapter_features','uniform','normal','component','chord_speed','local_accumulated_before'];ticks={k:[] for k in tickkeys};blocks=[];digests=[]
    support_records=read(GO1/'condition_support.json')['original_GT_support'];available=np.array([next(r['available'] for r in support_records if r['fold']==fold and r['class']==a) for a in range(12)])
    device=next(net.parameters()).device
    for k in range(4):
        x=go.features(prefix,lo,hi,24-6*k,lop,hip);p=old.oldgen.maskprob(go.probabilities(params,x,'C'),x[:,0],fold);u=old.oldgen.category(1701,query.tolist(),members,k);selected=(u[:,None]>p.cumsum(1)).sum(1);assert (selected<12).all()
        v=m.causal_speed(prefix);request=selected.copy();g=np.full(N,np.nan);requestedg=g.copy();localpos=np.full((N,2),np.nan);requestedpos=localpos.copy();invalid=np.zeros(N,bool);human_class_legal=np.ones(N,bool);human_speed_legal=np.ones(N,bool)
        if arm=='E':
            request=np.repeat(c['human_condition'][ids,k],members);requestedg=np.repeat(c['local_goal'][ids,k],members)
            statelegal=np.array([a in t1.CLASSES[int(s)] and available[a] for a,s in zip(request,x[:,0])]);glegal=center_legal(v,request,requestedg);human_class_legal=statelegal;human_speed_legal=glegal;invalid=~(statelegal&glegal);selected[~invalid]=request[~invalid];g[~invalid]=requestedg[~invalid]
            truth=np.repeat(c['human'][ids,6*k:6*k+6].sum(1),members,axis=0);requestedpos=truth.copy();localpos[~invalid]=truth[~invalid]
        lower,upper,lopen,hopen,legal=center_bounds(v,selected);sx=speedmodel.features(x,selected);sr=np.full((N,3,3),np.nan);su=old.subgoal_uniform(1701,query.tolist(),members,k);sc=np.full(N,-1,int)
        headmask=legal&(invalid if arm=='E' else True)
        if headmask.any():
            rr=speedhead(torch.as_tensor(sx[headmask],dtype=torch.float32,device=device));sr[headmask]=rr.cpu().numpy()
            values,details=speedmodel.sample_numpy(sr[headmask],v[headmask],selected[headmask],speedhead.target_scale,su[headmask,0],su[headmask,1]);g[headmask]=values;sc[headmask]=details['component']
        assert center_legal(v[legal],selected[legal],g[legal]).all()
        actualtotal=prefix[:,20:].sum(1);remaining=G-actualtotal;hx=sp.features(x,selected,np.where(legal,g,0),G,remaining);hr=np.full((N,3,6),np.nan);pu,pn=spatial_tape(query,members,k);pc=np.full(N,-1,int)
        spatialuse=legal&np.full(N,arm in ['C','D','E']);headposmask=spatialuse&(invalid if arm=='E' else True)
        if headposmask.any():
            head=heads['A' if arm=='C' else 'B'];rr=head(torch.as_tensor(hx[headposmask],device=device));hr[headposmask]=rr.cpu().numpy();yy,cc=bf.original_model.sample_numpy(rr,pu[headposmask],pn[headposmask]);localpos[headposmask]=yy*head.target_scale;pc[headposmask]=cc
        assert np.isfinite(localpos[spatialuse]).all();supported,outside=spatial_support(fold,selected,v,g,localpos)
        start=prefix.shape[1];bh=prefix[:,-20:].copy();acc=np.zeros((N,2))
        for phase in range(6):
            hist20=prefix[:,-20:];digests.append(hashlib.sha256(np.ascontiguousarray(hist20).tobytes()).hexdigest());h,base=m.encode_gt(net,gt,scale,hist20,selected,phase)
            feat=m.features(h,selected,phase,m.causal_speed(hist20),np.where(legal,g,0),np.where(spatialuse[:,None],localpos,0),acc)
            raw=adapters['old_blind'](feat[:,:44],base)
            if legal.any():
                if arm=='A':raw[legal]=adapters['old'](feat[legal,:44],base[legal])
                elif arm=='B':raw[legal]=adapters['B'](feat[legal],base[legal])
                else:raw[legal]=adapters['C'](feat[legal],base[legal])
            charge('joint_rows' if kind=='reference' else 'external_rows',N)
            draw=[(r.random(),r.standard_normal(2)) for r in rng];un=np.array([z[0] for z in draw]);normal=np.array([z[1] for z in draw]);y,comp=bf.original_model.sample_numpy(raw,un,normal);y*=scale
            if not torch.isfinite(raw).all() or not np.isfinite(y).all():
                npz('joint_failure_payload.npz',prefix=prefix,raw=raw.cpu().numpy(),increments=y,spatial_target=localpos,speed_target=g,uniform=un,normal=normal);save('joint_failure.json',{'fold':fold,'arm':arm,'block':k,'phase':phase,'kind':kind,'indices':ids,'no_retry':True});raise FloatingPointError('Saved numerical failure; no retry')
            before=acc.copy();acc+=y;prefix=np.concatenate([prefix,y[:,None]],1)
            for key,val in zip(tickkeys,[y,raw.cpu().numpy(),base.cpu().numpy(),feat.cpu().numpy(),un,normal,comp,m.causal_speed(prefix),before]):ticks[key].append(val)
        realized=legacy.goal(bh,prefix[:,start:])[:,0]*3+bf.labels(bh,prefix[:,start:])[0]
        blocks.append({'features':x,'probabilities':p,'categorical_uniform':u,'requested_class':request,'executed_class':selected,'realized_class':realized,'target_center':g,'requested_target':requestedg,'spatial_target':localpos,'used_spatial_adapter':spatialuse,'empty_endpoint_fallback':~legal,'invalid_human_request':invalid,'speed_head_features':sx,'speed_head_raw':sr,'subgoal_uniform':su,'subgoal_component':sc,'spatial_head_features':hx,'spatial_head_raw':hr,'spatial_uniform':pu,'spatial_normal':pn,'spatial_component':pc,'macro_accumulated_before':actualtotal,'macro_remaining_before':remaining,'spatial_training_supported':supported,'spatial_outside_training_range':outside,'block_initial_speed':v,'actual_local_displacement':acc})
        blocks[-1].update(requested_spatial_target=requestedpos if arm=='E' else localpos.copy(),human_condition_legal=human_class_legal,human_target_legal=human_speed_legal)
    result={key:np.stack(val,1).reshape((n,members,24)+val[0].shape[1:]) for key,val in ticks.items()}
    for key in blocks[0]:result[key]=np.stack([b[key] for b in blocks],1).reshape((n,members,4)+blocks[0][key].shape[1:])
    result.update(indices=ids,query_id=query,macro_target=macropos,scale=np.array(scale),history_digest=np.array(digests));return result
def main():
    check();assert read(OUT/'adapter_stage_decision.json')['part_B_admitted'];assert read(OUT/'subgoal_training_manifest.json')['status']=='COMPLETE';assert not (OUT/'joint_generation_started.json').exists()
    c=archive(CE1/'evidence/joint_reference.npz');c['macro_target']=c['human'].sum(1);npz('evidence/joint_reference.npz',**c)
    cases=[r for r in read(OUT/'external_spatial_manifest.json')['cases'] if 'targets' in r];index=np.array([r['reference_index'] for r in cases],int);ec={k:v[index] for k,v in c.items()};ec['intervention_targets']=np.array([r['targets'] for r in cases]);npz('evidence/external_spatial_reference.npz',**ec)
    save('joint_generation_started.json',{'time':now(),'code':binding(Path(__file__)),'model':binding(CODE/'model.py'),'spatial_head':binding(CODE/'subgoal.py'),'evaluation_code':binding(CODE/'joint_eval.py'),'protocol':sha(OUT/'protocol.json'),'gate':binding(OUT/'adapter_stage_decision.json'),'subgoal_models':binding(OUT/'subgoal_models_frozen.json'),'no_candidate_prediction':True})
    records=[];reused=[];weights=[];device=bf.original_common.backend()
    for r in read(CE1/'joint_rollout_manifest.json')['completed']:
        if r['kind']=='reference' and r['arm']=='D':
            src=CE1/r['path'];dest='historical_CE1/'+r['path'];(OUT/dest).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,OUT/dest);assert binding(src)==binding(OUT/dest)
            item={**r,'arm':'A','path':dest,'source_path':rel(src),'binding':binding(src),'reused_original_CE1_JD':True};records.append(item);reused.append(item)
    assert sum(r['queries'] for r in reused)==379
    save('joint_baseline_reuse.json',{'records':reused,'original_group':'CE1 J-D','same_history_speed_goal_members_tape_horizon':True,'new_neural_rows':0})
    for kind,cohort in [('reference',c),('external',ec)]:
        for fold in range(4):
            net,gt,scale,before=m.load_frozen(fold,device);adapters={'B':m.load_adapter(fold,'B',device)[0],'C':m.load_adapter(fold,'C',device)[0],'old':m.parent.load_adapter(fold,'C',device)[0],'old_blind':m.parent.load_adapter(fold,'B',device)[0]}
            heads={a:sp.load_head(fold,a,device)[0] for a in ['A','B']};speedhead=speedmodel.load_head(fold,'B',device)[0];params=read(GO1/f'organizer_parameters/C_fold{fold}.json');ids0=np.flatnonzero(cohort['fold']==fold)
            for arm in (['B','C','D','E'] if kind=='reference' else ['A','D']):
                for variant in ([None] if kind=='reference' else range(4)):
                    for off in range(0,len(ids0),32):
                        ids=ids0[off:off+32];pos=cohort['macro_target'][ids] if kind=='reference' else cohort['intervention_targets'][ids,variant]
                        z=run(net,gt,adapters,heads,speedhead,scale,cohort,ids,pos,arm,params,fold,kind);path=f'actual/joint/{kind}/{arm}/variant{variant}_fold{fold}_batch{off}.npz';npz(path,**z)
                        records.append({'kind':kind,'arm':arm,'variant':variant,'fold':fold,'offset':off,'path':path,'queries':len(ids),'members':8,'ticks':24,'binding':binding(OUT/path)})
                        save('joint_rollout_manifest.json',{'status':'RUNNING','completed':records,'weights':weights})
                print(json.dumps({'joint_generated':kind,'fold':fold,'arm':arm,'rows':read(OUT/'resource_ledger.json')['closed_loop_rows']}),flush=True)
            assert before==m.hashes(net,gt);weights.append({'kind':kind,'fold':fold,'before':before,'after':m.hashes(net,gt)})
    save('joint_rollout_manifest.json',{'status':'COMPLETE','completed':records,'weights':weights,'all_actual_paths_retained':True,'no_resampling_no_corrections':True})
if __name__=='__main__':main()
