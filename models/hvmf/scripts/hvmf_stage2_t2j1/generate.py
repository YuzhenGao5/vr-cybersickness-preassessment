"""Predeclared matched closed-loop policies. Every sampled path is retained."""
from j1common import *
import torch
sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t2s1'))
sgen=module('J1_readonly_S1_generator',ROOT/'scripts/hvmf_stage2_t2s1/generate_joint.py')
tem=module('J1_readonly_temporal_model',ROOT/'scripts/hvmf_stage2_ce2t/model.py')
tmgen=module('J1_readonly_temporal_support',ROOT/'scripts/hvmf_stage2_ce2t/generate_joint.py')
mid=module('J1_middle_model',CODE/'middle_model.py')
m=sgen.m;sp=sgen.sp;sm=sgen.speedmodel;old=sgen.old
TICK=['increments','raw','GT_raw','adapter_features','uniform','normal','component','chord_speed','local_accumulated_before']
BLOCK=['features','extra_features','organizer_features','original_probabilities','probabilities','categorical_uniform',
       'original_class','executed_class','realized_class','target_center','learned_speed_target','spatial_target',
       'used_spatial_adapter','used_temporal_adapter','empty_endpoint_fallback','terminal_inheritance_active',
       'compatibility_mask','masked_probability_mass','terminal_compatibility_fallback',
       'speed_head_features','speed_head_raw','subgoal_uniform','subgoal_component',
       'spatial_head_features','spatial_head_raw','spatial_uniform','spatial_normal','spatial_component',
       'macro_accumulated_before','macro_remaining_before','spatial_training_supported','spatial_outside_training_range',
       'temporal_training_supported','temporal_outside_training_range','block_initial_speed','actual_local_displacement']

def padded(value,d):
    out=np.zeros(value.shape[:-1]+(d,),value.dtype);out[...,:value.shape[-1]]=value;return out

@torch.inference_mode()
def run(net,gt,adapters,sphead,speedhead,scale,c,ids,macropos,arm,fold,source=None,technical=False):
    n=len(ids);members=8;N=n*members;query=c['query_id'][ids]
    prefix=np.repeat(c['history'][ids],members,axis=0).copy();rep=lambda key:np.repeat(c[key][ids],members)
    lo=rep('lower');hi=rep('upper');lop=rep('lower_open');hip=rep('upper_open');G=np.repeat(macropos,members,axis=0)
    ticks={k:[] for k in TICK};blocks=[];digests=[];rng=old.oldgen.tapes(1701,query.tolist(),members)
    startblock=0 if source is None else 3
    if source is not None:
        assert np.array_equal(source['query_id'],query) and np.array_equal(source['indices'],ids)
        prefix=np.concatenate([prefix,source['increments'].reshape(N,24,2)[:,:18]],axis=1)
        for key in TICK:
            v=source[key]
            if key=='adapter_features':v=padded(v,52)
            ticks[key]=list(v.reshape((N,24)+v.shape[3:])[:,:18].swapaxes(0,1))
        for k in range(3):
            b={}
            for key in BLOCK:
                sourcekey=key
                if key=='original_probabilities' and key not in source:sourcekey='probabilities'
                if key=='original_class' and key not in source:sourcekey='executed_class'
                if key=='learned_speed_target' and key not in source:sourcekey='target_center'
                if sourcekey in source:
                    v=source[sourcekey][:,:,k].reshape((N,)+source[sourcekey].shape[3:])
                    if key=='speed_head_features':v=padded(v,39)
                    b[key]=v
            blocks.append(b)
        digests=list(source['history_digest'][:18])
    learned=arm in ['B','C','N','U'];middle_arm='B' if arm=='B' else 'C';params=None if learned else read(GO1/f'organizer_parameters/C_fold{fold}.json')
    device=next(net.parameters()).device
    for k in range(startblock,4):
        x=go.features(prefix,lo,hi,24-6*k,lop,hip);v=m.causal_speed(prefix)
        total=prefix[:,20:].sum(1);remaining=G-total;extra=mid.extra_features(prefix,G,remaining,24-6*k);ox=mid.organizer_features(x,extra)
        originalp=mid.probabilities(fold,middle_arm,ox) if learned else go.probabilities(params,x,'C')
        originalp=old.oldgen.maskprob(originalp,x[:,0],fold);p=originalp.copy()
        u=old.oldgen.category(1701,query.tolist(),members,k);originalclass=(u[:,None]>p.cumsum(1)).sum(1)
        inherit=(k==3 and arm!='N');use_temporal=inherit and arm in ['T','U']
        feasible=np.ones((N,12),bool);mass=np.ones(N);compatfallback=np.zeros(N,bool)
        if inherit:
            feasible=compatible_interval(v[:,None],np.arange(12)[None,:],lo[:,None],hi[:,None],lop[:,None],hip[:,None])[4]
            p=np.where(feasible,p,0);mass=p.sum(1);compatfallback=mass<=0;p[~compatfallback]/=mass[~compatfallback,None];p[compatfallback]=originalp[compatfallback]
        selected=(u[:,None]>p.cumsum(1)).sum(1);assert (selected<12).all()
        lower,upper,lopen,hopen,legal=sgen.center_bounds(v,selected)
        sx=mid.speed_features(x,selected,extra) if learned else padded(sm.features(x,selected),39)
        sr=np.full((N,3,3),np.nan);su=old.subgoal_uniform(1701,query.tolist(),members,k);sc=np.full(N,-1,int);g=np.full(N,np.nan)
        if legal.any():
            rr=speedhead(torch.as_tensor(sx[legal] if learned else sx[legal,:32],dtype=torch.float32,device=device));sr[legal]=rr.cpu().numpy()
            g[legal],detail=sm.sample_numpy(sr[legal],v[legal],selected[legal],speedhead.target_scale,su[legal,0],su[legal,1]);sc[legal]=detail['component']
        learnedg=g.copy();active=np.zeros(N,bool)
        if inherit:
            il,iu,ilo,iuo,valid,representative=compatible_interval(v,selected,lo,hi,lop,hip)
            active=valid&~compatfallback;g[active]=representative[active];compatfallback|=~valid
        assert sgen.center_legal(v[legal],selected[legal],g[legal]).all()
        hx=sp.features(x,selected,np.where(legal,g,0),G,remaining);hr=np.full((N,3,6),np.nan)
        pu,pn=sgen.spatial_tape(query,members,k);pc=np.full(N,-1,int);localpos=np.full((N,2),np.nan)
        spatialuse=legal&~(active if use_temporal else np.zeros(N,bool))
        predictpos=spatialuse&~active if inherit else spatialuse
        if predictpos.any():
            rr=sphead(torch.as_tensor(hx[predictpos],device=device));hr[predictpos]=rr.cpu().numpy()
            yy,cc=bf.original_model.sample_numpy(rr,pu[predictpos],pn[predictpos]);localpos[predictpos]=yy*sphead.target_scale;pc[predictpos]=cc
        if inherit and not use_temporal:localpos[active]=remaining[active]
        supported,outside=sgen.spatial_support(fold,selected,v,g,localpos)
        ts=np.zeros(N,bool);to=np.zeros(N,bool)
        if use_temporal:ts,to,_=tmgen.training_support(fold,selected,v,lo,hi)
        bh=prefix[:,-20:].copy();acc=np.zeros((N,2));start=prefix.shape[1]
        for phase in range(6):
            hist20=prefix[:,-20:];digests.append(hashlib.sha256(np.ascontiguousarray(hist20).tobytes()).hexdigest())
            h,base=m.encode_gt(net,gt,scale,hist20,selected,phase)
            feat=m.features(h,selected,phase,m.causal_speed(hist20),np.where(legal,g,0),np.where(spatialuse[:,None],localpos,0),acc)
            raw=adapters['blind'](feat[:,:44],base);features=padded(feat.cpu().numpy(),52)
            if spatialuse.any():raw[spatialuse]=adapters['spatial'](feat[spatialuse],base[spatialuse])
            if use_temporal and active.any():
                speed,gap,count=tem.causal_interval(prefix[active],lo[active],hi[active],lop[active],hip[active])
                xx=tem.features(h[active],selected[active],phase,speed,g[active],lo[active],hi[active],lop[active],hip[active],np.full(active.sum(),3),count,signed_distance=gap)
                raw[active]=adapters['temporal'](xx,base[active]);features[active]=xx.cpu().numpy()
            if source is None:
                draws=[(r.random(),r.standard_normal(2)) for r in rng];un=np.array([d[0] for d in draws]);normal=np.array([d[1] for d in draws])
            else:
                un=source['uniform'][:,:,k*6+phase].reshape(N);normal=source['normal'][:,:,k*6+phase].reshape(N,2)
            charge('technical_rows' if technical else 'external_rows' if 'intervention_targets' in c else 'joint_rows',N)
            y,component=bf.original_model.sample_numpy(raw,un,normal);y*=scale
            if not torch.isfinite(raw).all() or not np.isfinite(y).all():
                npz(f'failure_{arm}_fold{fold}.npz',prefix=prefix,raw=raw.cpu().numpy(),increments=y,uniform=un,normal=normal)
                save('generation_failure.json',{'arm':arm,'fold':fold,'block':k,'phase':phase,'automatic_retry':False});raise FloatingPointError('Nonfinite actual path saved without retry')
            before=acc.copy();acc+=y;prefix=np.concatenate([prefix,y[:,None]],axis=1)
            vals=[y,raw.cpu().numpy(),base.cpu().numpy(),features,un,normal,component,m.causal_speed(prefix),before]
            for key,val in zip(TICK,vals):ticks[key].append(val)
        realized=legacy.goal(bh,prefix[:,start:])[:,0]*3+bf.labels(bh,prefix[:,start:])[0]
        b=dict(features=x,extra_features=extra,organizer_features=ox,original_probabilities=originalp,probabilities=p,categorical_uniform=u,original_class=originalclass,
            executed_class=selected,realized_class=realized,target_center=g,learned_speed_target=learnedg,spatial_target=localpos,
            used_spatial_adapter=spatialuse,used_temporal_adapter=active if use_temporal else np.zeros(N,bool),empty_endpoint_fallback=~legal,
            terminal_inheritance_active=active,compatibility_mask=feasible,masked_probability_mass=1-mass,terminal_compatibility_fallback=compatfallback,
            speed_head_features=sx,speed_head_raw=sr,subgoal_uniform=su,subgoal_component=sc,spatial_head_features=hx,spatial_head_raw=hr,spatial_uniform=pu,spatial_normal=pn,spatial_component=pc,
            macro_accumulated_before=total,macro_remaining_before=remaining,spatial_training_supported=supported,spatial_outside_training_range=outside,
            temporal_training_supported=ts,temporal_outside_training_range=to,block_initial_speed=v,actual_local_displacement=acc)
        blocks.append(b)
    # Fields absent in an immutable old prefix are explicitly missing, not invented.
    for key in BLOCK:
        shape=blocks[-1][key].shape
        for b in blocks:
            if key not in b:b[key]=np.full(shape,np.nan)
    result={k:np.stack(v,1).reshape((n,members,24)+v[0].shape[1:]) for k,v in ticks.items()}
    result.update({key:np.stack([b[key] for b in blocks],axis=1).reshape((n,members,4)+blocks[-1][key].shape[1:]) for key in BLOCK})
    result.update(indices=ids,query_id=query,macro_target=macropos,scale=np.array(scale),history_digest=np.array(digests))
    if source is not None:assert np.array_equal(result['increments'][:,:,:18],source['increments'][:,:,:18])
    return result

def main():
    check();assert (OUT/'middle_models_frozen.json').exists();assert read(OUT/'generation_admission.json')['status']=='PASS';assert not (OUT/'generation_started.json').exists()
    assert read(OUT/'generation_admission.json')['generation_code']==binding(Path(__file__))
    st=time.perf_counter();device=bf.original_common.backend();torch.set_num_threads(1)
    save('generation_started.json',{'time':now(),'protocol':binding(OUT/'protocol.json'),'models':binding(OUT/'middle_models_frozen.json'),
        'code':{p.name:binding(p) for p in [Path(__file__),CODE/'middle_model.py',CODE/'evaluate.py']},'no_new_model_selection':True})
    records=[];hashes=[]
    cohorts={'reference':archive(S1/'evidence/joint_reference.npz'),'external':archive(S1/'evidence/external_spatial_reference.npz')}
    parents=[r for r in read(S1/'joint_rollout_manifest.json')['completed'] if r['kind']=='reference' and r['arm']=='D']
    for kind,c in cohorts.items():
        for fold in range(4):
            net,gt,scale,before=m.load_frozen(fold,device)
            adapters={'blind':m.parent.load_adapter(fold,'B',device)[0],'spatial':m.load_adapter(fold,'C',device)[0],'temporal':tem.load_adapter(fold,'C',device)[0]}
            sphead=sp.load_head(fold,'B',device)[0];ids0=np.flatnonzero(c['fold']==fold)
            for arm in ['B','C']:
                speedhead=mid.load_head(fold,arm,device)[0]
                for variant in ([None] if kind=='reference' else range(4)):
                    for off in range(0,len(ids0),32):
                        ids=ids0[off:off+32];G=c['macro_target'][ids] if variant is None else c['intervention_targets'][ids,variant]
                        z=run(net,gt,adapters,sphead,speedhead,scale,c,ids,G,arm,fold)
                        path=f'actual/{kind}/{arm}/variant{variant}_fold{fold}_batch{off}.npz';npz(path,**z)
                        records.append({'kind':kind,'arm':arm,'fold':fold,'variant':variant,'offset':off,'path':path,'queries':len(ids),'members':8,'ticks':24,'new_ticks':24,'binding':binding(OUT/path)})
                        save('rollout_manifest.json',{'status':'RUNNING','completed':records,'frozen_hashes':hashes})
                print(json.dumps({'generated':kind,'arm':arm,'fold':fold,'rows':read(OUT/'resource_ledger.json')['closed_loop_rows']}),flush=True)
            if kind=='reference':
                for arm in ['I','T','N','U']:
                    speedhead=mid.load_head(fold,'C',device)[0] if arm in ['N','U'] else sm.load_head(fold,'B',device)[0]
                    srcs=[r for r in records if r['kind']=='reference' and r['arm']=='C' and r['fold']==fold] if arm in ['N','U'] else [r for r in parents if r['fold']==fold]
                    for r in srcs:
                        folder=OUT if arm in ['N','U'] else S1;source=archive(folder/r['path']);assert binding(folder/r['path'])==r['binding'];ids=source['indices']
                        z=run(net,gt,adapters,sphead,speedhead,scale,c,ids,c['macro_target'][ids],arm,fold,source)
                        path=f'actual/reference/{arm}/fold{fold}_batch{r["offset"]}.npz';npz(path,**z)
                        records.append({'kind':kind,'arm':arm,'fold':fold,'variant':None,'offset':r['offset'],'path':path,'queries':len(ids),'members':8,'ticks':24,'new_ticks':6,'source':rel(folder/r['path']),'source_binding':r['binding'],'binding':binding(OUT/path)})
                        save('rollout_manifest.json',{'status':'RUNNING','completed':records,'frozen_hashes':hashes})
                    print(json.dumps({'generated':kind,'arm':arm,'fold':fold,'rows':read(OUT/'resource_ledger.json')['closed_loop_rows']}),flush=True)
            assert before==m.hashes(net,gt);hashes.append({'kind':kind,'fold':fold,'before':before,'after':m.hashes(net,gt)})
    ledger=read(OUT/'resource_ledger.json');assert ledger['joint_rows']+ledger['external_rows']==252096
    save('rollout_manifest.json',{'status':'COMPLETE','completed':records,'frozen_hashes':hashes,'all_paths_retained':True,'expected_rows':252096})
    timing('closed_loop_generation',st)

if __name__=='__main__':main()
