"""Frozen J2 local and macro policies; every sampled path retained."""
from j2common import *
import torch
m=module('J2_execution_model',CODE/'model.py')
old=module('J2_readonly_J1_generator',ROOT/'scripts/hvmf_stage2_t2j1/generate.py')
sp=old.sp; mid=old.mid; sgen=old.sgen

def pad(a,n):
    z=np.zeros(a.shape[:-1]+(n,),a.dtype);z[...,:a.shape[-1]]=a;return z

def local_tapes(query,members=8):
    rng=[np.random.Generator(np.random.PCG64(keyseed(f'HVMF-CE2T/local/1701/{q}/member/{j}'))) for q in query for j in range(members)]
    u=np.zeros((len(rng),6));z=np.zeros((len(rng),6,2))
    for t in range(6):
        for i,r in enumerate(rng):u[i,t]=r.random();z[i,t]=r.standard_normal(2)
    return u,z

def macro_tapes(query,members=8):
    rng=old.old.oldgen.tapes(1701,query.tolist(),members);u=np.zeros((len(rng),24));z=np.zeros((len(rng),24,2))
    for t in range(24):
        for i,r in enumerate(rng):u[i,t]=r.random();z[i,t]=r.standard_normal(2)
    return u,z

@torch.inference_mode()
def run6(net,gt,adapter,blind,scale,history,joint,g,position,lo,hi,lop,hip,w,uniform,normal,arm,kind,legal=None):
    prefix=np.asarray(history).copy();n=len(prefix);legal=np.ones(n,bool) if legal is None else np.asarray(legal,bool);acc=np.zeros((n,2))
    keys=['increments','raw','GT_raw','adapter_features','uniform','normal','component','chord_speed','local_accumulated_before']
    values={k:[] for k in keys};digests=[]
    for phase in range(6):
        hist=prefix[:,-20:];digests.append(hashlib.sha256(np.ascontiguousarray(hist).tobytes()).hexdigest())
        h,base=m.encode_gt(net,gt,scale,hist,joint,phase);speed,gap,count=m.causal_interval(prefix,lo,hi,lop,hip)
        x=m.features(h,joint,phase,speed,np.where(legal,g,0),np.where(legal[:,None],position,0),acc,lo,hi,lop,hip,w,count,signed_distance=gap)
        raw=blind(x[:,:44],base)
        if legal.any():raw[legal]=adapter(x[legal,:48] if arm=='S' else x[legal],base[legal])
        charge(kind+'_rows',n);y,component=bf.original_model.sample_numpy(raw,uniform[:,phase],normal[:,phase]);y*=scale
        if not torch.isfinite(raw).all() or not np.isfinite(y).all():
            npz('generation_failure_payload.npz',history=prefix,raw=raw.cpu().numpy(),increments=y,uniform=uniform[:,phase],normal=normal[:,phase],phase=np.array(phase))
            save('generation_failure.json',{'arm':arm,'kind':kind,'phase':phase,'no_retry':True});raise FloatingPointError('Actual nonfinite path retained; no retry')
        before=acc.copy();acc+=y;prefix=np.concatenate([prefix,y[:,None]],1)
        for key,value in zip(keys,[y,raw.cpu().numpy(),base.cpu().numpy(),x.cpu().numpy(),uniform[:,phase],normal[:,phase],component,m.causal_speed(prefix),before]):values[key].append(value)
    result={k:np.stack(v,1) for k,v in values.items()};result['history_digest']=np.array(digests);return result

def local_run(net,gt,adapter,blind,scale,c,ids,position,arm,kind='local'):
    n=len(ids);rep=lambda k:np.repeat(c[k][ids],8,axis=0);history=rep('history');u,z=local_tapes(c['query_id'][ids])
    joint=rep('joint');g=rep('representative_point');pos=np.repeat(position,8,axis=0)
    out=run6(net,gt,adapter,blind,scale,history,joint,g,pos,rep('lower'),rep('upper'),rep('lower_open'),rep('upper_open'),rep('w'),u,z,arm,kind)
    realized=legacy.goal(history,out['increments'])[:,0]*3+bf.labels(history,out['increments'])[0]
    result={k:v.reshape((n,8,6)+v.shape[2:]) for k,v in out.items() if k!='history_digest'}
    result.update(indices=ids,query_id=c['query_id'][ids],original_block_id=c['original_block_id'][ids],requested_class=joint.reshape(n,8),realized_class=realized.reshape(n,8),spatial_target=position,representative_point=c['representative_point'][ids],history_digest=out['history_digest'],scale=np.array(scale))
    for k in ['lower','upper','lower_open','upper_open','w']:result[k]=c[k][ids]
    return result

def tail_run(net,gt,adapter,blind,scale,c,source,arm,kind='joint'):
    ids=source['indices'];n=len(ids);N=n*8;rep=lambda k:np.repeat(c[k][ids],8,axis=0)
    history=np.concatenate([rep('history'),source['increments'].reshape(N,24,2)[:,:18]],1)
    joint=source['executed_class'][:,:,-1].reshape(N);g=source['target_center'][:,:,-1].reshape(N)
    pos=source['spatial_target'][:,:,-1].reshape(N,2);legal=~source['empty_endpoint_fallback'][:,:,-1].astype(bool).reshape(N)
    out=run6(net,gt,adapter,blind,scale,history,joint,g,pos,rep('lower'),rep('upper'),rep('lower_open'),rep('upper_open'),np.full(N,3),source['uniform'].reshape(N,24)[:,18:],source['normal'].reshape(N,24,2)[:,18:],arm,kind,legal)
    result={k:v.copy() for k,v in source.items()}
    for key,v in out.items():
        if key=='history_digest':result[key]=np.r_[source[key][:18],v];continue
        before=source[key]
        if key=='adapter_features':before=pad(before,56)
        result[key]=np.concatenate([before[:,:,:18],v.reshape((n,8,6)+v.shape[2:])],axis=2)
    result['used_joint_adapter']=source.get('used_joint_adapter',np.zeros((n,8,4),bool)).copy();result['used_joint_adapter'][:,:,-1]=legal.reshape(n,8)
    result['used_spatial_adapter'][:,:,-1]=False;result['used_temporal_adapter'][:,:,-1]=False
    real=legacy.goal(history[:,-20:],out['increments'])[:,0]*3+bf.labels(history[:,-20:],out['increments'])[0];result['realized_class'][:,:,-1]=real.reshape(n,8)
    result['actual_local_displacement'][:,:,-1]=out['increments'].sum(1).reshape(n,8,2)
    for key in ['lower','upper','lower_open','upper_open','w']:
        result['execution_'+key]=np.full((n,8,4),np.nan)
        result['execution_'+key][:,:,-1]=3 if key=='w' else c[key][ids,None]
    assert np.array_equal(result['increments'][:,:,:18],source['increments'][:,:,:18])
    return result

@torch.inference_mode()
def full_run(net,gt,adapter,blind,sphead,speedhead,scale,c,ids,macropos,arm,fold,kind='joint'):
    n=len(ids);N=n*8;query=c['query_id'][ids];prefix=np.repeat(c['history'][ids],8,axis=0).copy();rep=lambda key:np.repeat(c[key][ids],8)
    lo=rep('lower');hi=rep('upper');lop=rep('lower_open');hip=rep('upper_open');G=np.repeat(macropos,8,axis=0);device=next(net.parameters()).device
    uniform,normal=macro_tapes(query);ticks={};blocks=[];digests=[]
    for k in range(4):
        x=go.features(prefix,lo,hi,24-6*k,lop,hip);v=m.causal_speed(prefix);total=prefix[:,20:].sum(1);remaining=G-total
        extra=mid.extra_features(prefix,G,remaining,24-6*k);ox=mid.organizer_features(x,extra)
        originalp=old.old.oldgen.maskprob(mid.probabilities(fold,'C',ox),x[:,0],fold);p=originalp.copy();u=old.old.oldgen.category(1701,query.tolist(),8,k)
        originalclass=(u[:,None]>p.cumsum(1)).sum(1);feasible=np.ones((N,12),bool);mass=np.ones(N);fallback=np.zeros(N,bool)
        if k==3:
            feasible=compatible_interval(v[:,None],np.arange(12)[None,:],lo[:,None],hi[:,None],lop[:,None],hip[:,None])[4]
            p=np.where(feasible,p,0);mass=p.sum(1);fallback=mass<=0;p[~fallback]/=mass[~fallback,None];p[fallback]=originalp[fallback]
        selected=(u[:,None]>p.cumsum(1)).sum(1);assert (selected<12).all()
        _,_,_,_,legal=sgen.center_bounds(v,selected);sx=mid.speed_features(x,selected,extra);sr=np.full((N,3,3),np.nan)
        su=old.old.subgoal_uniform(1701,query.tolist(),8,k);sc=np.full(N,-1,int);g=np.full(N,np.nan)
        if legal.any():
            rr=speedhead(torch.as_tensor(sx[legal],dtype=torch.float32,device=device));sr[legal]=rr.cpu().numpy();g[legal],detail=old.sm.sample_numpy(sr[legal],v[legal],selected[legal],speedhead.target_scale,su[legal,0],su[legal,1]);sc[legal]=detail['component']
        learnedg=g.copy();active=np.zeros(N,bool)
        if k==3:
            il,iu,ilo,iuo,valid,representative=compatible_interval(v,selected,lo,hi,lop,hip);active=valid&~fallback;g[active]=representative[active];fallback|=~valid
        hx=sp.features(x,selected,np.where(legal,g,0),G,remaining);hr=np.full((N,3,6),np.nan);pu,pn=sgen.spatial_tape(query,8,k);pc=np.full(N,-1,int);localpos=np.full((N,2),np.nan);predict=legal&~active
        if predict.any():
            rr=sphead(torch.as_tensor(hx[predict],device=device));hr[predict]=rr.cpu().numpy();yy,cc=bf.original_model.sample_numpy(rr,pu[predict],pn[predict]);localpos[predict]=yy*sphead.target_scale;pc[predict]=cc
        localpos[active]=remaining[active];supported,outside=sgen.spatial_support(fold,selected,v,g,localpos)
        el=lo if k==3 else np.maximum(0,np.where(legal,g,0)-EPS);eh=hi if k==3 else np.where(legal,g,0)+EPS
        elo=lop if k==3 else np.zeros(N,bool);eho=hip if k==3 else np.zeros(N,bool);w=np.full(N,3 if k==3 else 1)
        initial=prefix[:,-20:].copy();out=run6(net,gt,adapter,blind,scale,prefix,selected,g,localpos,el,eh,elo,eho,w,uniform[:,6*k:6*k+6],normal[:,6*k:6*k+6],'P' if arm=='D' else 'J',kind,legal)
        prefix=np.concatenate([prefix,out['increments']],1);realized=legacy.goal(initial,out['increments'])[:,0]*3+bf.labels(initial,out['increments'])[0]
        for key,value in out.items():
            if key=='history_digest':digests.extend(value.tolist())
            else:ticks.setdefault(key,[]).append(value)
        blocks.append(dict(features=x,extra_features=extra,organizer_features=ox,original_probabilities=originalp,probabilities=p,categorical_uniform=u,original_class=originalclass,executed_class=selected,realized_class=realized,target_center=g,learned_speed_target=learnedg,spatial_target=localpos,
                           used_spatial_adapter=np.zeros(N,bool),used_temporal_adapter=np.zeros(N,bool),used_joint_adapter=legal,empty_endpoint_fallback=~legal,terminal_inheritance_active=active,compatibility_mask=feasible,masked_probability_mass=1-mass,terminal_compatibility_fallback=fallback,
                           speed_head_features=sx,speed_head_raw=sr,subgoal_uniform=su,subgoal_component=sc,spatial_head_features=hx,spatial_head_raw=hr,spatial_uniform=pu,spatial_normal=pn,spatial_component=pc,
                           macro_accumulated_before=total,macro_remaining_before=remaining,spatial_training_supported=supported,spatial_outside_training_range=outside,block_initial_speed=v,actual_local_displacement=out['increments'].sum(1),
                           execution_lower=el,execution_upper=eh,execution_lower_open=elo,execution_upper_open=eho,execution_w=w,request_endpoint_domain_compatible=compatible_interval(v,selected,el,eh,elo,eho)[4]))
    result={key:np.concatenate(value,axis=1).reshape((n,8,24)+value[0].shape[2:]) for key,value in ticks.items()}
    result.update({key:np.stack([b[key] for b in blocks],1).reshape((n,8,4)+blocks[0][key].shape[1:]) for key in blocks[0]})
    result.update(indices=ids,query_id=query,macro_target=macropos,scale=np.array(scale),history_digest=np.array(digests));return result

def dependencies():
    return {rel(p):binding(p) for p in [CODE/'generate.py',CODE/'model.py',CODE/'j2common.py',CODE/'evaluate.py']}

def main():
    check();assert read(OUT/'generation_admission.json')['status']=='PASS';assert read(OUT/'generation_admission.json')['generation_code']==binding(Path(__file__))
    assert (OUT/'adapter_models_frozen.json').exists() and not (OUT/'generation_started.json').exists()
    save('generation_started.json',{'time':now(),'protocol':binding(OUT/'protocol.json'),'models':binding(OUT/'adapter_models_frozen.json'),'code':dependencies(),'all_models_frozen':True})
    torch.set_num_threads(1);device=bf.original_common.backend();start=time.perf_counter();records=[];weights=[]
    local=archive(CE2/'evidence/local_reference.npz');cohorts={'reference':archive(S1/'evidence/joint_reference.npz'),'external':archive(S1/'evidence/external_spatial_reference.npz')}
    selection=np.array([np.flatnonzero((local['person']==p)&(local['w']==3))[0] for p in PEOPLE]);inter={k:v[selection] for k,v in local.items()};positions=inter['human'].sum(1);targets=positions[:,None]*np.array([1.,.75,1.25,-1.])[None,:,None]
    npz('evidence/spatial_intervention_reference.npz',**inter,source_local_view=selection,intervention_targets=targets)
    def record(path,z,**meta):
        npz(path,**z);records.append({'path':path,'binding':binding(OUT/path),**meta});save('rollout_manifest.json',{'status':'RUNNING','completed':records,'frozen_hashes':weights})
    for f in range(4):
        net,gt,scale,before=m.load_frozen(f,device);blind=sgen.m.parent.load_adapter(f,'B',device)[0];adapters={a:m.load_adapter(f,a,device)[0] for a in ['S','P','I','J']}
        ids0=np.flatnonzero(local['fold']==f)
        for a in ['S','P','I','J']:
            for off in range(0,len(ids0),32):
                ids=ids0[off:off+32];z=local_run(net,gt,adapters[a],blind,scale,local,ids,local['human'][ids].sum(1),a)
                record(f'actual/local/{a}/fold{f}_batch{off}.npz',z,kind='local',arm=a,fold=f,variant=None,offset=off,new_ticks=6,queries=len(ids),members=8)
        ids=np.flatnonzero(inter['fold']==f)
        for variant in range(4):
            z=local_run(net,gt,adapters['J'],blind,scale,inter,ids,targets[ids,variant],'J','intervention')
            record(f'actual/intervention/J/variant{variant}_fold{f}.npz',z,kind='intervention',arm='J',fold=f,variant=variant,offset=0,new_ticks=6,queries=len(ids),members=8)
        sphead=sp.load_head(f,'B',device)[0];speedhead=mid.load_head(f,'C',device)[0]
        for kind,c in cohorts.items():
            chargekind='joint' if kind=='reference' else 'external';ids0=np.flatnonzero(c['fold']==f)
            for a in ['D','F']:
                for variant in ([None] if kind=='reference' else range(4)):
                    for off in range(0,len(ids0),32):
                        ids=ids0[off:off+32];G=c['macro_target'][ids] if variant is None else c['intervention_targets'][ids,variant]
                        z=full_run(net,gt,adapters['P' if a=='D' else 'J'],blind,sphead,speedhead,scale,c,ids,G,a,f,chargekind)
                        record(f'actual/{kind}/{a}/variant{variant}_fold{f}_batch{off}.npz',z,kind=kind,arm=a,fold=f,variant=variant,offset=off,new_ticks=24,queries=len(ids),members=8)
            parents=[r for r in read(J1/'rollout_manifest.json')['completed'] if r['kind']==kind and r['arm']=='C' and r['fold']==f]
            for a in (['P','I','J'] if kind=='reference' else ['J']):
                for r in parents:
                    source=archive(J1/r['path']);assert binding(J1/r['path'])==r['binding'];z=tail_run(net,gt,adapters[a],blind,scale,c,source,a,chargekind)
                    record(f'actual/{kind}/{a}/variant{r["variant"]}_fold{f}_batch{r["offset"]}.npz',z,kind=kind,arm=a,fold=f,variant=r['variant'],offset=r['offset'],new_ticks=6,queries=len(source['indices']),members=8,source=rel(J1/r['path']),source_binding=r['binding'])
        assert before==m.hashes(net,gt);weights.append({'fold':f,'before':before,'after':m.hashes(net,gt)})
        print(json.dumps({'generation_fold':f,'closed_loop_rows':read(OUT/'resource_ledger.json')['closed_loop_rows']}),flush=True)
    ledger=read(OUT/'resource_ledger.json');assert ledger['closed_loop_rows']==592944 and ledger['technical_rows']==2880
    save('rollout_manifest.json',{'status':'COMPLETE','completed':records,'frozen_hashes':weights,'formal_rows':590064,'all_paths_retained':True,'no_resampling':True});timing('generation',start)

if __name__=='__main__':main()
