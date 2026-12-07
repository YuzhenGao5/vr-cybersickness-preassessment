"""Bounded actual motion only. No candidate forecasts or human refresh in autonomous arms."""
from gcommon import *
import torch
oldgen=module('GO1_frozen_T1_executor',ROOT/'scripts/hvmf_stage2_t1_temporal_organization/generate.py')
def charge(kind,n,organizer=0):
    r=read(OUT/'resource_ledger.json');r[kind+'_rows']+=n;r['forward_calls']+=1;r['organizer_rows']+=organizer;assert r['actual_rows']+r['technical_rows']<=r['cap'];save('resource_ledger.json',r)
def tapes(seed,queries,members):return [np.random.Generator(np.random.PCG64(bf.original_common.keyseed(f'{seed}/{q}/member/{m}'))) for q in queries for m in range(members)]
def category(seed,queries,members,k):return np.array([np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(f'HVMF-GO1/condition/{seed}/{q}/member/{m}/block{k}'.encode()).digest()[:8],'little'))).random() for q in queries for m in range(members)])
def maskprob(p,state,fold):
    out=p.copy();records=read(OUT/'condition_support.json')['original_GT_support'];available=np.array([next(r['available'] for r in records if int(r['fold'])==fold and r['class']==a) for a in range(12)])
    out[:,~available]=0
    for value in [0,1]:
        illegal=np.setdiff1d(np.arange(12),t1.CLASSES[value]);out[np.ix_(np.flatnonzero(state==value),illegal)]=0
    assert np.all(out.sum(1)>0);return out/out.sum(1,keepdims=True)
@torch.inference_mode()
def run(net,adapter,scale,initial,queries,seed,members,arm,params,fold,lower,upper,lower_open,upper_open,oracle=None):
    assert (oracle is not None)==(arm=='D');n=len(initial);N=n*members;prefix=np.repeat(initial,members,axis=0).copy();lower=np.repeat(lower,members);upper=np.repeat(upper,members);lop=np.repeat(lower_open,members);uop=np.repeat(upper_open,members);rng=tapes(seed,queries,members);values={k:[] for k in ['increments','raw','uniform','normal','component']};blocks={k:[] for k in ['features','probabilities','categorical_uniform','requested_class','executed_class','realized_class','invalid_human_request','weak_request','decision_seconds']};digests=[];s=[];records=read(OUT/'condition_support.json')['original_GT_support'];weak=np.array([next(r['weak'] for r in records if int(r['fold'])==fold and r['class']==a) for a in range(12)]);available=np.array([next(r['available'] for r in records if int(r['fold'])==fold and r['class']==a) for a in range(12)])
    for k in range(4):
        st=time.perf_counter();x=features(prefix,lower,upper,24-k*6,lop,uop);p=maskprob(probabilities(params,x,'A' if arm=='D' else arm),x[:,0],fold);u=category(seed,queries,members,k);selected=(u[:,None]>p.cumsum(1)).sum(1);assert (selected<12).all();invalid=np.zeros(N,bool);request=selected.copy()
        if arm=='D':
            request=np.repeat(oracle[:,k],members);legal=np.array([a in t1.CLASSES[int(state)] and available[a] for a,state in zip(request,x[:,0])]);invalid=~legal;selected[legal]=request[legal];p[legal]=np.eye(12)[selected[legal]]
        dt=time.perf_counter()-st;bh=prefix[:,-20:].copy();begin=prefix.shape[1]
        for phase in range(6):
            hist=prefix[:,-20:];digests.append(hashlib.sha256(np.ascontiguousarray(hist).tobytes()).hexdigest());raw=oldgen.raw_step(net,adapter,scale,hist,selected//3,selected%3,phase);charge('actual',N,N if phase==0 else 0);draws=[(r.random(),r.standard_normal(2)) for r in rng];un=np.array([v[0] for v in draws]);normal=np.array([v[1] for v in draws]);inc,comp=bf.original_model.sample_numpy(raw,un,normal);inc*=scale
            if not np.isfinite(inc).all() or not torch.isfinite(raw).all():
                npz('failure_payload.npz',prefix=prefix,raw=raw.cpu().numpy(),increment=inc,uniform=un,normal=normal,request=request,executed=selected);save('generation_failure.json',{'arm':arm,'seed':seed,'fold':fold,'queries':queries,'block':k,'phase':phase,'RNG':[r.bit_generator.state for r in rng],'no_retry':True});raise FloatingPointError('Saved failure; no retry')
            for key,value in [('increments',inc),('raw',raw.cpu().numpy()),('uniform',un),('normal',normal),('component',comp)]:values[key].append(value)
            prefix=np.concatenate([prefix,inc[:,None]],1);s.append(np.linalg.norm(prefix[:,-3:].sum(1),axis=-1)/.3)
        y=prefix[:,begin:];real=legacy.goal(bh,y)[:,0]*3+bf.labels(bh,y)[0]
        for key,value in [('features',x),('probabilities',p),('categorical_uniform',u),('requested_class',request),('executed_class',selected),('realized_class',real),('invalid_human_request',invalid),('weak_request',weak[selected]),('decision_seconds',np.full(N,dt/N))]:blocks[key].append(value.copy())
    result={k:np.stack(v,1).reshape((n,members,24)+v[0].shape[1:]) for k,v in values.items()};result.update({k:np.stack(v,1).reshape((n,members,4)+v[0].shape[1:]) for k,v in blocks.items()});result.update(chord_speed=np.stack(s,1).reshape(n,members,24),history_digest=np.array(digests),scale=np.array(scale));return result
@torch.inference_mode()
def admission():
    check();assert read(OUT/'training_manifest.json')['all_converged'];assert not (OUT/'runtime_admission.json').exists();device=bf.original_common.backend();c=legacy.cohort('short');batches=read(I2/'execution_batch_manifest.json')['short'];errors=[];same=[];weights=[]
    for fold in range(4):
        net,adapter,scale,before=oldgen.load_frozen(fold,1701,device);b=next(r for r in batches if r['fold']==fold);ids=np.array(b['indices']);old=archive(I2/f'batches/short/GT/seed1701/fold{fold}_batch{b["offset"]}/complete.npz');h=np.repeat(c['history'][ids],16,axis=0);raw=oldgen.raw_step(net,adapter,scale,h,old['goal'][:,:,0].ravel(),old['trend'][:,:,0].ravel(),0);charge('technical',len(h));e=float(abs(raw.cpu().numpy()-old['raw'][:,:,0].reshape(-1,3,6)).max());assert e<=2e-6;errors.append(e);npz(f'evidence/admission_fold{fold}.npz',raw=raw.cpu().numpy(),original_raw=old['raw'][:,:,0],history=h)
        # Exact single-row original PP actual-prefix check, preserving its sampler and tape.
        cc=pp.cohort(0);j=int(np.flatnonzero(cc['fold']==fold)[0]);z=archive(PP/f'actual/task0/A/seed1701_case{j:02d}.npz');prefix=cc['history'][j:j+1].copy();rng=tapes(1701,[str(cc['query_id'][j])],1)[0];a=int(z['block_meta'][0,0])
        for phase in range(6):
            raw=oldgen.raw_step(net,adapter,scale,prefix[:,-20:],np.array([a//3]),np.array([a%3]),phase);charge('technical',1);assert np.array_equal(raw.cpu().numpy()[0],z['raw'][phase]);un=np.array([rng.random()]);normal=rng.standard_normal((1,2));inc,_=bf.original_model.sample_numpy(raw,un,normal);inc*=scale;assert np.array_equal(inc[0],z['increments'][phase]);prefix=np.concatenate([prefix,inc[:,None]],1)
        same.append(6);after={'GRU':bf.tensor_hash(net.state_dict()),'GT':bf.tensor_hash(adapter.state_dict())};assert before==after;weights.append({'fold':fold,'before':before,'after':after})
    save('runtime_admission.json',{'status':'PASS','old_I2_same_batch_checks':4,'max_raw_error':max(errors),'old_PP_single_row_prefix_bitwise_rows':sum(same),'frozen_weights':weights,'technical_rows':read(OUT/'resource_ledger.json')['technical_rows'],'no_experimental_trajectory_used_for_tuning':True})
@torch.inference_mode()
def main():
    start=time.perf_counter();check();assert read(OUT/'runtime_admission.json')['status']=='PASS';assert not (OUT/'generation_started.json').exists();trained=read(OUT/'trained_models_frozen.json')
    for key,b in trained['parameters'].items():assert binding(OUT/'organizer_parameters'/(key+'.json'))==b
    save('random_stream_manifest.json',{'actual':'Original PCG64 keyseed(seed/query/member/m); uniform then2normals each tick; shared arms.','condition':'HVMF-GO1/condition/{seed}/{query}/member/{m}/block{k}, SHA256first8little PCG64, shared arms independent of actual','general_seed':1701,'external_seeds':[1701,1702],'no_predictive_stream':True,'same_frozen_GT_seed':1701});save('generation_started.json',{'time':now(),'code':binding(Path(__file__)),'core':binding(CODE/'gcommon.py'),'protocol':binding(OUT/'protocol.json'),'trained_models':binding(OUT/'trained_models_frozen.json'),'random_streams':binding(OUT/'random_stream_manifest.json')});device=bf.original_common.backend();completed=[];weightchecks=[]
    for kind in ['reference','external_task0','external_task1']:
        c=archive(OUT/f'evidence/{kind}.npz');arms=ARMS if kind=='reference' else ('B','C');seeds=[1701] if kind=='reference' else [1701,1702];members=8 if kind=='reference' else 1;batch=32 if kind=='reference' else 1
        for fold in range(4):
            net,adapter,scale,before=oldgen.load_frozen(fold,1701,device);allids=np.flatnonzero(c['fold']==fold)
            for arm in arms:
                params=read((T1/f'organizer_parameters/C_fold{fold}.json') if arm in ['A','D'] else OUT/f'organizer_parameters/{arm}_fold{fold}.json')
                for seed in seeds:
                    for off in range(0,len(allids),batch):
                        ids=allids[off:off+batch];st=time.perf_counter();result=run(net,adapter,scale,c['history'][ids],c['query_id'][ids].tolist(),seed,members,arm,params,fold,c['lower'][ids],c['upper'][ids],c['lower_open'][ids],c['upper_open'][ids],c['human_condition'][ids] if arm=='D' else None);path=f'actual/{kind}/{arm}/seed{seed}_fold{fold}_batch{off}.npz';npz(path,indices=ids,query_id=c['query_id'][ids],**result);completed.append({'kind':kind,'arm':arm,'seed':seed,'fold':fold,'offset':off,'path':path,'queries':len(ids),'members':members,'ticks':24,'seconds':time.perf_counter()-st,'binding':binding(OUT/path)});save('rollout_manifest.json',{'status':'RUNNING','completed':completed,'weights':weightchecks})
            after={'GRU':bf.tensor_hash(net.state_dict()),'GT':bf.tensor_hash(adapter.state_dict())};assert before==after;weightchecks.append({'kind':kind,'fold':fold,'before':before,'after':after});print(json.dumps({'generated':kind,'fold':fold,'actual_rows':read(OUT/'resource_ledger.json')['actual_rows']}),flush=True)
    save('rollout_manifest.json',{'status':'COMPLETE','completed':completed,'weights':weightchecks,'no_failures':True,'all_original_and_new_models_frozen':True,'all_actual_trajectories_retained':True,'prediction_rows':0});timing('actual_generation',start)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--admit',action='store_true');p.add_argument('--generate',action='store_true');a=p.parse_args()
    if a.admit:admission()
    if a.generate:main()
