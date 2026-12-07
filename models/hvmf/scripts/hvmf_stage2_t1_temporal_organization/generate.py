"""Finite local frozen-GT rollout. Autonomous runner accepts no human future."""
from tcommon import *
import argparse
import torch
from model2 import Adapter, load_base

def category_uniform(seed,queries,block):
    return np.array([np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(f'HVMF-Stage2-T1/condition/{seed}/{q}/member/{m}/block/{block}'.encode()).digest()[:8],'little'))).random() for q in queries for m in range(16)])

def reserve(label,rows):
    r=read(OUT/'resource_ledger.json');assert r['active'] is None and r['history_rows']+rows<=r['cap_history_rows']
    r['active']={'label':label,'planned_rows':rows,'completed_rows':0,'adapter_rows':0,'organizer_rows':0};save('resource_ledger.json',r)
    return r

def charge(r,rows,organizer=0):
    r['history_rows']+=rows;r['adapter_rows']+=rows;r['organizer_rows']+=organizer
    r['active']['completed_rows']+=rows;r['active']['adapter_rows']+=rows;r['active']['organizer_rows']+=organizer
    assert r['history_rows']<=r['cap_history_rows'];save('resource_ledger.json',r)

def finish(r):
    r['calls'].append(r['active']);r['active']=None;save('resource_ledger.json',r)

@torch.inference_mode()
def raw_step(net,adapter,scale,history,goals,trends,phase):
    device=next(net.parameters()).device;x=torch.as_tensor(history/scale,dtype=torch.float32,device=device)
    encoded,_=net.gru(x,x.new_zeros(1,len(x),32));hh=encoded[:,-1];raw=net.head(hh).reshape(-1,3,6)
    return adapter(hh,raw,torch.tensor(goals,dtype=torch.long,device=device),x.new_full((len(x),),phase/5),torch.tensor(trends,dtype=torch.long,device=device),True)

@torch.inference_mode()
def run_batch(net,adapter,scale,initial_history,queries,seed,arm,params,oracle_schedule=None):
    assert (oracle_schedule is None)==(arm in ['B','C'])
    n=len(queries);rows=n*16;ticks=96 if arm=='D' else 100
    prefix=np.repeat(initial_history[:,None],16,axis=1).reshape(rows,20,2).copy()
    rng=[np.random.Generator(np.random.PCG64(bf.original_common.keyseed(f'{seed}/{q}/member/{m}'))) for q in queries for m in range(16)]
    values={k:[] for k in ['increments','raw','uniform','normal','component']};blocks={k:[] for k in ['features','observed_age','censored','probabilities','categorical_uniform','goal','trend']};digests=[]
    ledger=reserve(f'{arm}/seed{seed}/firstquery{queries[0]}',rows*ticks)
    for tick in range(ticks):
        phase=tick%6;organizer=0
        if phase==0:
            x,age,cens=features(prefix)
            if arm in ['B','C']:
                p=probabilities(params,x,arm);u=category_uniform(seed,queries,tick//6);a=(u[:,None]>np.cumsum(p,1)).sum(1);assert (a<12).all();g=a//3;t=a%3;organizer=rows
                assert np.all(p[np.arange(rows),a]>0)
            else:
                target=np.repeat(oracle_schedule['target_LOW'][:,tick//6].astype(bool),16);low=x[:,0].astype(bool);g=np.where(target,np.where(low,1,0),np.where(low,2,3));t=np.repeat(oracle_schedule['trend'][:,tick//6],16);p=np.eye(12)[g*3+t];u=np.full(rows,np.nan)
            for k,v in [('features',x),('observed_age',age),('censored',cens),('probabilities',p),('categorical_uniform',u),('goal',g),('trend',t)]:blocks[k].append(v.copy())
        history=prefix[:,-20:];digests.append(hashlib.sha256(np.ascontiguousarray(history).tobytes()).hexdigest())
        raw=raw_step(net,adapter,scale,history,g,t,phase);charge(ledger,rows,organizer)
        draws=[(r.random(),r.standard_normal(2)) for r in rng];un=np.array([z[0] for z in draws]);normal=np.stack([z[1] for z in draws]);inc,component=bf.original_model.sample_numpy(raw,un,normal);inc*=scale
        if not np.isfinite(inc).all() or not torch.isfinite(raw).all():
            name=f'failures/{arm}_{seed}_{hashlib.sha256(str(queries).encode()).hexdigest()[:12]}'
            npz(name+'.npz',history=history,prefix=prefix,raw=raw.cpu().numpy(),increment=inc,features=x,age=age,censored=cens,goal=g,trend=t,probabilities=p,phase=np.array(phase),uniform=un,normal=normal,query_id=queries,finite_prefix=np.stack(values['increments'],1) if values['increments'] else np.empty(0))
            save(name+'.json',{'arm':arm,'seed':seed,'tick':tick,'RNG_states':[r.bit_generator.state for r in rng],'failed_rows':np.flatnonzero(~np.isfinite(inc).all(1)),'no_retry':True});finish(ledger);raise FloatingPointError(name)
        for k,v in [('increments',inc),('raw',raw.cpu().numpy()),('uniform',un),('normal',normal),('component',component)]:values[k].append(v)
        prefix=np.concatenate([prefix,inc[:,None]],1)
    finish(ledger)
    result={k:np.stack(v,1).reshape((n,16,ticks)+v[0].shape[1:]) for k,v in values.items()}
    result.update({k:np.stack(v,1).reshape((n,16,len(v))+v[0].shape[1:]) for k,v in blocks.items()});result['history_digest']=np.array(digests)
    return result

def load_frozen(fold,seed,device):
    net,scale,base_record=load_base(fold,seed,device);net.eval().requires_grad_(False)
    rec=read(I2/'training_manifest.json')['outer_models'][f'GT_fold{fold}_seed{seed}'];assert binding(I2/rec['checkpoint'])==rec['binding']
    ck=torch.load(I2/rec['checkpoint'],map_location='cpu',weights_only=False);adapter=Adapter(seed).to(device);adapter.load_state_dict(ck['adapter']);adapter.eval().requires_grad_(False)
    return net,adapter,scale,{'GRU':bf.tensor_hash(net.state_dict()),'GT':bf.tensor_hash(adapter.state_dict())}

@torch.inference_mode()
def runtime_admission():
    check();assert not (OUT/'runtime_admission.json').exists();device=bf.original_common.backend();c=legacy.cohort('short');batches=read(I2/'execution_batch_manifest.json')['short'];errors=[];weights=[]
    for fold in range(4):
        seed=1701;batch=next(b for b in batches if b['fold']==fold);ids=np.array(batch['indices']);net,adapter,scale,before=load_frozen(fold,seed,device)
        old=archive(I2/f'batches/short/GT/seed{seed}/fold{fold}_batch{batch["offset"]}/complete.npz',['raw','goal','trend']);h=np.repeat(c['history'][ids,None],16,1).reshape(-1,20,2)
        ledger=reserve(f'runtime_admission/fold{fold}',len(h));raw=raw_step(net,adapter,scale,h,old['goal'][:,:,0].ravel(),old['trend'][:,:,0].ravel(),0);charge(ledger,len(h));finish(ledger)
        err=float(np.max(abs(raw.cpu().numpy()-old['raw'][:,:,0].reshape(-1,3,6))));assert err<=2e-6,err;errors.append(err)
        assert before=={'GRU':bf.tensor_hash(net.state_dict()),'GT':bf.tensor_hash(adapter.state_dict())};weights.append(before)
    save('runtime_admission.json',{'status':'PASS','exact_original_I2_batch_first_step_checks':4,'max_raw_error':max(errors),'weight_hashes':weights,'rows':read(OUT/'resource_ledger.json')['history_rows'],'no_new_model_variant':True})

@torch.inference_mode()
def main():
    check();assert read(OUT/'training_manifest.json')['status']=='COMPLETE';assert read(OUT/'runtime_admission.json')['status']=='PASS';assert (OUT/'real_history_organizer_results.json').exists();assert not (OUT/'generation_started.json').exists()
    start=time.perf_counter();save('generation_started.json',{'time':now(),'code':binding(Path(__file__)),'features_code':binding(CODE/'tcommon.py')});device=bf.original_common.backend();c=cohort();batches=read(OUT/'execution_batch_manifest.json');done=[];failures=[];frozen=[]
    whole=np.concatenate([c['history'],c['human']],1);target=[];trends=[]
    for k in range(16):
        hh=whole[:,6*k:20+6*k];yy=c['human'][:,6*k:6*k+6];target.append(chord(hh,yy)[:,0,-1]<=.05);trends.append(bf.labels(hh,yy)[0])
    oracle={'target_LOW':np.stack(target,1),'trend':np.stack(trends,1)};npz('evidence/oracle_schedule.npz',query_id=c['query_id'],**oracle)
    for seed in SEEDS:
        for arm in ['B','C','D']:
            buffers=[];failed=False
            for fold in range(4):
                net,adapter,scale,before=load_frozen(fold,seed,device);params=read(OUT/f'organizer_parameters/{arm}_fold{fold}.json') if arm!='D' else None
                for batch in [b for b in batches if b['fold']==fold]:
                    ix=np.array(batch['indices']);name=f'batches/{arm}/seed{seed}/fold{fold}_batch{batch["offset"]}'
                    try:
                        result=run_batch(net,adapter,scale,c['history'][ix],c['query_id'][ix].tolist(),seed,arm,params,{k:v[ix] for k,v in oracle.items()} if arm=='D' else None)
                    except FloatingPointError as ex:
                        failed=True;failures.append({'arm':arm,'seed':seed,'fold':fold,'batch':batch['offset'],'failure':str(ex)});break
                    npz(name+'.npz',query_id=c['query_id'][ix],indices=ix,scale=np.array(scale),**result);buffers.append((ix,result))
                after={'GRU':bf.tensor_hash(net.state_dict()),'GT':bf.tensor_hash(adapter.state_dict())};assert before==after;frozen.append({'fold':fold,'seed':seed,'arm':arm,'before':before,'after':after})
                print(json.dumps({'generated':arm,'fold':fold,'seed':seed,'rows':read(OUT/'resource_ledger.json')['history_rows']}),flush=True)
                if failed:break
            if not failed:
                arrays={}
                for ix,result in buffers:
                    for k,v in result.items():
                        if k=='history_digest':continue
                        if k not in arrays:arrays[k]=np.empty((len(c['person']),)+v.shape[1:],v.dtype)
                        arrays[k][ix]=v
                path=f'predictions/{arm}/seed{seed}.npz';npz(path,query_id=c['query_id'],**arrays);done.append({'arm':arm,'seed':seed,'path':path,'binding':binding(OUT/path),'ticks':arrays['increments'].shape[2]})
            save('rollout_manifest.json',{'status':'RUNNING','completed':done,'failures':failures,'frozen_weights':frozen})
    save('rollout_manifest.json',{'status':'COMPLETE' if not failures else 'INCOMPLETE_EXECUTION','completed':done,'failures':failures,'frozen_weights':frozen,'A':'Original BF archived arrays reused, exact289query identities and histories','generation_rows':4106112 if not failures else None,'all_historical_optimizer_updates':0});timing('generation',start)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--admit',action='store_true');p.add_argument('--generate',action='store_true');a=p.parse_args()
    if a.admit:runtime_admission()
    if a.generate:main()
    if not any(vars(a).values()):print('Read-only default: --admit / --generate explicitly required.')
