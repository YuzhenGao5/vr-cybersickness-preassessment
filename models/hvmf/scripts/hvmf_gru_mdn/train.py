"""One fixed configuration, 12 inner selections and 12 exact-update outer refits."""
from common import *
import torch,time,math,random,traceback,argparse
from model import HistoryGRUMDN,log_density

def atomic_checkpoint(path,state):
    if (OUT/'manifest.json').exists():raise RuntimeError('sealed')
    temp=path.with_name(path.name+'.tmp');torch.save(state,temp);temp.replace(path)

def init(seed,device):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    net=HistoryGRUMDN().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.Generator(np.random.PCG64(seed))
    return net,opt,rng

def data_partition(w,people,scale,device):
    mask=np.isin(w['person'],people)
    x=torch.as_tensor(w['history'][mask]/scale,dtype=torch.float32,device=device)
    y=torch.as_tensor(w['target'][mask]/scale,dtype=torch.float32,device=device)
    ps=w['person'][mask];index=[np.flatnonzero(ps==p) for p in people]
    assert all(len(a)>0 for a in index)
    return x,y,index,ps

@torch.inference_mode()
def evaluate_nll(net,x,y,index,scale):
    net.eval();vals=[]
    for ids in index:
        total=0.
        for start in range(0,len(ids),2048):
            ii=ids[start:start+2048]
            loss=-log_density(net(x[ii]),y[ii])
            if not torch.isfinite(loss).all():raise FloatingPointError('nonfinite validation NLL')
            total+=float(loss.double().sum().cpu())
        vals.append(total/len(ids))
    net.train()
    return float(np.mean(vals)),[v+2*np.log(scale) for v in vals]

def draw_batch(rng,index):
    person=rng.integers(len(index),size=256)
    uniform=rng.random(256)
    ids=np.empty(256,dtype=np.int64)
    for p,available in enumerate(index):
        select=person==p;ids[select]=available[np.floor(uniform[select]*len(available)).astype(int)]
    return ids,person

def fit(w,fold,seed,role,people,scale,device,validation=None,selected_updates=None):
    tag=f'fold{fold}_seed{seed}_{role}';folder=OUT/'checkpoints'
    final=folder/(tag+'_complete.pt');last=folder/(tag+'_resume.pt');logfile=OUT/'training_logs'/(tag+'.json')
    active=OUT/'training_logs'/(tag+'_active_epoch.json')
    if active.exists():raise RuntimeError(f'Interrupted epoch requires review; automatic replay prohibited: {active}')
    if final.exists():
        saved=torch.load(final,map_location='cpu',weights_only=False)
        assert saved['status']=='COMPLETE' and saved['protocol_sha256']==sha(OUT/'protocol.json')
        result=read(logfile)
        if result.get('status')!='COMPLETE':
            result.update(status='COMPLETE',selected_updates=saved['best_update'] if role=='inner' else saved['updates'],checkpoint=final.relative_to(OUT).as_posix(),early_stop=(role=='inner' and saved['bad']>=8),completed_utc=now())
            save(logfile,result)
        return result
    net,opt,rng=init(seed,device)
    x,y,index,ps=data_partition(w,people,scale,device)
    epoch_updates=math.ceil(len(x)/256)
    cap=4000 if role=='inner' else int(selected_updates)
    assert 1<=cap<=4000
    if validation:
        vx,vy,vi,vps=data_partition(w,validation,scale,device)
    update=epoch=bad=clipped=0;best=float('inf');best_update=0;records=[];elapsed=0.;draw_counts=np.zeros(len(people),np.int64)
    if last.exists():
        ck=torch.load(last,map_location=device,weights_only=False)
        assert ck['protocol_sha256']==sha(OUT/'protocol.json') and ck['people']==people and ck['scale']==scale
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['sampler_rng']
        torch.set_rng_state(ck['torch_rng'].cpu())
        if torch.cuda.is_available():torch.cuda.set_rng_state_all([s.cpu() for s in ck['cuda_rng']])
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng'])
        update=ck['updates'];epoch=ck['epoch'];bad=ck['bad'];best=ck['best'];best_update=ck['best_update'];clipped=ck['clipped'];records=ck['records'];elapsed=ck['elapsed_seconds'];draw_counts=np.asarray(ck['draw_counts'])
    def snapshot(status):
        return {'schema':'hvmf.gru_mdn.checkpoint.v1','status':status,'protocol_sha256':sha(OUT/'protocol.json'),'model':net.state_dict(),'optimizer':opt.state_dict(),'sampler_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'fold':fold,'seed':seed,'role':role,'people':people,'scale':scale,'updates':update,'epoch':epoch,'bad':bad,'best':best,'best_update':best_update,'clipped':clipped,'records':records,'elapsed_seconds':elapsed,'draw_counts':draw_counts.tolist(),'configuration':CONFIG,'exact_recovery_boundary':'last completed nominal epoch checkpoint; no mid-update checkpoint; incomplete-epoch interruption requires review, not automatic replay'}
    start=time.monotonic()
    while update<cap and (role!='inner' or (epoch<40 and bad<8)):
        losses=[];norms=[];nstep=min(epoch_updates,cap-update);net.train()
        save(active,{'fit':tag,'fold':fold,'seed':seed,'role':role,'completed_updates_before_epoch':update,'planned_updates':nstep,'utc':now(),'unaccounted_mid_epoch_updates_if_interrupted':'0..planned_updates; no automatic replay'})
        for _ in range(nstep):
            ids,person=draw_batch(rng,index);draw_counts+=np.bincount(person,minlength=len(people))
            opt.zero_grad(set_to_none=True)
            loss=-log_density(net(x[ids]),y[ids]).mean()
            if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite training loss {tag} at update {update}')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();update+=1
            losses.append(float(loss.detach().cpu()));norms.append(float(norm.cpu()));clipped+=int(norm>1.)
        epoch+=1
        if not all(bool(torch.isfinite(p).all()) for p in net.parameters()):raise FloatingPointError(f'nonfinite parameters {tag} update {update}')
        val,by_person=evaluate_nll(net,vx,vy,vi,scale) if validation else (None,None)
        improved=val is not None and val<best
        if improved:best=val;best_update=update;bad=0
        elif validation:bad+=1
        elapsed+=time.monotonic()-start;start=time.monotonic()
        row={'epoch':epoch,'updates':update,'epoch_updates':nstep,'train_sampled_nll_normalized':np.mean(losses),'train_sampled_nll_source':np.mean(losses)+2*np.log(scale),'validation_nll_normalized':val,'validation_nll_source':None if val is None else val+2*np.log(scale),'validation_people':validation,'validation_person_nll_source':by_person,'best_updates':best_update,'improved':improved,'mean_preclip_norm':np.mean(norms),'clip_count_epoch':sum(n>1 for n in norms),'wall_seconds_cumulative':elapsed}
        records.append(row)
        if improved:atomic_checkpoint(folder/(tag+'_best.pt'),snapshot('INNER_SELECTED_SO_FAR'))
        atomic_checkpoint(last,snapshot('EPOCH_BOUNDARY'))
        save(logfile,{'fit':tag,'status':'RUNNING','fold':fold,'seed':seed,'role':role,'people':people,'scale':scale,'windows':len(x),'epoch_updates':epoch_updates,'records':records,'updates':update,'best_updates':best_update,'gradient_clipping_count':clipped,'nonfinite_losses':0,'seconds':elapsed,'participant_draw_counts':dict(zip(people,draw_counts.tolist()))})
        active.unlink()
        print(json.dumps({'fit':tag,'epoch':epoch,'updates':update,'val_nll':val,'best_updates':best_update,'bad_epochs':bad}),flush=True)
    if role=='outer':assert update==selected_updates
    else:assert best_update>0
    result=read(logfile);result.update(status='COMPLETE',selected_updates=best_update if role=='inner' else selected_updates,checkpoint=final.relative_to(OUT).as_posix(),early_stop=(role=='inner' and bad>=8),completed_utc=now())
    atomic_checkpoint(final,snapshot('COMPLETE'));save(logfile,result)
    return result

def run():
    protocol=frozen_check();device=backend();seg,paths,split=load_data();w=windows(seg,paths)
    partitions_saved=read(OUT/'participant_split_manifest.json')['folds'];norm=read(OUT/'normalization_statistics.json');completed=[]
    receipt=OUT/'training_manifest.json'
    if receipt.exists() and read(receipt).get('status')=='COMPLETE':print('already completed; no retraining');return
    start=now()
    for fold,row in partitions_saved.items():
        for seed in SEEDS:
            a=fit(w,int(fold),seed,'inner',row['inner_train'],norm[fold]['inner']['scale'],device,validation=row['inner_validation'])
            completed.append(a)
            save(receipt,{'status':'RUNNING','started_utc':start,'completed_fits':len(completed),'fits':completed,'optimizer_updates':sum(x['updates'] for x in completed),'actual_current_fit':f'fold{fold}_seed{seed}_outer'})
            b=fit(w,int(fold),seed,'outer',row['train_people'],norm[fold]['outer']['scale'],device,selected_updates=a['selected_updates'])
            completed.append(b)
            save(receipt,{'status':'RUNNING','started_utc':start,'completed_fits':len(completed),'fits':completed,'optimizer_updates':sum(x['updates'] for x in completed)})
    total=sum(x['updates'] for x in completed);assert len(completed)==24 and total<=96000
    save(receipt,{'status':'COMPLETE','started_utc':start,'completed_utc':now(),'completed_fits':24,'inner_selection_fits':12,'outer_refits':12,'folds':4,'seeds':list(SEEDS),'optimizer_updates':total,'fit_seconds_total':sum(x['seconds'] for x in completed),'gradient_clipping_count':sum(x['gradient_clipping_count'] for x in completed),'nonfinite_losses':0,'fits':completed,'final_outer_checkpoints':{p.name:binding(p) for p in (OUT/'checkpoints').glob('*outer_complete.pt')},'no_seed_selection':True,'additional_model_configurations':0})
    print('TRAINING_COMPLETE',total,flush=True)

if __name__=='__main__':
    try:run()
    except Exception:
        save(OUT/'training_failure.json',{'utc':now(),'status':'INCOMPLETE_EXECUTION','traceback':traceback.format_exc(),'automatic_restart':False});raise
