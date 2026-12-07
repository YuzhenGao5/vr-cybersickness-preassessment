"""Only the inherited terminal six ticks are newly executed; prefix is immutable."""
from qcommon import *
import torch
model=module('CE2T_terminal_model',CODE/'model.py')
_support_cache={}

def training_support(fold,joint,speed,lower,upper):
    if fold not in _support_cache:
        m=archive(OUT/'temporal_goal_metadata.npz');b=archive(CE1/'local_block_manifest.npz');part=read(OUT/'train_test_fold_manifest.json')['folds'][fold]
        train=np.isin(m['person'],part['inner_train'])&(m['w']==3);cuts=np.array(read(OUT/'temporal_goal_support.json')['train_only_bins'][str(fold)]['initial_speed_quartiles']);bins=np.digitize(b['initial_speed'][m['original_block_id']],cuts);tables={}
        for a in range(12):
            for bi in range(4):
                ix=train&(m['joint']==a)&(bins==bi)
                if ix.any():
                    ids=np.unique(m['original_block_id'][ix]);people=len(set(m['person'][ix]));segments=len(set(m['segment'][ix]));tables[(a,bi)]=(len(ids),len(ids)>=30 and people>=4 and segments>=2,m['width'][ix].min(),m['width'][ix].max(),m['center'][ix].min(),m['center'][ix].max())
        _support_cache[fold]=(cuts,tables)
    cuts,tables=_support_cache[fold];newbins=np.digitize(speed,cuts)
    support=np.zeros(len(joint),bool);outside=np.ones(len(joint),bool);count=np.zeros(len(joint),int)
    for a in range(12):
        for bi in range(4):
            select=(joint==a)&(newbins==bi)
            if not select.any() or (a,bi) not in tables:continue
            num,ok,wlo,whi,clo,chi=tables[(a,bi)];count[select]=num;support[select]=ok
            width=upper-lower;center=(upper+lower)/2
            outside[select]=(width[select]<wlo)|(width[select]>whi)|(center[select]<clo)|(center[select]>chi)
    return support,outside,count

@torch.inference_mode()
def run(net,gt,adapter,scale,c,old,arm,fold,kind):
    ids=old['indices'];n=len(ids);members=old['increments'].shape[1];N=n*members
    initial=np.repeat(c['history'][ids],members,0);oldy=old['increments'].reshape(N,24,2);prefix=np.concatenate([initial,oldy[:,:18]],1).copy();blockhistory=prefix[:,-20:].copy()
    repeat=lambda k:np.repeat(c[k][ids],members)
    lo=repeat('lower');hi=repeat('upper');lop=repeat('lower_open');hip=repeat('upper_open');window=np.full(N,3);speed=model.causal_speed(prefix)
    originalp=old['probabilities'][:,:,3].reshape(N,12);u=old['categorical_uniform'][:,:,3].reshape(N)
    feas=compatible_interval(speed[:,None],np.arange(12)[None,:],lo[:,None],hi[:,None],lop[:,None],hip[:,None])[4]
    prob=np.where(feas,originalp,0);mass=prob.sum(1);fallback=mass<=0;prob[~fallback]/=mass[~fallback,None];prob[fallback]=originalp[fallback]
    selected=(u[:,None]>prob.cumsum(1)).sum(1);assert (selected<12).all();original_class=old['executed_class'][:,:,3].reshape(N);selected[fallback]=original_class[fallback]
    elo,ehi,elop,ehip,valid,g=compatible_interval(speed,selected,lo,hi,lop,hip)
    fallback|=~valid;g[fallback]=old['target_center'][:,:,3].reshape(N)[fallback]
    active=np.flatnonzero(~fallback);supported,outside,count=training_support(fold,selected,speed,lo,hi)
    rawold=old['raw'].reshape(N,24,3,6);baseold=old['GT_raw'].reshape(N,24,3,6);oldfeatures=old['adapter_features'].reshape(N,24,44)
    values={k:[] for k in ['increments','raw_terminal','GT_raw_terminal','adapter_features_terminal','uniform_terminal','normal_terminal','component_terminal','chord_speed_terminal']};digests=[]
    for phase in range(6):
        raw=rawold[:,18+phase].copy();base=baseold[:,18+phase].copy();x=np.zeros((N,52),np.float32);x[:,:44]=oldfeatures[:,18+phase]
        y=oldy[:,18+phase].copy();un=old['uniform'][:,:,18+phase].reshape(N);normal=old['normal'][:,:,18+phase].reshape(N,2);component=old['component'][:,:,18+phase].reshape(N).copy()
        digests.append(hashlib.sha256(np.ascontiguousarray(prefix[:,-20:]).tobytes()).hexdigest())
        if len(active):
            h,gt_raw=model.encode_gt(net,gt,scale,prefix[active,-20:],selected[active],phase)
            current,gap,run=model.causal_interval(prefix[active],lo[active],hi[active],lop[active],hip[active])
            xx=model.features(h,selected[active],phase,current,g[active],lo[active],hi[active],lop[active],hip[active],window[active],run,signed_distance=gap)
            rr=adapter(xx[:,:44].contiguous(),gt_raw) if arm=='B' else adapter(xx,gt_raw)
            yy,co=bf.original_model.sample_numpy(rr,un[active],normal[active]);yy*=scale;charge('joint_rows' if kind=='reference' else 'external_rows',len(active))
            if not torch.isfinite(rr).all() or not np.isfinite(yy).all():
                npz('joint_failure_payload.npz',prefix=prefix,raw=rr.cpu().numpy(),increment=yy,active=active,uniform=un,normal=normal);save('joint_generation_failure.json',{'kind':kind,'arm':arm,'fold':fold,'phase':phase,'indices':ids,'retry':False});raise FloatingPointError('Saved nonfinite terminal execution; no retry')
            y[active]=yy;component[active]=co;raw[active]=rr.cpu().numpy();base[active]=gt_raw.cpu().numpy();x[active]=xx.cpu().numpy()
        prefix=np.concatenate([prefix,y[:,None]],1)
        for k,v in [('increments',y),('raw_terminal',raw),('GT_raw_terminal',base),('adapter_features_terminal',x),('uniform_terminal',un),('normal_terminal',normal),('component_terminal',component),('chord_speed_terminal',model.causal_speed(prefix))]:values[k].append(v)
    result={k:np.stack(v,1).reshape((n,members,6)+v[0].shape[1:]) for k,v in values.items()}
    result['increments']=np.concatenate([old['increments'][:,:,:18],result['increments']],2)
    result['chord_speed']=np.concatenate([old['chord_speed'][:,:,:18],result.pop('chord_speed_terminal')],2)
    realized=legacy.goal(blockhistory,prefix[:,38:])[:,0]*3+bf.labels(blockhistory,prefix[:,38:])[0]
    for k in ['executed_class','realized_class','target_center']:
        result[k]=old[k].copy()
    result['executed_class'][:,:,3]=selected.reshape(n,members);result['realized_class'][:,:,3]=realized.reshape(n,members);result['target_center'][:,:,3]=g.reshape(n,members)
    result.update(indices=ids,query_id=c['query_id'][ids],lower=c['lower'][ids],upper=c['upper'][ids],lower_open=c['lower_open'][ids],upper_open=c['upper_open'][ids],w=np.full(n,3),original_probabilities=originalp.reshape(n,members,12),terminal_probabilities=prob.reshape(n,members,12),compatibility_mask=feas.reshape(n,members,12),masked_probability_mass=(1-mass).reshape(n,members),categorical_uniform=u.reshape(n,members),original_class=original_class.reshape(n,members),terminal_class=selected.reshape(n,members),fallback=fallback.reshape(n,members),representative_point=g.reshape(n,members),intersection_lower=elo.reshape(n,members),intersection_upper=ehi.reshape(n,members),intersection_lower_open=elop.reshape(n,members),intersection_upper_open=ehip.reshape(n,members),terminal_initial_speed=speed.reshape(n,members),training_supported=supported.reshape(n,members),target_outside_training_envelope=outside.reshape(n,members),training_cell_unique_blocks=count.reshape(n,members),history_digest=np.array(digests),scale=np.array(scale))
    assert np.array_equal(result['increments'][:,:,:18],old['increments'][:,:,:18])
    assert np.array_equal(result['increments'].reshape(N,24,2)[fallback],oldy[fallback]);return result

def main():
    check();assert read(OUT/'local_stage_decision.json')['joint_admitted'];assert not (OUT/'joint_generation_started.json').exists();st=time.perf_counter()
    parent_records=[r for r in read(CE1/'joint_rollout_manifest.json')['completed'] if r['arm']=='D'];reuse=[{**r,'path':rel(CE1/r['path']),'source_arm':'CE1_J-D','new_arm':'A'} for r in parent_records]
    save('joint_baseline_reuse.json',{'records':reuse,'no_new_forward_rows':0,'exact_first18_reused_for_all_new_arms':True,'parent_seal':binding(CE1/'seal_verification.json')})
    save('joint_generation_started.json',{'time':now(),'local_stage_decision':binding(OUT/'local_stage_decision.json'),'protocol':binding(OUT/'protocol.json'),'code':binding(Path(__file__)),'analysis_code':binding(CODE/'analyze_joint.py')});records=[];weights=[];device=bf.original_common.backend()
    for kind in ('reference','external_task0','external_task1'):
        c=archive(CE1/('evidence/joint_reference.npz' if kind=='reference' else f'evidence/{kind}.npz'))
        for fold in range(4):
            net,gt,scale,before=model.load_frozen(fold,device);subset=[r for r in parent_records if r['kind']==kind and r['fold']==fold]
            for arm in ('B','C','D'):
                adapter,_=model.load_adapter(fold,{'B':'A','C':'B','D':'C'}[arm],device)
                for r in subset:
                    assert binding(CE1/r['path'])==r['binding'];old=archive(CE1/r['path']);out=run(net,gt,adapter,scale,c,old,arm,fold,kind)
                    name=f'actual/joint/{kind}/{arm}/seed{r["seed"]}_fold{fold}_batch{r["offset"]}.npz';npz(name,**out)
                    records.append({'kind':kind,'arm':arm,'seed':r['seed'],'fold':fold,'offset':r['offset'],'path':name,'queries':r['queries'],'members':r['members'],'ticks':24,'new_ticks':6,'fallback_paths':int(out['fallback'].sum()),'source_parent':rel(CE1/r['path']),'source_binding':r['binding'],'binding':binding(OUT/name)});save('joint_rollout_manifest.json',{'status':'RUNNING','completed':records,'weights':weights})
                print(json.dumps({'joint':kind,'fold':fold,'arm':arm,'closed_rows':read(OUT/'resource_ledger.json')['closed_loop_rows']}),flush=True)
            after=model.parent().hashes(net,gt);assert before==after;weights.append({'kind':kind,'fold':fold,'before':before,'after':after})
    save('joint_rollout_manifest.json',{'status':'COMPLETE','completed':records,'weights':weights,'prefix18_exact':True,'no_planning_resampling_or_correction':True,'all_fallbacks_retained':True,'sampling_tapes':'Exact saved CE1 final-block uniform/normal and category uniform'});timing('terminal_execution',st)

if __name__=='__main__':main()
