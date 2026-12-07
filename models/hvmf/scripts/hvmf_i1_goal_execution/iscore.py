"""Frozen motion operators, source-unit signals, and equal-participant reductions."""
from icommon import *
import importlib.util
from scipy.stats import wasserstein_distance
spec=importlib.util.spec_from_file_location('e1_analysis_helpers',ROOT/'scripts/hvmf_e1_conditional_execution/analyze.py');eh=importlib.util.module_from_spec(spec);spec.loader.exec_module(eh)
signals=eh.signals

def prediction(kind,arm,seed):
    c=cohort(kind)
    if arm=='H':return c['human'][:,None]
    if arm in ['CM','G','FEEDBACK_LEGACY','FEEDBACK_GOAL']:
        if kind=='instant_low':
            sources=[(cohort(k),archive(OUT/f'predictions/{k}/{arm}/seed{seed}.npz',['increments'])['increments']) for k in ['early_low','adjacent_low']];lookup={q:y[i] for cc,y in sources for i,q in enumerate(cc['query_id'])};return np.stack([lookup[q] for q in c['query_id']])
        return archive(OUT/f'predictions/{kind}/{arm}/seed{seed}.npz',['increments'])['increments']
    if arm=='A':
        if kind=='short':return eh.prediction(kind,arm,seed)['increments']
        a=archive(bf.V13/f'targeted/predictions/seed{seed}.npz',['query_id','A_increments']);lookup={q:i for i,q in enumerate(a['query_id'])};return a['A_increments'][[lookup[q] for q in c['query_id']]]
    return e.old_predictions(kind,arm,seed)['increments']

def energy(h,y):
    n,m,t,_=y.shape;z=np.concatenate([np.broadcast_to(h[:,None,-2:],(n,m,2,2)),y],2);ds=[z[:,:,i:i+t] for i in range(3)];ind=sum(np.sum(d*d,-1) for d in ds);cross=2*sum(np.sum(ds[i]*ds[j],-1) for i,j in [(0,1),(0,2),(1,2)]);ch=np.sum(sum(ds)**2,-1);length=sum(np.linalg.norm(d,axis=-1) for d in ds);ratio=np.divide(np.sqrt(ch),length,out=np.full(ch.shape,np.nan),where=length>0);res=float(np.max(abs(ind+cross-ch)));assert res<1e-12
    return {'individual_energy':ind,'cross_energy':cross,'chord_energy':ch,'cancellation_ratio':ratio,'zero_total_length':(length==0).astype(float)},res

def extras(c,y,requested=None):
    s=signals(c['history'],y);n,m,t,_=y.shape;low=chord(c['history'],y)<=.05;g=goal(c['history'],y);want=goal(c['history'],c['human'])[:,0] if requested is None else requested;wanted=np.broadcast_to(want[:,None],(n,m));dest=np.isin(wanted,[0,1]);at=low[:,:,1:]==dest[:,:,None];cross=low[:,:,1:]!=low[:,:,:1];first=np.where(cross.any(2),cross.argmax(2)+1,t+1);transition=(low[:,:,1:]!=low[:,:,:-1]).sum(2);hold=np.cumprod(low[:,:,1:],2);reached=np.where(at.any(2),at.argmax(2)+1,t+1);duration=np.zeros((n,m),float)
    reached=np.where(low[:,:,0]==dest,0,reached)
    for j in range(t):duration+=((np.arange(t)[None,None,:]>=reached[:,:,None]-1)&np.cumprod(np.where(np.arange(t)[None,None,:]>=reached[:,:,None]-1,at,True),2))[:,:,j]
    ptable,pdup,prms=motion.fair_path(positions(c['history'],y),positions(c['history'],c['human'][:,None])[:,0]);stable,sdup,srms=motion.fair_path(s['speed'][...,None],np.linalg.norm(c['human'],axis=-1)[...,None]/.1);pf,ps,pe=ptable.T;sf,ss,se=stable.T
    out={'Cartesian_ES':pe,'Cartesian_fit':pf,'Cartesian_spread':ps,'speed_sequence_ES':se,'speed_sequence_fit':sf,'speed_sequence_spread':ss,'goal_completion':(g==wanted).astype(float),'terminal_goal_state':at[:,:,-1].astype(float),'first_crossing_rmt':np.minimum(first,t)*.1,'first_crossing_probability':cross.any(2).astype(float),'destination_dwell_after_first_reach':duration*.1,'transitions':transition,'reversal_probability':(transition>1).astype(float),'continuous_destination_fraction':at.mean(2),'full_goal_holding':at.all(2).astype(float),'low_survival_06':hold[:,:,-1],'first_exit_rmt':np.minimum(np.where((~low[:,:,1:]).any(2),(~low[:,:,1:]).argmax(2)+1,t+1),t)*.1,'exact_zero_increment_fraction':(np.linalg.norm(y,axis=-1)==0).mean(2),'increment_magnitude':np.linalg.norm(y,axis=-1).mean(2),'instant_low_fraction':(s['speed']<=.05).mean(2),'signed_speed_change':s['speed'][:,:,-1]-np.linalg.norm(c['history'][:,-1],axis=-1)[:,None]/.1,'within_member_speed_sd':s['speed'].std(2),'between_member_speed_sd':s['speed'].std(1).mean(1),'low_reentry':(low[:,:,1:]&(np.cumsum(~low[:,:,1:],2)>0)).any(2).astype(float),'boundary_acceleration':s['acceleration'][:,:,::6].mean(2),'boundary_jerk':s['jerk'][:,:,::6].mean(2)}
    out.update({'Cartesian_duplicate_fraction':pdup,'Cartesian_pair_RMS':prms,'speed_duplicate_fraction':sdup,'speed_pair_RMS':srms});out.update({f'realized_{name}':(g==k).astype(float) for k,name in enumerate(GOALS)})
    out.update({f'first_crossing_at_{j}':(first==j).astype(float) for j in range(1,t+2)})
    for name in ['speed','chord_speed','tangential_acceleration','acceleration','jerk','chord_direction_rate_abs']:
        for j in range(t):out[f'{name}_tick{j+1}']=s[name][:,:,j]
    en,res=energy(c['history'],y)
    for name,v in en.items():out[name+'_all']=v.mean(2);out[name+'_generated3to6']=mean(v[:,:,2:],2);out[name+'_realized_LOW']=mean(np.where(low[:,:,1:],v,np.nan),2)
    return out,s,{'low':low,'goal':g,'first_crossing':first,'transition_count':transition,'destination_dwell':duration*.1,**en,'energy_identity_residual':np.array(res)}

def groups(c,kind):
    g=goal(c['history'],c['human'][:,:6])[:,0];names=['ALL']+list(GOALS);masks=[np.ones(len(g),bool)]+[g==k for k in range(4)]
    if kind=='short':
        v=np.linalg.norm(c['history'][:,-3:].sum(1),axis=1)/.3;ss=np.searchsorted([.05,.15,.5],v,side='left');names+=['HISTORY_LOW','HISTORY_SLOW','HISTORY_MIDDLE','HISTORY_HIGH'];masks+=[ss==k for k in range(4)]
    return names,masks

def natural(c,y,masks,gate,exclude):
    bins=read(bf.OLD/'evidence/speed_direction_bins.json');names=list(archive(bf.V13/'evidence/motion_person.npz',['metric_names'])['metric_names']);values=np.full((len(masks),22,len(names)),np.nan);elig=np.zeros_like(values,bool);counts=np.zeros_like(values,np.int32)
    for fold in range(4):
        ix=np.flatnonzero(c['fold']==fold);hist=c['history'][ix];human=motion.evaluate(hp(hist),positions(hist,c['human'][ix,None]),bins[str(fold)]);res=motion.evaluate(hp(hist),positions(hist,y[ix]),bins[str(fold)]);fm=motion.feature_map(res);hm=motion.feature_map(human)
        for gi,mask in enumerate(masks):
          for pi,p in enumerate(PEOPLE):
            j=np.flatnonzero((c['person'][ix]==p)&mask[ix]);glob=ix[j]
            if not len(j):continue
            vv,ee,ss,qq=scoring.person_metrics(res,human,j);assert list(vv)==names;val=np.array(list(vv.values()));good=np.array(list(ee.values()))&(np.array(list(qq.values()))>=gate);good&=len(j)>=gate and len(set(c['segment'][glob]))>=2 and not(exclude and p=='WITHHELD_HISTORICAL_EXCLUSION')
            for ki,key in enumerate(names):
                raw=key[4:] if key.startswith('ABS_') else key;present=None
                if raw.startswith('recovery_'):good[ki]&=qq[key]>=30
                if raw in fm:
                    present=np.isfinite(fm[raw][j]).any(1)
                    if key.startswith('ABS_'):present&=np.isfinite(hm[raw][j]).any(1)
                elif key.startswith('W1_') and key[3:] in res['signals']:
                    present=np.isfinite(res['signals'][key[3:]][j]).any((1,2))&np.isfinite(human['signals'][key[3:]][j]).any((1,2))
                if present is not None:good[ki]&=present.sum()>=gate and len(set(c['segment'][glob[present]]))>=2
            values[gi,pi]=val;elig[gi,pi]=good;counts[gi,pi]=list(qq.values())
    return names,values,elig,counts

def compact(z):
    if isinstance(z,dict):return {k:compact(v) for k,v in z.items() if k!='per_person'}
    if isinstance(z,list):return [compact(v) for v in z]
    return z
