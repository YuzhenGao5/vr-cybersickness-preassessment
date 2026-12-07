"""Local frozen-output analysis. Original motion operators; no neural runtime."""
from ecommon import *
import csv,gc
PRINCIPAL=['speed_sequence_ES','W1_tangential_acceleration','W1_acceleration','W1_jerk']
EXTRA=['Cartesian_ES','Cartesian_fit','Cartesian_spread','speed_sequence_fit','speed_sequence_spread','completion','delta_chord','under_response','overshoot_vs_human_endpoint','infeasible_decrease','all_blocks_complete','low_survival_06','first_exit_rmt_06','low_reentry_06','instant_low_fraction','within_member_speed_sd','between_member_speed_sd','signed_progress','boundary_acceleration','boundary_jerk']+[f'realized_{k}' for k in LABELS]+[f'progress_step{i}' for i in range(1,7)]
FOCUS=PRINCIPAL+EXTRA+['speed_mean','speed_sd','acceleration_mean','jerk_mean','jerk_q95','jerk_q99','tangential_acceleration_mean','acceleration_sign_switch_fraction','speed_acf_lag1','speed_acf_lag3','speed_acf_lag6','speed_acf_lag12','acceleration_acf_lag1','acceleration_acf_lag3','acceleration_acf_lag6','acceleration_acf_lag12','acceleration_complete_duration_mean','deceleration_complete_duration_mean','W1_complete_acceleration_duration','W1_complete_deceleration_duration','tangential_psd_above2hz_fraction','low_fraction','current_low','recovery_speed_mean','recovery_acceleration_mean','recovery_jerk_mean','recovery_speed_change','W1_speed','W1_chord_direction_rate_abs','W1_lateral_acceleration_abs','ABS_speed_direction_joint_total_variation','chord_direction_valid_fraction','chord_direction_pair_valid_fraction','chord_direction_rate_abs_mean','chord_direction_corr_lag1','chord_direction_corr_lag3','W1_seam_acceleration','W1_seam_jerk','seam_acceleration','seam_jerk','interior_acceleration_mean','interior_jerk_mean']
def compact(x):
    if isinstance(x,dict):return {k:compact(v) for k,v in x.items() if k!='per_person'}
    if isinstance(x,list):return [compact(v) for v in x]
    return x
def prediction(kind,arm,seed):
    c=cohort(kind)
    if arm=='H':return {'increments':c['human'][:,None]}
    if kind=='long':return archive(OUT/f'predictions/{arm}/seed{seed}.npz',['increments','condition','phase'])
    if arm=='A':
        a=archive(bf.V13/f'predictions/seed{seed}.npz',['query_id','history','paths']);lookup={q:i for i,q in enumerate(a['query_id'])};ix=[lookup[q] for q in c['query_id']];paths=a['paths'][ix,:,:c['human'].shape[1]];return {'increments':np.diff(np.concatenate([np.broadcast_to(a['history'][ix,None,-1:],(len(ix),16,1,2)),paths],2),axis=2)}
    return old_predictions(kind,arm,seed)
def signals(h,y):
    n,m,t,_=y.shape;full=np.concatenate([np.broadcast_to(h[:,None],(n,m,20,2)),y],2);v=full/.1;speed=np.linalg.norm(v,axis=-1);acc=np.diff(v,axis=2)/.1;jerk=np.diff(acc,axis=2)/.1;scalar=np.diff(speed,axis=2)/.1;chord=(full[:,:,18:18+t]+full[:,:,19:19+t]+full[:,:,20:20+t])/.3;cs=np.linalg.norm(chord,axis=-1);prev=(full[:,:,17:17+t]+full[:,:,18:18+t]+full[:,:,19:19+t])/.3;pcs=np.linalg.norm(prev,axis=-1);angles=np.arctan2(chord[...,1],chord[...,0]);pa=np.arctan2(prev[...,1],prev[...,0]);rate=np.where((cs>.05)&(pcs>.05),motion.wrap_angle(angles-pa)/.1,np.nan)
    return {'speed':speed[:,:,20:],'tangential_acceleration':scalar[:,:,19:],'acceleration':np.linalg.norm(acc[:,:,19:],axis=-1),'jerk':np.linalg.norm(jerk[:,:,18:],axis=-1),'chord_speed':cs,'chord_direction_rate':rate,'chord_direction_rate_abs':abs(rate)}
def extras(c,y,s):
    n,m,h,_=y.shape;blocks=h//6;truelab=c['labels'][:,:blocks];full=np.concatenate([np.broadcast_to(c['history'][:,None],(n,m,20,2)),y],2);start=np.stack([np.linalg.norm(full[:,:,17+6*b:20+6*b].sum(2),axis=-1)/.3 for b in range(blocks)],2);progress=s['chord_speed'][:,:,:blocks*6].reshape(n,m,blocks,6)-start[:,:,:,None];delta=progress[:,:,:,-1];real=np.where(delta<-.025,0,np.where(delta>.025,2,1));want=np.broadcast_to(truelab[:,None],real.shape);done=real==want;humanend=c['human_block_delta'][:,:blocks,None].transpose(0,2,1);under=np.where(want==0,np.maximum(0,delta+.025),np.where(want==2,np.maximum(0,.025-delta),np.maximum(0,abs(delta)-.025)));over=np.where(want==0,np.maximum(0,humanend-delta),np.where(want==2,np.maximum(0,delta-humanend),np.maximum(0,abs(delta)-.025)))
    pf,ps,pe=motion.fair_path(positions(c['history'],y),positions(c['history'],c['human'][:,None])[:,0])[0].T;sf,ss,se=motion.fair_path(s['speed'][...,None],(np.linalg.norm(c['human'],axis=-1)/.1)[...,None])[0].T;low=s['chord_speed'][:,:,:6]<=.05;surv=np.cumprod(low,2);exitstep=np.minimum(np.where(low,100,np.arange(1,7)).min(2),6);out={'Cartesian_ES':pe,'Cartesian_fit':pf,'Cartesian_spread':ps,'speed_sequence_ES':se,'speed_sequence_fit':sf,'speed_sequence_spread':ss,'completion':done.mean(2),'delta_chord':delta.mean(2),'under_response':under.mean(2),'overshoot_vs_human_endpoint':over.mean(2),'infeasible_decrease':((want==0)&(start<=.025)).mean(2),'all_blocks_complete':done.all(2).astype(float),'low_survival_06':surv[:,:,-1],'first_exit_rmt_06':exitstep*.1,'low_reentry_06':(low&(np.cumsum(~low,2)>0)).mean(2),'instant_low_fraction':(s['speed']<=.05).mean(2),'within_member_speed_sd':s['speed'].std(2),'between_member_speed_sd':s['speed'].std(1).mean(1),'signed_progress':(progress*np.where(want==0,-1,np.where(want==2,1,0))[...,None]).mean((2,3)),'boundary_acceleration':s['acceleration'][:,:,::6].mean(2),'boundary_jerk':s['jerk'][:,:,::6].mean(2)}
    out.update({f'realized_{label}':(real==k).mean(2) for k,label in enumerate(LABELS)});out.update({f'progress_step{i+1}':progress[:,:,:,i].mean(2) for i in range(6)})
    return out,{'progress':progress,'realized':real,'delta':delta,'start_chord':start,'completion':done,'infeasible_decrease':(want==0)&(start<=.025)}
def main():
    check();st=time.perf_counter();ct=time.process_time();assert not (OUT/'analysis_complete.json').exists();bins=read(bf.OLD/'evidence/speed_direction_bins.json');allrows=[];summaries={};completion={};lowresults={};schedule_results={};names0=list(archive(bf.V13/'evidence/motion_person.npz',['metric_names'])['metric_names']);names=names0+['speed_sequence_ES']+EXTRA
    assert len(names)==len(set(names));csvpath=OUT/'per_person_metrics.csv';f=csvpath.open('w',encoding='utf8',newline='');writer=csv.writer(f);writer.writerow(['cohort','group','arm','seed','person','metric','value','eligible','samples','queries'])
    for kind in ['short','long','ten','early_low','adjacent_low','instant_low']:
        c=cohort(kind);n=len(c['person']);groups=['ALL']+([] if kind=='ten' else list(LABELS));masks=[np.ones(n,bool)]+([] if kind=='ten' else [c['labels'][:,0]==k for k in range(3)]);arms=['H','D'] if kind=='ten' else ['H','A','D','C'] if kind=='short' else ['H','D','C'];gate=30 if 'low' in kind else 5;exclude=kind in ['early_low','instant_low'];values=np.full((len(arms),3,len(groups),22,len(names)),np.nan);eligible=np.zeros_like(values,bool);counts=np.zeros_like(values,np.int32);queries=np.zeros_like(values,np.int32);blockrows=[]
        for ai,arm in enumerate(arms):
            for si,seed in enumerate(SEEDS if arm!='H' else [1701]):
                y=prediction(kind,arm,seed)['increments'];sg=signals(c['history'],y);ex,block=extras(c,y,sg);featcache={};eventcache={};support_cache={};
                for fold in range(4):
                    ix=np.flatnonzero(c['fold']==fold);hh=hp(c['history'][ix]);human=motion.evaluate(hh,positions(c['history'][ix],c['human'][ix,None]),bins[str(fold)]);res=human if arm=='H' else motion.evaluate(hh,positions(c['history'][ix],y[ix]),bins[str(fold)]);fm=motion.feature_map(res)
                    for key,x in fm.items():
                        if key not in featcache:featcache[key]=np.full((n,y.shape[1]),np.nan)
                        featcache[key][ix]=x
                    for key,x in res['events'].items():
                        if len(x):xx=x.copy();xx[:,0]=ix[xx[:,0].astype(int)];eventcache.setdefault(key,[]).append(xx)
                    for gi,mask in enumerate(masks):
                        for pi,p in enumerate(PEOPLE):
                            j=np.flatnonzero((c['person'][ix]==p)&mask[ix]);glob=ix[j]
                            if not len(j):continue
                            vv,ee,ss,qq=scoring.person_metrics(res,human,j);assert list(vv)==names0;validperson=len(j)>=gate and len(set(c['segment'][glob]))>=2 and not(exclude and p=='WITHHELD_HISTORICAL_EXCLUSION');val=np.array(list(vv.values()));good=np.array(list(ee.values()))&validperson&(np.array(list(qq.values()))>=gate)
                            # Availability must come from contributing anchors in >=2 segments.
                            for ki,key in enumerate(names0):
                                rawkey=key[4:] if key.startswith('ABS_') else key
                                if rawkey.startswith('recovery_'):good[ki] &= qq[key]>=30
                                if rawkey in fm:
                                    present=np.isfinite(fm[rawkey][j]).any(1)
                                    if key.startswith('ABS_'):present &= np.isfinite(motion.feature_map(human)[rawkey][j]).any(1)
                                    good[ki] &= len(set(c['segment'][glob[present]]))>=2
                            values[ai,si,gi,pi,:len(names0)]=val;eligible[ai,si,gi,pi,:len(names0)]=good;counts[ai,si,gi,pi,:len(names0)]=list(ss.values());queries[ai,si,gi,pi,:len(names0)]=list(qq.values())
                for gi,mask in enumerate(masks):
                    for ki,key in enumerate(names[len(names0):],len(names0)):
                        pp=pm(ex[key],c,mask,gate,exclude);values[ai,si,gi,:,ki]=pp;eligible[ai,si,gi,:,ki]=np.isfinite(pp);queries[ai,si,gi,:,ki]=support(c,mask,gate,exclude)[1][:,0]
                npz(f'evidence/signals_{kind}_{arm}_{seed}.npz',query_id=c['query_id'],**sg,**{'feature_'+k:v for k,v in featcache.items()},**{'event_'+k:np.concatenate(v) for k,v in eventcache.items()},**{'block_'+k:v for k,v in block.items()})
                if kind=='long':
                    for bi in range(4):
                        for labeli,label in enumerate(LABELS):
                            mask=c['labels'][:,bi]==labeli;stats={key:ci(pm(block[key][:,:,bi],c,mask,5)) for key in ['completion','delta','start_chord','infeasible_decrease']};progress=np.stack([pm(block['progress'][:,:,bi,t],c,mask,5) for t in range(6)],1);blockrows.append({'arm':arm,'seed':seed,'block':bi,'condition':label,'target_count':int(mask.sum()),'stats':compact(stats),'progress_per_person':progress})
                print(json.dumps({'scored':kind,'arm':arm,'seed':seed}),flush=True);del sg,featcache,eventcache;gc.collect()
            if arm=='H':values[ai,1:]=values[ai,0];eligible[ai,1:]=eligible[ai,0];counts[ai,1:]=counts[ai,0];queries[ai,1:]=queries[ai,0]
        npz(f'evidence/person_{kind}.npz',arms=np.array(arms),seeds=SEEDS,groups=np.array(groups),people=np.array(PEOPLE),metrics=np.array(names),values=values,eligible=eligible,counts=counts,queries=queries)
        for ai,arm in enumerate(arms):
            for si,seed in enumerate(SEEDS if arm!='H' else [1701]):
                for gi,group in enumerate(groups):
                    for pi,p in enumerate(PEOPLE):
                        writer.writerows((kind,group,arm,seed,p,key,values[ai,si,gi,pi,ki] if np.isfinite(values[ai,si,gi,pi,ki]) else '',int(eligible[ai,si,gi,pi,ki]),counts[ai,si,gi,pi,ki],queries[ai,si,gi,pi,ki]) for ki,key in enumerate(names))
        rows=[]
        for gi,group in enumerate(groups):
            for ki,key in enumerate(names):
                if key not in FOCUS and not (key.startswith('ABS_') and key[4:] in FOCUS):continue
                vv=np.where(eligible[:,:,gi,:,ki],values[:,:,gi,:,ki],np.nan);levels={arm:ci(np.where(np.isfinite(vv[ai]).all(0),mean(vv[ai],0),np.nan)) for ai,arm in enumerate(arms)};row={'group':group,'metric':key,'levels':levels,'gap_metric':key.startswith(('W1_','ABS_')) or key.endswith('_ES')}
                if 'C' in arms:row['C_minus_D']=compare(vv[arms.index('D')],vv[arms.index('C')])
                if 'A' in arms:row['C_minus_A']=compare(vv[arms.index('A')],vv[arms.index('C')])
                if key in ['speed_mean','acceleration_mean','jerk_mean','instant_low_fraction','within_member_speed_sd','acceleration_sign_switch_fraction','tangential_psd_above2hz_fraction']:row['D_minus_H']=compare(vv[0],vv[arms.index('D')]);row['C_minus_H']=compare(vv[0],vv[arms.index('C')]) if 'C' in arms else None
                rows.append(compact(row))
        summaries[kind]=rows;completion[kind]=[r for r in rows if r['metric'] in ['completion','delta_chord','under_response','overshoot_vs_human_endpoint','infeasible_decrease','all_blocks_complete'] or r['metric'].startswith(('progress_step','realized_'))];lowresults[kind]=[r for r in rows if r['metric'].startswith(('low','first_exit','instant_low','recovery','ABS_recovery'))];schedule_results[kind]=blockrows
        print(json.dumps({'cohort_complete':kind,'groups':groups}),flush=True)
    f.close();save('short_condition_execution.json',{'results':summaries['short'],'A_note':'Historical V1.3 A; B-neutral algebraically identical to A, no new inference.','human_completion':'Tautological under retrospective label definition; no human controllability claim.'});save('natural_motion_execution_results.json',summaries);save('continuous_schedule_results.json',{'results':summaries['long'],'per_block':schedule_results['long'],'first_label_groups':'Aggregate whole trajectory grouped by first human label only; per_block uses each actual scheduled label.','later_infeasibility':'Retained; not masked/replaced.'});save('condition_completion_results.json',completion);save('low_holding_recovery_results.json',{'results':lowresults,'primary_WITHHELD_HISTORICAL_EXCLUSION_excluded':['early_low','instant_low'],'rare_gate':30,'short_recovery':'Six-step horizon cannot measure original recovery profiles requiring exit plus six follow-up steps; do not infer RESUME.','ten_recovery':'Descriptive autonomous 10s original event operators; no known-condition10s output.'});save('analysis_complete.json',{'status':'COMPLETE','cohorts':list(summaries),'full_metrics':names,'new_inference':0});timed('motion_analysis',st,ct)
if __name__=='__main__':main()
