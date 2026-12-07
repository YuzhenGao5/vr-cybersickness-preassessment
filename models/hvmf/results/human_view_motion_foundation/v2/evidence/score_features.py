"""仅评分：固定0.1秒因果观测网格上的平移特征；不拟合或生成轨迹。"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import numpy as np
from scipy.signal import welch
from scipy.spatial.distance import pdist

DT=.1
LOW=.05
ACF_LAGS=(1,3,6,12)
FEATURE_NAMES=[
    'speed_mean','speed_sd','speed_q50','speed_q90','speed_q95','speed_max',
    'acceleration_mean','acceleration_rms','acceleration_q95','acceleration_max',
    'jerk_mean','jerk_rms','jerk_q95','jerk_q99','jerk_max',
    'tangential_acceleration_mean','accelerating_fraction','decelerating_fraction',
    'positive_acceleration_mean','negative_acceleration_magnitude_mean',
    'path_length','net_displacement','efficiency',
    'translation_heading_rate_mean','translation_heading_rate_q95','heading_valid_fraction',
    'curvature_mean','reversals_per_second',
    'seam_velocity_change','seam_acceleration_change','seam_jerk','first_three_jerk_max',
    'low_occupancy','low_entries_per_second','low_exits_per_second',
    'complete_dwell_mean','complete_dwell_count','current_low','history_low_left_censored',
    'current_low_restricted_exit','current_low_exit_observed','right_censored_low',
    'longest_observed_low','ends_low',
    'recovery_speed_mean','recovery_acceleration_mean','recovery_jerk_mean','recovery_speed_change',
    'speed_first_third','speed_last_third','speed_last_minus_first',
    *['speed_acf_lag'+str(k) for k in ACF_LAGS],
    *['tangential_acceleration_acf_lag'+str(k) for k in ACF_LAGS],
    'speed_psd_total','speed_psd_above2hz_fraction']
SIGNAL_NAMES=['speed','acceleration','jerk','tangential_acceleration','translation_heading_rate','curvature']

def finite_mean(x,axis=None):
    x=np.asarray(x,dtype=float)
    ok=np.isfinite(x)
    num=np.where(ok,x,0.).sum(axis=axis)
    count=ok.sum(axis=axis)
    return np.divide(num,count,out=np.full_like(np.asarray(num,dtype=float),np.nan),where=count>0)

def finite_quantile(x,q,axis=-1):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanquantile(np.where(np.isfinite(x),x,np.nan),q,axis=axis)

def acf(x,lag,atol=None):
    """段内Pearson；短窗和常量不伪造零相关。"""
    if x.shape[-1]<max(12,2*lag+1):return np.full(x.shape[:-1],np.nan)
    a=x[...,:-lag];b=x[...,lag:]
    aa=a-a.mean(axis=-1,keepdims=True);bb=b-b.mean(axis=-1,keepdims=True)
    den=np.sqrt((aa*aa).sum(axis=-1)*(bb*bb).sum(axis=-1))
    ta=1e-12*(1+np.abs(a).mean(axis=-1));tb=1e-12*(1+np.abs(b).mean(axis=-1))
    if atol is not None:ta=np.maximum(ta,atol);tb=np.maximum(tb,atol)
    ok=(a.std(axis=-1)>ta) & (b.std(axis=-1)>tb)
    return np.divide((aa*bb).sum(axis=-1),den,out=np.full(den.shape,np.nan),where=ok)

def derive(history,future):
    """history[N,21,2], future[N,M,H,2] -> features, signals, low, events。

    event行=(query,member,start,end_exclusive,observed_ticks,complete,onset_in_future,
             right_censored)。只有complete行的observed_ticks才是完整duration。
    """
    history=np.asarray(history,float);future=np.asarray(future,float)
    n,m,h,_=future.shape
    assert history.shape==(n,21,2) and h>=1
    hh=np.broadcast_to(history[:,None],(n,m,21,2))
    full=np.concatenate((hh,future),axis=2)
    # 绝对坐标相减的舍入误差不应被判成恒速轨迹的加减速事件。
    coordinate_scale=np.maximum(1.,np.max(np.abs(full),axis=(2,3)))
    velocity_roundoff=128*np.finfo(float).eps*coordinate_scale/DT
    acceleration_roundoff=velocity_roundoff/DT
    vv=np.diff(full,axis=2)/DT
    aa=np.diff(vv,axis=2)/DT
    jj=np.diff(aa,axis=2)/DT
    v=vv[:,:,20:];a=aa[:,:,19:];j=jj[:,:,18:]
    speed=np.linalg.norm(v,axis=-1)
    an=np.linalg.norm(a,axis=-1);jn=np.linalg.norm(j,axis=-1)
    oldspeed=np.linalg.norm(vv[:,:,19],axis=-1)
    tang=np.diff(np.concatenate((oldspeed[...,None],speed),axis=2),axis=2)/DT
    prevv=vv[:,:,19:-1];prevspeed=np.linalg.norm(prevv,axis=-1)
    angle=np.arctan2(prevv[...,0]*v[...,1]-prevv[...,1]*v[...,0],(prevv*v).sum(axis=-1))
    heading_valid=(speed>LOW)&(prevspeed>LOW)
    turn=np.where(heading_valid,np.abs(angle)/DT,np.nan)
    curvature=np.divide(np.abs(angle),.5*(speed+prevspeed)*DT,out=np.full(speed.shape,np.nan),where=heading_valid)
    chord=np.linalg.norm(full[:,:,3:]-full[:,:,:-3],axis=-1)/(3*DT)
    lowall=chord<=LOW
    low=lowall[:,:,18:]
    previous_low=lowall[:,:,17:-1]
    entries=low & ~previous_low
    exits=~low & previous_low
    history_left=lowall[:,:,:18].all(axis=2)
    current_low=lowall[:,:,17]
    feat={}
    for name,arr in [('speed',speed),('acceleration',an),('jerk',jn)]:
        feat[name+'_mean']=arr.mean(axis=2)
        feat[name+'_max']=arr.max(axis=2)
        feat[name+'_q95']=np.quantile(arr,.95,axis=2)
    feat['speed_sd']=speed.std(axis=2)
    feat['speed_q50']=np.quantile(speed,.5,axis=2);feat['speed_q90']=np.quantile(speed,.90,axis=2)
    feat['acceleration_rms']=np.sqrt((an*an).mean(axis=2))
    feat['jerk_rms']=np.sqrt((jn*jn).mean(axis=2));feat['jerk_q99']=np.quantile(jn,.99,axis=2)
    feat['tangential_acceleration_mean']=tang.mean(axis=2)
    positive=tang>acceleration_roundoff[...,None];negative=tang < -acceleration_roundoff[...,None]
    feat['accelerating_fraction']=positive.mean(axis=2);feat['decelerating_fraction']=negative.mean(axis=2)
    feat['positive_acceleration_mean']=finite_mean(np.where(positive,tang,np.nan),axis=2)
    feat['negative_acceleration_magnitude_mean']=finite_mean(np.where(negative,-tang,np.nan),axis=2)
    feat['path_length']=speed.sum(axis=2)*DT
    feat['net_displacement']=np.linalg.norm(future[:,:,-1]-history[:,None,-1],axis=-1)
    feat['efficiency']=np.divide(feat['net_displacement'],feat['path_length'],out=np.full((n,m),np.nan),where=feat['path_length']>1e-12)
    feat['translation_heading_rate_mean']=finite_mean(turn,axis=2)
    feat['translation_heading_rate_q95']=finite_quantile(turn,.95)
    feat['heading_valid_fraction']=heading_valid.mean(axis=2)
    feat['curvature_mean']=finite_mean(curvature,axis=2)
    feat['reversals_per_second']=((np.abs(angle)>np.pi/2)&heading_valid).sum(axis=2)/(h*DT)
    feat['seam_velocity_change']=np.linalg.norm(v[:,:,0]-vv[:,:,19],axis=-1)
    feat['seam_acceleration_change']=np.linalg.norm(a[:,:,0]-aa[:,:,18],axis=-1)
    feat['seam_jerk']=jn[:,:,0];feat['first_three_jerk_max']=jn[:,:,:min(3,h)].max(axis=2)
    feat['low_occupancy']=low.mean(axis=2)
    feat['low_entries_per_second']=entries.sum(axis=2)/(h*DT)
    feat['low_exits_per_second']=exits.sum(axis=2)/(h*DT)
    for name in ['complete_dwell_mean','current_low_restricted_exit','current_low_exit_observed','recovery_speed_mean','recovery_acceleration_mean','recovery_jerk_mean','recovery_speed_change']:
        feat[name]=np.full((n,m),np.nan)
    for name in ['complete_dwell_count','longest_observed_low']:
        feat[name]=np.zeros((n,m))
    feat['current_low']=current_low.astype(float)
    feat['history_low_left_censored']=history_left.astype(float)
    feat['right_censored_low']=low[:,:,-1].astype(float)
    feat['ends_low']=low[:,:,-1].astype(float)
    events=[]
    for ni in range(n):
        for mi in range(m):
            if not np.isfinite(future[ni,mi]).all():continue
            labels=low[ni,mi]
            changes=np.diff(np.r_[False,labels,False].astype(np.int8))
            starts=np.flatnonzero(changes==1);ends=np.flatnonzero(changes==-1)
            ds=[]
            for start,end in zip(starts,ends):
                onset=(start>0) or not current_low[ni,mi]
                complete=onset and end<h
                events.append((ni,mi,start,end,end-start,int(complete),int(onset),int(end==h)))
                if complete:ds.append((end-start)*DT)
                feat['longest_observed_low'][ni,mi]=max(feat['longest_observed_low'][ni,mi],(end-start)*DT)
            feat['complete_dwell_count'][ni,mi]=len(ds)
            if ds:feat['complete_dwell_mean'][ni,mi]=np.mean(ds)
            if current_low[ni,mi]:
                notlow=np.flatnonzero(~labels)
                feat['current_low_restricted_exit'][ni,mi]=(notlow[0]+1)*DT if len(notlow) else h*DT
                feat['current_low_exit_observed'][ni,mi]=bool(len(notlow))
            rec=[]
            for e in np.flatnonzero(exits[ni,mi]):
                if e+6<h:
                    sl=slice(e+1,e+7)
                    rec.append((speed[ni,mi,sl].mean(),an[ni,mi,sl].mean(),jn[ni,mi,sl].mean(),speed[ni,mi,e+6]-speed[ni,mi,e]))
            if rec:
                values=np.mean(rec,axis=0)
                for k,name in enumerate(['recovery_speed_mean','recovery_acceleration_mean','recovery_jerk_mean','recovery_speed_change']):feat[name][ni,mi]=values[k]
    third=max(1,h//3)
    feat['speed_first_third']=speed[:,:,:third].mean(axis=2)
    feat['speed_last_third']=speed[:,:,-third:].mean(axis=2)
    feat['speed_last_minus_first']=feat['speed_last_third']-feat['speed_first_third']
    for lag in ACF_LAGS:
        feat['speed_acf_lag'+str(lag)]=acf(speed,lag,velocity_roundoff)
        feat['tangential_acceleration_acf_lag'+str(lag)]=acf(tang,lag,acceleration_roundoff)
    freq=np.empty(0);psd=np.empty((n,m,0))
    if h>=36:
        freq,psd=welch(speed,fs=1/DT,nperseg=min(32,h),noverlap=min(32,h)//2,axis=2,detrend='constant',scaling='density')
        df=freq[1]-freq[0]
        total=psd.sum(axis=2)*df
        high=psd[:,:,freq>2].sum(axis=2)*df
        feat['speed_psd_total']=total
        feat['speed_psd_above2hz_fraction']=np.divide(high,total,out=np.full((n,m),np.nan),where=total>velocity_roundoff**2)
    else:
        feat['speed_psd_total']=np.full((n,m),np.nan)
        feat['speed_psd_above2hz_fraction']=np.full((n,m),np.nan)
    supported=np.isfinite(future).all(axis=(2,3))&np.isfinite(history).all(axis=(1,2))[:,None]
    features=np.stack([feat[x] for x in FEATURE_NAMES],axis=-1)
    features[~supported]=np.nan
    low_out=low.astype(float);low_out[~supported]=np.nan
    signals={'v':v,'a':a,'j':j,'speed':speed,'acceleration':an,'jerk':jn,'tangential_acceleration':tang,'translation_heading_rate':turn,'curvature':curvature}
    for arr in signals.values():arr[~supported]=np.nan
    return {'features':features,'signals':signals,'low':low_out,'events':np.asarray(events,dtype=np.int64).reshape(-1,8),'frequency':freq,'psd':psd,'supported':supported}

def fair_path(pred,truth):
    n,m,h,_=pred.shape
    fit=np.sqrt(((pred-truth[:,None])**2).sum(axis=-1).mean(axis=-1)).mean(axis=1)
    spread=np.zeros(n)
    duplicate=np.zeros(n);pair_rms=np.zeros(n)
    for i in range(n):
        if not np.isfinite(pred[i]).all():spread[i]=duplicate[i]=pair_rms[i]=np.nan;continue
        if m>1:
            pairs=pdist(pred[i].reshape(m,-1))/np.sqrt(h)
            spread[i]=.5*pairs.mean();duplicate[i]=(pairs==0).mean();pair_rms[i]=np.sqrt((pairs*pairs).mean())
    return np.stack([fit,spread,fit-spread],axis=-1),duplicate,pair_rms

def scalar_crps(samples,truth):
    """每query聚合所有剩余时点/坐标，不将对角项放回spread。"""
    n,m=samples.shape[:2]
    fit=np.abs(samples-truth[:,None]).reshape(n,m,-1).mean(axis=(1,2))
    spread=np.zeros(n)
    if m>1:
        ss=np.sort(samples,axis=1).reshape(n,m,-1)
        coeff=(2*np.arange(m)-m+1)[None,:,None]
        spread=(ss*coeff).sum(axis=1).mean(axis=1)/(m*(m-1))
    return fit-spread

def interval_coverage(samples,truth):
    lo,hi=np.quantile(samples,[.05,.95],axis=1,method='linear')
    n=len(samples)
    return (((truth>=lo)&(truth<=hi)).reshape(n,-1).mean(axis=1),(hi-lo).reshape(n,-1).mean(axis=1))
