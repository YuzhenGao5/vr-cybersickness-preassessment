"""MCL1 macro execution: unchanged full-batch J1/S1/J2, learned conditional density."""
from mcommon import *
legacy_common=old();STAGES=legacy_common.STAGES
speed=legacy_common.speed;goal_class=legacy_common.goal_class;inside=legacy_common.inside
load_models_module=legacy_common.load_models_module
sys.path.insert(0,str(ROOT/'scripts/hvmf_bva3'))
from continuity_model import sample as continuity_sample,load as load_continuity

from resource import Resource
SEED='HVMF-BVA3/macro/v1'
FORMAL=379*8*24*4;TECHNICAL=0
def module():
 sys.path.insert(0,str(ROOT/'scripts/hvmf_stage2_t2j2'))
 p=ROOT/'scripts/hvmf_stage2_t2j2/generate.py';s=importlib.util.spec_from_file_location('MCL1_readonly_macro_J2',p)
 g=importlib.util.module_from_spec(s);sys.modules[s.name]=g;s.loader.exec_module(g);return g
def cohort():
 c=arrays(BASE/STAGES['S1']/'evidence/joint_reference.npz');c['original_block_id']=c['query_id'].copy();return c
def seed(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'little')

def tapes(g,query,legacy=False):
    N=len(query)*8
    if legacy:
        u,e=g.macro_tapes(query)
        cat=np.stack([g.old.old.oldgen.category(1701,query.tolist(),8,k) for k in range(4)],1)
        su=np.stack([g.old.old.subgoal_uniform(1701,query.tolist(),8,k) for k in range(4)],1)
        sp=[g.sgen.spatial_tape(query,8,k) for k in range(4)]
        return u,e,cat,su,np.stack([x[0] for x in sp],1),np.stack([x[1] for x in sp],1)
    rr=[np.random.Generator(np.random.PCG64(seed(f'{SEED}/executor/{q}/member/{j}'))) for q in query for j in range(8)]
    u=np.empty((N,24));e=np.empty((N,24,2))
    for t in range(24):
        for i,r in enumerate(rr):u[i,t]=r.random();e[i,t]=r.standard_normal(2)
    cat=np.empty((N,4));su=np.empty((N,4,2));pu=np.empty((N,4));pn=np.empty((N,4,2))
    for i,(q,j) in enumerate((q,j) for q in query for j in range(8)):
        for k in range(4):
            cat[i,k]=np.random.Generator(np.random.PCG64(seed(f'{SEED}/organizer/{q}/{j}/{k}'))).random()
            su[i,k]=np.random.Generator(np.random.PCG64(seed(f'{SEED}/speed_head/{q}/{j}/{k}'))).random(2)
            r=np.random.Generator(np.random.PCG64(seed(f'{SEED}/spatial_head/{q}/{j}/{k}')))
            pu[i,k]=r.random();pn[i,k]=r.standard_normal(2)
    return u,e,cat,su,pu,pn

class Runner:
    def __init__(self,g):
        import torch
        self.g=g;self.torch=torch;torch.set_num_threads(1)
        self.device=g.bf.original_common.backend()
        self.resource=Resource(cpu_cap=600,wall_cap=900)
        self.rows={scope:{k:0 for k in ['sampled','encoder','blind','S1','J2','speed_head','spatial_head','organizer']} for scope in ['technical','formal']}
        self.records=[];self.weights=[]
    def count(self,scope,key,n):
        r=self.rows[scope];r[key]+=n
        cap=TECHNICAL if scope=='technical' else FORMAL
        assert r[key]<=cap//6 if key in ['speed_head','spatial_head','organizer'] else r[key]<=cap
    def load(self,fold):
        g=self.g
        net,gt,scale,before=g.m.load_frozen(fold,self.device)
        blind=g.sgen.m.parent.load_adapter(fold,'B',self.device)[0]
        spatial=g.sgen.m.load_adapter(fold,'C',self.device)[0]
        joint=g.m.load_adapter(fold,'J',self.device)[0]
        sphead=g.sp.load_head(fold,'B',self.device)[0];speedhead=g.mid.load_head(fold,'C',self.device)[0]
        models=dict(net=net,gt=gt,blind=blind,spatial=spatial,joint=joint,sphead=sphead,speedhead=speedhead)
        for model in models.values():model.eval().requires_grad_(False)
        return models,scale,before
    def run(self,models,scale,c,ids,fold,arm,scope,legacy=False):
        g=self.g;torch=self.torch;N=len(ids)*8;n=len(ids);rep=lambda k:np.repeat(c[k][ids],8,axis=0)
        prefix=rep('history').copy();G=rep('macro_target');lo=rep('lower');hi=rep('upper');lop=rep('lower_open');hip=rep('upper_open')
        uniform,eps,cat,su,pu,pn=tapes(g,c['query_id'][ids],legacy)
        normal=eps.copy()
        if arm=='AR1':
            for t in range(1,24):normal[:,t]=.5*normal[:,t-1]+np.sqrt(.75)*eps[:,t]
        ticks={};blocks=[];digests=[]
        with torch.inference_mode():
            for k in range(4):
                self.resource.check(torch)
                x=g.go.features(prefix,lo,hi,24-6*k,lop,hip);v=g.m.causal_speed(prefix)
                total=prefix[:,20:].sum(1);remaining=G-total
                extra=g.mid.extra_features(prefix,G,remaining,24-6*k);ox=g.mid.organizer_features(x,extra)
                p0=g.old.old.oldgen.maskprob(g.mid.probabilities(fold,'C',ox),x[:,0],fold);self.count(scope,'organizer',N)
                p=p0.copy();feasible=np.ones((N,12),bool);mass=np.ones(N);fallback=np.zeros(N,bool)
                if k==3:
                    feasible=g.compatible_interval(v[:,None],np.arange(12)[None,:],lo[:,None],hi[:,None],lop[:,None],hip[:,None])[4]
                    p=np.where(feasible,p,0);mass=p.sum(1);fallback=mass<=0
                    p[~fallback]/=mass[~fallback,None];p[fallback]=p0[fallback]
                a=(cat[:,k,None]>p.cumsum(1)).sum(1);assert (a<12).all()
                legal=g.sgen.center_bounds(v,a)[4]
                sx=g.mid.speed_features(x,a,extra)
                assert np.isfinite(sx).all()
                rr=models['speedhead'](torch.as_tensor(sx,dtype=torch.float32,device=self.device))
                self.count(scope,'speed_head',N);speedraw=rr.cpu().numpy()
                sr=np.full((N,3,3),np.nan);sr[legal]=speedraw[legal]
                goal=np.full(N,np.nan);sc=np.full(N,-1,int)
                if legal.any():
                    goal[legal],detail=g.old.sm.sample_numpy(sr[legal],v[legal],a[legal],models['speedhead'].target_scale,su[legal,k,0],su[legal,k,1]);sc[legal]=detail['component']
                learned=goal.copy();active=np.zeros(N,bool)
                if k==3:
                    _,_,_,_,valid,representative=g.compatible_interval(v,a,lo,hi,lop,hip)
                    active=valid&~fallback;goal[active]=representative[active];fallback|=~valid
                assert g.sgen.center_legal(v[legal],a[legal],goal[legal]).all()
                hx=g.sp.features(x,a,np.where(legal,goal,0),G,remaining)
                assert np.isfinite(hx).all()
                rr=models['sphead'](torch.as_tensor(hx,device=self.device))
                self.count(scope,'spatial_head',N);spraw=rr.cpu().numpy()
                predict=legal&~active;pos=np.full((N,2),np.nan);hr=np.full((N,3,6),np.nan);pc=np.full(N,-1,int)
                if predict.any():
                    hr[predict]=spraw[predict]
                    yy,cc=g.bf.original_model.sample_numpy(rr[predict],pu[predict,k],pn[predict,k])
                    pos[predict]=yy*models['sphead'].target_scale;pc[predict]=cc
                pos[active]=remaining[active]
                assert np.isfinite(goal[legal]).all() and np.isfinite(pos[legal]).all()
                initial=prefix[:,-20:].copy();acc=np.zeros((N,2));blockys=[]
                for phase in range(6):
                    t=k*6+phase;history=prefix[:,-20:]
                    digests.append(hashlib.sha256(np.ascontiguousarray(history).tobytes()).hexdigest())
                    h,base=g.m.encode_gt(models['net'],models['gt'],scale,history,a,phase);self.count(scope,'encoder',N)
                    speed,gap,count=g.m.causal_interval(prefix,lo,hi,lop,hip)
                    feat=g.m.features(h,a,phase,speed,np.where(legal,goal,0),np.where(legal[:,None],pos,0),acc,lo,hi,lop,hip,np.full(N,3),count,signed_distance=gap)
                    assert torch.isfinite(feat).all() and torch.isfinite(base).all()
                    rawb=models['blind'](feat[:,:44],base);raws=models['spatial'](feat[:,:48],base);rawj=models['joint'](feat,base)
                    for name in ('blind','S1','J2'):self.count(scope,name,N)
                    mask=torch.as_tensor(legal,device=self.device)
                    raw=torch.where(mask[:,None,None],raws if k<3 else rawj,rawb)
                    assert torch.isfinite(rawb).all() and torch.isfinite(raws).all() and torch.isfinite(rawj).all()
                    y,comp,adapted=continuity_sample(continuity,history,raw,scale,uniform[:,t],normal[:,t],g.bf.original_model);self.count(scope,'sampled',N)
                    if not np.isfinite(y).all():
                        npz('macro_actual/nonfinite_failure.npz',indices=ids,history=prefix,raw=raw.cpu().numpy(),increments=y)
                        raise FloatingPointError('Nonfinite raw sample saved; no retry.')
                    before=acc.copy();acc+=y;prefix=np.concatenate([prefix,y[:,None]],1);blockys.append(y)
                    vals=dict(increments=y,raw=raw.cpu().numpy(),GT_raw=base.cpu().numpy(),adapter_features=feat.cpu().numpy(),
                         uniform=uniform[:,t],normal=normal[:,t],iid_normal=eps[:,t],component=comp,
                         chord_speed=g.m.causal_speed(prefix),local_accumulated_before=before,
                         request_lower=lo,request_upper=hi,request_lower_open=lop,request_upper_open=hip)
                    vals.update(adapted)
                    for name,val in vals.items():ticks.setdefault(name,[]).append(val)
                yy=np.stack(blockys,1);real=g.legacy.goal(initial,yy)[:,0]*3+g.bf.labels(initial,yy)[0]
                blocks.append(dict(features=x,extra_features=extra,organizer_features=ox,original_probabilities=p0,probabilities=p,
                    categorical_uniform=cat[:,k],original_class=(cat[:,k,None]>p0.cumsum(1)).sum(1),executed_class=a,realized_class=real,
                    target_center=goal,learned_speed_target=learned,spatial_target=pos,
                    empty_endpoint_fallback=~legal,terminal_inheritance_active=active,compatibility_mask=feasible,
                    masked_probability_mass=1-mass,terminal_compatibility_fallback=fallback,
                    speed_head_features=sx,speed_head_raw=sr,speed_head_raw_full=speedraw,subgoal_uniform=su[:,k],subgoal_component=sc,
                    spatial_head_features=hx,spatial_head_raw=hr,spatial_head_raw_full=spraw,spatial_uniform=pu[:,k],spatial_normal=pn[:,k],spatial_component=pc,
                    macro_accumulated_before=total,macro_remaining_before=remaining,block_initial_speed=v,actual_local_displacement=acc,
                    used_spatial_adapter=legal&(k<3),used_joint_adapter=legal&(k==3)))
        result={k:np.stack(v,1).reshape((n,8,24)+v[0].shape[1:]) for k,v in ticks.items()}
        result.update({k:np.stack([b[k] for b in blocks],1).reshape((n,8,4)+blocks[0][k].shape[1:]) for k in blocks[0]})
        result.update(indices=ids,query_id=c['query_id'][ids],macro_target=c['macro_target'][ids],scale=np.array(scale),history_digest=np.array(digests))
        self.resource.check(torch);return result

def main():
 global continuity
 check();assert read(OUT/'training_manifest.json')['status']=='COMPLETE';assert not (OUT/'macro_runtime.json').exists()
 g=module();c=cohort();r=Runner(g)
 for fold in range(4):
  models,scale,before=r.load(fold);ids0=np.flatnonzero(c['fold']==fold)
  for off in range(0,len(ids0),32):
   ids=ids0[off:off+32]
   for arm in ARMS:
    continuity=load_continuity(fold,arm,r.device)
    z=r.run(models,scale,c,ids,fold,arm,'formal')
    oldz=arrays(BVA3/f'macro_actual/IID/fold{fold}_batch{off}.npz')
    for k in ['uniform','normal','categorical_uniform','subgoal_uniform','spatial_uniform','spatial_normal']:assert np.array_equal(z[k],oldz[k]),k
    path=f'macro_actual/{arm}/fold{fold}_batch{off}.npz';npz(path,**z)
    r.records.append(dict(arm=arm,fold=fold,offset=off,queries=len(ids),members=8,ticks=24,path=path,binding=binding(OUT/path)))
   save('macro_runtime.json',dict(status='RUNNING',completed=r.records,rows=r.rows,baseline_root=str(BVA3),resources=r.resource.check(r.torch)))
  assert before==g.m.hashes(models['net'],models['gt']);r.weights.append(dict(fold=fold,before=before,after=g.m.hashes(models['net'],models['gt'])))
  print(json.dumps({'macro_fold':fold,'rows':r.rows,'seconds':r.resource.check(r.torch)['wall_seconds']}),flush=True)
 for k,value in r.rows['formal'].items():assert value==(FORMAL//6 if k in ['speed_head','spatial_head','organizer'] else FORMAL)
 save('macro_runtime.json',dict(status='COMPLETE',completed=r.records,rows=r.rows,baseline_root=str(BVA3),resources=r.resource.check(r.torch),weights=r.weights,all_paths_retained=True))
if __name__=='__main__':main()
