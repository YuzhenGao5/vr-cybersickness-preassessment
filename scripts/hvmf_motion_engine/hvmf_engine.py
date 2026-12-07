"""Local frozen HVMF runner. No training, no remote service, no trajectory repair.

The standalone distribution resolves all historical inference assets under
models/hvmf. This collaboration export accepts structured plans only.
"""
import os,sys,time,json,hashlib,re,argparse,traceback
from pathlib import Path
# Match the frozen runtime before the first NumPy import. Late setup can load
# both Anaconda MKL and Torch's OpenMP DLL on this Windows environment.
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
DEFAULT_ASSET_ROOT=HERE.parents[1]/'models/hvmf'
DT=.1
def read(p):return json.loads(Path(p).read_text('utf8'))
def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return dict(bytes=p.stat().st_size,sha256=h.hexdigest())
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2);f.write('\n')
def hash_array(x):return hashlib.sha256(x.tobytes()).hexdigest()

def validate_plan(plan):
    import numpy as np
    assert plan['schemaVersion']=='hvmf-demo1-plan-1'
    assert plan['fold']==0,'This compact demo ships fold0; do not mix other fold assets.'
    assert plan['trainingSeed'] in [2901,2902]
    assert isinstance(plan['noiseSeed'],int) and plan['members']==8
    h=np.asarray(plan['initialHistory'],float);p=np.asarray(plan['initialPosition'],float)
    assert h.shape==(20,2) and p.shape==(2,) and np.isfinite(h).all() and np.isfinite(p).all()
    assert plan['totalTicks']>0 and plan['totalTicks']%6==0 and plan['totalTicks']<=1200
    previous=None;seen=set()
    for req in plan['requests']:
        t,d=req['visibleTick'],req['deadlineTick']
        assert isinstance(t,int) and isinstance(d,int) and t%6==d%6==0 and 6<=d-t<=24 and d<=plan['totalTicks']
        assert t not in seen,'One current command per6tick boundary';seen.add(t)
        assert np.isfinite(req['target']).all() and len(req['target'])==2
        assert 0<=req['speedLow']<req['speedHigh'] and np.isfinite([req['speedLow'],req['speedHigh']]).all()
        assert req.get('positionActive',True) is True,'This integration validates joint position+speed requests only.'
        assert isinstance(req['taskIndex'],int) and req['taskIndex']>=0 and isinstance(req['revision'],int) and req['revision']>=0
        if previous is None:assert t==0 and not req['replacement'] and req['taskIndex']==0 and req['revision']==0
        else:
            assert t>previous['visibleTick']
            if req['replacement']:assert d==previous['deadlineTick'] and req['taskIndex']==previous['taskIndex'] and req['revision']==previous['revision']+1
            else:assert t==previous['deadlineTick'] and req['taskIndex']==previous['taskIndex']+1 and req['revision']==0
        previous=req
    assert previous is not None and previous['deadlineTick']==plan['totalTicks']
    # Native subgoals have fixed, fold-bound radii, not user-selected tolerances.
    assert plan['localRadius']==.023660651185427786 and plan['macroRadius']==.0724774988094423
    return plan

class DependencyTrace:
    def __init__(self,asset_root):self.root=Path(asset_root).resolve();self.files=set();self.writes=[]
    def audit(self,event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        try:p=Path(args[0]).resolve()
        except (ValueError,OSError):return
        if p.is_relative_to(self.root):
            mode=args[1] if len(args)>1 else None;flags=args[2] if len(args)>2 else 0
            write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
            # Output dirs live under handoff during assembly, not historical assets.
            if write and ('scripts' in p.relative_to(self.root).parts[:1] or 'results' in p.relative_to(self.root).parts[:1]):
                self.writes.append(str(p));raise RuntimeError('Historical source/model writes prohibited: '+str(p))
            if not write:self.files.add(p)
    def report(self):
        out={}
        for p in sorted(self.files):
            if p.suffix=='.pyc' and p.parent.name=='__pycache__':p=p.parent.parent/(p.name.split('.')[0]+'.py')
            if p.is_file() and p.is_relative_to(self.root) and p.relative_to(self.root).parts[0] in ['scripts','results']:
                out[p.relative_to(self.root).as_posix()]=binding(p)
        return out

class HvmfSession:
    """Persistent8member batch. submit() accepts only causally visible requests."""
    def __init__(self,plan,asset_root=None,variant='MCL8'):
        import numpy as np
        self.np=np;self.plan=validate_plan(plan);self.asset_root=Path(asset_root or DEFAULT_ASSET_ROOT).resolve();self.variant=variant
        assert variant in ['MCL7','MCL8']
        sys.path.insert(0,str(self.asset_root/'scripts/hvmf_mcl8'))
        import runner as engine
        import stream_block as stream
        import torch
        if not torch.cuda.is_available():raise RuntimeError('This verified runtime requires local CUDA PyTorch; use pregenerated Unity playback on CPU-only machines. CPU port has not been validated.')
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        self.engine,self.stream,self.torch=engine,stream,torch
        self.runner=engine.Runner('CONTINUOUS_HORIZON','outer') if variant=='MCL8' else engine.parent.Runner('HORIZON_VALID_UNPOOLED','outer')
        self.runner.execution_fold=plan['fold']
        self.runner._radius_override=True;self.runner.radius=plan['localRadius'] # avoids reading a full historical training metadata cache
        self.parents,self.scale=self.runner.load_parents(plan['fold'])
        assert self.scale==plan['sourceScale'] and self.runner.macro_radius==plan['macroRadius']
        self.model,self.model_record=engine.parent.base.load_model('POSITION',plan['fold'],plan['trainingSeed'])
        self.parent_hashes=self.runner.hashes(self.parents)
        self.model_hashes=[engine.parent.base.loader.cal.thash(x) for x in self.model]
        self.state=stream.MotionState(np.repeat(np.asarray(plan['initialHistory'],float)[None],8,0),np.repeat(np.asarray(plan['initialPosition'],float)[None],8,0))
        self.evidence=self.runner.pending=engine.Evidence(1,plan['totalTicks'])
        self.origin=None;self.current=None;self.command_log=[];self.block_log=[];self.latencies=[]
        self.rngs={}
        for member in range(8):
            for channel in ['uniform','normal','categorical','speed','spatial_uniform','spatial_normal']:
                label=f"HVMF-DEMO1/v1/{plan['planId']}/fold{plan['fold']}/training{plan['trainingSeed']}/noise{plan['noiseSeed']}/member{member}/{channel}"
                seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'little')
                self.rngs[member,channel]=np.random.Generator(np.random.PCG64(seed))
        self.started=time.perf_counter()
    def submit(self,request):
        np=self.np;r=dict(request)
        assert r['visibleTick']==self.state.global_tick
        if not r['replacement']:self.origin=self.state.position.copy()
        self.state.install(r['requestId'],r['target'],r['speedLow'],r['speedHigh'],r['deadlineTick'],visible_tick=r['visibleTick'],position_active=True,replacement=r['replacement'])
        self.current=r
        self.command_log.append(r|dict(actualGlobalTick=self.state.global_tick,randomCursor=self.state.random_cursor,actualWorldPositions=self.state.position.tolist()))
    def advance(self):
        if self.current is None or self.state.global_tick>=self.current['deadlineTick']:
            raise RuntimeError('REQUEST_REQUIRED: deadline reached; caller must consume task result and submit next request. No silent deadline extension.')
        np=self.np;before=self.state.snapshot();noise={}
        for channel in ['uniform','normal','categorical','speed','spatial_uniform','spatial_normal']:
            shape={'uniform':(6,),'normal':(6,2),'categorical':(),'speed':(2,),'spatial_uniform':(),'spatial_normal':(2,)}[channel]
            noise[channel]=np.asarray([(self.rngs[m,channel].standard_normal(shape) if channel in ['normal','spatial_normal'] else self.rngs[m,channel].random(shape)) for m in range(8)])
        begin=time.perf_counter()
        detail=self.stream.advance_block(self.runner,self.evidence,self.model,self.parents,self.scale,self.state,self.origin,noise,self.current['taskIndex'],self.current['revision'])
        self.torch.cuda.synchronize();self.latencies.append(time.perf_counter()-begin)
        self.evidence.add('block',{'stream_'+k:v for k,v in detail.items()})
        assert self.state.global_tick==before['global_tick']+6 and self.state.random_cursor==before['random_cursor']+6
        task_result=self.status()
        self.block_log.append(dict(startTick=before['global_tick'],endTick=self.state.global_tick,historyBeforeSha256=hash_array(before['history']),historyAfterSha256=hash_array(self.state.history),
            randomCursorBefore=before['random_cursor'],randomCursorAfter=self.state.random_cursor,requestId=self.current['requestId'],deadlineTick=self.current['deadlineTick'],
            worldBefore=before['position'].tolist(),worldAfter=self.state.position.tolist(),velocityAfter=self.state.velocity.tolist(),accelerationAfter=self.state.acceleration.tolist(),taskResult=task_result))
        return self.state.snapshot()|task_result
    def status(self):
        """Causal task result; never read future plan commands or saved outcomes."""
        np=self.np
        if self.current is None:return dict(requestId=None,taskOutcomeKnown=False,taskStatus=['REQUEST_REQUIRED']*8,constraintReleased=False)
        req=self.current
        if self.state.global_tick<req['deadlineTick']:
            return dict(requestId=req['requestId'],deadlineTick=req['deadlineTick'],taskOutcomeKnown=False,taskStatus=['ACTIVE']*8,constraintReleased=False)
        assert self.state.global_tick==req['deadlineTick'],'No silent execution beyond deadline'
        h=self.state.history;lo,hi=req['speedLow'],req['speedHigh'];chord=[];path=[]
        for end in [18,19,20]:
            inc=h[:,end-3:end];chord.append(np.linalg.norm(inc.sum(1),axis=-1)/.3);path.append(np.linalg.norm(inc,axis=-1).sum(1)/.3)
        chord=np.stack(chord,1);path=np.stack(path,1)
        gap=float(self.engine.parent.hr.threshold_values(self.runner.human_reference,np.asarray([(lo+hi)/2]))[0][0])
        error=np.linalg.norm(self.state.position-np.asarray(req['target']),axis=-1);spatial=error<=self.plan['macroRadius']
        velocity=((chord>=lo)&(chord<=hi)&(path<=hi+gap)).all(1);joint=spatial&velocity
        return dict(requestId=req['requestId'],deadlineTick=req['deadlineTick'],taskOutcomeKnown=True,taskStatus=['SUCCESS' if ok else 'FAILED' for ok in joint],
            spatialSuccess=spatial.tolist(),velocitySuccess=velocity.tolist(),endpointError=error.tolist(),constraintReleased=False,
            nextAction='Consume this result before submit(next request). No automatic retry, deadline extension or success relabeling.')
    def finish(self):
        assert self.state.global_tick==self.plan['totalTicks']
        assert self.parent_hashes==self.runner.hashes(self.parents)
        assert self.model_hashes==[self.engine.parent.base.loader.cal.thash(x) for x in self.model]
        assert self.runner.ledger['optimizer_updates']==0
        return self.evidence.output(complete=True)

def outcomes(session,z):
    np=session.np;plan=session.plan;y=z['increments'][0];whole=np.concatenate([np.repeat(np.asarray(plan['initialHistory'])[None],8,0),y],1)
    tasks=sorted(set(r['taskIndex'] for r in plan['requests']));out=[dict(per_task={k:[] for k in ['spatial_success','historical_terminal3_chord','genuine_velocity_Q95','genuine_joint_Q95','endpoint_error']}) for _ in range(8)]
    for k in tasks:
        req=[r for r in plan['requests'] if r['taskIndex']==k][-1];end=req['deadlineTick'];lo,hi=req['speedLow'],req['speedHigh']
        gap=float(session.engine.parent.hr.threshold_values(session.runner.human_reference,np.asarray([(lo+hi)/2]))[0][0])
        position=z['world_position'][0,:,end-1];error=np.linalg.norm(position-np.asarray(req['target']),axis=-1);spatial=error<=plan['macroRadius']
        chord=[];path=[]
        for t in range(end-3,end):
            inc=whole[:,20+t-2:20+t+1];chord.append(np.linalg.norm(inc.sum(1),axis=-1)/.3);path.append(np.linalg.norm(inc,axis=-1).sum(1)/.3)
        chord=np.stack(chord,1);path=np.stack(path,1);chord_ok=((chord>=lo)&(chord<=hi)).all(1);velocity=chord_ok&(path<=hi+gap).all(1)
        for m in range(8):
            vals=dict(spatial_success=float(spatial[m]),historical_terminal3_chord=float(chord_ok[m]),genuine_velocity_Q95=float(velocity[m]),genuine_joint_Q95=float(spatial[m] and velocity[m]),endpoint_error=float(error[m]))
            for name,value in vals.items():out[m]['per_task'][name].append(value)
    for m in out:m['all_tasks_joint_success']=float(all(m['per_task']['genuine_joint_Q95']))
    return out

def write_generation(session,z,output,plan_path,trace,elapsed_cpu,elapsed_wall):
    np=session.np;plan=session.plan;output=Path(output);output.mkdir(parents=True,exist_ok=False)
    # Portable clip exporter is a copy of the DEMO1 serialization layer, not a model.
    from clip_format import export_case
    y=z['increments'][0];request_members=[]
    for m in range(8):
        rows=[]
        for tick in range(plan['totalTicks']):
            available=[r for r in plan['requests'] if r['visibleTick']<=tick];req=available[-1]
            value=dict(lower=req['speedLow'],upper=req['speedHigh'],target=req['target'],deadline=req['deadlineTick'],task_index=req['taskIndex'],revision=req['revision'],effective_mode=int(z['sequence_mode'][0,m,tick]),requested_position_active=True)
            if rows and rows[-1]['value']==value:rows[-1]['end_tick']=tick+1
            else:rows.append(dict(start_tick=tick,end_tick=tick+1,value=value))
        request_members.append(rows)
    metrics=outcomes(session,z);name=f"{plan['planId']}_training{plan['trainingSeed']}_noise{plan['noiseSeed']}"
    data=dict(increments=y.tolist(),request_segments=request_members,outcomes=metrics,provenance=dict(planId=plan['planId'],trainingSeed=plan['trainingSeed'],noiseSeed=plan['noiseSeed'],tensorHashes=session.model_hashes),radius=plan['macroRadius'])
    case=dict(id=name,kind='long',scope=plan['planId'],seed=plan['trainingSeed'],fold=plan['fold'],ticks=plan['totalTicks'],history=plan['initialHistory'],initial_world_position=plan['initialPosition'],models={('CANDIDATE' if session.variant=='MCL8' else 'MCL7'):data})
    clips=[];plan_binding=binding(plan_path)
    for member in range(8):
        clip=export_case(case,'CANDIDATE' if session.variant=='MCL8' else 'MCL7',member,plan_binding)
        clip.update(clipId=f'generated_{name}_member{member}_{session.variant}',pairKey=f'generated_{name}_member{member}',
            title=f"New frozen inference / {plan['planId']} / training {plan['trainingSeed']} / noise {plan['noiseSeed']} / member {member}",
            executionMode='pregenerated_frozen_model_new_cli',noiseSeed=plan['noiseSeed'],unitsPerL=plan.get('unitsPerL',1.),
            provenance=json.dumps(dict(plan=plan_path.name,planBinding=plan_binding,modelTensorHashes=session.model_hashes,parentTensorHashes=session.parent_hashes,engine='hvmf_engine.py',noTraining=True),ensure_ascii=False),
            limitations='Frozen-model engineering execution from a structured coarse plan; not new scientific acceptance. Native CUDA sampling law unchanged. Actual model increments, no trajectory repair.')
        from plan_metadata import apply_plan_metadata
        apply_plan_metadata(clip,plan,plan_binding,session.runner.human_reference)
        path='clips/'+clip['clipId']+'.json';save(output/path,clip)
        clips.append({k:clip[k] for k in ['clipId','pairKey','title','modelVersion','seed','member','durationSeconds','hasFailure','aliasOf','executionMode']}|dict(path=path,binding=binding(output/path),noiseSeed=plan['noiseSeed']))
    np.savez_compressed(output/'raw_model_execution.npz',increments=z['increments'],world_position=z['world_position'],uniform=z['uniform'],normal=z['normal'],initial_history=np.asarray(plan['initialHistory']),initial_position=np.asarray(plan['initialPosition']),final_history=session.state.history,final_position=session.state.position)
    save(output/'executed_plan.json',plan);save(output/'state_and_request_log.json',dict(commands=session.command_log,blocks=session.block_log,finalTick=session.state.global_tick,finalRandomCursor=session.state.random_cursor))
    dependency_files=trace.report()
    receipt=dict(status='PASS_COMPLETED_FROZEN_INFERENCE',schemaVersion='hvmf-demo1-generation-1',variant=session.variant,planBinding=plan_binding,
        trainingSeed=plan['trainingSeed'],noiseSeed=plan['noiseSeed'],fold=plan['fold'],members=8,ticks=plan['totalTicks'],nativeDt=.1,
        actualGeneratedMotionTicks=int(y.shape[0]*y.shape[1]),modelTensorHashes=session.model_hashes,parentTensorHashes=session.parent_hashes,
        incrementsFloat64Sha256=hash_array(y),allWeightsUnchanged=True,optimizerUpdates=0,trainingCalls=0,
        noHistoryReset=True,noRandomReset=True,noTaskDeadlineExtension=True,allMembersRetained=True,
        blockLatencySeconds=dict(mean=float(np.mean(session.latencies)),p95=float(np.quantile(session.latencies,.95)),maximum=max(session.latencies)),
        resources=dict(cpuSeconds=elapsed_cpu,wallSeconds=elapsed_wall,cudaDevice=session.torch.cuda.get_device_name(0),peakCudaReservedBytes=session.torch.cuda.max_memory_reserved(),scope='Initialization plus generation only; serialization and dependency hashing excluded. Full verification receipt separately records end-to-end worker cost.'),
        outcomeRole='Integration checks under existing request definitions; not new scientific acceptance.',clips=clips,
        rawModelExecution=binding(output/'raw_model_execution.npz'),stateAndRequestLog=binding(output/'state_and_request_log.json'),dependencies=dependency_files,historicalWrites=trace.writes,
        dependencyScope='Every observed source/weight/metadata open while initializing and advancing this declared plan; dynamic module source included.')
    save(output/'generation_receipt.json',receipt);save(output/'catalog.json',dict(schemaVersion='hvmf-demo1-catalog-1',clips=clips,defaultClipId=clips[0]['clipId']))
    return receipt

def generate(plan_path,output,asset_root,variant):
    cpu,wall=time.process_time(),time.perf_counter();plan=read(plan_path);trace=DependencyTrace(asset_root);sys.addaudithook(trace.audit)
    session=HvmfSession(plan,asset_root,variant);requests={r['visibleTick']:r for r in plan['requests']}
    for tick in range(0,plan['totalTicks'],6):
        if tick in requests:session.submit(requests[tick])
        session.advance()
        if (tick+6)%120==0:print(json.dumps(dict(status='GENERATING',tick=tick+6,total=plan['totalTicks'],cpu=time.process_time()-cpu)),flush=True)
    z=session.finish();receipt=write_generation(session,z,Path(output),Path(plan_path),trace,time.process_time()-cpu,time.perf_counter()-wall)
    print(json.dumps({k:receipt[k] for k in ['status','actualGeneratedMotionTicks','incrementsFloat64Sha256','blockLatencySeconds','resources']}),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('generate',help='Generate all eight members from a validated structured plan')
    g.add_argument('--plan',required=True);g.add_argument('--output',required=True)
    g.add_argument('--asset-root',default=str(DEFAULT_ASSET_ROOT))
    g.add_argument('--model',choices=['MCL7','MCL8'],default='MCL8')
    args=p.parse_args()
    generate(args.plan,args.output,Path(args.asset_root),args.model)
if __name__=='__main__':main()
