"""Pure clip serialization reused from DEMO1; no historical extraction CLI."""
from pathlib import Path
import json,hashlib,math,time
ROOT=Path(__file__).resolve().parents[2]
DT=.1

def binding(p):
    data=Path(p).read_bytes();return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def read(p):return json.loads(Path(p).read_text('utf8'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
def norm(v):return math.hypot(*v)
def sub(a,b):return [a[i]-b[i] for i in range(2)]
def scale(v,s):return [a*s for a in v]
def parsed_case(p):
    s=p.read_text('utf8');prefix='window.__MCL8_ACCEPT_CASE__('
    assert s.startswith(prefix) and s.rstrip().endswith(');')
    return json.loads(s[len(prefix):].rstrip()[:-2])

def model_data(case,label):
    data=case['models'][label]
    return case['models'][data['alias_of']] if 'alias_of' in data else data

def export_case(case,label,member,source_binding):
    model=model_data(case,label);model_name='MCL8' if label=='CANDIDATE' else label
    pair=f"existing_{case['id']}_member{member}"
    clip_id=pair+'_'+model_name
    alias=pair+'_'+case['models'][label]['alias_of'] if 'alias_of' in case['models'][label] else ''
    y=model['increments'][member];hist=case['history'];initial=case.get('initial_world_position',[0.,0.])
    request=[None]*len(y)
    for s in model['request_segments'][member]:
        for i in range(s['start_tick'],s['end_tick']):assert request[i] is None;request[i]=s['value']
    assert all(v is not None for v in request)
    is_long=case['kind']=='long';original=model['outcomes'][member]
    tasks=[];updates=[];task_for_tick=[]
    if is_long:
        for k in sorted(set(v['task_index'] for v in request)):
            indices=[i for i,v in enumerate(request) if v['task_index']==k];start,end=indices[0],indices[-1]+1
            first=request[indices[0]];last=request[indices[-1]];result=original['per_task'];joint=bool(result['genuine_joint_Q95'][k])
            tasks.append(dict(taskId=f'task{k}',startTime=start*DT,deadlineTime=last['deadline']*DT,endTime=end*DT,
                targetX=first['target'][0],targetZ=first['target'][1],speedLow=first['lower'],speedHigh=first['upper'],
                outcomeTargetX=last['target'][0],outcomeTargetZ=last['target'][1],outcomeSpeedLow=last['lower'],outcomeSpeedHigh=last['upper'],
                hasSpatialTarget=True,hasSpeedTarget=True,hasSpatialResult=True,hasSpeedResult=True,
                result='SUCCESS' if joint else 'FAILED',spatialSuccess=bool(result['spatial_success'][k]),velocitySuccess=bool(result['genuine_velocity_Q95'][k]),
                jointSuccess=joint,endpointError=result['endpoint_error'][k],description='Task '+str(k)))
            seen=set()
            for i in indices:
                revision=request[i]['revision']
                if revision>0 and revision not in seen:
                    seen.add(revision);updates.append(dict(time=i*DT,taskId=f'task{k}',description='Original-deadline-preserving target and speed revision',
                        targetX=request[i]['target'][0],targetZ=request[i]['target'][1],speedLow=request[i]['lower'],speedHigh=request[i]['upper'],deadlineTime=request[i]['deadline']*DT))
        task_for_tick=[v['task_index'] for v in request]
    else:
        # Original event stage transitions are retained, not refactored into new goals.
        keys=[]
        for v in request:
            key=(v.get('stage',0),v.get('deadline',-1),tuple(v['target']),v['lower'],v['upper'])
            if not keys or key!=keys[-1]:keys.append(key)
            task_for_tick.append(len(keys)-1)
        for k,key in enumerate(keys):
            ids=[i for i,q in enumerate(task_for_tick) if q==k];start,end=ids[0],ids[-1]+1;first=request[start];last=request[end-1]
            failed=any(request[i].get('failure_code',0)!=0 for i in ids)
            completed=any(request[i].get('stage_after',key[0])>key[0] for i in ids) or key[0]==3
            result='FAILED' if failed else 'SUCCESS' if completed else 'PENDING'
            tasks.append(dict(taskId=f'event_stage{key[0]}_{k}',startTime=start*DT,deadlineTime=key[1]*DT,endTime=end*DT,
                targetX=first['target'][0],targetZ=first['target'][1],speedLow=first['lower'],speedHigh=first['upper'],
                hasSpatialTarget=bool(first.get('requested_position_active',False)),hasSpeedTarget=True,hasSpatialResult=False,hasSpeedResult=False,
                result=result,spatialSuccess=False,velocitySuccess=False,jointSuccess=result=='SUCCESS',endpointError=0.,
                description='Original JOINT_RETURN stage '+str(key[0]),originalStage=key[0]))
    position=list(initial);whole=[list(v) for v in hist];knots=[]
    def knot(t,inc,task,status,released,initial_state=False):
        vel=scale(inc,10);acc=scale(sub(whole[-1],whole[-2]),100)
        j=scale([whole[-1][i]-2*whole[-2][i]+whole[-3][i] for i in range(2)],1000)
        return dict(t=t,x=position[0],z=position[1],dx=inc[0],dz=inc[1],vx=vel[0],vz=vel[1],speed=norm(vel),
            ax=acc[0],az=acc[1],acceleration=norm(acc),jx=j[0],jz=j[1],jerk=norm(j),taskIndex=task,status=status,
            constraintReleased=bool(released),isInitialState=initial_state)
    knots.append(knot(0,hist[-1],0,'ACTIVE',False,True))
    for i,inc in enumerate(y):
        whole.append(list(inc));position=[position[d]+inc[d] for d in range(2)];v=request[i];k=task_for_tick[i]
        if is_long:status=tasks[k]['result'] if i+1>=v['deadline'] else 'ACTIVE'
        else:status='FAILED' if v.get('failure_code',0) else 'SUCCESS' if v.get('stage_after',0)==3 else 'ACTIVE'
        knots.append(knot((i+1)*DT,inc,k,status,v.get('expired_spatial_released',False)))
    return dict(schemaVersion='hvmf-demo1-clip-1',clipId=clip_id,pairKey=pair,title=f"{case['scope']} / {model_name} / seed {case['seed']} / member {member}",
        modelVersion=model_name,seed=case['seed'],trainingSeed=case['seed'],member=member,fold=case['fold'],sampleDtSeconds=DT,unitsPerL=1.,headSeed=7100+member,
        durationSeconds=len(y)*DT,sourceUnits='L_UNCALIBRATED',translationMode='frozen_model_pregenerated',executionMode='existing_sealed_trajectory_playback',
        derivativeSemantics='10Hz backward finite differences of raw source increments, not derivatives of Unity interpolation',aliasOf=alias,
        provenance=json.dumps(dict(case=case['id'],sourceFile=f"viewer/cases/{case['id']}.js",sourceFileBinding=source_binding,rawEvidence=case['models'][label].get('provenance'),aliasEvidence=case['models'][label].get('evidence')),ensure_ascii=False),
        hasFailure=not bool(original['all_tasks_joint_success'] if is_long else original['complete_success']),
        originalOutcome=json.dumps(original,ensure_ascii=False),knots=knots,tasks=tasks,updates=updates,
        initialHistory=hist,rawRequestSegments=model['request_segments'][member],
        limitations='Development evidence. Uncalibrated source L. No new scientific acceptance or independent MCL8 long-sample gain. All selected case members preserved.')
