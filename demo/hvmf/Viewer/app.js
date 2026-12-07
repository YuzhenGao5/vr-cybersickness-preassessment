'use strict';
const $=id=>document.getElementById(id), CAT=window.__HVMF_DEMO1_CATALOG__;
const COLORS={raw:'#007b86',pair:'#7655b5',actual:'#bd6421',grid:'#dce5e9',muted:'#657883'};
let current=null,pair=null,requested='',playing=false,startedAt=0,startedTime=0,raf=0,lastDraw=0,run=null,comparisonRun=null;
const clips=new Map(), pending=new Map();
const fmt=(v,d=3)=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(d):'N/A';
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const finite=v=>typeof v==='number'&&Number.isFinite(v);
const failed=t=>t.jointSuccess===false||/^(failed|failure|expired|false)$/i.test(String(t.result));
const norm=(x,z)=>Math.hypot(x,z);
function quaternion(row,prefix){const q=['x','y','z','w'].map(k=>row[prefix+k]);if(!q.every(finite))return null;const n=Math.hypot(...q);return n>1e-10?q.map(x=>x/n):null}
function qmul(a,b){return [a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1],a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3],a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2]]}
function qangle(a,b){if(!a||!b)return null;const r=qmul([-a[0],-a[1],-a[2],a[3]],b);return 2*Math.atan2(Math.hypot(r[0],r[1],r[2]),Math.abs(r[3]))*180/Math.PI}
function qyaw(q){if(!q)return null;const x=2*(q[0]*q[2]+q[3]*q[1]),z=1-2*(q[0]*q[0]+q[1]*q[1]);return Math.hypot(x,z)>1e-7?Math.atan2(x,z)*180/Math.PI:null}
const angleDelta=(a,b)=>((b-a+540)%360+360)%360-180;
// Only absorb IEEE-754 representation noise (e.g. 24 * .1 versus 2.4), not a sample interval.
const timeLeq=(a,b)=>a<=b+32*Number.EPSILON*Math.max(1,Math.abs(a),Math.abs(b));
const vectorText=(x,z)=>finite(x)&&finite(z)?`${fmt(x)} / ${fmt(z)}`:'UNKNOWN';
function direction(x,z){if(!finite(x)||!finite(z))return null;const n=norm(x,z);return n>1e-7?{x:x/n,z:z/n}:null}
const availability={dx:'incrementAvailable',dz:'incrementAvailable',vx:'velocityAvailable',vz:'velocityAvailable',speed:'velocityAvailable',ax:'accelerationAvailable',az:'accelerationAvailable',acceleration:'accelerationAvailable',jx:'jerkAvailable',jz:'jerkAvailable',jerk:'jerkAvailable',chordSpeed3:'chordSpeed3Available',pathSpeed3:'pathSpeed3Available'};
const metric=(k,key)=>k[availability[key]]===true&&finite(k[key])?k[key]:null;
function planDirection(task){
 if(task?.hasPlannedDirection===true)return direction(task.plannedDirectionX,task.plannedDirectionZ);
 if(!current?.controlPlan||!task||task.hasSpatialTarget===false)return null;
 const i=current.tasks.indexOf(task),origin=i>0?[current.tasks[i-1].targetX,current.tasks[i-1].targetZ]:current.controlPlan.initialPosition;
 return origin?.length===2?direction(task.targetX-origin[0],task.targetZ-origin[1]):null;
}
function windowSpeed(c,index,kind){
 const field=kind==='chord'?'chordSpeed3':'pathSpeed3',k=c.knots[index];if(k[availability[field]]===false)return null;if(finite(k[field]))return k[field];
 // Old clips without initial history cannot supply the first three-increment window.
 if(index<3)return null;const a=c.knots.slice(index-2,index+1),dt=c.knots[index].t-c.knots[index-3].t;
 if(!a.every(x=>finite(x.dx)&&finite(x.dz))||dt<=0)return null;
 return (kind==='chord'?norm(a.reduce((s,x)=>s+x.dx,0),a.reduce((s,x)=>s+x.dz,0)):a.reduce((s,x)=>s+norm(x.dx,x.dz),0))/dt;
}
function stop(){playing=false;cancelAnimationFrame(raf);$('play').textContent='播放'}
function validClip(c){
 if(c.schemaVersion!=='hvmf-demo1-clip-1'||!c.clipId||!Array.isArray(c.knots)||c.knots.length<2)throw Error('不支持的 clip 结构');
 for(let i=0;i<c.knots.length;i++){let k=c.knots[i];if(!['t','x','z'].every(n=>finite(k[n]))||(i&&k.t<=c.knots[i-1].t))throw Error('位置节点含无效值或时间非递增');for(const [field,flag] of Object.entries(availability)){if(typeof k[flag]!=='boolean'||(k[flag]?!finite(k[field]):k[field]!==null))throw Error('指标 availability 与数值不一致：'+field+' @ '+i)}}
 if(Math.abs(c.knots[0].t)>1e-7||Math.abs(c.knots.at(-1).t-c.durationSeconds)>1e-7)throw Error('原始时域不完整');
 return c;
}
window.__HVMF_DEMO1_ACCEPT_CLIP__=c=>{try{validClip(c);clips.set(c.clipId,c);pending.get(c.clipId)?.resolve(c)}catch(e){pending.get(c.clipId)?.reject(e)}finally{pending.delete(c.clipId)}};
function fetchClip(id){
 if(clips.has(id))return Promise.resolve(clips.get(id));if(pending.has(id))return pending.get(id).promise;
 const row=CAT.clips.find(x=>x.clipId===id);if(!row||!/^clips\/[A-Za-z0-9_.-]+\.js$/.test(row.file))return Promise.reject(Error('未知本地轨迹'));
 let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});pending.set(id,{promise,resolve,reject});
 const s=document.createElement('script');s.src=row.file;s.onload=()=>{s.remove();if(pending.has(id)){reject(Error('分片没有提供对应 clip'));pending.delete(id)}};s.onerror=()=>{s.remove();reject(Error('本地分片缺失，请完整解压 Viewer 与 Trajectories'));pending.delete(id)};document.head.append(s);return promise;
}
function matchingRows(){return CAT.clips.filter(c=>['model','seed','member'].every(id=>$(id).value==='all'||String(c[id==='model'?'modelVersion':id])===$(id).value))}
function populate(preferred){
 const rows=matchingRows();$('clip').replaceChildren();for(const r of rows){const o=document.createElement('option');o.value=r.clipId;o.textContent=`${r.title} · ${r.durationSeconds}s${r.hasFailure?' · 含失败':''}`;$('clip').append(o)}
 $('coverage').textContent=`当前 ${rows.length} / 全部 ${CAT.clips.length} 条实际序列`;
 if(rows.length){$('clip').value=rows.some(r=>r.clipId===preferred)?preferred:rows[0].clipId;activate($('clip').value)}
}
async function activate(id){
 stop();requested=id;current=null;pair=null;$('play').disabled=true;$('loadStatus').textContent='读取本地实际序列…';
 try{
  const c=await fetchClip(id);if(requested!==id)return;current=c;
  const row=CAT.clips.find(r=>r.clipId===id),peer=row.pairKey&&CAT.clips.find(r=>r.pairKey===row.pairKey&&r.modelVersion!==row.modelVersion);
  if(peer){const p=await fetchClip(peer.clipId);if(requested!==id)return;pair=p}
  $('seek').max=c.durationSeconds;$('seek').value=0;$('play').disabled=false;
  $('loadStatus').textContent=`已读取 ${c.knots.length} 个真实节点；完整 ${c.durationSeconds} 秒。`;
  $('clipInfo').textContent=`${c.modelVersion} · training seed ${c.seed} · noise seed ${c.noiseSeed??row.noiseSeed??'源记录随机流'} · member ${c.member} · ${row.executionMode??c.translationMode} · ${c.sourceUnits} · ${c.sampleDtSeconds}s / sample`;
  const alias=c.aliasOf||pair?.aliasOf;
  $('alias').textContent=alias?`配对别名：${alias}。相同已采样运动不构成独立重复或额外长时收益。`:pair?'对照为相同 pairKey 的实际配对序列；未人工对齐或平滑。':'此序列未提供另一模型的实际配对，查看器不补造对照。';
  $('rawDownload').href=row.rawFile;
  $('provenance').textContent=JSON.stringify({clipId:c.clipId,pairKey:c.pairKey,aliasOf:c.aliasOf,rawFileBinding:row.rawBinding,source:c.provenance,derivativeSemantics:c.derivativeSemantics},null,2);
  $('updates').textContent=JSON.stringify(c.updates||[],null,2);
  $('tasks').innerHTML=(c.tasks||[]).map((t,i)=>{const d=planDirection(t),result=(flag,value)=>flag===false?'UNKNOWN':typeof value==='boolean'?(value?'PASS':'FAIL'):'UNKNOWN';return `<tr data-task="${i}"><td>${i+1}. ${esc(t.taskId)}<br>${esc(t.phaseLabel||'')}</td><td>${fmt(t.startTime)} / ${fmt(t.deadlineTime)} / ${fmt(t.endTime)}</td><td>${d?vectorText(d.x,d.z):'UNKNOWN'}</td><td>${t.hasSpatialTarget===false?'不适用':vectorText(t.targetX,t.targetZ)}</td><td>${t.hasSpeedTarget===false?'不适用':`${fmt(t.speedLow)} – ${fmt(t.speedHigh)}`}</td><td class="${failed(t)?'bad':''}">${esc(t.result)} <small>（最终记录）</small></td><td>${t.hasSpatialResult===false?'UNKNOWN':fmt(t.endpointError)}</td><td>空间 ${result(t.hasSpatialResult,t.spatialSuccess)}<br>速度 ${result(t.hasSpeedResult,t.velocitySuccess)}</td><td>${esc(t.description)}</td></tr>`}).join('');
  const cp=c.controlPlan,predeclared=cp?.source==='predeclared_before_generation';
  const failedMembers=cp?[...new Set(CAT.clips.filter(x=>x.planId===cp.planId&&x.hasFailure).map(x=>x.member))].sort((a,b)=>a-b):[];
  $('planSummary').textContent=predeclared?`已在生成前固定：${cp.title||cp.planId}。${c.tasks.length} 个原生任务，完整 ${c.durationSeconds}s；所有绝对目标与种子预先声明。显示全部成员，默认成员依据计划选择。最终记录：本成员 ${row.failedTaskIds.length} 项失败；同计划含失败成员 ${failedMembers.length?failedMembers.join('、'):'无'}，均保留在选择器和完整结果表中。`:'此序列保留源记录请求；未提供本轮生成前固定计划的身份。下方可审阅请求与实际执行，不将历史记录重新标为新计划实验。';
  $('planMetadata').textContent=JSON.stringify({controlPlan:cp??null,planSemantics:c.planSemantics??'UNKNOWN',speedBandSemantics:'终端 0.3s chord 速度要求；并非整段瞬时速度硬约束',coordinateAxes:'world +X right / +Z forward; original XYZ unchanged'},null,2);
  refreshLogPanel();render();
 }catch(e){$('loadStatus').textContent='读取失败：'+e.message;$('loadStatus').className='bad'}
}
function at(c,t){
 const a=c.knots;if(timeLeq(t,a[0].t))return {index:0,alpha:0,x:a[0].x,z:a[0].z,knot:a[0]};
 if(timeLeq(a.at(-1).t,t))return {index:a.length-1,alpha:0,x:a.at(-1).x,z:a.at(-1).z,knot:a.at(-1)};
 let lo=0,hi=a.length-1;while(lo+1<hi){const m=(lo+hi)>>1;if(timeLeq(a[m].t,t))lo=m;else hi=m}
 const f=Math.max(0,Math.min(1,(t-a[lo].t)/(a[hi].t-a[lo].t)));return {index:lo,alpha:f,x:a[lo].x+(a[hi].x-a[lo].x)*f,z:a[lo].z+(a[hi].z-a[lo].z)*f,knot:a[lo]};
}
function fit(canvas){const w=Math.max(250,canvas.clientWidth),h=canvas.clientHeight,d=window.devicePixelRatio||1;if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)}const g=canvas.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);g.font='11px system-ui';return {g,w,h}}
function selectedFrames(source=run){return source&&current&&source.clipId===current.clipId?source.frames.filter(f=>source!==run||$('epoch').value==='all'||String(f.epoch)===$('epoch').value):[]}
function closestFrame(t,source=run){let best=null,dist=Infinity;for(const f of selectedFrames(source)){const d=Math.abs(f.t-t);if(d<dist){best=f;dist=d}}return best&&dist<=.15?best:null}
function taskAt(t){return (current.tasks||[]).find(x=>timeLeq(x.startTime,t)&&!timeLeq(x.endTime,t))||(timeLeq(current.durationSeconds,t)?current.tasks.at(-1):null)}
function requestAt(t){const task=taskAt(t);if(!task)return null;const value={taskId:task.taskId,phaseLabel:task.phaseLabel,description:task.description,startTime:task.startTime,deadlineTime:task.deadlineTime,targetX:task.targetX,targetZ:task.targetZ,speedLow:task.speedLow,speedHigh:task.speedHigh,terminalPathCap:task.terminalPathCap,hasSpatialTarget:task.hasSpatialTarget,hasSpeedTarget:task.hasSpeedTarget,plannedDirection:planDirection(task),appliedUpdateTimes:[]};for(const u of current.updates||[])if(u.taskId===task.taskId&&u.time<=t+1e-8){for(const key of ['targetX','targetZ','speedLow','speedHigh','deadlineTime','terminalPathCap'])if(finite(u[key]))value[key]=u[key];value.appliedUpdateTimes.push(u.time)}return value}
function controlState(t){
 const s=at(current,t),k=s.knot,r=requestAt(t),actual=direction(metric(k,'vx'),metric(k,'vz')),planned=r?.plannedDirection;
 const chord=windowSpeed(current,s.index,'chord'),path=windowSpeed(current,s.index,'path'),task=taskAt(t),index=current.tasks.indexOf(task);
 const sourceBelongsToCurrentTask=!k.isInitialState&&k.taskIndex===index&&k.t>=task?.startTime;
 return {time:t,rawSampleTime:k.t,taskId:r?.taskId,request:r,position:{x:k.x,z:k.z},instantSpeed:metric(k,'speed'),chordSpeed3:chord,pathSpeed3:path,
  actualDirection:actual,plannedDirection:planned,spatialDistance:r&&r.hasSpatialTarget!==false&&finite(r.targetX)&&finite(r.targetZ)?norm(k.x-r.targetX,k.z-r.targetZ):null,
  directionErrorDegrees:actual&&planned?Math.acos(Math.max(-1,Math.min(1,actual.x*planned.x+actual.z*planned.z)))*180/Math.PI:null,
  speedBandDistance:r&&r.hasSpeedTarget!==false&&finite(chord)&&finite(r.speedLow)&&finite(r.speedHigh)?Math.max(r.speedLow-chord,chord-r.speedHigh,0):null,
  pathCapExcess:r&&finite(r.terminalPathCap)&&finite(path)?Math.max(0,path-r.terminalPathCap):null,
  remainingToDeadline:r?r.deadlineTime-t:null,status:sourceBelongsToCurrentTask?(k.status??'UNKNOWN'):(task?'ACTIVE':'UNKNOWN'),constraintReleased:sourceBelongsToCurrentTask?!!k.constraintReleased:false,
  rawRecordedStatus:k.status??'UNKNOWN',rawRecordedTaskIndex:k.taskIndex,sourceBelongsToCurrentTask};
}
function planPanel(t){
 const state=controlState(t),r=state.request,task=taskAt(t),dir=d=>d?vectorText(d.x,d.z):'N/A（缺失、零速或未声明）';
 $('phaseSummary').textContent=task?`当前第 ${current.tasks.indexOf(task)+1} / ${current.tasks.length} 阶段：${task.phaseLabel||task.taskId} · 原始节点 ${fmt(state.rawSampleTime,1)}s · ${state.status} · 距截止 ${fmt(Math.max(0,state.remainingToDeadline),1)}s`:'当前无生效任务';
 const rows=[
  ['方向（单位 X/Z）',dir(state.plannedDirection),dir(state.actualDirection),`夹角 ${fmt(state.directionErrorDegrees,1)}°；描述实际运动方向，不是 Camera 头向或独立验收门槛。`],
  ['位置（L）',r&&r.hasSpatialTarget!==false?vectorText(r.targetX,r.targetZ):'无空间目标',vectorText(state.position.x,state.position.z),`距当前目标 ${fmt(state.spatialDistance)} L；空间约束${state.constraintReleased?'已释放':'未释放'}。`],
  ['终端 chord 速度（L/s）',r&&r.hasSpeedTarget!==false?`${fmt(r.speedLow)} – ${fmt(r.speedHigh)}`:'无速度目标',fmt(state.chordSpeed3),`当前 0.3s chord 到区间距离 ${fmt(state.speedBandDistance)}；仅作过程诊断，最终成功取保存的截止结果。`],
  ['终端 path 速度（L/s）',r&&finite(r.terminalPathCap)?`≤ ${fmt(r.terminalPathCap)}（冻结 Q95 gap）`:'UNKNOWN：未保存该上限',fmt(state.pathSpeed3),`当前 0.3s path 超出量 ${fmt(state.pathCapExcess)}；不是瞬时速度上限。`],
  ['瞬时速度（L/s）','未另设逐帧跟踪要求',fmt(state.instantSpeed),'原始 ||Δposition|| / 0.1s；不能直接以此判定终端 chord 要求失败。']
 ];
 const frame=closestFrame(t);if(frame)rows.push(['Unity 实际 Root（L）',run.mapping.motionMode==='rotation'?'固定初始位置（仅旋转模式）':'映射同一原始模型节点插值',vectorText(frame.x,frame.z),`模型映射误差 ${fmt(frame.error,8)} scene units；实际 mode=${run.mapping.motionMode}。`]);
 $('controlComparison').innerHTML=rows.map(row=>`<tr>${row.map(x=>`<td>${esc(x)}</td>`).join('')}</tr>`).join('');
 const {g,w,h}=fit($('timeline')),left=38,right=16,W=w-left-right;
 g.fillStyle=COLORS.muted;g.fillText('完整预定阶段；底部色块为最终记录，当前状态以上方原始节点为准。',left,13);
 for(const [i,a] of current.tasks.entries()){
  const x=left+a.startTime/current.durationSeconds*W,x2=left+a.endTime/current.durationSeconds*W,active=task===a;
  g.fillStyle=active?'#b4d7d5':i%2?'#edf1f3':'#dde8eb';g.fillRect(x,24,Math.max(1,x2-x-1),38);
  g.fillStyle=active?'#123c42':'#425a65';g.fillText(String(i+1),x+3,47);
  g.fillStyle=failed(a)?'#b54a4a':'#7a9296';g.fillRect(x,67,Math.max(1,x2-x-1),5);
 }
 g.strokeStyle='#263e48';g.lineWidth=2;g.beginPath();g.moveTo(left+t/current.durationSeconds*W,20);g.lineTo(left+t/current.durationSeconds*W,78);g.stroke();
 for(let i=0;i<=4;i++)g.fillText(fmt(current.durationSeconds*i/4,1)+'s',Math.min(w-46,left+W*i/4-8),96);
}
function line(g,points,map,color,width=1.4,dash=[]){g.strokeStyle=color;g.lineWidth=width;g.setLineDash(dash);g.beginPath();let open=false,epoch=null;for(const p of points){if(!finite(p.x)||!finite(p.z)){open=false;continue}const [x,y]=map(p);if(!open||p.epoch!==epoch){g.moveTo(x,y);open=true}else g.lineTo(x,y);epoch=p.epoch}g.stroke();g.setLineDash([])}
function pathPlot(t){
 const {g,w,h}=fit($('path')),fr=selectedFrames();let points=current.knots.slice();if(pair&&$('compare').checked)points=points.concat(pair.knots);if(fr.length)points=points.concat(fr);
 const targets=(current.tasks||[]).filter(x=>x.hasSpatialTarget!==false&&finite(x.targetX)&&finite(x.targetZ));points=points.concat(targets.map(x=>({x:x.targetX,z:x.targetZ})));
 const initial=current.controlPlan?.initialPosition,planned=current.controlPlan?[(initial?.length===2?{x:initial[0],z:initial[1]}:null),...targets.map(x=>({x:x.targetX,z:x.targetZ}))].filter(Boolean):[];
 points=points.concat(planned,(current.updates||[]).filter(u=>finite(u.targetX)&&finite(u.targetZ)).map(u=>({x:u.targetX,z:u.targetZ})));
 let xmin=Math.min(...points.map(p=>p.x)),xmax=Math.max(...points.map(p=>p.x)),zmin=Math.min(...points.map(p=>p.z)),zmax=Math.max(...points.map(p=>p.z));
 const scale=Math.min((w-80)/Math.max(xmax-xmin,.1),(h-75)/Math.max(zmax-zmin,.1)),cx=(xmin+xmax)/2,cz=(zmin+zmax)/2;
 const map=p=>[w/2+(p.x-cx)*scale,h/2-(p.z-cz)*scale];g.strokeStyle=COLORS.grid;g.fillStyle=COLORS.muted;
 for(let i=0;i<=4;i++){const x=xmin+(xmax-xmin)*i/4,[px]=map({x,z:cz});g.beginPath();g.moveTo(px,22);g.lineTo(px,h-28);g.stroke();g.fillText(fmt(x,1),px-13,h-8);const z=zmin+(zmax-zmin)*i/4,[,py]=map({x:cx,z});g.beginPath();g.moveTo(38,py);g.lineTo(w-20,py);g.stroke();g.fillText(fmt(z,1),3,py+3)}
 g.fillText('+X 右 / L',w-70,h-8);g.fillText('+Z 前 / L',3,12);
 if(planned.length)line(g,planned,map,'#487a4d',2,[7,5]);
 line(g,current.knots,map,'#c5dce0',1.3);if(pair&&$('compare').checked)line(g,pair.knots,map,COLORS.pair,1.2,[5,4]);
 line(g,current.knots.filter(k=>k.t<=t),map,COLORS.raw,2);if(fr.length)line(g,fr,map,COLORS.actual,1.5);
 for(const task of targets){const [x,y]=map({x:task.targetX,z:task.targetZ});g.strokeStyle=failed(task)?'#ba4b4b':'#7e9099';g.beginPath();g.moveTo(x-4,y);g.lineTo(x+4,y);g.moveTo(x,y-4);g.lineTo(x,y+4);g.stroke();if(planned.length){g.fillStyle='#375d3e';g.fillText(String(current.tasks.indexOf(task)+1),x+5,y-5)}}
 const activeRequest=requestAt(t);if(activeRequest&&activeRequest.hasSpatialTarget!==false){const [tx,ty]=map({x:activeRequest.targetX,z:activeRequest.targetZ});g.strokeStyle='#293d46';g.lineWidth=2;g.beginPath();g.moveTo(tx-7,ty);g.lineTo(tx+7,ty);g.moveTo(tx,ty-7);g.lineTo(tx,ty+7);g.stroke();g.fillStyle='#293d46';g.fillText('当前请求',Math.min(w-70,tx+8),ty-6)}
 const p=at(current,t),[x,y]=map(p);g.fillStyle=COLORS.raw;g.beginPath();g.arc(x,y,5,0,Math.PI*2);g.fill();
 const d=planDirection(taskAt(t));if(d){g.strokeStyle='#487a4d';g.lineWidth=2;g.beginPath();g.moveTo(x,y);g.lineTo(x+d.x*30,y-d.z*30);g.stroke();g.fillStyle='#487a4d';g.fillText('预定方向',Math.min(w-65,x+d.x*30+5),y-d.z*30-5)}
 const f=closestFrame(t);if(f){const [fx,fy]=map(f);g.fillStyle=COLORS.actual;g.beginPath();g.arc(fx,fy,4,0,Math.PI*2);g.fill();const q=f.row;let dx=2*(q.camera_qx*q.camera_qz+q.camera_qw*q.camera_qy),dz=1-2*(q.camera_qx*q.camera_qx+q.camera_qy*q.camera_qy),n=Math.hypot(dx,dz);if(finite(n)&&n>1e-7){dx/=n;dz/=n;g.strokeStyle=COLORS.actual;g.beginPath();g.moveTo(fx,fy);g.lineTo(fx+dx*24,fy-dz*24);g.stroke();g.fillText('Camera',fx+7,fy-9)}}
 if(f&&finite(f.baseYaw)){const [fx,fy]=map(f),a=f.baseYaw*Math.PI/180;g.strokeStyle='#487a4d';g.lineWidth=2;g.beginPath();g.moveTo(fx,fy);g.lineTo(fx+Math.sin(a)*36,fy-Math.cos(a)*36);g.stroke();g.fillStyle='#487a4d';g.fillText('Base',fx+Math.sin(a)*36+4,fy-Math.cos(a)*36-4)}
}
function headingPlot(t){
 const {g,w,h}=fit($('heading')),left=58,right=20,top=24,bottom=29,W=w-left-right,H=h-top-bottom,primary=selectedFrames(),secondary=selectedFrames(comparisonRun);
 const map=(time,angle)=>[left+time/current.durationSeconds*W,top+(180-angle)/360*H];g.fillStyle=COLORS.muted;g.fillText('水平 yaw / degrees（+Z = 0°, +X = +90°）',left,13);
 for(const angle of [-180,-90,0,90,180]){const [,y]=map(0,angle);g.strokeStyle=angle===0?'#8c9ca3':COLORS.grid;g.beginPath();g.moveTo(left,y);g.lineTo(w-right,y);g.stroke();g.fillText(String(angle),9,y+4)}
 for(let i=0;i<=4;i++)g.fillText(fmt(current.durationSeconds*i/4,1)+'s',Math.min(w-46,left+W*i/4-10),h-7);
 for(let i=1;i<primary.length;i++){const a=primary[i-1],b=primary[i];if(a.row.heading_held&&a.epoch===b.epoch&&b.t>a.t&&b.t-a.t<.25){g.fillStyle='rgba(100,110,115,.10)';g.fillRect(map(a.t,0)[0],top,(b.t-a.t)/current.durationSeconds*W,H)}}
 const series=[{frames:primary,key:'movementYaw',color:COLORS.raw,dash:[2,3]},{frames:primary,key:'baseYaw',color:'#487a4d'},{frames:primary,key:'cameraYaw',color:COLORS.actual},{frames:primary,key:'extraYaw',color:COLORS.pair,dash:[7,3]},
 {frames:secondary,key:'baseYaw',color:'#306a97',dash:[6,4]},{frames:secondary,key:'cameraYaw',color:'#c37955',dash:[6,4]}];
 for(const s of series){g.strokeStyle=s.color;g.lineWidth=1.5;g.setLineDash(s.dash||[]);g.beginPath();let last=null;for(const f of s.frames){const value=f[s.key];if(!finite(value)){last=null;continue}const [x,y]=map(f.t,value);if(!last||last.epoch!==f.epoch||f.t<last.t||Math.abs(value-last.value)>180)g.moveTo(x,y);else g.lineTo(x,y);last={t:f.t,epoch:f.epoch,value}}g.stroke()}g.setLineDash([]);
 g.strokeStyle='#263e48';g.beginPath();g.moveTo(map(t,0)[0],top);g.lineTo(map(t,0)[0],top+H);g.stroke();
 if(!primary.length){g.fillStyle=COLORS.muted;g.fillText('没有匹配的实际 Unity 朝向；不绘制假设曲线。',left+8,top+H/2)}
 const frame=closestFrame(t),other=closestFrame(t,comparisonRun);
 $('headingState').textContent=frame?JSON.stringify({modelTime:frame.t,configuredBasePolicy:run.mapping.basePolicy,effectiveBasePolicy:run.mapping.effectiveBasePolicy,movementInputWindowAvailable:frame.row.heading_input_valid,movementDirectionValid:frame.movementDirectionValid,movementInputTime:frame.row.heading_input_time,movementYawDegrees:frame.movementYaw,held:frame.row.heading_held,holdReason:frame.row.heading_hold_reason,recordedTargetYawDegrees:frame.row.heading_target_yaw_degrees,computedFollowerCandidateDegrees:frame.row.follow_candidate_yaw_degrees,actualBaseYawDegrees:frame.baseYaw,extraHeadLocalYawProjectionDegrees:frame.extraYaw,actualCameraYawDegrees:frame.cameraYaw,quaternionCompositionErrorDegrees:frame.compositionError,secondActualRun:other?{configuredBasePolicy:comparisonRun.mapping.basePolicy,effectiveBasePolicy:comparisonRun.mapping.effectiveBasePolicy,baseYawDegrees:other.baseYaw,cameraYawDegrees:other.cameraYaw,compositionErrorDegrees:other.compositionError}:null},null,2):'当前时刻附近无匹配的实际朝向帧。';
}
function speedBands(){
 const bands=[];for(const task of current.tasks||[]){if(task.hasSpeedTarget===false||!finite(task.speedLow)||!finite(task.speedHigh))continue;let start=task.startTime,low=task.speedLow,high=task.speedHigh,cap=task.terminalPathCap;
  for(const u of (current.updates||[]).filter(x=>x.taskId===task.taskId&&x.time>=task.startTime&&x.time<=task.endTime).sort((a,b)=>a.time-b.time)){bands.push({start,end:u.time,low,high,cap});start=u.time;if(finite(u.speedLow))low=u.speedLow;if(finite(u.speedHigh))high=u.speedHigh;if(finite(u.terminalPathCap))cap=u.terminalPathCap}
  bands.push({start,end:task.endTime,low,high,cap});
 }return bands;
}
function plot(canvas,series,title,unit,t,bands=[]){
 const {g,w,h}=fit(canvas),l=63,r=18,top=22,b=28,W=w-l-r,H=h-top-b;let max=0;
 for(const s of series)for(const p of s.points)if(finite(p.v))max=Math.max(max,p.v);for(const b of bands)max=Math.max(max,b.high,finite(b.cap)?b.cap:0);max=Math.max(max,1e-8)*1.08;
 g.fillStyle=COLORS.muted;g.fillText(`${title} · ${unit}`,l,13);
 for(const b of bands){const x=l+b.start/current.durationSeconds*W,x2=l+b.end/current.durationSeconds*W,y=top+H-b.high/max*H,y2=top+H-b.low/max*H;g.fillStyle='rgba(73,128,76,.17)';g.fillRect(x,y,x2-x,y2-y);if(finite(b.cap)){g.strokeStyle='#487a4d';g.setLineDash([2,3]);g.beginPath();g.moveTo(x,top+H-b.cap/max*H);g.lineTo(x2,top+H-b.cap/max*H);g.stroke();g.setLineDash([])}}
 for(let i=0;i<=3;i++){let y=top+H*i/3;g.strokeStyle=COLORS.grid;g.beginPath();g.moveTo(l,y);g.lineTo(w-r,y);g.stroke();g.fillText((max*(1-i/3)).toPrecision(3),3,y+4)}
 for(let i=0;i<=4;i++){const tt=current.durationSeconds*i/4,x=l+W*i/4;g.fillText(fmt(tt,1),Math.min(w-44,Math.max(l-6,x-12)),h-6)}
 for(const task of current.tasks||[]){const x=l+task.startTime/current.durationSeconds*W;g.strokeStyle='#dab16d';g.setLineDash([2,4]);g.beginPath();g.moveTo(x,top);g.lineTo(x,top+H);g.stroke();g.setLineDash([])}
 for(const s of series){g.strokeStyle=s.color;g.lineWidth=s.width||1.25;g.setLineDash(s.dash||[]);g.beginPath();let on=false,epoch=null;for(const p of s.points){if(!finite(p.v)||!finite(p.t)){on=false;continue}let x=l+p.t/current.durationSeconds*W,y=top+H-p.v/max*H;if(!on||p.epoch!==epoch)g.moveTo(x,y);else g.lineTo(x,y);on=true;epoch=p.epoch}g.stroke();g.setLineDash([])}
 g.strokeStyle='#344854';g.beginPath();g.moveTo(l+t/current.durationSeconds*W,top);g.lineTo(l+t/current.durationSeconds*W,top+H);g.stroke();
 if(!series.some(s=>s.points.length)){g.fillStyle=COLORS.muted;g.fillText('没有实际 Unity 日志；不绘制推测数据。',l+8,top+H/2)}
}
function signals(kind){const out=[{color:COLORS.raw,points:current.knots.map(k=>({t:k.t,v:metric(k,kind)}))}];if(pair&&$('compare').checked)out.push({color:COLORS.pair,dash:[4,3],points:pair.knots.map(k=>({t:k.t,v:metric(k,kind)}))});if(kind==='speed'){out.push({color:'#174f65',dash:[5,3],points:current.knots.map((k,i)=>({t:k.t,v:windowSpeed(current,i,'chord')}))});out.push({color:'#73a6a0',dash:[2,2],points:current.knots.map((k,i)=>({t:k.t,v:windowSpeed(current,i,'path')}))})}const f=selectedFrames();if(f.length&&$('frameSignals').checked)out.push({color:COLORS.actual,points:f.map(x=>({t:x[kind+'Time']??x.t,v:x[kind],epoch:x.epoch}))});return out}
function render(){
 if(!current)return;const t=Number($('seek').value),sample=at(current,t),task=taskAt(t);$('time').textContent=fmt(t,3)+' s';
 $('rawState').textContent=JSON.stringify({displayModelTime:t,sourceSampleIndex:sample.index,displayAlpha:sample.alpha,currentRequest:requestAt(t),rawKnot:sample.knot},null,2);
 const control=controlState(t);$('currentState').textContent=`当前任务 ${task?.taskId??'无'} · ${control.status} · 空间约束释放 ${control.constraintReleased} · 显示 X/Z ${fmt(sample.x)} / ${fmt(sample.z)} L。原始节点任务索引 ${sample.knot.taskIndex??'UNKNOWN'} / 状态 ${sample.knot.status??'UNKNOWN'} 原样保留。`;
 for(const row of $('tasks').children)row.classList.toggle('active',current.tasks[Number(row.dataset.task)]===task);
 planPanel(t);pathPlot(t);headingPlot(t);plot($('speed'),signals('speed'),'瞬时 / 0.3s chord / path 速度','L/s',t,speedBands());plot($('acceleration'),signals('acceleration'),'加速度','L/s²',t);plot($('jerk'),signals('jerk'),'jerk','L/s³',t);
 const f=selectedFrames();plot($('error'),f.length?[{color:COLORS.actual,points:f.map(x=>({t:x.t,v:x.error,epoch:x.epoch}))}]:[],'实际 Root 与源轨迹映射误差','scene units',t);
 const frame=closestFrame(t);$('frameState').textContent=frame?JSON.stringify({comparisonErrorSceneUnits:frame.error,expectedLogErrorSceneUnits:frame.expectedError,frame:frame.row},null,2):'当前时刻附近没有匹配的实际帧记录。';
}
function animate(now){if(!playing||!current)return;const t=Math.min(current.durationSeconds,startedTime+(now-startedAt)/1000*Number($('rate').value));$('seek').value=t;if(now-lastDraw>45||t===current.durationSeconds){render();lastDraw=now}if(t>=current.durationSeconds){stop();return}raf=requestAnimationFrame(animate)}
function play(){if(!current)return;if(playing){stop();return}if(Number($('seek').value)>=current.durationSeconds)$('seek').value=0;startedTime=Number($('seek').value);startedAt=performance.now();playing=true;$('play').textContent='暂停';raf=requestAnimationFrame(animate)}
function resolveMeta(m){
 const mapping=m.mapping||{},clipId=m.clipId??m.clip_id,sha=m.clipSha256??m.clip_sha256??m.clipSHA256??m.clipSHA??m.clip_hash;
 const units=Number(m.unitsPerL??mapping.unitsPerL??mapping.units_per_L),ox=Number(mapping.originX??m.originX??mapping.origin_x??0),oz=Number(mapping.originZ??m.originZ??mapping.origin_z??0),motionMode=m.motionMode??m.motion_mode;
 if(!clipId||typeof sha!=='string'||!finite(units)||units<=0||!finite(ox)||!finite(oz))throw Error('元数据缺少 clipId、clipSha256 或明确 unitsPerL / origin 映射');
 if((mapping.yawDegrees??m.yawDegrees??0)!==0)throw Error('此查看器尚未验证非零 yaw 映射，不绘制可能错误的对照');
 if(!['translation','rotation','combined'].includes(motionMode))throw Error('缺少已声明 motionMode：translation / rotation / combined');
 const basePolicy=m.base_heading_policy,headingConfigSha=m.heading_config_sha256;
 if(!['movement_follow','fixed'].includes(basePolicy))throw Error('新查看器需要明确 base_heading_policy；旧包日志请用原封存查看器');
 if(!headingConfigSha||headingConfigSha!==CAT.headingConfigBinding.sha256)throw Error('实际 heading_config_sha256 与本包冻结配置不一致');
 const baseOverride=m.base_heading_override??'none';
 if(motionMode==='rotation'&&baseOverride!=='rotation_only_world_z')throw Error('Rotation Only 需要明确实际 BaseHeading 固定 +Z 的 override');
 if(motionMode!=='rotation'&&baseOverride!=='none')throw Error('非 Rotation Only 记录含未验证的 BaseHeading override');
 const effectiveBasePolicy=baseOverride==='rotation_only_world_z'?'fixed':basePolicy;
 if(m.base_heading_effective_policy!==undefined&&m.base_heading_effective_policy!==effectiveBasePolicy)throw Error('配置、override 与声明的实际 BaseHeading 策略不一致');
 return {clipId,sha:sha.toLowerCase(),units,ox,oz,motionMode,basePolicy,effectiveBasePolicy,baseOverride,headingConfigSha};
}
function prepareRun(metadata,rawFrames,c){
 const m=resolveMeta(metadata),entry=CAT.clips.find(x=>x.clipId===m.clipId);if(!entry||m.sha!==entry.rawBinding.sha256)throw Error('clip ID 或原始 clip 文件 SHA256 与本包不一致');
 if(!Array.isArray(rawFrames)||!rawFrames.length)throw Error('没有实际帧数据');const frames=[];let last=null,vel=null,acc=null,implicitEpoch=0;
 for(const [i,row] of rawFrames.entries()){
  if(!['model_time','root_x','root_z','wall_time'].every(k=>finite(row[k])))throw Error(`第 ${i+1} 帧缺少有限时间或 Root 坐标`);
  const t=row.model_time;if(t<-.0001||t>c.durationSeconds+.0001)throw Error(`第 ${i+1} 帧模型时刻越界`);
  if(row.clip_id&&row.clip_id!==m.clipId)throw Error('frames 内含其他 clip');
  if(row.motion_mode&&row.motion_mode!==m.motionMode)throw Error('frames 与 metadata 运行模式不一致');
  if(row.base_heading_policy!==m.basePolicy||row.heading_config_sha256!==m.headingConfigSha)throw Error('帧与元数据的 BaseHeading 模式或配置不一致');
  if((row.base_heading_override??'none')!==m.baseOverride)throw Error('帧与元数据的 BaseHeading override 不一致');
  if(row.base_heading_effective_policy!==undefined&&row.base_heading_effective_policy!==m.effectiveBasePolicy)throw Error('帧与元数据的实际 BaseHeading 策略不一致');
  const baseQ=quaternion(row,'base_q'),extraQ=quaternion(row,'head_q'),cameraQ=quaternion(row,'camera_q');if(!baseQ||!extraQ||!cameraQ)throw Error('实际帧缺少有效 BaseHeading / ExtraHead / Camera quaternion');
  if(last&&t<last.t-1e-8)implicitEpoch++;
  const epoch=row.seek_epoch??implicitEpoch,x=(row.root_x-m.ox)/m.units,z=(row.root_z-m.oz)/m.units,p=at(c,m.motionMode==='rotation'?0:Math.max(0,Math.min(c.durationSeconds,t)));
  const ex=row.root_x-(m.ox+m.units*p.x),ez=row.root_z-(m.oz+m.units*p.z);
  const qn=Math.hypot(row.head_qx,row.head_qy,row.head_qz,row.head_qw),headIdentityError=finite(qn)&&qn>0?2*Math.acos(Math.min(1,Math.abs(row.head_qw)/qn))*180/Math.PI:null;
  const f={t,x,z,epoch,row,error:norm(ex,ez),errorComponent:Math.max(Math.abs(ex),Math.abs(ez)),headIdentityError,expectedError:finite(row.expected_x)&&finite(row.expected_z)?norm(row.expected_x-(m.ox+m.units*p.x),row.expected_z-(m.oz+m.units*p.z)):null};
  f.baseYaw=qyaw(baseQ);f.extraYaw=qyaw(extraQ);f.cameraYaw=qyaw(cameraQ);f.compositionError=qangle(qmul(baseQ,extraQ),cameraQ);f.baseYawLogError=finite(row.applied_base_yaw_degrees)&&finite(f.baseYaw)?Math.abs(angleDelta(f.baseYaw,row.applied_base_yaw_degrees)):null;
  f.movementDirectionValid=m.motionMode!=='rotation'&&Boolean(row.heading_input_valid)&&!row.heading_held&&norm(row.heading_input_vx,row.heading_input_vz)>1e-10;
  f.movementYaw=f.movementDirectionValid?Math.atan2(row.heading_input_vx,row.heading_input_vz)*180/Math.PI:null;
  f.futureInputSeconds=finite(row.heading_input_time)?Math.max(0,row.heading_input_time-t):null;
  if(last&&epoch===last.epoch&&t-last.t>1e-7&&!row.paused&&!last.row.paused){
   const dt=t-last.t,v={x:(x-last.x)/dt,z:(z-last.z)/dt,t:(t+last.t)/2};f.speed=norm(v.x,v.z);f.speedTime=v.t;
   if(vel&&v.t-vel.t>1e-7){const d=v.t-vel.t,a={x:(v.x-vel.x)/d,z:(v.z-vel.z)/d,t:(v.t+vel.t)/2};f.acceleration=norm(a.x,a.z);f.accelerationTime=a.t;if(acc&&a.t-acc.t>1e-7){const d2=a.t-acc.t;f.jerk=norm((a.x-acc.x)/d2,(a.z-acc.z)/d2);f.jerkTime=(a.t+acc.t)/2}acc=a}else acc=null;vel=v;
  }else{vel=null;acc=null}
  frames.push(f);last=f;
 }
 return {clipId:m.clipId,metadata,mapping:m,frames};
}
function actualRunSummary(source){const frames=selectedFrames(source),max=key=>{const values=frames.map(x=>x[key]).filter(finite);return values.length?Math.max(...values):null};return {clipId:source?.clipId,basePolicy:source?.mapping.basePolicy,effectiveBasePolicy:source?.mapping.effectiveBasePolicy,motionMode:source?.mapping.motionMode,frameCount:frames.length,maxRootError:max('error'),maxCompositionErrorDegrees:max('compositionError'),maxBaseYawLogErrorDegrees:max('baseYawLogError'),maxFutureInputSeconds:max('futureInputSeconds'),maxAbsoluteBaseYawDegrees:frames.length?Math.max(...frames.map(x=>Math.abs(x.baseYaw))):null,validMovementDirectionFrames:frames.filter(x=>x.movementDirectionValid).length,heldFrames:frames.filter(x=>x.row.heading_held).length}}
function refreshHeadingPanel(){
 const a=actualRunSummary(run),b=actualRunSummary(comparisonRun);
 $('headingStatus').textContent=a.frameCount?`第一份实际运行：配置 BaseHeading=${a.basePolicy}，实际策略=${a.effectiveBasePolicy}，motion=${a.motionMode}。曲线来自实际动态 base_q、head_q、camera_q；完整复合按 quaternion 校验。`:'尚未导入匹配的实际运行，不绘制假设的 Unity 朝向。';
 $('headingSummary').innerHTML=a.frameCount?`<div class="stats"><span>Camera vs Base × ExtraHead 最大角差 ${fmt(a.maxCompositionErrorDegrees,8)}°</span><span>base quaternion vs 记录 yaw ${fmt(a.maxBaseYawLogErrorDegrees,8)}°</span><span>最新输入超过当前时刻 ${fmt(a.maxFutureInputSeconds,8)}s</span><span>${a.heldFrames} 个 hold/warmup 帧</span></div>`:'';
 $('comparisonStatus').textContent=b.frameCount?`第二份实际运行：${comparisonRun.clipId}，配置 BaseHeading=${b.basePolicy}，实际策略=${b.effectiveBasePolicy}，motion=${b.motionMode}。同一原始 clip 与映射；虚线显示其真实朝向。`:comparisonRun?'第二份运行与当前 clip 不匹配；当前未绘制。':'尚未导入第二份实际运行。';
 $('comparisonSummary').innerHTML=b.frameCount?`<div class="stats"><span>${b.frameCount} 个实际帧</span><span>Root 最大误差 ${fmt(b.maxRootError,8)} scene units</span><span>动态复合最大角差 ${fmt(b.maxCompositionErrorDegrees,8)}°</span><span>${esc(comparisonRun.metadata.playbackMode??comparisonRun.metadata.playback_mode??'UNKNOWN')} 模式</span></div>`:'';
}
function refreshLogPanel(){
 refreshHeadingPanel();
 if(!run){$('logStatus').textContent='尚未导入 Unity 实际执行数据。';$('motionMode').textContent='未导入 Unity 日志；当前仅显示模型平移参考。模拟头动不是实际 HMD 设备追踪。';$('logSummary').replaceChildren();$('runMetadata').textContent='无数据。';return}
 $('runMetadata').textContent=JSON.stringify(run.metadata,null,2);
 if(!current||run.clipId!==current.clipId){$('logStatus').textContent=`已导入 ${run.clipId}；与当前序列不匹配，当前不显示 overlay。`;$('motionMode').textContent='当前序列没有匹配的实际运行模式记录。';$('logSummary').replaceChildren();return}
 const f=selectedFrames(),rms=f.length?Math.sqrt(f.reduce((s,x)=>s+x.error*x.error,0)/f.length):null,max=f.length?Math.max(...f.map(x=>x.error)):null;
 $('logStatus').textContent=`已匹配实际运行日志：${run.clipId}。原始文件 SHA256 一致。`;
 const mode=run.mapping.motionMode,modeName={translation:'Translation · 附加头动关闭',rotation:'Rotation Only · 仅旋转',combined:'Combined · 平移与附加头动'}[mode];
 $('motionMode').textContent=`实际运行模式：${modeName}；配置 BaseHeading=${run.mapping.basePolicy}，实际策略=${run.mapping.effectiveBasePolicy}。${mode==='rotation'?'Root 固定在 clip 起始映射位置，实际 BaseHeading 固定 +Z，Camera 仅使用旧 ExtraHead；内部候选跟随未应用。蓝／紫平移曲线仅作未执行原始参考，不绘制其为有效移动方向。':mode==='translation'?'Root 执行原始平移；ExtraHead 应保持 identity。BaseHeading 可独立随实际运动转向，不等于整个Camera无旋转。':'Root 执行原始平移，模拟 ExtraHead 在动态 BaseHeading 子层独立执行。'} 头部来源：${run.metadata.headSource??run.metadata.head_source??'未在元数据中说明'}；此交付未认证真实 HMD 设备追踪。`;
 $('logSummary').innerHTML=`<div class="stats"><span>${f.length} 个实际帧</span><span>Root 最大欧氏误差 ${fmt(max,8)} scene units</span><span>最大分量误差 ${fmt(f.length?Math.max(...f.map(x=>x.errorComponent)):null,8)} scene units</span><span>RMS ${fmt(rms,8)} scene units</span><span>${esc(run.metadata.playbackMode??run.metadata.playback_mode??'UNKNOWN')} 模式</span></div>`;
 if(mode==='translation'){const a=f.map(x=>x.headIdentityError).filter(finite);$('logSummary').insertAdjacentHTML('beforeend',`<p>HeadLocal 相对 identity 最大角差：${fmt(a.length?Math.max(...a):null,8)}°。</p>`)}
}
async function importFiles(fileList,secondary=false){
 try{
  const files=Array.from(fileList),metaFile=files.find(f=>f.name==='run_metadata.json'),frameFile=files.find(f=>f.name==='frames.jsonl');if(!metaFile||!frameFile)throw Error('请同时选择 run_metadata.json 和 frames.jsonl');
  const metadata=JSON.parse(await metaFile.text()),info=resolveMeta(metadata),entry=CAT.clips.find(x=>x.clipId===info.clipId);if(!entry)throw Error('运行对应 clip 不在本包目录');
  const c=await fetchClip(info.clipId),lines=(await frameFile.text()).trim().split(/\r?\n/),raw=lines.map((x,i)=>{try{return JSON.parse(x)}catch(e){throw Error(`frames 第 ${i+1} 行 JSON 无效`)}});
  const candidate=prepareRun(metadata,raw,c);
  if(secondary){if(!run)throw Error('请先导入第一份真实运行');for(const key of ['clipId','sha','units','ox','oz'])if(candidate.mapping[key]!==run.mapping[key])throw Error('第二份运行必须匹配第一份的 clip SHA256 与平移映射');comparisonRun=candidate;refreshLogPanel();render();return}
  run=candidate;$('epoch').replaceChildren(new Option('全部分段','all'));for(const e of [...new Set(run.frames.map(x=>x.epoch))])$('epoch').add(new Option(String(e),String(e)));
  ['model','seed','member'].forEach(k=>$(k).value='all');populate(info.clipId);refreshLogPanel();render();
 }catch(e){const target=secondary?'comparisonStatus':'logStatus';$(target).textContent='新日志未启用：'+e.message;$(target).className='bad'}
}
function initialize(){
 if(!CAT||!Array.isArray(CAT.clips)||!CAT.clips.length){$('loadStatus').textContent='catalog.js 尚未生成或缺失。请使用完整交付包。';return}
 for(const id of ['model','seed','member']){const key=id==='model'?'modelVersion':id;for(const value of [...new Set(CAT.clips.map(c=>c[key]))].sort((a,b)=>String(a).localeCompare(String(b),undefined,{numeric:true})))$(id).add(new Option(String(value),String(value)));$(id).onchange=()=>populate(current?.clipId)}
 $('clip').onchange=()=>activate($('clip').value);$('play').onclick=play;$('start').onclick=()=>{stop();$('seek').value=0;render()};$('seek').oninput=()=>{stop();render()};$('rate').onchange=()=>{if(playing){stop();play()}};$('compare').onchange=render;$('frameSignals').onchange=render;
 $('firstFailure').onclick=()=>{const row=matchingRows().find(x=>x.hasFailure);if(row){$('clip').value=row.clipId;activate(row.clipId)}else $('loadStatus').textContent='当前筛选范围没有已记录失败；未隐藏其他范围。'};
 $('epoch').onchange=()=>{refreshLogPanel();render()};$('logFiles').onchange=()=>importFiles($('logFiles').files);$('comparisonFiles').onchange=()=>importFiles($('comparisonFiles').files,true);$('clearComparison').onclick=()=>{comparisonRun=null;$('comparisonFiles').value='';refreshLogPanel();render()};$('clearLogs').onclick=()=>{run=null;comparisonRun=null;$('logFiles').value='';$('comparisonFiles').value='';$('epoch').replaceChildren(new Option('全部分段','all'));refreshLogPanel();render()};window.addEventListener('resize',render);
 const initial=CAT.clips.find(c=>c.clipId===CAT.defaultClipId)||CAT.clips.find(c=>c.durationSeconds===60&&c.modelVersion==='MCL8')||CAT.clips[0];populate(initial.clipId);
}
window.__DEMO1={activate,fetchClip,at,validClip,resolveMeta,prepareRun,requestAt,controlState,windowSpeed,speedBands,quaternion,qmul,qangle,qyaw,importFiles,render,getState:()=>({currentId:current?.clipId,pairId:pair?.clipId,playing,time:Number($('seek').value),catalogCount:CAT?.clips.length,hasUnityRun:!!run,hasComparisonRun:!!comparisonRun,motionMode:run?.mapping.motionMode??null,baseHeadingPolicy:run?.mapping.basePolicy??null,renderedUnityFrames:selectedFrames().length,actualHeading:actualRunSummary(run),comparisonHeading:actualRunSummary(comparisonRun),currentDuration:current?.durationSeconds,taskCount:current?.tasks.length,planId:current?.controlPlan?.planId??null,planPredeclared:current?.controlPlan?.source==='predeclared_before_generation',frameSignalsVisible:$('frameSignals').checked,currentStatus:current?controlState(Number($('seek').value)).status:null,currentRequest:current?requestAt(Number($('seek').value)):null,currentControl:current?controlState(Number($('seek').value)):null})};
initialize();
