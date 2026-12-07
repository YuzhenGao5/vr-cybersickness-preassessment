"""Inspect the new offline viewer using an already announced/root-owned Edge CDP.

Never launches/closes the browser process. Close only this script's own target.
Run only after visible Unity checks have ended and root authorizes activation.
"""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import time
import traceback
import urllib.request
import websocket

VIEW = Path(__file__).resolve().parent

def binding(path):
    return dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def main(port, primary=None, secondary=None, import_only=False):
    cpu, wall = time.process_time(), time.perf_counter()
    output = VIEW / 'checks' / time.strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    result = dict(status='RUNNING', checks=[], screenshots=[], new_model_calls=0,
                  new_motion_samples=0, browser_process_owned_by_root=True, import_only=import_only,
                  inputs={name: binding(VIEW/name) for name in ['app.js','index.html','style.css','catalog.js','viewer_manifest.json']})
    connection, target_id, message_id, errors = None, None, 0, []
    def http(path):
        with urllib.request.urlopen('http://127.0.0.1:'+str(port)+path, timeout=10) as r:
            return json.load(r)
    def call(method, params=None):
        nonlocal message_id
        message_id += 1
        mid = message_id
        connection.send(json.dumps(dict(id=mid, method=method, params=params or {})))
        while True:
            row = json.loads(connection.recv())
            if row.get('method') == 'Runtime.exceptionThrown': errors.append(row['params'])
            if row.get('id') == mid:
                if 'error' in row: raise RuntimeError(row['error'])
                return row.get('result', {})
    def js(expression):
        value = call('Runtime.evaluate', dict(expression=expression, returnByValue=True, awaitPromise=True))
        if 'exceptionDetails' in value: raise RuntimeError(value['exceptionDetails'])
        return value.get('result', {}).get('value')
    def wait(expression):
        deadline = time.monotonic()+20
        while time.monotonic() < deadline:
            if js(expression): return
            time.sleep(.1)
        raise RuntimeError('Timed out: '+expression)
    def check(name, value):
        result['checks'].append(dict(name=name, passed=bool(value)))
        if not value: raise AssertionError(name)
    def shot(name):
        path = output / (name+'.png')
        path.write_bytes(base64.b64decode(call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False))['data']))
        result['screenshots'].append(dict(path=path.relative_to(VIEW).as_posix(), binding=binding(path)))
    def activate(cid):
        js('__DEMO1.activate('+json.dumps(cid)+')')
        wait('__DEMO1.getState().currentId==='+json.dumps(cid)+'&&!document.getElementById("play").disabled')
    def import_run(directory, selector, role):
        directory=Path(directory).resolve()
        meta_path, frame_path=directory/'run_metadata.json',directory/'frames.jsonl'
        meta=json.loads(meta_path.read_text('utf8'))
        rows=[json.loads(line) for line in frame_path.read_text('utf8').splitlines() if line.strip()]
        result[role+'_inputs']={p.name:binding(p) for p in [meta_path,frame_path]}
        version='causal_zoh_v2_start_state_integrate_then_sample'
        check(role+'_corrected_boundary_algorithm_metadata',meta.get('heading_algorithm_version')==version)
        check(role+'_corrected_boundary_algorithm_all_frames',all(row.get('heading_algorithm_version')==version for row in rows))
        result[role+'_metadata']={key:meta.get(key) for key in ['clipId','clipSha256','base_heading_policy','base_heading_effective_policy','base_heading_override','motion_mode','playbackMode','heading_algorithm_version','heading_config_sha256']}
        document=call('DOM.getDocument')
        node=call('DOM.querySelector',dict(nodeId=document['root']['nodeId'],selector=selector))['nodeId']
        call('DOM.setFileInputFiles',dict(nodeId=node,files=[str(meta_path),str(frame_path)]))
        field='actualHeading' if role=='primary' else 'comparisonHeading'
        wait('__DEMO1.getState().'+field+'.frameCount>0')
        state=js('__DEMO1.getState().'+field)
        check(role+'_all_actual_frames_loaded',state['frameCount']==len(rows))
        check(role+'_base_policy_from_actual_metadata',state['basePolicy']==meta['base_heading_policy'])
        if meta.get('base_heading_effective_policy') is not None:
            check(role+'_effective_policy_from_actual_metadata',state['effectiveBasePolicy']==meta['base_heading_effective_policy'])
        check(role+'_dynamic_composition_numeric',isinstance(state['maxCompositionErrorDegrees'],(int,float)))
        check(role+'_no_future_heading_input',state['maxFutureInputSeconds']<=1e-8)
        result[role+'_actual_summary']=state
        if role=='primary':
            hold=next((row for row in rows if row['heading_hold_reason']=='low_speed_hold'),None)
            hold=hold or next((row for row in rows if row['heading_held']),None)
            if hold:
                js('document.getElementById("seek").value='+json.dumps(hold['model_time'])+';__DEMO1.render()')
                held_state=js('JSON.parse(document.getElementById("headingState").textContent)')
                check('held_direction_not_treated_as_valid',held_state['held'] and held_state['movementDirectionValid'] is False and held_state['movementYawDegrees'] is None)
                result['actual_hold_display_state']=held_state
                if hold['heading_hold_reason']=='low_speed_hold':
                    js('document.getElementById("headingPanel").scrollIntoView()')
                    shot('actual_low_speed_hold_heading')
        return meta,rows
    try:
        browser=websocket.create_connection(http('/json/version')['webSocketDebuggerUrl'],timeout=30,skip_origin=True)
        browser.send(json.dumps(dict(id=1,method='Target.createTarget',params=dict(url=(VIEW/'index.html').as_uri(),background=False))))
        while True:
            created=json.loads(browser.recv())
            if created.get('id')==1:break
        browser.close()
        target_id=created['result']['targetId']
        target=next(row for row in http('/json/list') if row['id']==target_id)
        connection=websocket.create_connection(target['webSocketDebuggerUrl'],timeout=30,skip_origin=True)
        call('Runtime.enable');call('Page.enable')
        call('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1050,deviceScaleFactor=1,mobile=False))
        call('Page.bringToFront')
        wait('!!window.__DEMO1&&!!__DEMO1.getState().currentId')
        check('no_fabricated_unity_before_import',js('!__DEMO1.getState().hasUnityRun&&!__DEMO1.getState().hasComparisonRun&&__DEMO1.getState().actualHeading.frameCount===0'))
        if not import_only:
            loaded=js('(async()=>{let n=0,total=0;for(const e of __HVMF_DEMO1_CATALOG__.clips){const c=await __DEMO1.fetchClip(e.clipId);total+=c.knots.length;n++}return {clips:n,knots:total}})()')
            result['loaded_objects']=loaded
            check('all_16_clips_load',loaded==dict(clips=16,knots=8656))
            check('new_predeclared60_default',js('__DEMO1.getState().currentDuration===60&&__DEMO1.getState().taskCount===25&&__DEMO1.getState().planPredeclared&&__DEMO1.getState().currentId.includes("ordinary_walk60")&&__DEMO1.getState().currentId.includes("member0")'))
            check('history_velocity_NA_not_zero',js('__DEMO1.controlState(0).instantSpeed===null&&__DEMO1.controlState(0).actualDirection===null'))
            check('first3_chord_path_NA',js('[0,.1,.2].every(t=>__DEMO1.controlState(t).chordSpeed3===null&&__DEMO1.controlState(t).pathSpeed3===null)'))
            check('generated_speed_available',js('__DEMO1.controlState(.1).instantSpeed!==null&&__DEMO1.controlState(.3).chordSpeed3!==null'))
            check('N_A_visible_in_actual_DOM',js('document.getElementById("controlComparison").innerText.includes("N/A")'))
            js('document.getElementById("planPanel").scrollIntoView()');shot('privacy_t0_NA')
            result['raw_peaks']=js('(async()=>{const c=await __DEMO1.fetchClip(__DEMO1.getState().currentId);return {speed:Math.max(...c.knots.map(x=>x.speed)),acceleration:Math.max(...c.knots.map(x=>x.acceleration)),jerk:Math.max(...c.knots.map(x=>x.jerk))}})()')
            js('document.getElementById("seek").value=30;__DEMO1.render();document.getElementById("planPanel").scrollIntoView()');shot('new60_plan_current')
            js('document.getElementById("path").parentElement.scrollIntoView()');shot('new60_raw_signals')
            old=js('__HVMF_DEMO1_CATALOG__.clips.find(x=>x.artifactRole==="reused_sealed_cardinal48"&&x.member===3).clipId')
            activate(old)
            js('document.getElementById("seek").value=48;__DEMO1.render();document.getElementById("planPanel").scrollIntoView()')
            check('old48_member3_failure_preserved',js('__DEMO1.getState().currentControl.status==="FAILED"'))
            shot('old48_member3_failed')
            activate(js('__HVMF_DEMO1_CATALOG__.defaultClipId'))
            js('document.getElementById("play").click()');time.sleep(.3)
            check('actual_browser_animation_advances',js('__DEMO1.getState().playing&&__DEMO1.getState().time>.05'))
            js('document.getElementById("play").click()')
            call('Emulation.setDeviceMetricsOverride',dict(width=430,height=900,deviceScaleFactor=1,mobile=False))
            js('__DEMO1.render();document.getElementById("planPanel").scrollIntoView()')
            check('narrow430_no_document_overflow',js('innerWidth===430&&document.documentElement.scrollWidth<=document.documentElement.clientWidth'))
            shot('new_viewer_narrow430')
            call('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1050,deviceScaleFactor=1,mobile=False))
        if primary:
            meta, rows=import_run(primary,'#logFiles','primary')
            if secondary: import_run(secondary,'#comparisonFiles','secondary')
            time_value=rows[len(rows)//2]['model_time']
            js('document.getElementById("seek").value='+json.dumps(time_value)+';__DEMO1.render();document.getElementById("headingPanel").scrollIntoView()')
            result['current_heading_state']=js('JSON.parse(document.getElementById("headingState").textContent)')
            check('actual_dynamic_heading_visible',js('document.getElementById("headingStatus").textContent.includes("BaseHeading=" )&&document.getElementById("headingSummary").textContent.includes("Base × ExtraHead")'))
            shot('actual_heading_comparison')
            js('document.getElementById("path").parentElement.scrollIntoView()');shot('actual_raw_and_frame_signals')
            js('document.getElementById("logStatus").scrollIntoView()');shot('actual_mode_root_error')
            if secondary:
                js('document.getElementById("comparisonStatus").scrollIntoView()');shot('actual_second_run_summary')
            check('incorrect_heading_config_rejected',js('(()=>{try{__DEMO1.resolveMeta('+json.dumps(dict(meta,heading_config_sha256='0'*64))+');return false}catch(e){return e.message.includes("heading_config_sha256")}})()'))
        check('no_javascript_runtime_errors',not errors)
        result['status']='PASS'
    except BaseException as error:
        result.update(status='FAILED',error=repr(error),traceback=traceback.format_exc())
    finally:
        if connection: connection.close()
        if target_id:
            try:http('/json/close/'+target_id)
            except Exception:pass
        result.update(runtime_exceptions=errors,cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-wall,
                      browser_cpu_seconds='Owned and accounted separately by root')
        (output/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print(json.dumps(dict(status=result['status'],output=str(output),checks=len(result['checks']),error=result.get('error'))))
    if result['status']!='PASS':raise RuntimeError('Failed; exact receipt retained')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--primary')
    parser.add_argument('--secondary')
    parser.add_argument('--import-only',action='store_true')
    args=parser.parse_args()
    main(args.port,args.primary,args.secondary,args.import_only)
