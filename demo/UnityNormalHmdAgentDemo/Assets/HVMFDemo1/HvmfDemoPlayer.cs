using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using NormalHmdAgentDemo;
using UnityEngine;

namespace HvmfDemo1
{
    public sealed class HvmfDemoPlayer:MonoBehaviour
    {
        // One fixed mapping for every clip. This is scene placement, not calibration.
        private const double OriginX=4,OriginZ=-6;
        private MotionClip clip;
        private ClipCatalog catalog;
        private string dataRoot,baseOutput,output,clipPath,error;
        private string motionMode="translation";
        private string headingMode="movement_follow";
        private bool diagnosticUi;
        private CausalMovementHeading headingStream;
        private CausalMovementHeading.State headingState;
        private double appliedBaseYaw;
        private Quaternion appliedBaseRotation;
        private GameObject scaleCues;
        private string viewHeadingPolicy="world_z",viewHeadingSource;
        private double fixedViewYaw,fixedViewSin,fixedViewCos;
        private Quaternion fixedViewRotation;
        private Quaternion simulatedHeadRotation;
        private Transform root,tracking,viewHeading,head;
        private Camera firstPerson,observer;
        private Renderer positionMarker,targetMarker;
        private LineRenderer recordedPath,headingLine,plannedPath;
        private readonly List<Renderer> waypointMarkers=new List<Renderer>();
        private readonly List<int> waypointTaskIndices=new List<int>();
        private double mapMinX,mapMaxX,mapMinZ,mapMaxZ;
        private LegacyHeadRotationStream rotationStream;
        private StreamWriter frames,headNative,events;
        private readonly List<string> screenshots=new List<string>();
        private readonly HashSet<int> captured=new HashSet<int>();
        private double[] captureTimes;
        private double elapsed,lastWall,startWall,expectedX,expectedZ,modelExpectedX,modelExpectedZ,alpha,headAlpha,maxRootError,maxCameraError;
        private int sampleIndex,headIndex,frameIndex,seekEpoch,session,auditFrame;
        private int warmupFrames;
        private bool inWarmup;
        private bool paused,observerView,showCatalog,autoQuit,auditMode,closing,closed;
        private Vector2 catalogScroll,planScroll;
        private Font uiFont;
        private GUIStyle compactStyle,smallStyle;

        private static string Arg(string key,string fallback=null)
        {
            string[] args=Environment.GetCommandLineArgs();
            for(int i=0;i<args.Length;i++)
            {
                if(args[i].StartsWith(key+"=",StringComparison.Ordinal))return args[i].Substring(key.Length+1);
                if(args[i]==key && i+1<args.Length && !args[i+1].StartsWith("--"))return args[i+1];
            }
            return fallback;
        }
        private static bool Flag(string value){return Environment.GetCommandLineArgs().Contains(value);}
        internal static string Sha(byte[] b)
        {
            using(var h=SHA256.Create())return BitConverter.ToString(h.ComputeHash(b)).Replace("-","").ToLowerInvariant();
        }
        private void Awake()
        {
            autoQuit=Flag("--auto-quit");
            try
            {
            motionMode=Arg("--motion-mode","translation");
            if(!new[]{"translation","rotation","combined"}.Contains(motionMode))throw new ArgumentException("--motion-mode must be translation|rotation|combined");
            headingMode=Arg("--heading","movement_follow");
            if(!new[]{"movement_follow","fixed"}.Contains(headingMode))throw new ArgumentException("--heading must be movement_follow|fixed");
            string uiMode=Arg("--ui","clean");if(!new[]{"clean","diagnostic"}.Contains(uiMode))throw new ArgumentException("--ui must be clean|diagnostic");
            diagnosticUi=uiMode=="diagnostic";viewHeadingPolicy="world_z";
            Application.runInBackground=true;Application.targetFrameRate=60;QualitySettings.vSyncCount=0;
            // Invoke the original scene functions without adding its old motion controller.
            foreach(string method in new[]{"BuildLighting","BuildHorizonGarden"})
            {
                var f=typeof(NormalHmdDemoBootstrap).GetMethod(method,BindingFlags.NonPublic|BindingFlags.Static);
                if(f==null)throw new MissingMethodException(method);f.Invoke(null,null);
            }
            root=new GameObject("HVMF Translation Root - sole world XZ authority").transform;
            tracking=new GameObject("TrackingOrigin - fixed display eye height").transform;tracking.SetParent(root,false);
            tracking.localPosition=new Vector3(0,1.65f,0);
            viewHeading=new GameObject("BaseHeading - presentation yaw ONLY, never translation authority").transform;viewHeading.SetParent(tracking,false);
            head=new GameObject("ExtraHead - original model ROTATION ONLY").transform;head.SetParent(viewHeading,false);
            var cameraObject=new GameObject("HVMF First Person");cameraObject.transform.SetParent(head,false);
            firstPerson=cameraObject.AddComponent<Camera>();firstPerson.fieldOfView=75;firstPerson.nearClipPlane=.05f;firstPerson.farClipPlane=250;
            firstPerson.cullingMask=~(1<<31);firstPerson.depth=0;
            firstPerson.clearFlags=CameraClearFlags.Skybox;cameraObject.AddComponent<AudioListener>();
            observer=new GameObject("HVMF Overhead Observer").AddComponent<Camera>();
            observer.orthographic=true;observer.orthographicSize=12;observer.farClipPlane=250;observer.nearClipPlane=.1f;
            observer.depth=2;observer.clearFlags=CameraClearFlags.SolidColor;observer.backgroundColor=new Color(.025f,.045f,.055f);
            observer.transform.position=new Vector3(0,30,0);observer.transform.rotation=Quaternion.Euler(90,0,0);observer.enabled=false;
            positionMarker=CreateMarker("Actual HVMF position",new Color(.1f,.95f,.75f),.34f);
            targetMarker=CreateMarker("Current request target",new Color(1,.74f,.12f),.24f);
            recordedPath=CreateLine("Full recorded trajectory (playback evidence)",new Color(.1f,.75f,.9f),.055f);
            plannedPath=CreateLine("Predeclared waypoint polyline (not generated motion)",new Color(1f,.64f,.12f),.085f);
            headingLine=CreateLine("Actual horizontal head orientation",Color.white,.07f);headingLine.positionCount=2;
            uiFont=Font.CreateDynamicFontFromOSFont(new[]{"Microsoft YaHei UI","Arial"},15);
            }
            catch(Exception e){Fail(e);}
        }
        private static Renderer CreateMarker(string name,Color color,float size)
        {
            var go=GameObject.CreatePrimitive(PrimitiveType.Sphere);go.name=name;go.layer=31;go.transform.localScale=Vector3.one*size;
            var r=go.GetComponent<Renderer>();
            var template=Resources.Load<Material>("HvmfSurfaceMaterial");
            if(template==null)throw new InvalidOperationException("HvmfSurfaceMaterial resource missing; rebuild with DEMO1 builder.");
            r.material=new Material(template);r.material.color=color;
            r.shadowCastingMode=UnityEngine.Rendering.ShadowCastingMode.Off;
            Destroy(go.GetComponent<Collider>());return r;
        }
        private static LineRenderer CreateLine(string name,Color color,float width)
        {
            var line=new GameObject(name).AddComponent<LineRenderer>();line.gameObject.layer=31;line.useWorldSpace=true;line.widthMultiplier=width;
            line.material=new Material(Shader.Find("Sprites/Default"));line.startColor=color;line.endColor=color;
            line.shadowCastingMode=UnityEngine.Rendering.ShadowCastingMode.Off;line.receiveShadows=false;return line;
        }
        private void Start()
        {
            if(error!=null)return;
            try
            {
                dataRoot=Path.Combine(Application.streamingAssetsPath,"HvmfDemo1");
                string catalogPath=Path.Combine(dataRoot,"catalog.json");
                if(File.Exists(catalogPath))catalog=JsonUtility.FromJson<ClipCatalog>(File.ReadAllText(catalogPath));
                autoQuit=Flag("--auto-quit");auditMode=Flag("--audit-fixed60");observerView=Flag("--observer");
                baseOutput=Path.GetFullPath(Arg("--output",Path.Combine(Application.persistentDataPath,"HVMF_DEMO1_VISUAL_REFINEMENT",DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff"))));
                if(Directory.Exists(baseOutput)&&Directory.EnumerateFileSystemEntries(baseOutput).Any())throw new InvalidOperationException("Output directory must be new or empty: "+baseOutput);
                Directory.CreateDirectory(baseOutput);
                string requested=Arg("--clip");
                if(string.IsNullOrEmpty(requested))
                {
                    if(catalog==null||catalog.clips==null||catalog.clips.Length==0)throw new InvalidOperationException("No packaged clips; pass --clip absolute-file.json.");
                    var preferred=catalog.clips.FirstOrDefault(c=>c.clipId==catalog.defaultClipId)??catalog.clips[0];
                    requested=Path.Combine(dataRoot,preferred.path);
                }
                LoadClip(Path.GetFullPath(requested));
            }
            catch(Exception e){Fail(e);}
        }
        private void LoadClip(string path)
        {
            if(frames!=null)Finish("clip_switch",false);
            byte[] raw=File.ReadAllBytes(path);var next=JsonUtility.FromJson<MotionClip>(System.Text.Encoding.UTF8.GetString(raw));
            Validate(next);clip=next;clipPath=path;
            ConfigureFixedViewHeading();headingStream=new CausalMovementHeading(clip.knots);
            output=session==0?baseOutput:Path.Combine(baseOutput,"session_"+session.ToString("D3")+"_"+Safe(clip.clipId));session++;
            if(output!=baseOutput && Directory.Exists(output))throw new IOException("Session directory exists.");
            Directory.CreateDirectory(output);File.WriteAllBytes(Path.Combine(output,"raw_input_clip.json"),raw);
            frames=NewWriter("frames.jsonl");headNative=NewWriter("head_native.jsonl");events=NewWriter("events.jsonl");
            elapsed=0;frameIndex=0;seekEpoch=0;auditFrame=0;warmupFrames=0;inWarmup=true;maxRootError=0;maxCameraError=0;paused=false;closing=false;closed=false;
            captured.Clear();screenshots.Clear();
            int headSeed=clip.headSeed==0?clip.seed:clip.headSeed;
            rotationStream=new LegacyHeadRotationStream(headSeed,r=>headNative.WriteLine(JsonUtility.ToJson(r)));
            var runtime=rotationStream.Runtime;
            var metadata=new RunMetadata{clipId=clip.clipId,clipSha256=Sha(raw),clipSourcePath=Path.GetFileName(path),modelVersion=clip.modelVersion,
                seed=clip.seed,member=clip.member,headSeed=headSeed,headSeedWindowIndex=rotationStream.SeedWindowIndex,
                translationExecutionMode=string.IsNullOrEmpty(clip.executionMode)?"pregenerated_frozen_inference":clip.executionMode,
                playbackMode=auditMode?"fixed60_audit":"real_time",sourceUnits=clip.sourceUnits,unitsPerL=clip.unitsPerL,
                originX=OriginX,originZ=OriginZ,rootY=0,eyeHeightSceneUnits=1.65,sourceDtSeconds=clip.sampleDtSeconds,headDtSeconds=rotationStream.Dt,durationSeconds=clip.durationSeconds,
                headModelSha256=runtime.ExportSha256,headSourceModelSha256=runtime.Data.sourceModelSha256,
                headCombination="Unmodified legacy autonomous9D process; render rotation only. Old root yaw and all old translation excluded. Not joint conditional training.",
                motion_mode=motionMode,translation_enabled=motionMode!="rotation",simulated_head_rotation_enabled=motionMode!="translation",
                view_heading_policy=headingMode,view_heading_source="independent_BaseHeading_presentation_adapter",fixed_view_yaw_degrees=fixedViewYaw,
                fixed_view_qx=fixedViewRotation.x,fixed_view_qy=fixedViewRotation.y,fixed_view_qz=fixedViewRotation.z,fixed_view_qw=fixedViewRotation.w,
                base_heading_policy=headingMode,heading_config_json=CausalMovementHeading.ConfigJson,heading_config_sha256=CausalMovementHeading.ConfigHash,heading_algorithm_version=CausalMovementHeading.AlgorithmVersion,ui_mode=diagnosticUi?"diagnostic":"clean",
                base_heading_effective_policy=motionMode=="rotation"?"fixed":headingMode,base_heading_override=motionMode=="rotation"?"rotation_only_world_z":"none",
                task_state_semantics="Saved reference-clip execution status. Rotation-only disables displayed translation; source task outcomes do not establish task execution in that display mode.",
                renderInterpolation="World XZ piecewise-linear between original10Hz position knots; HeadLocal quaternion SLERP at native0.027s knots. No smoothing/physics correction. Render derivatives differ from10Hz finite differences.",
                headGoldenError=runtime.GoldenMaxAbsError,headEventGoldenError=runtime.EventGoldenMaxAbsError,
                headRootInnovationGoldenError=runtime.InnovationGoldenMaxAbsError,headCombinedGoldenError=runtime.CombinedStochasticGoldenMaxAbsError,
                unityVersion=Application.unityVersion,graphicsDevice=SystemInfo.graphicsDeviceName,operatingSystem=SystemInfo.operatingSystem,startedUtc=DateTime.UtcNow.ToString("O")};
            File.WriteAllText(Path.Combine(output,"run_metadata.json"),JsonUtility.ToJson(metadata,true));
            string captures=Arg("--capture-times");
            captureTimes=!string.IsNullOrEmpty(captures)?captures.Split(',').Select(v=>double.Parse(v,CultureInfo.InvariantCulture)).ToArray():
                Flag("--capture")?new[]{0.0,clip.durationSeconds*.5,Math.Max(0,clip.durationSeconds-.2)}:new double[0];
            mapMinX=clip.knots.Min(k=>k.x)*clip.unitsPerL;mapMaxX=clip.knots.Max(k=>k.x)*clip.unitsPerL;
            mapMinZ=clip.knots.Min(k=>k.z)*clip.unitsPerL;mapMaxZ=clip.knots.Max(k=>k.z)*clip.unitsPerL;
            recordedPath.positionCount=clip.knots.Length;
            for(int i=0;i<clip.knots.Length;i++)recordedPath.SetPosition(i,new Vector3((float)(OriginX+clip.knots[i].x*clip.unitsPerL),.1f,(float)(OriginZ+clip.knots[i].z*clip.unitsPerL)));
            BuildPlanOverlay();BuildScaleCues();
            startWall=lastWall=Time.unscaledTimeAsDouble;SetView();ApplyPose();
            events.WriteLine("{\"event\":\"start\",\"model_time\":0,\"explicit_clip_reset\":true}");
        }
        private static string Safe(string s){return new string((s??"clip").Select(c=>char.IsLetterOrDigit(c)||c=='-'||c=='_'?c:'_').ToArray());}
        private void BuildPlanOverlay()
        {
            foreach(var marker in waypointMarkers)if(marker!=null)Destroy(marker.gameObject);
            waypointMarkers.Clear();waypointTaskIndices.Clear();planScroll=Vector2.zero;
            var points=new List<Vector3>{new Vector3((float)(OriginX+clip.knots[0].x*clip.unitsPerL),.14f,(float)(OriginZ+clip.knots[0].z*clip.unitsPerL))};
            if(clip.tasks!=null)for(int i=0;i<clip.tasks.Length;i++)
            {
                var task=clip.tasks[i];if(!task.hasSpatialTarget)continue;
                double x=task.targetX*clip.unitsPerL,z=task.targetZ*clip.unitsPerL;
                mapMinX=Math.Min(mapMinX,x);mapMaxX=Math.Max(mapMaxX,x);mapMinZ=Math.Min(mapMinZ,z);mapMaxZ=Math.Max(mapMaxZ,z);
                points.Add(new Vector3((float)(OriginX+x),.14f,(float)(OriginZ+z)));
                var marker=CreateMarker("Predeclared waypoint "+(i+1),new Color(1,.64f,.12f),.13f);
                marker.transform.position=points[points.Count-1];waypointMarkers.Add(marker);waypointTaskIndices.Add(i);
            }
            plannedPath.positionCount=points.Count;plannedPath.SetPositions(points.ToArray());
        }
        private void FitObserver()
        {
            observer.transform.position=new Vector3((float)(OriginX+(mapMinX+mapMaxX)*.5),30,(float)(OriginZ+(mapMinZ+mapMaxZ)*.5));
            observer.orthographicSize=Mathf.Max(1.8f,(float)Math.Max(mapMaxZ-mapMinZ,(mapMaxX-mapMinX)/Math.Max(.1,observer.aspect))*.64f);
        }
        private void BuildScaleCues()
        {
            if(scaleCues!=null)return; // Fixed scene bounds, independent of the selected member.
            scaleCues=new GameObject("Visual scale references - scene units, NOT metre calibration");
            // Root's predeclared plan bounds plus a fixed surrounding margin.
            // All these lines are static, without colliders or feedback.
            const int minX=0,maxX=22,minZ=-13,maxZ=9;
            for(int x=minX;x<=maxX;x++)ScaleLine("Grid X "+x,new Vector3(x,.014f,minZ),new Vector3(x,.014f,maxZ),x%5==0?.018f:.009f,new Color(.16f,.24f,.23f));
            for(int z=minZ;z<=maxZ;z++)ScaleLine("Grid Z "+z,new Vector3(minX,.014f,z),new Vector3(maxX,.014f,z),z%5==0?.018f:.009f,new Color(.16f,.24f,.23f));
            MakeRuler("2 scene units",new Vector3((float)OriginX-1.3f,.075f,(float)OriginZ),2);
            MakeRuler("5 scene units",new Vector3((float)OriginX-1.7f,.075f,(float)OriginZ),5);
        }
        private void ScaleLine(string name,Vector3 start,Vector3 end,float width,Color color)
        {
            var line=CreateLine(name,width>.02f?color:new Color(color.r,color.g,color.b,1),width);
            line.gameObject.layer=0;line.transform.SetParent(scaleCues.transform,false);line.positionCount=2;line.SetPosition(0,start);line.SetPosition(1,end);
        }
        private void MakeRuler(string label,Vector3 start,int length)
        {
            Color color=new Color(.32f,.40f,.37f);ScaleLine(label,start,start+Vector3.forward*length,.025f,color);
            for(int i=0;i<=length;i++)ScaleLine(label+" tick "+i,start+Vector3.forward*i-Vector3.right*.12f,start+Vector3.forward*i+Vector3.right*.12f,.02f,color);
            var go=new GameObject(label+" label");go.transform.SetParent(scaleCues.transform,false);
            go.transform.position=start+new Vector3(-.15f,.015f,length+.2f);go.transform.rotation=Quaternion.Euler(90,0,0);
            var text=go.AddComponent<TextMesh>();text.text=label;text.fontSize=48;text.characterSize=.055f;text.anchor=TextAnchor.MiddleCenter;text.color=color;
        }
        private void ConfigureFixedViewHeading()
        {
            double dx=0,dz=1;viewHeadingSource="fixed_world_z_plan_frame";
            if(viewHeadingPolicy=="initial_request_forward")
            {
                var first=clip.tasks!=null&&clip.tasks.Length>0?clip.tasks[0]:null;
                if(first!=null&&first.hasSpatialTarget)
                {
                    dx=first.targetX-clip.knots[0].x;dz=first.targetZ-clip.knots[0].z;
                }
                else{dx=0;dz=0;}
                viewHeadingSource="first_declared_spatial_request_minus_initial_position";
                if(dx*dx+dz*dz<=1e-16)
                {
                    // t0 dx/dz is explicitly the last observed history increment,
                    // never the first generated future displacement.
                    if(!clip.knots[0].isInitialState)throw new InvalidDataException("Causal heading fallback requires initial-history knot.");
                    dx=clip.knots[0].dx;dz=clip.knots[0].dz;viewHeadingSource="causal_last_history_increment";
                    if(dx*dx+dz*dz<=1e-16){dx=0;dz=1;viewHeadingSource="world_z_zero_causal_reference";}
                }
            }
            fixedViewYaw=Math.Atan2(dx,dz)*180/Math.PI;
            fixedViewSin=Math.Sin(fixedViewYaw*Math.PI/180);fixedViewCos=Math.Cos(fixedViewYaw*Math.PI/180);
            fixedViewRotation=Quaternion.Euler(0,(float)fixedViewYaw,0).normalized;
            viewHeading.localPosition=Vector3.zero;viewHeading.localRotation=fixedViewRotation;
        }
        private StreamWriter NewWriter(string name){return new StreamWriter(new FileStream(Path.Combine(output,name),FileMode.CreateNew,FileAccess.Write,FileShare.Read));}
        private static void Validate(MotionClip v)
        {
            if(v==null||v.knots==null||v.knots.Length<2||v.unitsPerL<=0||!double.IsFinite(v.unitsPerL)||v.durationSeconds<=0)throw new InvalidDataException("Invalid clip contract.");
            if(Math.Abs(v.sampleDtSeconds-.1)>1e-8||Math.Abs(v.knots[0].t)>1e-8||Math.Abs(v.knots[v.knots.Length-1].t-v.durationSeconds)>1e-6)throw new InvalidDataException("Expected complete original10Hz knots including t0.");
            for(int i=0;i<v.knots.Length;i++)
            {
                var k=v.knots[i];if(!double.IsFinite(k.x)||!double.IsFinite(k.z)||!double.IsFinite(k.t))throw new InvalidDataException("Nonfinite knot.");
                if(i>0&&Math.Abs(k.t-v.knots[i-1].t-.1)>1e-6)throw new InvalidDataException("Discontinuous sample clock.");
            }
        }
        private void Update()
        {
            if(error!=null||clip==null||closed)return;
            try
            {
                double now=Time.unscaledTimeAsDouble;
                // Time values are cached for the frame. Loading a model in Start
                // must not become elapsed motion on the next Update. Render t0
                // for three explicit warmup frames before starting the 1x clock.
                inWarmup=warmupFrames<3;
                if(inWarmup){warmupFrames++;startWall=now;elapsed=0;}
                else if(!paused&&!closing)
                {
                    elapsed=auditMode?Math.Min(clip.durationSeconds,auditFrame++/60.0):Math.Min(clip.durationSeconds,elapsed+now-lastWall);
                }
                lastWall=now;
                if(Input.GetKeyDown(KeyCode.Space))TogglePause();
                if(Input.GetKeyDown(KeyCode.H)){diagnosticUi=!diagnosticUi;showCatalog=false;SetView();events.WriteLine("{\"event\":\"ui_mode_switch\",\"model_time\":"+elapsed.ToString("R",CultureInfo.InvariantCulture)+",\"ui_mode\":\""+(diagnosticUi?"diagnostic":"clean")+"\"}");}
                if(Input.GetKeyDown(KeyCode.F))SetHeadingMode(headingMode=="fixed"?"movement_follow":"fixed");
                if(Input.GetKeyDown(KeyCode.C)){observerView=!observerView;SetView();}
                ApplyPose();
            }
            catch(Exception e){Fail(e);}
        }
        private void ApplyPose()
        {
            sampleIndex=Math.Min(clip.knots.Length-2,Math.Max(0,(int)Math.Floor(elapsed/clip.sampleDtSeconds)));
            var a=clip.knots[sampleIndex];var b=clip.knots[sampleIndex+1];alpha=Math.Max(0,Math.Min(1,(elapsed-a.t)/(b.t-a.t)));
            modelExpectedX=OriginX+(a.x+(b.x-a.x)*alpha)*clip.unitsPerL;modelExpectedZ=OriginZ+(a.z+(b.z-a.z)*alpha)*clip.unitsPerL;
            expectedX=motionMode=="rotation"?OriginX+clip.knots[0].x*clip.unitsPerL:modelExpectedX;
            expectedZ=motionMode=="rotation"?OriginZ+clip.knots[0].z*clip.unitsPerL:modelExpectedZ;
            root.SetPositionAndRotation(new Vector3((float)expectedX,0,(float)expectedZ),Quaternion.identity);
            tracking.localPosition=new Vector3(0,1.65f,0);tracking.localRotation=Quaternion.identity;head.localPosition=Vector3.zero;
            headingState=headingStream.At(elapsed);appliedBaseYaw=motionMode=="rotation"||headingMode=="fixed"?fixedViewYaw:headingState.yaw;
            appliedBaseRotation=Quaternion.Euler(0,(float)appliedBaseYaw,0).normalized;
            viewHeading.localPosition=Vector3.zero;viewHeading.localRotation=appliedBaseRotation;
            simulatedHeadRotation=rotationStream.At(elapsed,out headIndex,out headAlpha);
            head.localRotation=motionMode=="translation"?Quaternion.identity:simulatedHeadRotation;
            positionMarker.transform.position=root.position+Vector3.up*.18f;
            var forward=Vector3.ProjectOnPlane(firstPerson.transform.forward,Vector3.up).normalized;
            headingLine.SetPosition(0,root.position+Vector3.up*.25f);headingLine.SetPosition(1,root.position+Vector3.up*.25f+forward);
            var task=CurrentTask();
            if(task!=null&&task.hasSpatialTarget)
            {
                double tx=task.targetX,tz=task.targetZ;
                if(clip.updates!=null)foreach(var change in clip.updates)if(change.taskId==task.taskId&&change.time<=elapsed){tx=change.targetX;tz=change.targetZ;}
                targetMarker.transform.position=new Vector3((float)(OriginX+tx*clip.unitsPerL),.18f,(float)(OriginZ+tz*clip.unitsPerL));
            }
            targetMarker.enabled=task!=null&&task.hasSpatialTarget;
            for(int i=0;i<waypointMarkers.Count;i++)waypointMarkers[i].material.color=TaskColor(clip.tasks[waypointTaskIndices[i]]);
        }
        private MotionKnot CurrentKnot(){return clip.knots[Math.Min(clip.knots.Length-1,(int)Math.Floor((elapsed+1e-9)/clip.sampleDtSeconds))];}
        private MotionTask NativeTask()
        {
            int index=CurrentKnot().taskIndex;
            return clip.tasks!=null&&index>=0&&index<clip.tasks.Length?clip.tasks[index]:null;
        }
        private int CurrentTaskIndex()
        {
            if(clip.tasks==null||clip.tasks.Length==0)return -1;
            for(int i=0;i<clip.tasks.Length;i++)if(elapsed>=clip.tasks[i].startTime-1e-8&&elapsed<clip.tasks[i].endTime-1e-8)return i;
            return elapsed>=clip.tasks[clip.tasks.Length-1].endTime-1e-8?clip.tasks.Length-1:0;
        }
        private MotionTask CurrentTask(){int i=CurrentTaskIndex();return i<0?null:clip.tasks[i];}
        private void CurrentRequestValues(MotionTask task,out double x,out double z,out double low,out double high)
        {
            x=task==null?0:task.targetX;z=task==null?0:task.targetZ;low=task==null?0:task.speedLow;high=task==null?0:task.speedHigh;
            if(task!=null&&clip.updates!=null)foreach(var change in clip.updates)if(change.taskId==task.taskId&&change.time<=elapsed){x=change.targetX;z=change.targetZ;low=change.speedLow;high=change.speedHigh;}
        }
        private string TaskStatus(MotionTask task)
        {
            if(elapsed<task.startTime-1e-8)return "PENDING";
            if(elapsed<task.deadlineTime-1e-8)return "ACTIVE";
            return string.IsNullOrEmpty(task.result)?"ENDED / NO RESULT":task.result;
        }
        private Color TaskColor(MotionTask task)
        {
            if(elapsed<task.startTime-1e-8)return new Color(.62f,.60f,.50f);
            if(elapsed<task.deadlineTime-1e-8)return new Color(.30f,.70f,1f);
            if(!task.hasSpatialResult&&!task.hasSpeedResult)return new Color(.62f,.60f,.50f);
            return task.jointSuccess?new Color(.35f,.90f,.60f):new Color(1f,.43f,.36f);
        }
        private string PlannedDirection(MotionTask task)
        {
            if(task==null)return "unspecified";
            double dx=task.plannedDirectionX,dz=task.plannedDirectionZ;
            if(!task.hasPlannedDirection)
            {
                if(!task.hasSpatialTarget)return "unspecified";
                int index=Array.IndexOf(clip.tasks,task);
                dx=task.targetX-(index>0?clip.tasks[index-1].targetX:clip.knots[0].x);
                dz=task.targetZ-(index>0?clip.tasks[index-1].targetZ:clip.knots[0].z);
            }
            if(dx*dx+dz*dz<1e-16)return "hold / zero delta";
            string direction=Math.Abs(dz)>=Math.Abs(dx)?(dz>=0?"FORWARD +Z":"BACKWARD -Z"):(dx>=0?"RIGHT +X":"LEFT -X");
            return direction+" ("+Math.Atan2(dx,dz).ToString("F2")+" rad from +Z)";
        }
        private void LateUpdate()
        {
            if(error!=null||clip==null||closed)return;
            try
            {
                var p=root.position;var cp=firstPerson.transform.position;var hq=head.localRotation;var cq=firstPerson.transform.rotation;var knot=CurrentKnot();var task=NativeTask();var current=CurrentTask();
                double tx,tz,vlow,vhigh;CurrentRequestValues(current,out tx,out tz,out vlow,out vhigh);
                maxRootError=Math.Max(maxRootError,Math.Sqrt(Math.Pow(p.x-expectedX,2)+Math.Pow(p.z-expectedZ,2)));
                maxCameraError=Math.Max(maxCameraError,Math.Sqrt(Math.Pow(cp.x-p.x,2)+Math.Pow(cp.z-p.z,2)));
                var f=new FrameRecord{clip_id=clip.clipId,frame_index=frameIndex++,model_time=elapsed,wall_time=Time.unscaledTimeAsDouble-startWall,
                    sample_index=sampleIndex,alpha=alpha,head_sample_index=headIndex,head_alpha=headAlpha,expected_x=expectedX,expected_z=expectedZ,
                    model_expected_x=modelExpectedX,model_expected_z=modelExpectedZ,motion_mode=motionMode,
                    view_heading_policy=headingMode,view_heading_source="independent_BaseHeading_presentation_adapter",fixed_view_yaw_degrees=fixedViewYaw,
                    base_heading_policy=headingMode,heading_config_sha256=CausalMovementHeading.ConfigHash,heading_algorithm_version=CausalMovementHeading.AlgorithmVersion,ui_mode=diagnosticUi?"diagnostic":"clean",
                    base_heading_effective_policy=motionMode=="rotation"?"fixed":headingMode,base_heading_override=motionMode=="rotation"?"rotation_only_world_z":"none",
                    applied_base_yaw_degrees=appliedBaseYaw,follow_candidate_yaw_degrees=headingState.yaw,heading_target_yaw_degrees=headingState.targetYaw,
                    heading_input_vx=headingState.inputVx,heading_input_vz=headingState.inputVz,heading_input_speed=headingState.inputSpeed,heading_input_time=headingState.inputTime,
                    heading_input_valid=headingState.inputValid,heading_held=!headingState.moving,heading_hold_reason=headingState.holdReason,heading_source_index=headingState.sourceIndex,
                    incrementAvailable=knot.incrementAvailable,velocityAvailable=knot.velocityAvailable,accelerationAvailable=knot.accelerationAvailable,
                    jerkAvailable=knot.jerkAvailable,chordSpeed3Available=knot.chordSpeed3Available,pathSpeed3Available=knot.pathSpeed3Available,
                    heading_angular_velocity=headingState.angularVelocity,base_qx=appliedBaseRotation.x,base_qy=appliedBaseRotation.y,base_qz=appliedBaseRotation.z,base_qw=appliedBaseRotation.w,
                    fixed_view_qx=fixedViewRotation.x,fixed_view_qy=fixedViewRotation.y,fixed_view_qz=fixedViewRotation.z,fixed_view_qw=fixedViewRotation.w,
                    signed_view_forward_speed=knot.vx*Math.Sin(appliedBaseYaw*Math.PI/180)+knot.vz*Math.Cos(appliedBaseYaw*Math.PI/180),
                    signed_view_right_speed=knot.vx*Math.Cos(appliedBaseYaw*Math.PI/180)-knot.vz*Math.Sin(appliedBaseYaw*Math.PI/180),
                    root_x=p.x,root_y=p.y,root_z=p.z,camera_x=cp.x,camera_y=cp.y,camera_z=cp.z,
                    head_qx=hq.x,head_qy=hq.y,head_qz=hq.z,head_qw=hq.w,camera_qx=cq.x,camera_qy=cq.y,camera_qz=cq.z,camera_qw=cq.w,
                    simulated_head_qx=simulatedHeadRotation.x,simulated_head_qy=simulatedHeadRotation.y,simulated_head_qz=simulatedHeadRotation.z,simulated_head_qw=simulatedHeadRotation.w,
                    translation_enabled=motionMode!="rotation",simulated_head_rotation_enabled=motionMode!="translation",real_device_tracking=false,
                    startup_warmup=inWarmup,
                    task_state_semantics=motionMode=="rotation"?"reference_clip_only_translation_disabled":"saved_reference_clip_execution",
                    task_id=task==null?"none":task.taskId,status=knot.status,constraint_released=knot.constraintReleased,paused=paused,seek_epoch=seekEpoch,
                    current_request_task_id=current==null?"none":current.taskId,current_request_status=current==null?"NONE":TaskStatus(current),current_request_phase=current==null?"":current.phaseLabel,
                    current_request_has_spatial_target=current!=null&&current.hasSpatialTarget,current_request_has_speed_target=current!=null&&current.hasSpeedTarget,
                    current_request_target_x=tx,current_request_target_z=tz,current_request_speed_low=vlow,current_request_speed_high=vhigh,current_request_deadline=current==null?0:current.deadlineTime,
                    playback_mode=auditMode?"fixed60_audit":"real_time",view=observerView?"overhead":"first_person"};
                string frameJson=JsonUtility.ToJson(f);
                if(!knot.velocityAvailable)frameJson=Regex.Replace(frameJson,"\"(signed_view_(?:forward|right)_speed)\":[^,}]+",m=>"\""+m.Groups[1].Value+"\":null");
                frames.WriteLine(frameJson);
                if(frameIndex%60==0){frames.Flush();headNative.Flush();events.Flush();}
                for(int i=0;i<captureTimes.Length;i++)if(!captured.Contains(i)&&elapsed+1e-8>=captureTimes[i])
                {
                    string file=Path.Combine(output,"capture_"+i.ToString("D2")+"_t"+elapsed.ToString("F3",CultureInfo.InvariantCulture)+".png");
                    ScreenCapture.CaptureScreenshot(file);captured.Add(i);screenshots.Add(file);
                }
                if(elapsed>=clip.durationSeconds&&!closing)
                {
                    paused=true;closing=autoQuit;
                    if(autoQuit)StartCoroutine(FinishAndQuit());
                }
            }
            catch(Exception e){Fail(e);}
        }
        private IEnumerator FinishAndQuit()
        {
            yield return null;yield return null;
            Finish("full_clip_played",true);Application.Quit(0);
        }
        private void SetView()
        {
            firstPerson.enabled=!observerView;firstPerson.rect=new Rect(0,0,1,1);
            observer.enabled=observerView||diagnosticUi;observer.rect=observerView?new Rect(0,0,1,1):new Rect(.40f,0,.28f,.31f);
            positionMarker.enabled=true;recordedPath.enabled=true;headingLine.enabled=true;plannedPath.enabled=true;
            targetMarker.enabled=clip!=null&&CurrentTask()!=null&&CurrentTask().hasSpatialTarget;
            if(clip!=null)FitObserver();
        }
        private void SetHeadingMode(string mode)
        {
            headingMode=mode;ApplyPose();
            events.WriteLine("{\"event\":\"heading_display_switch\",\"model_time\":"+elapsed.ToString("R",CultureInfo.InvariantCulture)+",\"base_heading_policy\":\""+mode+"\",\"state_reset\":false}");
        }
        private void SetMotionMode(string mode)
        {
            if(motionMode==mode)return;motionMode=mode;SetView();ApplyPose();
            events.WriteLine("{\"event\":\"display_mode_switch\",\"model_time\":"+elapsed.ToString("R",CultureInfo.InvariantCulture)+",\"motion_mode\":\""+mode+"\",\"state_reset\":false}");
        }
        private void TogglePause()
        {
            paused=!paused;events.WriteLine("{\"event\":\"pause_toggle\",\"model_time\":"+elapsed.ToString("R",CultureInfo.InvariantCulture)+",\"paused\":"+(paused?"true":"false")+"}");
        }
        private void Seek(double t)
        {
            elapsed=Math.Max(0,Math.Min(clip.durationSeconds,t));auditFrame=(int)Math.Round(elapsed*60);seekEpoch++;lastWall=Time.unscaledTimeAsDouble;
            events.WriteLine("{\"event\":\"explicit_seek\",\"model_time\":"+elapsed.ToString("R",CultureInfo.InvariantCulture)+",\"seek_epoch\":"+seekEpoch+"}");
            ApplyPose();
        }
        private static string Available(double value,bool available){return available?value.ToString("F3",CultureInfo.InvariantCulture):"N/A";}
        private void OnGUI()
        {
            if(uiFont!=null)GUI.skin.font=uiFont;
            if(error!=null){GUI.Box(new Rect(12,12,Screen.width-24,220),"HVMF DEMO1 STOPPED\n"+error);return;}
            if(clip==null)return;
            if(compactStyle==null)
            {
                compactStyle=new GUIStyle(GUI.skin.label){fontSize=14,wordWrap=true};
                smallStyle=new GUIStyle(GUI.skin.label){fontSize=12,wordWrap=true};
            }
            if(!diagnosticUi)
            {
                GUI.Box(new Rect(12,Screen.height-44,Mathf.Min(Screen.width-24,920),32),
                    (auditMode?"Audit60":"1x")+" | "+(motionMode=="rotation"?"fixed +Z (Rotation Only)":headingMode)+" | extra head "+(motionMode=="translation"?"OFF":"SIMULATED")+
                    (motionMode=="rotation"?" | translation OFF":"")+" | H: details | F: heading | Space: pause | C: overview");
                return;
            }
            float width=Screen.width-24,split=Screen.width*.68f;
            // Camera viewports do not clear the UI-only right column. Opaque
            // repaint prevents old GUI text accumulating outside those views.
            Color backgroundColor=GUI.color;GUI.color=new Color(.025f,.03f,.035f,1);
            GUI.DrawTexture(new Rect(0,0,Screen.width,187),Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(split,187,Screen.width-split,Screen.height-187),Texture2D.whiteTexture);
            GUI.color=backgroundColor;
            GUI.Box(new Rect(0,0,Screen.width,187),GUIContent.none);
            GUILayout.BeginArea(new Rect(12,7,width,145));
            GUILayout.Label("HVMF VISUAL REFINEMENT | SAME FROZEN TRANSLATION | H: CLEAN VIEW | F: HEADING",compactStyle);
            GUILayout.Label((clip.controlPlan==null?clip.title:clip.controlPlan.title)+" | "+clip.modelVersion+" | seed "+clip.seed+" | member "+clip.member,compactStyle);
            GUILayout.BeginHorizontal();
            if(GUILayout.Button("Translation Only",GUILayout.Width(135)))SetMotionMode("translation");
            if(GUILayout.Button("Rotation Only",GUILayout.Width(120)))SetMotionMode("rotation");
            if(GUILayout.Button("Combined",GUILayout.Width(95)))SetMotionMode("combined");
            if(GUILayout.Button(paused?"Play":"Pause",GUILayout.Width(65)))TogglePause();
            if(GUILayout.Button("Replay",GUILayout.Width(65))){Seek(0);paused=false;}
            if(GUILayout.Button(observerView?"First person [C]":"Overhead [C]",GUILayout.Width(135))){observerView=!observerView;SetView();}
            if(GUILayout.Button("All clips / models / seeds / members")){showCatalog=!showCatalog;}
            GUILayout.EndHorizontal();
            GUILayout.Label((auditMode?"FIXED60 AUDIT":"REAL TIME 1x")+" | "+(motionMode=="translation"?"TRANSLATION ONLY; rotation not applied":motionMode=="rotation"?"ROTATION ONLY; reference translation disabled":"COMBINED; simulated head")+
                " | real tracking: NO | 1 L = "+clip.unitsPerL+" scene units, not metres",smallStyle);
            float requested=GUILayout.HorizontalSlider((float)elapsed,0,(float)clip.durationSeconds);
            if(Math.Abs(requested-elapsed)>.035)Seek(requested);
            GUILayout.Label(elapsed.ToString("F2")+" / "+clip.durationSeconds.ToString("F1")+" s | "+(motionMode=="rotation"?"fixed +Z (Rotation Only override)":headingMode)+" base "+appliedBaseYaw.ToString("F1")+" deg | "+headingState.holdReason+" | H: clean | F: heading | logged seek",smallStyle);
            GUILayout.EndArea();
            if(clip.tasks!=null&&clip.tasks.Length>0)
            {
                float cell=width/clip.tasks.Length;
                for(int i=0;i<clip.tasks.Length;i++)
                {
                    Color saved=GUI.color;GUI.color=TaskColor(clip.tasks[i]);
                    var cellRect=new Rect(12+i*cell,153,cell-2,28);
                    GUI.DrawTexture(cellRect,Texture2D.whiteTexture);GUI.color=Color.black;
                    GUI.Label(cellRect,(i+1).ToString(),new GUIStyle(GUI.skin.label){alignment=TextAnchor.MiddleCenter});GUI.color=saved;
                }
            }
            var k=CurrentKnot();var task=CurrentTask();double tx,tz,vlow,vhigh;
            CurrentRequestValues(task,out tx,out tz,out vlow,out vhigh);
            float infoWidth=Mathf.Min(470,split-20);
            GUILayout.BeginArea(new Rect(12,194,infoWidth,260),GUI.skin.box);
            GUILayout.Label((motionMode=="rotation"?"REFERENCE REQUEST (translation disabled)":"CURRENT REQUEST")+" "+(task==null?"none":task.taskId+" | "+TaskStatus(task)),compactStyle);
            if(task!=null)
            {
                GUILayout.Label((task.phaseLabel??"")+" | "+PlannedDirection(task),compactStyle);
                GUILayout.Label("Target "+(task.hasSpatialTarget?"("+tx.ToString("F3")+", "+tz.ToString("F3")+") L":"none")+
                    " | due "+task.deadlineTime.ToString("F1")+" s",compactStyle);
                GUILayout.Label("TERMINAL speed ["+vlow.ToString("F3")+", "+vhigh.ToString("F3")+"] L/s"+
                    (clip.controlPlan==null?"":"; path cap "+task.terminalPathCap.ToString("F3")),compactStyle);
            }
            double nativeX=(modelExpectedX-OriginX)/clip.unitsPerL,nativeZ=(modelExpectedZ-OriginZ)/clip.unitsPerL;
            GUILayout.Label("Source actual ("+nativeX.ToString("F3")+", "+nativeZ.ToString("F3")+") L | inst. speed "+Available(k.speed,k.velocityAvailable),compactStyle);
            GUILayout.Label(!k.velocityAvailable?"Raw direction N/A | forward N/A / right N/A":
                "Raw direction "+(k.speed<1e-9?"zero":(Math.Atan2(k.vx,k.vz)*180/Math.PI).ToString("F1")+" deg")+
                " | forward "+(k.vx*Math.Sin(appliedBaseYaw*Math.PI/180)+k.vz*Math.Cos(appliedBaseYaw*Math.PI/180)).ToString("+0.000;-0.000;0.000")+" / right "+(k.vx*Math.Cos(appliedBaseYaw*Math.PI/180)-k.vz*Math.Sin(appliedBaseYaw*Math.PI/180)).ToString("+0.000;-0.000;0.000"),compactStyle);
            if(clip.controlPlan!=null)GUILayout.Label("Current .3 s chord "+Available(k.chordSpeed3,k.chordSpeed3Available)+" / path "+Available(k.pathSpeed3,k.pathSpeed3Available)+" L/s",compactStyle);
            GUILayout.Label("RAW 10 Hz: a "+Available(k.acceleration,k.accelerationAvailable)+" L/s2; jerk "+Available(k.jerk,k.jerkAvailable)+" L/s3 (N/A = private history removed)",compactStyle);
            var native=NativeTask();
            GUILayout.Label("Last native outcome: "+(native==null?"none":native.taskId)+" / "+k.status+(k.constraintReleased?"; constraint released":""),smallStyle);
            GUILayout.EndArea();
            GUILayout.BeginArea(new Rect(split+8,194,Screen.width-split-16,Screen.height-203),GUI.skin.box);
            GUILayout.Label("COMPLETE PLAN / DEADLINE RESULTS",compactStyle);
            GUILayout.Label("Speed is terminal: last three .3 s chord windows + Q95 path cap; not per-frame tracking. Results appear only after each deadline.",smallStyle);
            planScroll=GUILayout.BeginScrollView(planScroll);
            if(clip.tasks!=null)for(int i=0;i<clip.tasks.Length;i++)
            {
                var t=clip.tasks[i];Color saved=GUI.contentColor;
                GUI.contentColor=elapsed<t.startTime-1e-8?new Color(.95f,.95f,.88f):elapsed<t.deadlineTime-1e-8?new Color(.5f,1f,1f):TaskColor(t);
                GUILayout.Label((i+1).ToString("D2")+"  "+t.startTime.ToString("F1")+"-"+t.endTime.ToString("F1")+" s  "+(t.phaseLabel??t.taskId)+"  "+TaskStatus(t),compactStyle);
                GUI.contentColor=saved;
                GUILayout.Label((t.hasSpatialTarget?"goal ("+t.targetX.ToString("F3")+", "+t.targetZ.ToString("F3")+") L; ":"")+
                    (t.hasSpeedTarget?"v ["+t.speedLow.ToString("F3")+", "+t.speedHigh.ToString("F3")+"]":""),smallStyle);
                if(elapsed>=t.deadlineTime-1e-8)
                    GUILayout.Label("Recorded: spatial "+(t.hasSpatialResult?(t.spatialSuccess?"PASS":"FAIL"):"N/A")+"; speed "+(t.hasSpeedResult?(t.velocitySuccess?"PASS":"FAIL"):"N/A")+
                        (t.hasSpatialResult?"; endpoint error "+t.endpointError.ToString("F4")+" L":""),smallStyle);
                GUILayout.Space(5);
            }
            GUILayout.EndScrollView();GUILayout.EndArea();
            float mapLeft=observerView?12:Screen.width*.40f+4;
            float mapTop=observerView?Screen.height-49:Screen.height*.69f-49;
            GUI.Box(new Rect(mapLeft,mapTop,Mathf.Max(200,split-mapLeft-4),47),"Amber: plan / cyan: whole saved path\nGreen: root; white: view | +Z up, +X right");
            if(showCatalog&&catalog!=null&&catalog.clips!=null)
            {
                GUILayout.BeginArea(new Rect(20,190,Screen.width-40,Screen.height-210),GUI.skin.box);
                GUILayout.Label("ALL SAVED CLIPS - offline final-outcome catalogue (includes failures)",compactStyle);
                GUILayout.BeginHorizontal();
                if(GUILayout.Button("Close catalogue",GUILayout.Width(160)))showCatalog=false;
                GUILayout.Label("Current plan members appear first; select any seed / member / model. This starts a new logged session.",smallStyle);
                GUILayout.EndHorizontal();
                catalogScroll=GUILayout.BeginScrollView(catalogScroll);
                var entries=catalog.clips.OrderByDescending(c=>clip.controlPlan!=null&&c.controlPlanId==clip.controlPlan.planId);
                foreach(var entry in entries)
                {
                    string label=entry.title+" | "+(entry.hasFailure?"RECORDED FAILURE INCLUDED":"saved outcomes")+" | "+entry.clipId;
                    if(GUILayout.Button(label))
                    {
                        try{LoadClip(Path.Combine(dataRoot,entry.path));showCatalog=false;}catch(Exception e){Fail(e);}break;
                    }
                }
                GUILayout.EndScrollView();GUILayout.EndArea();
            }
        }
        private void Finish(string reason,bool complete)
        {
            if(closed||clip==null)return;closed=true;
            frames?.Flush();headNative?.Flush();events?.Flush();
            var result=new CompletionRecord{status=complete?"COMPLETE":"STOPPED",reason=reason,clipId=clip.clipId,
                finishedUtc=DateTime.UtcNow.ToString("O"),playbackMode=auditMode?"fixed60_audit":"real_time",error=error,
                motion_mode=motionMode,
                renderedFrames=frameIndex,headGeneratedSteps=rotationStream==null?0:rotationStream.GeneratedSteps,seekEpochs=seekEpoch,
                modelSeconds=elapsed,wallSeconds=Time.unscaledTimeAsDouble-startWall,maximumRootMappingError=maxRootError,maximumCameraHorizontalError=maxCameraError,
                screenshotsRequested=screenshots.Count,screenshotPaths=screenshots.ToArray()};
            File.WriteAllText(Path.Combine(output,"completion.json"),JsonUtility.ToJson(result,true));
            frames?.Dispose();headNative?.Dispose();events?.Dispose();frames=null;headNative=null;events=null;
        }
        private void Fail(Exception e)
        {
            error=e.ToString();Debug.LogError(error);
            try{Finish("runtime_exception",false);}catch{}
            if(autoQuit)Application.Quit(2);
        }
        private void OnApplicationQuit(){Finish("application_quit",elapsed>= (clip==null?double.PositiveInfinity:clip.durationSeconds));}
    }
}
