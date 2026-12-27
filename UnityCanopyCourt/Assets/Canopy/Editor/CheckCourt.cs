using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;
using V=UnityEngine.Vector3;
using P=UnityEngine.Vector2;

namespace Canopy.Editor
{
    public static partial class CourtBuilder
    {
        // All fixtures and hit tests are Editor-only and never enter the Windows Player.
        [Serializable] class Audit
        {
            public string unity=Application.unityVersion, device=SystemInfo.graphicsDeviceName;
            public List<string> checks=new List<string>(), failures=new List<string>();
            public List<Start> starts=new List<Start>();
            public List<PathResult> paths=new List<PathResult>();
            public List<HitResult> hits=new List<HitResult>();
            public List<Sight> sights=new List<Sight>();
            public List<Footprint> boxes=new List<Footprint>();
            public int staticColliders;
            public float radius,height,slot20,slot27,slot40,slot54,wallEcho,wallActual;
        }
        [Serializable] class Start { public string name; public float x,z,yaw,pitch,drift; public int overlap,signs; }
        [Serializable] class PathResult { public string name; public int from,steps; public float meters,maxDeviation,endX,endZ; public bool contact,offFloor; }
        [Serializable] class HitResult { public string name; public float requested,actual,x,z; public int flags; public bool lateral; public int penetrations; }
        [Serializable] class Sight { public string name; public int samples,inView,clear; public string blocker; }
        [Serializable] class Footprint { public string name; public V center,size; }

        static CourtRig rig;
        static Audit audit;
        static void Test(bool valid,string label)
        {
            audit.checks.Add(label);
            if (valid) return;
            audit.failures.Add(label);
            Debug.LogError("CANOPY FAILED: "+label);
        }

        static void Starts()
        {
            CharacterController cc=rig.GetComponent<CharacterController>();
            audit.radius=cc.radius; audit.height=cc.height;
            Test(Mathf.Abs(cc.radius-.5f)<1e-5f && cc.minMoveDistance==0 && cc.detectCollisions,"body settings");
            Test(rig.eye.fieldOfView==65 && Mathf.Abs(rig.eye.nearClipPlane-.06f)<.001f &&
                 UnityEngine.Object.FindObjectsByType<Camera>(FindObjectsSortMode.None).Length==1,"one perspective eye");
            Test(EditorBuildSettings.scenes.Length==1 && EditorBuildSettings.scenes[0].path==ScenePath &&
                 EditorBuildSettings.scenes[0].enabled,"only isolated scene in build");
            Test(!rig.normalSigns.activeSelf && !rig.reversedSigns.activeSelf,"clean initial scene");
            foreach(Collider c in rig.transform.parent.GetComponentsInChildren<Collider>())
            {
                if (c==cc) continue;
                audit.staticColliders++;
                audit.boxes.Add(new Footprint {name=c.name,center=c.bounds.center,size=c.bounds.size});
            }
            for(int i=1;i<=rig.starts.Length;i++)
            {
                rig.LoadStart(i);
                var q=rig.eye.transform.rotation;
                V basepoint=rig.transform.position;
                V p=basepoint+cc.center,v=V.up*(cc.height*.5f-cc.radius);
                int overlaps=0;
                foreach(var c in Physics.OverlapCapsule(p-v,p+v,cc.radius+.004f))
                    if (c!=cc) ++overlaps;
                var first=rig.ReadRgb();
                var data=new Start{name=rig.starts[i-1].name,x=basepoint.x,z=basepoint.z,
                    yaw=rig.basis.eulerAngles.y,pitch=Mathf.DeltaAngle(0,rig.eye.transform.localEulerAngles.x),
                    overlap=overlaps,signs=rig.Signs};
                for(int j=0;j<45;j++) rig.MoveWorld(P.zero);
                data.drift=V.Distance(rig.transform.position,basepoint);
                audit.starts.Add(data);
                Test(overlaps==0 && data.drift<1e-5f && Physics.Raycast(p,V.down,1.1f),"spawn and zero input "+i);
                Test((rig.eye.transform.position-basepoint-V.up*1.65f).magnitude<.0001f,"eye offset "+i);
                rig.MoveWorld(new P(.1f,.15f)); rig.SetView(32,Quaternion.Euler(12,18,8)); rig.LoadStart(i);
                var second=rig.ReadRgb();
                bool same=first.Length==960*540*3 && first.Length==second.Length;
                for(int j=0; same && j<first.Length; j++) if(first[j]!=second[j]) same=false;
                Test(same && rig.transform.position==basepoint && Quaternion.Angle(q,rig.eye.transform.rotation)<.04f,
                    "reset pose and identical RGB "+i);
            }
        }

        static void Walk(int start,string name,params P[] points)
        {
            rig.LoadStart(start);
            var data=new PathResult{name=name,from=start};
            foreach(P end in points)
            {
                P a=rig.XZ;
                float d=(end-a).magnitude;
                int n=Mathf.CeilToInt(d/.04f);
                for (int i=1;i<=n;i++)
                {
                    P before=rig.XZ;
                    var flags=rig.MoveWorld((end-a)/n);
                    data.contact|=(flags&CollisionFlags.Sides)!=0;
                    data.steps++;
                    data.meters+=(rig.XZ-before).magnitude;
                    data.maxDeviation=Mathf.Max(data.maxDeviation,(rig.XZ-P.Lerp(a,end,i/(float)n)).magnitude,Mathf.Abs(rig.transform.position.y));
                    if(!Physics.Raycast(rig.transform.position+V.up*.28f,V.down,out var hit,.4f) || hit.collider.name!="Floor") data.offFloor=true;
                }
            }
            data.endX=rig.XZ.x;data.endZ=rig.XZ.y;
            audit.paths.Add(data);
            Test(!data.contact && !data.offFloor && data.maxDeviation<.005f,"walk "+name);
        }

        static void Stop(int start,string name,P direction,float distance,float expected,params P[] approach)
        {
            rig.LoadStart(start);
            foreach(P to in approach)
            {
                P delta=to-rig.XZ;
                int k=Mathf.CeilToInt(delta.magnitude/.05f);
                for(int j=0;j<k;j++) rig.MoveWorld(delta/k);
                Test((rig.XZ-to).magnitude<.004f,"clear setup "+name);
            }
            P before=rig.XZ;
            CollisionFlags flags=0;
            int n=Mathf.CeilToInt(distance/.06f);
            for (int i=0;i<n;i++) flags|=rig.MoveWorld(direction.normalized*(distance/n));
            var data=new HitResult{name=name,requested=distance,actual=(rig.XZ-before).magnitude,
                x=rig.XZ.x,z=rig.XZ.y,flags=(int)flags};
            audit.hits.Add(data);
            Test((flags&CollisionFlags.Sides)!=0 && Mathf.Abs(data.actual-expected)<.06f,"blocked "+name);
        }

        // The initial oblique fixtures are retained. Normal motion is blocked while the
        // tangential component may continue, so endpoint distance is not time of first hit.
        static void Slide(int start,string name,P direction,float distance,bool zPlane=false)
        {
            rig.LoadStart(start);
            P a=rig.XZ;
            CollisionFlags flags=0;
            int penetrations=0;
            var cc=rig.GetComponent<CharacterController>();
            int n=Mathf.CeilToInt(distance/.06f);
            for(int i=0;i<n;i++)
            {
                flags|=rig.MoveWorld(direction.normalized*distance/n);
                // Distance to an infinite plane is invalid near a finite door jamb. Check
                // the actual solids throughout the slide with a 2 cm allowance for skin.
                V p=rig.transform.position+cc.center;
                V axis=V.up*(cc.height*.5f-cc.radius);
                foreach (var other in Physics.OverlapCapsule(p-axis,p+axis,cc.radius-.02f))
                    if(other!=cc) penetrations++;
            }
            float restored=(rig.XZ-a).magnitude;
            var data=new HitResult{name=name,requested=distance,actual=restored,flags=(int)flags,x=rig.XZ.x,z=rig.XZ.y,lateral=true,penetrations=penetrations};
            audit.hits.Add(data);
            Test((flags&CollisionFlags.Sides)!=0 && penetrations==0 && restored<distance-.03f &&
                 Mathf.Abs(zPlane?rig.XZ.x-a.x:rig.XZ.y-a.y)>.5f,"side contact without crossing "+name);
        }

        static void Paths()
        {
            var hub=new P(0,-6.2f);
            var turn=new P(0,-11.2f);
            Walk(1,"cross north",new P(0,1.28f));
            Walk(1,"cross west",new P(-8.1f,-6.66f));
            Walk(1,"cross east",new P(8.1f,-6.66f));
            Walk(1,"cross south",turn);
            Walk(2,"wall right into alcove and back",new P(-5.72f,-10.57f),turn);
            Walk(2,"wall left via return to cross",new P(5,-10.57f),new P(5,-6.2f),hub);
            Walk(3,"leave alcove and revisit",turn,new P(0,-8.4f),turn,new P(-4.29f,-11.2f));
            Walk(4,"enter east room",new P(8.1f,3.91f));
            Walk(5,"recover view and enter",new P(-1.23f,3.91f),new P(7.21f,3.91f));
            Walk(6,"enter west room",new P(-7.52f,3.91f));
            Walk(7,"approach a point before planter",new P(0,3.54f));
            P treePause=rig.XZ;
            for(int i=0;i<100;i++) rig.MoveWorld(P.zero);
            Test((rig.XZ-treePause).magnitude<.00001f,"no drift under zero requests near tree");
            Walk(8,"west pace strip to west room",new P(-8.10f,3.68f));
            Walk(9,"east pace strip to east room",new P(8.10f,3.68f));
            Walk(10,"west to east through court",new P(8.87f,4));
            Walk(11,"east to west through court",new P(-8.87f,4));
            Stop(2,"south wall",P.down,3,1.43f);
            Stop(3,"blind end",P.left,3,1.71f);
            Stop(7,"planter",P.up,5,4.13f);
            Stop(5,"standing screen",P.right,4,2.335f,new P(-1.23f,2.34f));
            Stop(8,"outer glazing",P.left,2,.8f,new P(-8.1f,-3.68f));
            Stop(10,"bench",P.up,2,.48f);
            Stop(4,"portal jamb",P.right,2,.65f,new P(2.7f,3.91f),new P(2.7f,5.21f));
            Slide(5,"standing screen",new P(2.97f,1.63f),4);
            Slide(8,"outer glazing",new P(-1.3f,3.29f),5);
            Slide(4,"portal jamb",new P(5.55f,1.27f),8,true);
        }

        static void MustReject(Action action,string label)
        {
            try { action(); Test(false,label); }
            catch(InvalidOperationException) {Test(true,label);}
            catch(ArgumentException) {Test(true,label);}
        }

        static void DriverChecks()
        {
            rig.LoadStart(7);
            var driver=new SlotDriver(rig);
            P d=new P(.02f,0);
            MustReject(()=>driver.Advance(20,d),"reject motion before pose zero");
            MustReject(()=>driver.Sample(0,0,new Quaternion(0,0,0,0)),"reject zero quaternion");
            var pose=driver.Sample(0,90,Quaternion.Euler(0,15,0));
            Test(Quaternion.Angle(pose.rotation,Quaternion.Euler(0,105,0))<.04f,"single composition");
            MustReject(()=>driver.Advance(19,d),"reject wrong clock");
            MustReject(()=>driver.Advance(20,new P(float.NaN,0)),"reject NaN");
            var a=driver.Advance(20,d);
            MustReject(()=>driver.Sample(1,0,Quaternion.identity),"reject early sampling");
            var b=driver.Advance(27,d);
            var eye=driver.Sample(1,87,Quaternion.Euler(11,13,8));
            Test(Mathf.Abs(eye.position.x-.027f)<.0001f && Quaternion.Angle(eye.rotation,
                 Quaternion.Euler(0,87,0)*Quaternion.Euler(11,13,8))<.04f,"27 ms eye position and local rotation");
            MustReject(()=>driver.Advance(40,new P(.0200001f,0)),"reject revised command inside slot");
            var c=driver.Advance(40,d);
            var e=driver.Advance(54,d);
            driver.Sample(2,0,Quaternion.identity);
            audit.slot20=a.actualXZ.x; audit.slot27=b.actualXZ.x; audit.slot40=c.actualXZ.x; audit.slot54=e.actualXZ.x;
            Test(a.slotComplete&&!b.slotComplete&&c.slotComplete&&!e.slotComplete &&
                Mathf.Abs(a.actualDelta.x-.02f)<.0001f&&Mathf.Abs(b.actualDelta.x-.007f)<.0001f&&
                Mathf.Abs(c.actualDelta.x-.013f)<.0001f&&Mathf.Abs(e.actualXZ.x-.054f)<.0001f,"20/27 ms partial slot readback");
            rig.LoadStart(2);
            MustReject(()=>driver.Advance(60,d),"reject stale driver after reset");
            for(int j=0;j<7;j++) rig.MoveWorld(new P(0,-.2f));
            driver=new SlotDriver(rig);
            driver.Sample(0,180,Quaternion.identity);
            var wall=driver.Advance(20,new P(0,-.11f));
            audit.wallEcho=wall.commandEcho.y; audit.wallActual=wall.actualDelta.y;
            Test((wall.flags&CollisionFlags.Sides)!=0 && wall.commandEcho.y==-.11f && Mathf.Abs(wall.actualDelta.y)<.085f,"collision does not overwrite command echo");
            rig.external=false;
        }

        public static void Verify()
        {
            Capture();
            rig=Load();
            Directory.CreateDirectory("Checks");
            audit=new Audit();
            Starts();
            Paths();
            DriverChecks();
            Visibility();
            File.WriteAllText("Checks/audit.json",JsonUtility.ToJson(audit,true));
            Debug.Log($"CANOPY checks {audit.checks.Count} failures {audit.failures.Count}");
            if (audit.failures.Count!=0) throw new Exception("See Checks/audit.json");
        }
    }
}
