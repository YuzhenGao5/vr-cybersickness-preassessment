using System.Collections.Generic;
using UnityEngine;
using V=UnityEngine.Vector3;
using P=UnityEngine.Vector2;

namespace Canopy.Editor
{
    public static partial class CourtBuilder
    {
        // Replicate the rendered triangles on an isolated query layer, including non-colliding artwork.
        // Ray counts are regular samples in object space, not pixel fractions or recognition results.
        static Sight Probe(string label,V center,V halfAcross,V halfUp)
        {
            var eye=rig.eye;
            const int w=43,h=25;
            var result=new Sight {name=label,samples=w*h};
            for(int j=0;j<h;j++) for(int i=0;i<w;i++)
            {
                V p=center+halfAcross*(2*(i+.5f)/w-1)+halfUp*(2*(j+.5f)/h-1);
                V screen=eye.WorldToViewportPoint(p);
                if (screen.z<eye.nearClipPlane || screen.x<0 || screen.x>1 || screen.y<0 || screen.y>1) continue;
                result.inView++;
                V delta=p-eye.transform.position;
                if (Physics.Raycast(eye.transform.position,delta.normalized,out var hit,delta.magnitude-.005f,1<<2))
                    result.blocker=hit.collider.name;
                else result.clear++;
            }
            audit.sights.Add(result);
            return result;
        }

        static void EastTarget(string name,string condition)
        {
            var aperture=Probe(name+" opening",new V(3.988f,1.375f,4),V.forward*1.095f,V.up*1.37f);
            var board=Probe(name+" header",new V(3.848f,3.077f,4),V.forward*1.269f,V.up*.304f);
            var digits=Probe(name+" numeral field",new V(3.848f,3.077f,4.768f),V.forward*.286f,V.up*.211f);
            foreach(var item in new[]{aperture,board,digits})
            {
                if(condition=="clear") Test(item.clear==item.samples,"full view "+item.name);
                else if(condition=="partial")
                    Test(item.inView==item.samples && item.clear>0 && item.clear<item.samples &&
                        item.blocker=="02 Exhibition screen","occlusion "+item.name);
                else Test(item.inView==0,"out of view "+item.name);
            }
        }

        static void Visibility()
        {
            bool old=Physics.queriesHitBackfaces;
            var proxies=new List<GameObject>();
            try
            {
                Physics.queriesHitBackfaces=true;
                rig.eye.aspect=16f/9;
                rig.LoadStart(4);
                foreach(var filter in rig.transform.parent.GetComponentsInChildren<MeshFilter>())
                {
                    var go=new GameObject(filter.name){layer=2};
                    proxies.Add(go);
                    go.transform.SetPositionAndRotation(filter.transform.position,filter.transform.rotation);
                    go.AddComponent<MeshCollider>().sharedMesh=filter.sharedMesh;
                }
                Physics.SyncTransforms();
                EastTarget("S04","clear");
                rig.LoadStart(5);
                EastTarget("S05","partial");
                for(int step=0;step<32;step++) rig.MoveWorld(P.up*.1f);
                rig.SetView(90,Quaternion.identity);
                EastTarget("S05 lateral recovery","clear");
                rig.LoadStart(6);
                EastTarget("S06","outside");
                rig.SetView(89,Quaternion.identity);
                EastTarget("S06 turned","clear");
                foreach(int s in new []{-1,1})
                {
                    rig.LoadStart(1);
                    string tag=s<0?"W":"E";
                    var panel=new V(9.328f*s,1.62f,-6.15f);
                    var initial=Probe("S01 "+tag,panel,V.forward*.511f,V.up*1.14f);
                    rig.SetView(90*s,Quaternion.identity);
                    var after=Probe("S01 turned "+tag,panel,V.forward*.511f,V.up*1.14f);
                    Test(initial.inView==0 && after.clear==after.samples,"side sign after independent yaw "+tag);
                    rig.LoadStart(s<0?8:9);
                    var pace=Probe("floor "+tag,new V(8.1f*s,.004f,-3.68f),V.right*.79f,V.forward*1.03f);
                    Test(pace.clear==pace.samples,"entire pace marker "+tag);
                    byte[][] frames=new byte[3][];
                    P origin=rig.XZ;
                    for(int mode=0;mode<=2;mode++)
                    {
                        rig.SelectSigns(mode); frames[mode]=rig.ReadRgb();
                        Test((rig.XZ-origin).sqrMagnitude==0 && !rig.MoveWorld(P.zero).HasFlag(CollisionFlags.Sides),
                            "no implicit motion "+tag+mode);
                    }
                    int swap=0,erase=0;
                    int Difference(int i,int other)
                    {
                        int d=0;
                        for(int k=i;k<i+3;k++) d=Mathf.Max(d,Mathf.Abs(frames[0][k]-frames[other][k]));
                        return d;
                    }
                    for(int i=0;i<frames[0].Length;i+=3)
                    {
                        if(Difference(i,1)>50) swap++;
                        if(Difference(i,2)>50) erase++;
                    }
                    Test(swap>5000 && erase>5000,"changed sign pixels "+tag);
                }
            }
            finally
            {
                Physics.queriesHitBackfaces=old;
                rig.eye.ResetAspect();
                foreach(var go in proxies) Object.DestroyImmediate(go);
            }
        }
    }
}
