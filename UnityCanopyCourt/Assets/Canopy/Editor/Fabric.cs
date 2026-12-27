// Adapted from the project's R12.7/8 DaylightHall: face attributes, flat shaded
// boxes, swept trunks, planted leaves. All construction happens in the editor.
using System;
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using V = UnityEngine.Vector3;
using M = UnityEngine.Mathf;

namespace Canopy.Editor
{
    internal sealed partial class Fabric
    {
        const int plaster=0xf2eddf, stone=0xc9beab, iron=0x233c40, brass=0xcb9357,
                  wood=0xd79e6c, walnut=0x905335, teal=0x176669, clay=0xbc512b, warm=0xffedc9;
        const int Matte=0, Oak=1, Slab=2, Light=3, Metal=4, Foliage=5, Sky=6, Bark=7,
                  Ceiling=8, Grass=9, FloorWood=10, Print=16;
        static readonly V X=V.right,Y=V.up,Z=V.forward;
        readonly System.Random rng = new System.Random(2589);
        readonly List<V> positions = new List<V>(), normals = new List<V>();
        readonly List<Vector2> uv = new List<Vector2>(), finish = new List<Vector2>(), baked = new List<Vector2>();
        readonly List<Color32> colors = new List<Color32>();
        readonly List<int> indices = new List<int>();
        readonly List<Bounds> solids = new List<Bounds>();
        readonly List<Chart> charts = new List<Chart>();
        readonly List<Mesh> meshes = new List<Mesh>();
        readonly Material mat;
        readonly Transform root;
        GameObject group;

        public Fabric(Material material, Transform parent) { mat=material; root=parent; }
        float R(float a,float b) => a+(b-a)*(float)rng.NextDouble();

        public static GameObject Child(Transform parent, string name, V at=default)
        {
            var go=new GameObject(name);
            go.transform.SetParent(parent,false);
            go.transform.localPosition=at;
            return go;
        }

        public static T Store<T>(T value,string path) where T:UnityEngine.Object
        {
            var old = AssetDatabase.LoadAssetAtPath<T>(path);
            if (old)
            {
                EditorUtility.CopySerialized(value,old);
                UnityEngine.Object.DestroyImmediate(value);
                EditorUtility.SetDirty(old);
                return old;
            }
            AssetDatabase.CreateAsset(value,path);
            return value;
        }

        void Begin(string name) { group=Child(root,name); }
        GameObject End(bool shadow=true)
        {
            string id=group.name.Replace(' ','_');
            var m=new Mesh { name=id, indexFormat=positions.Count>65534? IndexFormat.UInt32 : IndexFormat.UInt16 };
            m.SetVertices(positions); m.SetNormals(normals); m.SetColors(colors);
            m.SetUVs(0,uv); m.SetUVs(1,finish); m.SetUVs(2,baked);
            m.SetTriangles(indices,0); m.RecalculateBounds();
            m=Store(m,CourtBuilder.Root+"Materials/"+id+".asset");
            if (shadow) meshes.Add(m);
            group.AddComponent<MeshFilter>().sharedMesh=m;
            var renderer=group.AddComponent<MeshRenderer>();
            renderer.sharedMaterial=mat;
            renderer.shadowCastingMode=ShadowCastingMode.Off;
            renderer.receiveShadows=false;
            positions.Clear(); normals.Clear(); uv.Clear(); finish.Clear(); baked.Clear();
            colors.Clear(); indices.Clear();
            return group;
        }

        void Vertex(V p,V n,int color,int kind,float u,float v,float ao,Vector2 shadow)
        {
            positions.Add(p); normals.Add(n);
            colors.Add(new Color32((byte)(color>>16),(byte)(color>>8),(byte)color,255));
            uv.Add(new Vector2(u,v)); finish.Add(new Vector2(kind,ao)); baked.Add(shadow);
        }

        void Face(V a,V b,V c,V d,V normal,int color,int kind,float low=1,float high=1,Vector4 chart=default)
        {
            int i=positions.Count;
            Vertex(a,normal,color,kind,0,0,low, new Vector2(chart.x,chart.y));
            Vertex(b,normal,color,kind,1,0,low, new Vector2(chart.z,chart.y));
            Vertex(c,normal,color,kind,1,1,high,new Vector2(chart.z,chart.w));
            Vertex(d,normal,color,kind,0,1,high,new Vector2(chart.x,chart.w));
            indices.Add(i);indices.Add(i+1);indices.Add(i+2);
            if (c!=d) { indices.Add(i+2);indices.Add(i+3);indices.Add(i); }
        }

        // r/u are half-axes in the observer's right/up directions.
        void Panel(V p,V r,V u,int color,int kind=Matte,bool ambient=false)
        {
            V n=V.Cross(u,r).normalized;
            Face(p-r-u,p+r-u,p+r+u,p-r+u,n,color,kind,1,1,ambient?Map(p,r,u,n):default);
        }
        static V Abs(V v) => new V(M.Abs(v.x),M.Abs(v.y),M.Abs(v.z));

        void Box(V center,V dimensions,int col,int kind=Matte,bool ambient=false)
        {
            var s=Abs(dimensions)*.5f;
            V a=X*s.x,b=Y*s.y,c=Z*s.z;
            Panel(center-c, a,b,col,kind,ambient); Panel(center+c,-a,b,col,kind,ambient);
            Panel(center-a,-c,b,col,kind,ambient); Panel(center+a,c,b,col,kind,ambient);
            Panel(center+b,a,c,col,kind,ambient); Panel(center-b,a,-c,col,kind,ambient);
        }
        void Solid(string name,V p,V size,bool shade=true)
        {
            var collider=Child(group.transform,name,p).AddComponent<BoxCollider>();
            collider.size=Abs(size);
            if (shade) solids.Add(new Bounds(p,Abs(size)));
        }

        void Branch(V a,V b,float radiusA,float radiusB,int color,int kind,int sides=12,bool caps=false)
        {
            V axis=(b-a).normalized;
            V r=V.Cross(axis,M.Abs(axis.z)>.95f? X:Z).normalized;
            V s=V.Cross(axis,r);
            V prev=r;
            for (int i=1; i<=sides; ++i)
            {
                float t=i*2*M.PI/sides;
                V next=r*M.Cos(t)+s*M.Sin(t);
                V n=((prev+next)*.5f+axis*((radiusA-radiusB)/V.Distance(a,b))).normalized;
                Face(a+prev*radiusA,a+next*radiusA,b+next*radiusB,b+prev*radiusB,n,color,kind,.89f,1);
                if (caps)
                {
                    Face(b,b+next*radiusB,b+prev*radiusB,b+prev*radiusB,axis,color,kind);
                    Face(a,a+prev*radiusA,a+next*radiusA,a+next*radiusA,-axis,color,kind);
                }
                prev=next;
            }
        }
        void Ring(V p,float inner,float outer,int col,int kind,int n=72)
        {
            V last=X;
            for(int i=1;i<=n;i++)
            {
                float t=i*2*M.PI/n;
                V next=X*M.Cos(t)+Z*M.Sin(t);
                Face(p+last*inner,p+last*outer,p+next*outer,p+next*inner,Y,col,kind);
                last=next;
            }
        }

        // Wall coordinates: along = local right for a viewer inside, inward points into the room.
        void Frame(V at,V inward,float w,float h,int graphic,bool plaque=true)
        {
            V r=V.Cross(inward,Y);
            void Layer(float margin,float off,float depth,int col,int kind=Matte)
            {
                Box(at+inward*off,r*(w+margin)+Y*(h+margin)+inward*depth,col,kind);
            }
            Layer(.16f,.046f,.09f,walnut,Oak);
            Layer(.125f,.091f,.014f,brass,Metal);
            Layer(.109f,.100f,.012f,0xfff7e7);
            Panel(at+inward*.107f,r*w*.5f,Y*h*.5f,0xffffff,Print+graphic);
            solids.Add(new Bounds(at+inward*.042f,Abs(r*(w+.14f)+Y*(h+.14f)+inward*.075f)));
            if (!plaque) return;
            V card=at+inward*.029f+r*(w*.5f+.255f)-Y*(h*.34f);
            Box(card,r*.205f+Y*.125f+inward*.047f,0xfff7e1);
            for(int i=0;i<4;i++)
                Box(card+inward*.025f-Y*(.021f*i-.035f)-r*.022f,r*(i==0?.109f:.123f)+Y*(i==0?.012f:.005f)+inward*.003f,iron);
        }
    }
}
