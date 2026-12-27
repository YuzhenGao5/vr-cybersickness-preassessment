using System;
using System.IO;
using UnityEngine;
using UnityEditor;
using V=UnityEngine.Vector3;
using M=UnityEngine.Mathf;

namespace Canopy.Editor
{
    internal sealed partial class Fabric
    {
        // Fixed light, no temporal dithering. R stores contact shading charts. GB stores
        // the two bytes of a projected height field used for skylight and leaf shadows.
        const int Res=2048;
        struct Chart { public V p,r,u,n; public int x,y,w,h; }
        int px=2,py=2,row;
        Vector4 Map(V p,V r,V u,V n)
        {
            int w=M.CeilToInt(r.magnitude*48)+1, h=M.CeilToInt(u.magnitude*48)+1;
            if (px+w+2>=Res) { px=2; py+=row+4; row=0; }
            if(py+h+2>=Res) throw new InvalidOperationException("Increase lighting chart area.");
            charts.Add(new Chart{p=p,r=r,u=u,n=n,x=px,y=py,w=w,h=h});
            Vector4 rect=new Vector4(px+.5f,py+.5f,px+w-.5f,py+h-.5f)/Res;
            px+=w+4; row=M.Max(row,h);
            return rect;
        }

        void Ambient(Color32[] pixels)
        {
            var boxes=solids.ToArray();
            System.Threading.Tasks.Parallel.ForEach(charts, chart =>
            {
                var c=chart;
                var neighbors = new System.Collections.Generic.List<Bounds>();
                foreach (var b in boxes)
                {
                    if (V.Dot(b.center-c.p,c.n)+V.Dot(b.extents,Abs(c.n))<=.003f) continue;
                    var near = b;
                    near.Expand(Abs(c.r)*2+Abs(c.u)*2+V.one*2.4f);
                    if (near.Contains(c.p)) neighbors.Add(b);
                }
                for(int i=-1; i<=c.h; i++) for(int j=-1;j<=c.w;j++)
                {
                    V p=c.p+c.r*(2f*j/(c.w-1)-1)+c.u*(2f*i/(c.h-1)-1);
                    float ao=1;
                    foreach(var b in neighbors)
                    {
                        V diff=Abs(p-b.center)-b.extents;
                        if(diff.x>1.1f||diff.y>1.1f||diff.z>1.1f) continue;
                        float d=V.Max(diff,V.zero).magnitude;
                        float reach=M.Clamp(V.Dot(b.center-c.p,c.n)+V.Dot(b.extents,Abs(c.n)),.06f,1);
                        ao *= 1-.26f*M.Exp(-d*14f)-.135f*M.Exp(-d*3.8f/reach);
                    }
                    if(p.y<.001f)
                    {
                        float dx=p.x,dz=p.z-TreeZ;
                        ao *= 1-.52f*M.Exp(-M.Max(0,M.Sqrt(dx*dx+dz*dz)-.98f)*5f);
                    }
                    pixels[(c.y+i)*Res+c.x+j].r=(byte)(M.Clamp(ao,.43f,1)*255);
                }
            });
        }

        void Sun(Color32[] pixels)
        {
            float[] height=new float[Res*Res];
            foreach(Mesh m in meshes)
            {
                var v=m.vertices;
                var k=m.uv2;
                var ix=m.triangles;
                for (int i=0;i<v.Length;i++)
                {
                    V p=v[i];
                    v[i]=new V((p.x+.48f*p.y+16)*(Res/32f)-.5f,(p.z-.31f*p.y+16)*(Res/32f)-.5f,p.y);
                }
                for (int i=0;i<ix.Length;i+=3)
                {
                    if (k[ix[i]].x==Sky) continue;
                    V a=v[ix[i]],b=v[ix[i+1]],c=v[ix[i+2]];
                    V min=V.Min(a,V.Min(b,c)),max=V.Max(a,V.Max(b,c)),u=b-a,w=c-a;
                    float det=u.x*w.y-u.y*w.x;
                    if(M.Abs(det)<1e-6f) continue;
                    int x0=M.Max(0,M.CeilToInt(min.x)), x1=M.Min(Res-1,M.FloorToInt(max.x));
                    int y0=M.Max(0,M.CeilToInt(min.y)), y1=M.Min(Res-1,M.FloorToInt(max.y));
                    for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++)
                    {
                        float s=((x-a.x)*w.y-(y-a.y)*w.x)/det;
                        float t=((y-a.y)*u.x-(x-a.x)*u.y)/det;
                        if(s<-.0001f||t<-.0001f||s+t>1.0001f) continue;
                        int slot=y*Res+x;
                        height[slot]=M.Max(height[slot],a.z+s*u.z+t*w.z);
                    }
                }
            }
            for(int i=0;i<height.Length;i++)
            {
                int z=M.Clamp(M.RoundToInt(height[i]*4096),0,65535);
                pixels[i].g=(byte)(z>>8);pixels[i].b=(byte)z;
            }
        }

        public static Texture2D Import(string path,bool lighting)
        {
            AssetDatabase.ImportAsset(path,ImportAssetOptions.ForceSynchronousImport);
            var importer=(TextureImporter)AssetImporter.GetAtPath(path);
            importer.sRGBTexture=!lighting;
            importer.npotScale=TextureImporterNPOTScale.None;
            importer.maxTextureSize=lighting?Res:4096;
            importer.mipmapEnabled=!lighting;
            importer.textureCompression=TextureImporterCompression.Uncompressed;
            importer.wrapMode=TextureWrapMode.Clamp;
            importer.filterMode=lighting?FilterMode.Bilinear:FilterMode.Trilinear;
            importer.anisoLevel=lighting?1:8;
            importer.SaveAndReimport();
            return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        }
        void Bake()
        {
            var pixels=new Color32[Res*Res];
            for(int i=0;i<pixels.Length;i++) pixels[i]=new Color32(255,0,0,255);
            Ambient(pixels);
            Sun(pixels);
            var tex=new Texture2D(Res,Res,TextureFormat.RGB24,false,true);
            tex.SetPixels32(pixels);tex.Apply();
            const string path=CourtBuilder.Root+"Materials/Light.png";
            File.WriteAllBytes(path,tex.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(tex);
            mat.SetTexture("_LightMap",Import(path,true));
            EditorUtility.SetDirty(mat);
            Debug.Log($"CANOPY light charts {charts.Count}, extent {py+row}/{Res}, {meshes.Count} shadow meshes.");
        }
    }
}
