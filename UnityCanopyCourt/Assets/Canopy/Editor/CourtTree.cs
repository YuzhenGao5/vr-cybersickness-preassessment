using UnityEngine;
using V=UnityEngine.Vector3;
using M=UnityEngine.Mathf;

namespace Canopy.Editor
{
    internal sealed partial class Fabric
    {
        const float TreeZ=5.76f;
        static V Radial(float a) => X*M.Cos(a)+Z*M.Sin(a);

        void Blade(V p,V v,float w,int color)
        {
            V axis=V.Cross(v,X).normalized*w;
            V a=p+v*.39f+Y*w,b=p+v*.63f;
            Face(p,a+axis,b+axis*.67f,p+v,(Y+X*.6f).normalized,color,Grass,.78f,1);
            Face(p,p+v,b-axis*.67f,a-axis,(Y-X*.6f).normalized,color,Grass,.79f,1);
        }

        // Five swept lobes share a crease. Small color and inclination variations are
        // seeded, so no animated noise can confound a repeated viewpoint.
        void MapleLeaf(V p,float scale,float angle,int col)
        {
            V d=Radial(angle),r=V.Cross(Y,d);
            Vector3 n=(Y+d*R(-.47f,.95f)+r*R(-.73f,.73f)).normalized;
            V v=V.Cross(r,n).normalized;
            for (int i=-2;i<=2;i++)
            {
                float a=i*.64f;
                V mid=v*M.Cos(a)+r*M.Sin(a);
                V side=V.Cross(n,mid);
                float len=scale*(1-.145f*M.Abs(i));
                V q=p+mid*len*.48f;
                V tip=p+mid*len-Y*(len*.19f)+side*len*.084f;
                Face(p,q-side*len*.235f,tip,q+side*len*.235f,n,col,Foliage,.87f,1.04f);
            }
        }

        void Tuft(V tip,float size)
        {
            int[] colors={0xd34c19,0xd96616,0xed7615,0xdc4613,0xe45a16,0xf89821,0xc33611,0xf6a732};
            for(int i=0;i<64;i++)
            {
                float a=i*2.39996f;
                float e=R(.01f,1);
                V offset=Radial(a)*(M.Sqrt(e)*size)+Y*(size*R(-.17f,.68f)*(1-e*.58f));
                int index=rng.Next(0,colors.Length);
                if(offset.y<0 && rng.Next(2)==0) index=6;
                if(offset.y>.17f && rng.Next(2)==0) index=5;
                MapleLeaf(tip+offset,R(.107f,.202f),a+R(-.76f,.76f),colors[index]);
            }
        }
        void Bough(V root,V direction,float thickness,int level)
        {
            V side=V.Cross(direction,Y).normalized;
            V bend=root+direction*.475f+side*R(-.08f,.08f)-Y*.04f;
            V end=root+direction;
            Branch(root,bend+(bend-root).normalized*thickness*.35f,thickness,thickness*.86f,0x6c402a,Bark,9);
            Branch(bend-(end-bend).normalized*thickness*.42f,end+(end-bend).normalized*thickness*.21f,thickness*.862f,thickness*.58f,0x72432a,Bark,9);
            if (level==0)
            {
                Tuft(end,R(.235f,.405f));
                return;
            }
            for (int j=-1;j<=1;j+=2)
            {
                V heading=direction*.49f+side*j*R(.175f,.36f)+Y*R(-.082f,.174f);
                Bough(end,heading,thickness*.593f,level-1);
            }
            if(level==1) Bough(bend,side*R(-.28f,.28f)+Y*.255f,thickness*.47f,0);
        }

        void Tree()
        {
            Begin("05 Courtyard maple");
            V p=P(0,TreeZ);
            // Short cylindrical rim leaves clear air at eye height.
            var boundary=Child(group.transform,"Stone planter",p).AddComponent<MeshCollider>();
            boundary.sharedMesh=PlanterMesh();
            var trunk=Child(group.transform,"Trunk",p).AddComponent<CapsuleCollider>();
            trunk.radius=.205f;trunk.height=2.16f;trunk.center=Y*1.33f;
            Branch(p,p+Y*.115f,.79f,.79f,iron,Metal,72,true);
            Branch(p+Y*.115f,p+Y*.15f,.928f,.928f,brass,Metal,72,true);
            Branch(p+Y*.15f,p+Y*.40f,.93f,.996f,0xe4d4b9,Matte,72,true);
            Branch(p+Y*.4f,p+Y*.43f,.995f,.995f,iron,Metal,72,true);
            Branch(p+Y*.43f,p+Y*.51f,1.01f,1.01f,wood,Oak,72,true);
            Ring(p+Y*.511f,.71f,.745f,brass,Metal);
            Branch(p+Y*.512f,p+Y*.516f,.71f,.71f,0x453523,Matte,72,true);
            Ring(p+Y*.003f,1.135f,1.157f,brass,Metal);
            for(int j=0;j<52;j++)
            {
                V foot=p+Radial(j*2.39996f)*R(.26f,.648f)+Y*.51f;
                for(int i=0;i<13;i++)
                {
                    V v=Radial(R(0,6.283f))*R(.039f,.192f)+Y*R(.064f,.264f);
                    Blade(foot,v,R(.012f,.045f),rng.Next(3)==0?0x889942:0x39643a);
                }
            }
            V[] spine={p+Y*.51f,p+P(.096f,.044f,1.14f),p+P(-.115f,.073f,1.79f),
                       p+P(-.055f,.124f,2.36f),p+P(.16f,.01f,2.96f),p+P(.083f,-.04f,3.55f)};
            // Shared horizontal rings eliminate gaps where the trunk changes direction.
            for(int j=0;j<20;j++)
            {
                V offset(int a) => Radial(a*M.PI*.1f)*(1+.082f*M.Sin(6*a*M.PI*.1f));
                for(int i=0;i<spine.Length-1;i++)
                {
                    float r=.168f-i*.024f+(i==0?.063f:0),t=.144f-i*.024f;
                    V lo=spine[i],hi=spine[i+1],a=offset(j),b=offset(j+1);
                    Face(lo+a*r,lo+b*r,hi+b*t,hi+a*t,V.Cross(hi-lo,b-a).normalized,0x70402d,Bark);
                }
            }
            for(int j=0;j<13;j++)
            {
                int k=2+j/5;
                V start=V.Lerp(spine[k],spine[k+1],(j%5)*.184f);
                V delta=Radial(j*2.39996f+.34f)*R(.52f,.87f)*(k==4?.53f:1f)
                        +Y*(k==2?R(.37f,.632f):R(.47f,.72f));
                Bough(start,delta,.072f-(k-2)*.009f,2);
            }
            for(int i=0;i<22;i++)
            {
                V q=p+Radial(i*2.4f)*R(1.07f,1.78f);
                MapleLeaf(q+Y*.013f,.074f,R(-3,3),0xbd4c1e);
            }
            End();
        }

        Mesh PlanterMesh()
        {
            const int count=56;
            V[] v=new V[count*2+2];
            int[] tri=new int[count*12];
            v[count*2+1]=Y*.51f;
            for (int i=0;i<count;i++)
            {
                v[i*2]=Radial(2*M.PI*i/count)*1.01f;
                v[i*2+1]=v[i*2]+Y*.51f;
                int a=i*2,b=(i+1)%count*2;
                int[] f={a,a+1,b,b,a+1,b+1,count*2,a,b,count*2+1,b+1,a+1};
                f.CopyTo(tri,i*12);
            }
            Mesh m=new Mesh{name="Planter",vertices=v,triangles=tri};
            m.RecalculateNormals(); m.RecalculateBounds();
            return Store(m,CourtBuilder.Root+"Materials/Planter.asset");
        }
    }
}
