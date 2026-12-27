using UnityEngine;
using V=UnityEngine.Vector3;
using M=UnityEngine.Mathf;

namespace Canopy.Editor
{
    internal sealed partial class Fabric
    {
        const float CourtH=5.35f, GalleryH=4.1f, Low=3.36f, Lintel=2.75f;
        static V P(float x,float z,float y=0) => new V(x,y,z);

        void Floor(float left,float right,float south,float north,bool parquet=false)
        {
            V c=P((left+right)/2,(south+north)/2);
            float w=right-left,d=north-south;
            Panel(c,X*w*.5f,Z*d*.5f,parquet?0xe0af80:0xd7cfc0,parquet?FloorWood:Slab,true);
            Solid("Floor",c-Y*.08f,new V(w,.16f,d),false);
        }

        void Wall(V a,V b,V inward,float h=Low,int col=plaster,float from=0)
        {
            float w=V.Distance(a,b);
            V r=V.Cross(inward,Y),p=(a+b)*.5f,mid=p+Y*((h+from)*.5f);
            V size=r*w+Y*(h-from)+inward*.18f;
            Solid(from>0?"Lintel":"Wall",mid-inward*.09f,size);
            // The outer shell also closes the jambs, the top of the wall and reveals.
            Box(mid-inward*.091f,size-inward*.002f,col);
            Panel(mid+inward*(h==Lintel?.003f:0),r*w*.5f,Y*(h-from)*.5f,col,Matte,true);
            if (from==0) {
                Box(p+Y*.074f+inward*.012f,r*w+Y*.148f+inward*.024f,iron);
                Box(p+Y*.153f+inward*.014f,r*w+Y*.014f+inward*.026f,brass,Metal);
            }
            Box(p+Y*(h-.14f)+inward*.031f,r*w+Y*.28f+inward*.062f,walnut,Oak);
            Box(p+Y*(h-.287f)+inward*.027f,r*w+Y*.018f+inward*.05f,warm,Light);
        }
        void AlongX(float a,float b,float z,int toward,float h=Low,int col=plaster,float from=0)
            => Wall(P(a,z),P(b,z),Z*toward,h,col,from);
        void AlongZ(float x,float a,float b,int toward,float h=Low,int col=plaster,float from=0)
            => Wall(P(x,a),P(x,b),X*toward,h,col,from);

        void Louvers(V p,V inward,float width,float h,int color=wood,float step=.118f,float from=.16f)
        {
            V r=V.Cross(inward,Y);
            int count=M.Max(1,M.RoundToInt(width/step));
            step=width/count;
            V c=p+Y*((h+from)*.5f);
            Box(c+inward*.008f,r*width+Y*(h-from)+inward*.014f,walnut,Oak);
            for (int j=0;j<count;j++)
                Box(c+inward*.040f+r*((j+.5f)*step-width*.5f),
                    r*(step*.57f)+Y*(h-from)+inward*.062f,color,Oak);
        }

        void Roof(float x1,float x2,float z1,float z2,float h,float openX,float openZ)
        {
            V c=P((x1+x2)*.5f,(z1+z2)*.5f,h);
            float w=x2-x1,d=z2-z1;
            void Tile(float x,float z,float dx,float dz)
            {
                if(dx<=0 || dz<=0) return;
                Box(c+X*x+Z*z+Y*.071f,new V(dx,.142f,dz),plaster,Ceiling);
            }
            if(openX==0) { Tile(0,0,w,d); return; }
            for(int i=-1;i<=1;i+=2)
            {
                Tile(i*(w+openX)*.25f,0,(w-openX)*.5f,d);
                Tile(0,i*(d+openZ)*.25f,openX,(d-openZ)*.5f);
                Box(c+X*i*openX*.5f,new V(.15f,.35f,openZ),wood,Oak);
                Box(c+Z*i*openZ*.5f,new V(openX+.15f,.35f,.15f),wood,Oak);
                Box(c+X*i*openX*.5f-Y*.181f,new V(.05f,.014f,openZ),warm,Light);
                Box(c+Z*i*openZ*.5f-Y*.181f,new V(openX,.014f,.05f),warm,Light);
            }
            int nx=M.CeilToInt(openX/1.18f),nz=M.CeilToInt(openZ/1.58f);
            for(int i=1;i<nx;i++)
                Box(c+X*openX*(i/(float)nx-.5f)+Y*.045f,new V(.084f,.215f,openZ),iron,Metal);
            for(int i=1;i<nz;i++)
                Box(c+Z*openZ*(i/(float)nz-.5f)+Y*.113f,new V(openX,.125f,.058f),iron,Metal);
            Panel(c+Y*.245f,X*openX*.56f,-Z*openZ*.56f,0xffffff,Sky);
        }
        void Lamp(float x,float z,float h=Low)
        {
            V c=P(x,z,h);
            Branch(c-Y*.182f,c,.098f,.122f,iron,Metal,20,true);
            Branch(c-Y*.186f,c-Y*.18f,.073f,.073f,warm,Light,20,true);
        }

        // A short, clear opening; all woodwork is outside the 2.20 m passage.
        void Portal(int sign,float x,bool inner)
        {
            V p=P(x*sign,4),inward=-sign*X,r=V.Cross(inward,Y);
            int hue=inner?(sign<0?teal:clay):iron;
            for(int side=-1;side<=1;side+=2)
            {
                V at=p+r*side*1.21f+inward*.057f;
                Box(at+Y*1.375f,r*.22f+Y*2.75f+inward*.15f,walnut,Oak);
                Box(at+Y*1.375f+inward*.083f,r*.125f+Y*2.75f+inward*.022f,hue);
                Box(at+Y*1.375f+inward*.099f-r*side*.086f,r*.015f+Y*2.75f+inward*.022f,brass,Metal);
                Solid("Jamb",at+Y*1.375f,r*.22f+Y*2.75f+inward*.19f,false);
            }
            Box(p+Y*3.077f+inward*.05f,r*2.65f+Y*.654f+inward*.2f,walnut,Oak);
            Panel(p+Y*3.077f+inward*.152f,r*1.269f,Y*.304f,0xffffff,Print+(inner?(sign<0?0:1):3));
            Box(p+Y*2.755f+inward*.073f,r*2.15f+Y*.014f+inward*.095f,warm,Light);
            for(int side=-1;side<=1;side+=2)
                Box(p+inward*side*.114f+Y*.002f,r*2.2f+inward*.028f+Y*.003f,brass,Metal);
        }

        void Court()
        {
            Begin("01 Atrium");
            Floor(-4,4,0,8);
            AlongX(-4,4,8,-1,CourtH);
            AlongX(-1.3f,1.3f,0,1,CourtH,plaster,Low);
            for(int s=-1;s<=1;s+=2)
            {
                AlongX(s*1.3f,s*4,0,1,CourtH);
                AlongZ(s*4,0,2.9f,-s,CourtH);
                AlongZ(s*4,5.1f,8,-s,CourtH);
                AlongZ(s*4,2.9f,5.1f,-s,CourtH,plaster,Lintel);
                Louvers(P(s*4,4),-s*X,7.97f,5.05f,wood,.128f,3.56f);
                Louvers(P(s*2.64f,0),Z,2.63f,5.05f);
                Louvers(P(s*3.37f,8),-Z,1.22f,5.05f);
                Frame(P(s*2.68f,0,1.87f)+Z*.077f,Z,1.74f,1.16f,s<0?4:5,false);
                Lamp(s*3.48f,1,CourtH); Lamp(s*3.48f,6.9f,CourtH);
                Portal(s,4,true);
            }
            Roof(-4,4,0,8,CourtH,6.21f,6.08f);
            // A continuous band of oak and a brass gallery seal behind the canopy.
            Louvers(P(0,8),-Z,5.56f,2.32f,wood,.102f);
            V brand=P(0,0,4.03f);
            Box(brand+Z*.043f,new V(3.48f,.908f,.086f),brass,Metal);
            Panel(brand+Z*.088f,-X*1.702f,Y*.421f,0xffffff,Print+2);
            for(int i=-1;i<=1;i+=2)
                Box(P(i*2.68f,7.93f,3.18f),new V(.022f,3.62f,.062f),brass,Metal);
            End();

            Begin("02 Exhibition screen");
            // A free-standing gallery print, deliberately tall enough to conceal part of a header.
            V p=P(1.74f,2.34f);
            Box(p+Y*1.68f,new V(.22f,3.36f,1.34f),iron);
            Box(p+Y*1.69f,new V(.238f,3.27f,1.275f),wood,Oak);
            Box(p+Y*.062f,new V(.41f,.124f,1.45f),iron);
            Box(p+Y*.134f,new V(.325f,.02f,1.36f),brass,Metal);
            for(int s=-1;s<=1;s+=2) {
                V n=X*s,r=V.Cross(n,Y);
                Panel(p+n*.121f+Y*1.78f,r*.554f,Y*1.24f,0xffffff,Print+15);
                Box(p+Z*s*.66f+Y*1.68f,new V(.236f,3.32f,.019f),brass,Metal);
            }
            Solid("Freestanding screen",p+Y*1.68f,new V(.25f,3.36f,1.36f));
            Solid("Screen plinth",p+Y*.07f,new V(.41f,.14f,1.45f));
            End();
            Tree();
        }

        void Gallery(int s)
        {
            bool west=s<0;
            int hue=west?teal:clay;
            float x=s*8.1f;
            Begin(west?"03 Ridges":"04 Tides");
            Floor(x-2.5f,x+2.5f,1,7,true);
            Floor(4.8f*s-.8f,4.8f*s+.8f,2.9f,5.1f);
            AlongX(4*s,5.6f*s,2.9f,1,Lintel,hue);
            AlongX(4*s,5.6f*s,5.1f,-1,Lintel,hue);
            Roof(4.8f*s-.8f,4.8f*s+.8f,2.9f,5.1f,Lintel-.003f,0,0);
            Lamp(s*4.8f,4,Lintel);
            AlongX(x-2.5f,x+2.5f,7,-1,GalleryH,hue);
            AlongZ(10.6f*s,1,7,-s,GalleryH);
            AlongZ(5.6f*s,1,2.9f,s,GalleryH);
            AlongZ(5.6f*s,5.1f,7,s,GalleryH);
            AlongZ(5.6f*s,2.9f,5.1f,s,GalleryH,plaster,Lintel);
            AlongX(x-2.5f,x-1.3f,1,1,GalleryH);
            AlongX(x+1.3f,x+2.5f,1,1,GalleryH);
            AlongX(x-1.3f,x+1.3f,1,1,GalleryH,plaster,Low);
            Portal(-s,-5.6f,false);
            Roof(x-2.5f,x+2.5f,1,7,GalleryH,3.25f,3.85f);
            Frame(P(x,7,1.84f),-Z,3.12f,1.91f,west?4:5);
            Frame(P(s*10.6f,4,1.8f),-s*X,2.48f,1.55f,west?6:7);
            for(int b=-1;b<=1;b+=2)
            {
                Louvers(P(s*10.6f,4+2.46f*b),-s*X,1.06f,GalleryH-.31f);
                Louvers(P(x+b*2.19f,7),-Z,.56f,GalleryH-.31f);
                Lamp(x+b*1.97f,6.32f,GalleryH);
                Lamp(x+b*1.97f,1.65f,GalleryH);
            }
            V label=P(s*5.6f,1.93f,1.78f);
            Box(label+s*X*.03f,new V(.06f,2.36f,1.05f),brass,Metal);
            Panel(label+s*X*.063f,V.Cross(s*X,Y)*.49f,Y*1.139f,0xffffff,Print+(west?10:11));
            Bench(P(x,5.27f),1.95f,hue);
            End();
        }

        void Bench(V c,float w,int hue)
        {
            for(int j=-1;j<=1;j+=2)
                Box(c+Y*.19f+X*j*(w*.5f-.2f),new V(.11f,.38f,.46f),iron,Metal);
            Box(c+Y*.353f,new V(w,.108f,.58f),wood,Oak);
            Box(c+Y*.422f,new V(w-.07f,.038f,.535f),walnut);
            for(int j=0;j<3;j++)
                Box(c+Y*.476f+X*(j-1)*(w-.11f)/3,new V((w-.14f)/3,.101f,.54f),hue);
            Solid("Bench",c+Y*.26f,new V(w,.52f,.58f));
        }
    }
}
