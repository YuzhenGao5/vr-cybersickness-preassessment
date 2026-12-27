using UnityEngine;
using V=UnityEngine.Vector3;
using M=UnityEngine.Mathf;

namespace Canopy.Editor
{
    internal sealed partial class Fabric
    {
        void Arcade(float left,float right,float south,float north,bool longitudinal)
        {
            Floor(left,right,south,north);
            float x=(left+right)*.5f,z=(south+north)*.5f;
            float len=longitudinal?north-south:right-left;
            V r=longitudinal?X:Z, along=longitudinal?Z:X,c=P(x,z,Low);
            Roof(left,right,south,north,Low,longitudinal?1.25f:len-.46f,longitudinal?len-.46f:1.25f);
            for(int s=-1;s<=1;s+=2)
            {
                Box(c+r*s*.991f-Y*.043f,along*len+Y*.086f+r*.35f,wood,Oak);
                Box(c+r*s*1.173f-Y*.09f,along*len+Y*.018f+r*.035f,iron);
                Box(c+r*s*.984f-Y*.088f,along*len+Y*.013f+r*.038f,warm,Light);
            }
            int n=M.RoundToInt(len/2.65f);
            for(int j=0;j<=n;j++)
            {
                V pos=c+along*(len-.15f)*(j/(float)n-.5f)-Y*.158f;
                Box(pos,along*.114f+Y*.15f+r*2.6f,walnut,Oak);
                Box(pos-Y*.077f,along*.042f+Y*.012f+r*2.51f,brass,Metal);
            }
        }

        void Spine()
        {
            Begin("06 South cloister");
            Arcade(-1.3f,1.3f,-4.9f,0,true);
            Arcade(-9.4f,9.4f,-7.5f,-4.9f,false);
            Arcade(-1.3f,1.3f,-9.9f,-7.5f,true);
            Arcade(3.7f,6.3f,-9.9f,-7.5f,true);
            Arcade(-6.5f,6.3f,-12.5f,-9.9f,false);
            for(int s=-1;s<=1;s+=2)
            {
                AlongZ(s*1.3f,-4.9f,0,-s);
                AlongZ(s*1.3f,-9.9f,-7.5f,-s);
                AlongX(s*6.8f,s*1.3f,-4.9f,-1);
                Louvers(P(1.3f*s,-2.51f),-X*s,2.89f,Low-.32f,wood,.12f);
                Louvers(P(1.3f*s,-8.69f),-X*s,1.68f,Low-.32f,wood,.12f);
                Frame(P(4.16f*s,-4.9f,1.61f),-Z,2.04f,1.28f,s<0?14:7);
                Louvers(P(6.32f*s,-4.9f),-Z,.84f,Low-.31f);
                Louvers(P(1.76f*s,-4.9f),-Z,.79f,Low-.31f);
                // Reveals outside paths at the crossing, chosen to allow a sightline down each arm.
                for(float z=-7.5f;z< -4.8f;z+=2.6f)
                {
                    V at=P(1.39f*s,z+(z<-6?-.09f:.09f));
                    Box(at+Y*1.57f,new V(.181f,3.14f,.181f),walnut,Oak);
                    Box(at+Y*.377f,new V(.186f,.75f,.186f),iron);
                    Box(at+Y*.77f,new V(.19f,.023f,.19f),brass,Metal);
                }
            }
            AlongX(-9.4f,-1.3f,-7.5f,1);
            AlongX(1.3f,3.7f,-7.5f,1);
            AlongX(6.3f,9.4f,-7.5f,1);
            AlongZ(3.7f,-9.9f,-7.5f,1);
            AlongZ(6.3f,-12.5f,-7.5f,-1);
            AlongX(1.3f,3.7f,-9.9f,-1);
            AlongX(-6.5f,-1.3f,-9.9f,-1);
            AlongZ(-6.5f,-12.5f,-9.9f,1,Low,teal);
            AlongX(-6.5f,6.3f,-12.5f,1);
            Frame(P(-6.5f,-11.2f,1.62f),X,1.75f,1.112f,12,false);
            Frame(P(-4,-7.5f,1.64f),Z,2.55f,1.59f,6);
            Frame(P(2.5f,-7.5f,1.67f),Z,1.6f,1,5,false);
            // Closed wall of the T. The low pattern continues onto both possible routes.
            Louvers(P(0,-12.5f),Z,2.92f,Low-.31f,wood,.13f);
            Frame(P(0,-12.5f,1.61f)+Z*.077f,Z,1.79f,1.09f,13,false);
            Louvers(P(-3.87f,-9.9f),-Z,2.45f,Low-.31f,wood);
            Frame(P(6.3f,-10.68f,1.62f),-X,2.3f,1.43f,7);
            for(int s=-1;s<=1;s+=2)
            {
                Louvers(P(5.47f*s,-12.5f),Z,1.41f,Low-.31f,wood);
                Louvers(P(8.1f*s,-7.5f),Z,2.15f,Low-.31f);
            }
            // The inlay belongs to the floor, and contains no route arrow.
            V hub=P(0,-6.2f,.003f);
            Ring(hub,1.12f,1.226f,iron,Metal);
            Ring(hub,1.154f,1.177f,brass,Metal);
            Ring(hub,1.046f,1.062f,brass,Metal);
            End();
        }

        void Window(int s,float a,float b)
        {
            // Outer glazing has a continuous barrier. Bamboo lies outside the walkable footprint.
            float x=s*9.4f,mid=(a+b)*.5f,len=b-a;
            V c=P(x,mid),n=-X*s;
            Solid("Garden glazing",c-n*.092f+Y*Low*.5f,new V(.184f,Low,len));
            Box(c-n*.09f+Y*.29f,new V(.18f,.58f,len),stone);
            Box(c-n*.064f+Y*.61f,new V(.27f,.069f,len),walnut,Oak);
            Box(c-n*.09f+Y*3.078f,new V(.18f,.565f,len),walnut,Oak);
            for(int j=0;j<=4;j++)
            {
                V at=c+Z*(j/4f-.5f)*(len-.082f);
                Box(at+Y*1.69f-n*.051f,new V(.135f,2.23f,.081f),iron,Metal);
                Box(at+Y*1.68f+n*.021f,new V(.01f,2.15f,.029f),brass,Metal);
            }
            Box(c+Y*2.47f-n*.01f,new V(.069f,.061f,len),iron);
            // Enclosed, non-traversable light well with a bright limewashed backing.
            Box(c-n*1.503f+Y*1.97f,new V(.079f,4.3f,len+1.45f),0xf9edcd);
            Box(c-n*.78f+Y*.22f,new V(1.6f,.44f,len+.65f),0x655d42);
            for(int j=-1;j<=1;j+=2)
                Box(c-n*.76f+Y*1.95f+Z*j*(len/2+.18f),new V(1.56f,4,.12f),stone);
            for(int j=0;j<24;j++)
            {
                V foot=c-n*R(.37f,1.33f)+Z*R(-len*.49f,len*.49f);
                V axis=(Y+Z*R(-.13f,.13f)).normalized;
                int tone=rng.Next(2)==0?0x688446:0x98a054;
                float height=R(2.55f,4.17f);
                Branch(foot,foot+axis*height,.039f,.025f,tone,Grass,7);
                for(float y=.46f;y<height;y+=R(.28f,.48f))
                {
                    V at=foot+axis*y;
                    Branch(at,at+axis*.024f,.041f,.042f,0x557142,Grass,7);
                    if (rng.Next(3)==0) continue;
                    V twig=Z*R(-.4f,.4f)+Y*.207f+n*R(-.18f,.18f);
                    Branch(at,at+twig,.011f,.003f,tone,Grass,5);
                    for(int k=0;k<7;k++)
                    {
                        V q=at+twig*R(.54f,1.05f),v=Z*R(-.3f,.3f)+Y*R(-.24f,.15f)+n*R(-.08f,.08f);
                        Blade(q,v,.018f,rng.Next(2)==0?0x598649:0xa2b73f);
                    }
                }
            }
        }

        void Wings()
        {
            Begin("07 Garden walks");
            for(int s=-1;s<=1;s+=2)
            {
                float x=s*8.1f;
                Arcade(x-1.3f,x+1.3f,-4.9f,1,true);
                AlongZ(s*6.8f,-4.9f,1,s);
                AlongZ(s*9.4f,-7.5f,-4.35f,-s);
                AlongZ(s*9.4f,.51f,1,-s);
                Louvers(P(s*6.8f,-1.87f),s*X,2.6f,Low-.31f);
                Window(s,-4.35f,.51f);
                V wall=P(s*9.4f,-6.15f,1.62f);
                Box(wall-s*X*.035f,new V(.07f,2.34f,1.09f),brass,Metal);
                Panel(wall-s*X*.072f,V.Cross(-s*X,Y)*.511f,Y*1.14f,0xffffff,Print+(s<0?10:11));
            }
            End();
        }

        GameObject Signs(bool swap)
        {
            Begin(swap?"09 Pace reversed":"08 Pace standard");
            for(int s=-1;s<=1;s+=2)
            {
                V p=P(s*8.1f,-3.68f,.004f);
                Panel(p,X*.79f,Z*1.03f,0xffffff,Print+((s<0)^swap?8:9));
            }
            return End(false);
        }

        public void Make(CourtRig rig)
        {
            Court(); Gallery(-1); Gallery(1);
            Spine(); Wings();
            rig.normalSigns=Signs(false);
            rig.reversedSigns=Signs(true);
            Bake();
        }
    }
}
