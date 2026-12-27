// First-party continuation of R12.7 Daylight.shader. Compatible with its vertex
// color, world-space wood grain and filtered seams. No frame time or viewpoint jitter.
Shader "Canopy/Court"
{
    Properties
    {
        _Prints ("Museum graphics", 2D) = "white" {}
        _LightMap ("Ambient and projected height", 2D) = "white" {}
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" }
        Pass
        {
            Cull Off
            CGPROGRAM
            #pragma target 4.0
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            sampler2D _Prints, _LightMap;
            struct Input {
                float4 pos:POSITION; float3 n:NORMAL; float4 c:COLOR;
                float2 uv:TEXCOORD0; float2 material:TEXCOORD1; float2 chart:TEXCOORD2;
            };
            struct Out {
                float4 pos:SV_POSITION; float3 n:TEXCOORD0; float3 color:TEXCOORD1;
                float3 xyz:TEXCOORD2; float2 uv:TEXCOORD3; float2 mat:TEXCOORD4; float2 chart:TEXCOORD5;
            };
            Out vert(Input i) {
                Out o; o.pos=UnityObjectToClipPos(i.pos); o.n=UnityObjectToWorldNormal(i.n);
                o.xyz=mul(unity_ObjectToWorld,i.pos).xyz;
                o.color=i.c.rgb; o.uv=i.uv; o.mat=i.material; o.chart=i.chart; return o;
            }
            float hash(float2 p) {
                float3 q=frac(float3(p.xyx)*float3(.1031,.1030,.0973));
                q+=dot(q,q.yzx+33.33);
                return frac((q.x+q.y)*q.z);
            }
            float noise(float2 p) {
                float2 r=floor(p),t=frac(p);t=t*t*(3.-2.*t);
                return lerp(lerp(hash(r),hash(r+float2(1,0)),t.x),
                            lerp(hash(r+float2(0,1)),hash(r+1),t.x),t.y);
            }
            float seam(float v,float width) {
                float a=max(fwidth(v),.0001);
                return (1-smoothstep(width-a*.58,width+a*.58,abs(frac(v+.5)-.5)))*
                    saturate((.49-a)*2.5)*min(1,width*2/max(a,.0001));
            }
            float sunMask(float3 p,float3 n)
            {
                float2 projected=(p.xz+float2(.48,-.31)*p.y+16)/32.;
                float bias=.036+(1-abs(n.y))*.080;
                float light=0;
                [unroll] for(int y=-1;y<=1;y++) [unroll] for(int x=-1;x<=1;x++)
                {
                    float2 z=tex2Dlod(_LightMap,float4(projected+float2(x,y)/1700.,0,0)).gb;
                    float h=dot(z,float2(256,1))*(255./4096.);
                    light+=smoothstep(-.018,.018,p.y+bias-h);
                }
                return light/9;
            }
            float rect(float2 p,float2 halfSize,float b) {
                float2 d=abs(p)-halfSize;
                return 1-smoothstep(-b,b,max(d.x,d.y));
            }
            float4 frag(Out f):SV_Target
            {
                float3 p=f.xyz,n=normalize(f.n),v=normalize(p-_WorldSpaceCameraPos);
                float3 c=f.color;
                int type=(int)round(f.mat.x);
                if(type==6) {
                    float sky=smoothstep(.0,.96,v.y);
                    float3 cloud=lerp(float3(1.,.993,.914),float3(.51,.776,.925),sky);
                    cloud+=.136*smoothstep(.48,.84,noise(v.xz*6.8)+noise(v.xz*16.)*.21);
                    return float4(cloud,1);
                }
                if(type==3) return float4(c*1.13,1);
                float2 axis=(abs(n.z)>.55?p.xy:p.zy);
                if(abs(n.y)>.75) axis=p.xz;
                float grain=noise(axis*64)-.5;
                float3 skyColor=float3(.8,.862,.94);
                float2 court=p.xz-float2(0,4);
                float window=rect(court,float2(3.85,3.8),1.8);
                float hall=rect(float2(abs(p.x)-8.1,p.z-4),float2(2.4,2.89),1.05);
                float room=window+hall;
                float lit=sunMask(p,n);
                float3 sunDir=normalize(float3(-.48,1,.31));
                float facing=saturate(dot(n,sunDir));
                float ao=f.mat.y;
                if(f.chart.x>0) ao*=tex2Dlod(_LightMap,float4(f.chart,0,0)).r;
                ao*=1-.147*exp(-max(0,p.y)*7)*(1-abs(n.y));
                float3 base=float3(.744,.758,.77)+.089*n.y+dot(n,sunDir)*.053+.061*room;
                // Local wall washers, clerestory fill and warm reflected light.
                float along=abs(n.z)>.6?p.x:p.z;
                float down=max(0,3.15-p.y);
                float pool=abs(frac((along+.8)*.42)-.5)*2;
                float spot=exp(-8*pool*pool/(.22+down)-1.26*(down-1.08)*(down-1.08));
                float cove=exp(-abs(p.y-(3.06+window*1.39+hall*.66))*3.7);
                base+=float3(.225,.189,.125)*(spot+cove*.72)*(1-abs(n.y));
                base+=float3(.058,.026,.004)*exp(-p.y*.7);
                if(type==1||type==7||type==10) {
                    float2 a=axis;
                    if(type==10) {
                        a=axis+float2(step(0,p.x)*.19,0);
                        float2 plank=float2(a.x*5.65,a.y*.6+hash(floor(a.xx*5.65)));
                        c*=.921+.118*hash(floor(plank))-.32*seam(plank.x,.009)-.25*seam(plank.y,.0015);
                    }
                    if(type==7) a=float2(p.x*.936+p.z*.648,p.y);
                    float2 wood=float2(a.x*21+noise(a*1.79)*1.2,a.y*1.68);
                    float grain2=noise(wood*float2(2.86,.63));
                    c*=.83+.15*noise(wood)+.125*grain2+.04*sin(wood.x*3.3+grain2*3);
                }
                if(type==2 || type==10) {
                    if(type==2) {
                        float2 q=(p.xz+float2(.5,.25)) * 1.12;
                        float grout=max(seam(q.x,.0029),seam(q.y,.0029));
                        float flake=smoothstep(.75,.95,noise(axis*118));
                        c*=.916+.057*noise(axis*.91)+.033*noise(axis*10.)+.035*hash(floor(q));
                        c*=1.-.32*grout-.139*flake;
                    }
                    float2 ray=court+v.xz*(5.2/max(.01,-v.y));
                    float refl=rect(ray,float2(3.2,3.15),1.05);
                    c+=.103*refl*skyColor;
                    float gloss=pow(saturate(1+v.y),3.5);
                    c+=skyColor*(.094+.10*lit)*gloss;
                    c+=.031*pow(saturate(dot(reflect(v,n),sunDir)),34);
                }
                if(type==4) {
                    float edge=pow(1-saturate(abs(dot(n,v))),2);
                    c+=edge*skyColor*.172+.12*pow(saturate(dot(reflect(v,n),sunDir)),10);
                }
                if(type==5 || type==9) {
                    float side=abs(dot(n,sunDir));
                    base+=float3(.08,.123,.037)*side;
                    c*=.879+.21*noise(axis*17);
                    facing=.42+.63*side;
                    if(type==5) base+=.13*smoothstep(1.6,4,p.y);
                }
                if(type==8) {
                    base=float3(.864,.834,.79);
                    c*=1-.14*seam(axis.x*.6,.002);
                }
                if(type>=16) {
                    float i=type-16;
                    float2 cell=float2(fmod(i,4),3-floor(i/4));
                    float2 tc=(cell+lerp(.0085,.9915,saturate(f.uv)))*.25;
                    c=tex2D(_Prints,tc).rgb;
                    base=lerp(base,1,.52);
                    ao=lerp(ao,1,.63);
                    facing*=.33;
                }
                float3 direct=float3(.404,.32,.192)*lit*facing;
                c*=base*ao+direct;
                c+=float3(.018,.017,.013)*room+(.024*grain)*c;
                return float4(c,1);
            }
            ENDCG
        }
    }
}
