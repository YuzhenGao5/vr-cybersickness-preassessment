using System;
using System.Collections.Generic;
using System.IO;
using HvmfDemo1;
using UnityEngine;

namespace HvmfDemo1Editor
{
    public static class HeadingGeometryChecks
    {
        [Serializable] private sealed class Check { public string name;public bool pass;public string evidence; }
        [Serializable] private sealed class Result { public string status,scope,configSha256,algorithmVersion;public Check[] checks;public float maximumStepYawSpeed; }
        private static MotionKnot[] Signal(int count,Func<double,Vector2> velocity)
        {
            var knots=new MotionKnot[count+1];double x=0,z=0;
            for(int i=0;i<=count;i++)
            {
                if(i>0){var v=velocity((i-.5)*.1);x+=v.x*.1;z+=v.y*.1;}
                knots[i]=new MotionKnot{t=i*.1,x=x,z=z};
            }
            return knots;
        }
        public static void Run(string path)
        {
            if(File.Exists(path))throw new IOException("Geometry report already exists");
            var checks=new List<Check>();
            Action<string,bool,string> check=(name,pass,evidence)=>checks.Add(new Check{name=name,pass=pass,evidence=evidence});
            var source=Signal(80,t=>t<2?new Vector2(0,.4f):t<4?new Vector2(.4f,0):t<5?Vector2.zero:new Vector2(0,.4f));
            var h=new CausalMovementHeading(source);
            var early=h.At(.299);check("warmup_unknown_not_zero_speed",!early.inputValid&&!early.moving&&early.yaw==0,"t=.299 input invalid; initial world+Z");
            var start=h.At(.3);check("first_reached_0.3s_chord",start.inputValid&&start.moving&&start.sourceIndex==3,"t=.3 source index3");
            check("forward_to_right",Mathf.Abs(Mathf.DeltaAngle(h.At(3.9).yaw,90))<.4f,"right turn converges before stop");
            var stopped=h.At(4.4);var held=h.At(4.95);
            check("low_speed_hold_no_rotation",!stopped.moving&&!held.moving&&stopped.yaw==held.yaw&&held.angularVelocity==0,"current yaw frozen, angular velocity zero");
            check("restart_after_speed_recovers",h.At(5.4).moving&&Mathf.Abs(Mathf.DeltaAngle(h.At(7.9).yaw,0))<.4f,"restart returns toward forward");
            var pause1=h.At(2.537);var pause2=h.At(2.537);check("pause_idempotent",pause1.yaw==pause2.yaw&&pause1.angularVelocity==pause2.angularVelocity,"identical time never advances");
            var fresh=new CausalMovementHeading(source).At(2.537);check("seek_replays_same_state",fresh.yaw==pause1.yaw&&fresh.angularVelocity==pause1.angularVelocity,"query after later cache equals fresh causal prefix");
            var altered=(MotionKnot[])source.Clone();for(int i=31;i<altered.Length;i++)altered[i]=new MotionKnot{t=i*.1,x=1000*i,z=-300*i};
            var other=new CausalMovementHeading(altered);bool prefix=true;
            for(int i=0;i<=300;i++){double t=i*.01;var a=h.At(t);var b=other.At(t);prefix&=a.yaw==b.yaw&&a.angularVelocity==b.angularVelocity&&a.sourceIndex==b.sourceIndex;}
            check("future_positions_do_not_change_prefix",prefix,"301 times through3s, all later positions replaced");
            bool causal=true;float max=0,prior=0;
            for(int i=0;i<=480;i++){double t=i/60.0;var a=h.At(t);causal&=a.inputTime<=t+1e-9;float speed=Mathf.Abs(Mathf.DeltaAngle(prior,a.yaw))*60;if(i>0)max=Math.Max(max,speed);prior=a.yaw;}
            check("no_future_native_sample",causal,"input knot time never exceeds queried model time");
            check("configured_speed_bound_on_geometry",max<=120.001f,"observed maximum deg/s="+max);
            var wrapSource=Signal(80,t=>{double angle=(t<4?179:-179)*Math.PI/180;return new Vector2((float)Math.Sin(angle)*.4f,(float)Math.Cos(angle)*.4f);});
            var wrap=new CausalMovementHeading(wrapSource);float before=wrap.At(3.99).yaw,after=wrap.At(6).yaw;
            check("wrap_179_to_minus179_short_arc",Mathf.Abs(after-before)<4&&Mathf.Abs(Mathf.DeltaAngle(after,-179))<.2f,"yaw before="+before+" after="+after);
            var hysteresis=new CausalMovementHeading(Signal(90,t=>new Vector2(0,t<1?.06f:t<3?.08f:t<5?.06f:t<7?.04f:.08f)));
            check("hysteresis_retains_state_in_gap",!hysteresis.At(.9).moving&&hysteresis.At(4.9).moving&&!hysteresis.At(6.9).moving&&hysteresis.At(8.9).moving,".06 initially hold; .08 enter; .06 moving; .04 exit; .08 restart");
            check("fixed_display_candidate_same",new CausalMovementHeading(source).At(7.333).yaw==h.At(7.333).yaw,"display mode is not an input to heading stream");
            var boundarySource=Signal(30,t=>t<.3?new Vector2(0,.4f):t<.6?new Vector2(.4f,0):t<1.1?Vector2.zero:new Vector2(0,-.4f));
            var boundary=new CausalMovementHeading(boundarySource);
            Func<double,float> boundaryJump=t=>
            {
                float left=boundary.At(t-1e-7).yaw,at=boundary.At(t).yaw,right=boundary.At(t+1e-7).yaw;
                return Math.Max(Mathf.Abs(Mathf.DeltaAngle(left,at)),Mathf.Abs(Mathf.DeltaAngle(at,right)));
            };
            float stopJump=boundaryJump(.9),targetJump=Math.Max(boundaryJump(.4),boundaryJump(.5)),restartJump=boundaryJump(1.2),allJump=0;
            for(int i=3;i<30;i++)allJump=Math.Max(allJump,boundaryJump(i*.1));
            check("native_stop_boundary_yaw_continuity",stopJump<.001f&&!boundary.At(.9).moving,"left/at/right epsilon1e-7 maximum deg="+stopJump);
            check("native_target_boundary_yaw_continuity",targetJump<.001f,"left/at/right epsilon1e-7 maximum deg="+targetJump);
            check("native_restart_boundary_yaw_continuity",restartJump<.001f&&boundary.At(1.2).moving,"left/at/right epsilon1e-7 maximum deg="+restartJump);
            check("all_native_boundaries_yaw_continuous",allJump<.001f,"27 boundaries, epsilon1e-7, maximum deg="+allJump);
            bool all=checks.TrueForAll(c=>c.pass);
            File.WriteAllText(path,JsonUtility.ToJson(new Result{status=all?"PASS":"FAILED",scope="Synthetic geometry only, not HVMF/model/human evaluation",configSha256=CausalMovementHeading.ConfigHash,algorithmVersion=CausalMovementHeading.AlgorithmVersion,checks=checks.ToArray(),maximumStepYawSpeed=max},true));
            if(!all)throw new InvalidOperationException("Heading geometry checks failed; inspect "+path);
        }
    }
}
