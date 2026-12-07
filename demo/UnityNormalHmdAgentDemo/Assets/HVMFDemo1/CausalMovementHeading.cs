using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;

namespace HvmfDemo1
{
    // Presentation adapter only: it never writes positions, task data, or RNG.
    public sealed class CausalMovementHeading
    {
        public const double Step=1.0/60;
        public const string AlgorithmVersion="causal_zoh_v2_start_state_integrate_then_sample";
        public const string ConfigHash="bca94c00cb40568c29feae71cafa7c39c8b1640f4d30ae02922f27dfa862fe1b";
        private static string frozenJson;
        [Serializable] private sealed class Config
        {
            public int integrationHz;
            public float smoothTimeSeconds,maxYawSpeedDegPerSec;
            public double stopSpeedLps,resumeSpeedLps,warmupSeconds,initialYawDegrees;
        }
        private static Config config;
        public static string ConfigJson { get { LoadVerifiedConfig();return frozenJson; } }
        private static void LoadVerifiedConfig()
        {
            if(config!=null)return;
            var bytes=File.ReadAllBytes(Path.Combine(Application.streamingAssetsPath,"HvmfDemo1","heading_config.json"));
            if(HvmfDemoPlayer.Sha(bytes)!=ConfigHash)throw new InvalidDataException("Frozen heading configuration SHA256 mismatch");
            frozenJson=Encoding.UTF8.GetString(bytes);config=JsonUtility.FromJson<Config>(frozenJson);
            if(config.integrationHz!=60||config.warmupSeconds!=.3||config.initialYawDegrees!=0)throw new InvalidDataException("Unsupported heading time contract");
        }
        public struct State
        {
            public double time,inputVx,inputVz,inputSpeed,inputTime;
            public float yaw,targetYaw,angularVelocity;
            public int sourceIndex;
            public bool inputValid,moving;
            public string holdReason;
        }
        private readonly MotionKnot[] knots;
        private readonly List<State> cache=new List<State>();
        public int CachedSteps { get { return cache.Count-1; } }
        public CausalMovementHeading(MotionKnot[] source)
        {
            if(source==null||source.Length<2)throw new ArgumentException("Complete native knots required");
            LoadVerifiedConfig();
            knots=source;cache.Add(new State{time=0,yaw=0,targetYaw=0,angularVelocity=0,sourceIndex=0,inputValid=false,moving=false,holdReason="warmup_no_0.3s_display_history"});
        }
        private State Advance(State state,double time)
        {
            double delta=time-state.time;if(delta<=0)return state;
            // Integrate the target/state already known at the interval start.
            // An input first reached at the endpoint must never act backward
            // over the interval, or remainder queries can jump at a stop.
            if(state.moving)
                state.yaw=Mathf.SmoothDampAngle(state.yaw,state.targetYaw,ref state.angularVelocity,config.smoothTimeSeconds,config.maxYawSpeedDegPerSec,(float)delta);
            else state.angularVelocity=0;
            if(!float.IsFinite(state.yaw)||!float.IsFinite(state.angularVelocity))throw new InvalidOperationException("Nonfinite base heading");
            int index=Math.Min(knots.Length-1,Math.Max(0,(int)Math.Floor((time+1e-9)/.1)));
            state.time=time;state.sourceIndex=index;state.inputTime=knots[index].t;
            state.inputValid=index>=3;
            if(!state.inputValid)
            {
                state.moving=false;state.angularVelocity=0;state.holdReason="warmup_no_0.3s_display_history";return state;
            }
            double duration=knots[index].t-knots[index-3].t;
            state.inputVx=(knots[index].x-knots[index-3].x)/duration;
            state.inputVz=(knots[index].z-knots[index-3].z)/duration;
            state.inputSpeed=Math.Sqrt(state.inputVx*state.inputVx+state.inputVz*state.inputVz);
            if(state.moving&&state.inputSpeed<=config.stopSpeedLps)state.moving=false;
            else if(!state.moving&&state.inputSpeed>=config.resumeSpeedLps)state.moving=true;
            if(!state.moving)
            {
                state.angularVelocity=0;state.targetYaw=state.yaw;state.holdReason="low_speed_hold";return state;
            }
            state.holdReason="moving";
            state.targetYaw=(float)(Math.Atan2(state.inputVx,state.inputVz)*180/Math.PI);
            return state;
        }
        public State At(double time)
        {
            time=Math.Max(0,Math.Min(knots[knots.Length-1].t,time));
            int index=Math.Max(0,(int)Math.Floor(time/Step+1e-9));
            while(cache.Count<=index)cache.Add(Advance(cache[cache.Count-1],cache.Count*Step));
            State state=cache[index];
            // Never interpolate a future state: this copy sees only reached
            // native samples and does not mutate the deterministic cache.
            if(time-state.time>1e-12)state=Advance(state,time);
            return state;
        }
    }
}
