using System;
using System.Collections.Generic;
using NormalHmdAgentDemo;
using UnityEngine;

namespace HvmfDemo1
{
    // The original v4 9D autonomous process is unchanged internally. Only its
    // rotation is rendered. Its root and local translations never reach Unity.
    internal sealed class LegacyHeadRotationStream
    {
        internal readonly NormalHmdLstmRuntime Runtime;
        internal readonly int SeedWindowIndex;
        internal double Dt { get { return Runtime.Data.fixedDtSeconds; } }
        internal int GeneratedSteps { get { return rotations.Count-1; } }
        private readonly List<Quaternion> rotations=new List<Quaternion>();
        private readonly NormalHmdEventController horizontal, vertical;
        private readonly SeededRootInnovation innovation;
        private readonly Action<HeadRecord> record;
        private float[] state;

        internal LegacyHeadRotationStream(int seed, Action<HeadRecord> writer)
        {
            record=writer;
            Runtime=NormalHmdLstmRuntime.LoadVerified();
            var d=Runtime.Data;
            var random=new PortableHmdRandom(PortableHmdRandom.DeriveSeed(seed,d.seedWindowXorConstant));
            SeedWindowIndex=(int)(random.NextUInt32()%(uint)d.seedWindows.Length);
            var history=d.seedWindows[SeedWindowIndex].historyRaw;
            Runtime.Warm(history);
            state=new float[9];
            int offset=(d.historyLength-1)*9;
            for(int i=0;i<9;i++)state[i]=Mathf.Clamp(history[offset+i],d.stateClipLow[i],d.stateClipHigh[i]);
            horizontal=Runtime.CreateHorizontalController(state,PortableHmdRandom.DeriveSeed(seed,d.horizontalSeedXorConstant));
            vertical=Runtime.CreateVerticalController(state,PortableHmdRandom.DeriveSeed(seed,d.verticalSeedXorConstant));
            innovation=new SeededRootInnovation(PortableHmdRandom.DeriveSeed(seed,d.rootSeedXorConstant),d.rootInnovationRho,d.rootInnovationCholesky);
            Append();
        }
        private void Append()
        {
            var v=new Vector3(-state[6],-state[7],state[8]);
            float angle=v.magnitude;
            Quaternion q=angle>0.0000001f?Quaternion.AngleAxis(angle*Mathf.Rad2Deg,v/angle).normalized:Quaternion.identity;
            rotations.Add(q);
            int index=rotations.Count-1;
            record(new HeadRecord{index=index,native_time=index*Dt,
                ignored_root_right=state[0],ignored_root_forward=state[1],ignored_root_yaw_rate=state[2],
                ignored_head_x=state[3],ignored_head_y=state[4],ignored_head_z=state[5],
                rx=state[6],ry=state[7],rz=state[8],qx=q.x,qy=q.y,qz=q.z,qw=q.w});
        }
        internal Quaternion At(double t,out int index,out double alpha)
        {
            index=(int)Math.Floor(t/Dt);alpha=(t-index*Dt)/Dt;
            while(rotations.Count<=index+1)
            {
                var step=Runtime.PredictHeads();
                var composed=Runtime.ComposeBeforeInnovation(state,step,horizontal,vertical);
                var noise=innovation.Next(1f);
                for(int i=0;i<3;i++)noise[i]*=Runtime.Data.defaultRootNoiseScale;
                bool[] clipped;
                state=Runtime.ApplyInnovationAndSafety(composed,noise,out clipped);
                for(int i=0;i<9;i++)if(!float.IsFinite(state[i]))throw new InvalidOperationException("Nonfinite legacy head state.");
                Runtime.AdvanceExecuted(state);
                Append();
            }
            return Quaternion.Slerp(rotations[index],rotations[index+1],(float)alpha);
        }
    }
}
