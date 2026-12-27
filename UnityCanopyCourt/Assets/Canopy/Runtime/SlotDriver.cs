using System;
using UnityEngine;

namespace Canopy
{
    /// <summary>
    /// In-process W/D bridge following r126/execution/Loop.cs and r128/vision/session.py.
    /// Use one driver per reset. Sample frame zero first. The caller owns both clocks
    /// and supplies the heading and local head rotation at every camera boundary.
    /// </summary>
    public sealed class SlotDriver
    {
        public const int SlotMs = 20;
        public const int FrameMs = 27;

        public readonly struct Receipt
        {
            public readonly int endMs;
            public readonly Vector2 commandEcho; // Full 20 ms command, even for a partial advance.
            public readonly Vector2 actualXZ;
            public readonly Vector2 actualDelta; // Executed during this Advance call only.
            public readonly CollisionFlags flags; // Union over this call's 1 ms moves.
            public readonly bool slotComplete;

            internal Receipt(int time, Vector2 command, Vector2 before, Vector2 after, CollisionFlags hits)
            {
                endMs = time;
                commandEcho = command;
                actualXZ = after;
                actualDelta = after - before;
                flags = hits;
                slotComplete = time % SlotMs == 0;
            }
        }

        readonly CourtRig rig;
        readonly int epoch;
        int ms, nextK;
        Vector2 held;

        public SlotDriver(CourtRig rig)
        {
            if (rig == null) throw new ArgumentNullException(nameof(rig));
            this.rig = rig;
            epoch = rig.Epoch;
            rig.external = true;
        }

        public Pose Sample(int k, float yawDegrees, Quaternion local)
        {
            if (!rig.external || rig.Epoch != epoch || k != nextK || ms != (long)k * FrameMs)
                throw new InvalidOperationException("Sample requires external control at the next 27 ms frame.");
            if (!(Mathf.Abs(yawDegrees) < 10000f))
                throw new ArgumentOutOfRangeException(nameof(yawDegrees));
            if (!(Mathf.Abs(Quaternion.Dot(local, local) - 1f) < 0.0001f))
                throw new ArgumentException("Expected a finite unit quaternion.", nameof(local));

            rig.SetView(yawDegrees, local);
            Transform eye = rig.eye.transform;
            Pose pose = new Pose(eye.position, eye.rotation);
            nextK++;
            return pose;
        }

        /// <summary>Supply world XZ displacement for the whole slot, in scene units.</summary>
        public Receipt Advance(int nextMs, Vector2 slotDelta)
        {
            long boundary = Math.Min((ms / SlotMs + 1L) * SlotMs, (long)nextK * FrameMs);
            if (!rig.external || rig.Epoch != epoch || nextMs <= ms || nextMs != boundary)
                throw new InvalidOperationException("Advance must end at the next slot or camera boundary.");
            if (!(slotDelta.sqrMagnitude < 1f))
                throw new ArgumentOutOfRangeException(nameof(slotDelta));
            // Unity's Vector2 == uses an epsilon. The wire contract requires exact command reuse.
            if (ms % SlotMs == 0) held = slotDelta;
            else if (slotDelta.x != held.x || slotDelta.y != held.y)
                throw new InvalidOperationException("Cannot change a partially consumed slot.");

            Vector2 before = rig.XZ;
            Vector2 step = held / SlotMs;
            CollisionFlags hits = CollisionFlags.None;
            while (ms < nextMs)
            {
                hits |= rig.MoveWorld(step);
                ms++;
            }
            return new Receipt(ms, held, before, rig.XZ, hits);
        }
    }
}
