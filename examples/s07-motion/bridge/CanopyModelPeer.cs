using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Canopy
{
    // Included only in the temporary preflight player. The simulation clock
    // is owned by the model host. Never step from wall time or keyboard input.
    public static class CanopyModelPeer
    {
        const int Hello = 7128027;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void Run()
        {
            var args = Environment.GetCommandLineArgs();
            int flag = Array.IndexOf(args, "-canopyModelPort");
            if (flag < 0 || Application.isEditor) return;
            try
            {
                var rig = UnityEngine.Object.FindFirstObjectByType<CourtRig>();
                if (!Application.isBatchMode || Array.IndexOf(args, "-courtProbe") >= 0 ||
                    SceneManager.GetActiveScene().name != "CanopyCourt" || !rig ||
                    rig.StartNumber != 7 || rig.Signs != 2)
                    throw new InvalidOperationException("Expected S07, no pace marks, no scripted probe.");
                var body = rig.GetComponent<CharacterController>();
                if (!body.enabled || !body.detectCollisions)
                    throw new InvalidOperationException("Inactive collision body");
                var driver = new SlotDriver(rig);
                rig.eye.aspect = (float)CourtRig.Width / CourtRig.Height;
                Debug.Log($"CANOPY_MODEL start Unity={Application.unityVersion} GPU={SystemInfo.graphicsDeviceName} scene={SceneManager.GetActiveScene().path} S07 external={rig.external} controller={body.enabled} collisions={body.detectCollisions}");
                using (var client = new TcpClient(AddressFamily.InterNetwork))
                {
                    client.NoDelay = true;
                    client.ReceiveTimeout = client.SendTimeout = 120000;
                    client.Connect(IPAddress.Loopback, int.Parse(args[flag+1]));
                    using (var stream = client.GetStream())
                    using (var reader = new BinaryReader(stream))
                    using (var writer = new BinaryWriter(stream))
                    {
                        writer.Write(Hello);
                        writer.Write(System.Diagnostics.Process.GetCurrentProcess().Id);
                        writer.Write(rig.StartNumber); writer.Write(rig.Signs);
                        writer.Write(CourtRig.Width); writer.Write(CourtRig.Height);
                        writer.Write(rig.external); writer.Write(body.enabled && body.detectCollisions);
                        Pair(writer, rig.XZ);
                        writer.Write(rig.basis.eulerAngles.y);
                        writer.Write(Mathf.DeltaAngle(0, rig.eye.transform.localEulerAngles.x));
                        writer.Write(body.radius); writer.Write(body.height);
                        writer.Flush();
                        Pump(rig, driver, reader, writer);
                    }
                }
                Application.Quit(0);
            }
            catch (Exception error)
            {
                Debug.LogException(error);
                Application.Quit(2);
            }
        }

        static void Pair(BinaryWriter writer, Vector2 v)
        {
            writer.Write(v.x); writer.Write(v.y);
        }

        static void Pump(CourtRig rig, SlotDriver driver, BinaryReader r, BinaryWriter w)
        {
            int end = 0, pieces = 0, slots = 0, frames = 0, hits = 0;
            for (;;)
            {
                int op = r.ReadByte();
                if (op == 1)
                {
                    int time = r.ReadInt32();
                    var rec = driver.Advance(time, new Vector2(r.ReadSingle(), r.ReadSingle()));
                    pieces++;
                    if (rec.slotComplete) slots++;
                    if (rec.flags != CollisionFlags.None) hits++;
                    end = rec.endMs;
                    w.Write(end); Pair(w, rec.commandEcho); Pair(w, rec.actualXZ);
                    Pair(w, rec.actualDelta); w.Write((int)rec.flags); w.Write(rec.slotComplete);
                }
                else if (op == 2)
                {
                    int k = r.ReadInt32();
                    float yaw = r.ReadSingle();
                    var q = new Quaternion(r.ReadSingle(), r.ReadSingle(), r.ReadSingle(), r.ReadSingle());
                    var pose = driver.Sample(k, yaw, q);
                    var projection = rig.eye.projectionMatrix;
                    var pixels = rig.ReadRgb();
                    if (pixels.Length != CourtRig.Width * CourtRig.Height * 3)
                        throw new InvalidDataException("Invalid RGB24 length");
                    w.Write(k); w.Write(end);
                    w.Write(pose.position.x); w.Write(pose.position.y); w.Write(pose.position.z);
                    w.Write(pose.rotation.x); w.Write(pose.rotation.y);
                    w.Write(pose.rotation.z); w.Write(pose.rotation.w);
                    for (int row=0; row<4; ++row)
                        for (int col=0; col<4; ++col)
                            w.Write(projection[row,col]);
                    w.Write(pixels.Length); w.Write(pixels);
                    frames++;
                }
                else if (op == 3)
                {
                    if (end != (frames-1)*SlotDriver.FrameMs || end != slots*SlotDriver.SlotMs)
                        throw new InvalidDataException("Unfinished clocks");
                    w.Write(end); w.Write(pieces); w.Write(slots); w.Write(frames); w.Write(hits);
                    w.Flush();
                    Debug.Log($"CANOPY_MODEL seal ms={end} pieces={pieces} slots={slots} frames={frames} hitPieces={hits} external={rig.external} epoch={rig.Epoch}");
                    return;
                }
                else throw new InvalidDataException("Unknown opcode");
                w.Flush();
            }
        }
    }
}
