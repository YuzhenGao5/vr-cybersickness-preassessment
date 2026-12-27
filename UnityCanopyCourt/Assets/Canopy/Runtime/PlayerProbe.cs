using System;
using System.IO;
using UnityEngine;

namespace Canopy
{
    public sealed partial class CourtRig
    {
        // Explicit offline build smoke test only. A normal play session writes nothing on startup.
        void Start()
        {
            if (Application.isEditor || !Application.isBatchMode) return;
            var args=Environment.GetCommandLineArgs();
            int i=Array.IndexOf(args,"-courtProbe");
            if(i<0) return;
            external=true;
            try
            {
                string path=Path.GetFullPath(args[i+1]);
                if(Directory.Exists(path)) throw new IOException("Choose a new output directory.");
                Directory.CreateDirectory(path);
                if (!operatorCard || eye == null || !body.enabled || !body.detectCollisions)
                    throw new InvalidOperationException("Missing scene component.");
                Debug.Log($"CANOPY player {Application.unityVersion} {SystemInfo.graphicsDeviceName} start {StartNumber} signs {Signs}");
                SavePng(Path.Combine(path,"launch.png"));
                for(int n=1;n<=starts.Length;n++)
                {
                    LoadStart(n);
                    SavePng(Path.Combine(path,$"S{n:00}.png"));
                }
                LoadStart(7);
                BeginTrace(Path.Combine(path,"fixture.csv"));
                var driver=new SlotDriver(this);
                driver.Sample(0,basis.eulerAngles.y,eye.transform.localRotation);
                var command=new Vector2(.02f,0);
                var a=driver.Advance(20,command);
                WriteRow(command,a.actualDelta,a.flags,.020f);
                var b=driver.Advance(27,command);
                driver.Sample(1,90,Quaternion.Euler(0,15,0));
                WriteRow(command*(7f/20),b.actualDelta,b.flags,.007f);
                if (Mathf.Abs(b.actualXZ.x-.027f)>.0001f ||
                    Quaternion.Angle(eye.transform.rotation,Quaternion.Euler(0,105,0))>.04f)
                    throw new InvalidOperationException("Bad movement readback.");
                LoadStart(2);
                CollisionFlags flags=0;
                for (int step=0;step<40;step++)
                {
                    var before=XZ;
                    var hit=MoveWorld(Vector2.down*.05f);
                    WriteRow(Vector2.down*.05f,XZ-before,hit,.020f);
                    flags|=hit;
                }
                if((flags&CollisionFlags.Sides)==0 || XZ.y < -12.04f || XZ.y > -11.90f)
                    throw new InvalidOperationException("Expected a solid wall.");
                Debug.Log($"CANOPY probe OK, 27 ms x={b.actualXZ.x:R}, wall z={XZ.y:R}, flags={flags}");
                Application.Quit(0);
            }
            catch(Exception e)
            {
                Debug.LogException(e);
                Application.Quit(3);
            }
            finally { CloseLog(); }
        }
    }
}
