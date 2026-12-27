using System;
using System.Globalization;
using System.IO;
using UnityEngine;

namespace Canopy
{
    /// <summary>One collision owner, independent heading and local head rotation. No task logic.</summary>
    [RequireComponent(typeof(CharacterController))]
    public sealed partial class CourtRig : MonoBehaviour
    {
        public Transform basis;
        public Camera eye;
        public Transform[] starts;
        public Texture2D operatorCard;
        public GameObject normalSigns, reversedSigns;
        [Range(1, 11)] public int initialStart = 7;
        [Range(0, 2)] public int initialSigns = 2;
        public bool external;
        public int StartNumber { get; private set; }
        public int Signs { get; private set; }
        public int Epoch { get; private set; }
        public Vector2 XZ => new Vector2(transform.position.x, transform.position.z);
        public const int Width = 960, Height = 540;
        public const float EyeHeight = 1.65f, VerticalFov = 65f;

        CharacterController body;
        float yaw, pitch;
        bool showHelp, looking;
        StreamWriter log;
        string toast;
        float toastUntil;
        double t0;
        int segment;
        static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

        void Awake()
        {
            QualitySettings.antiAliasing = 4;
            Application.targetFrameRate = 90;
            int id = Arg("-courtStart", initialStart, 1, starts.Length);
            SelectSigns(Arg("-courtSigns", IsPace(id) ? 0 : initialSigns, 0, 2));
            ResetAt(id);
        }

        static bool IsPace(int id) => id == 8 || id == 9;

        static int Arg(string key, int fallback, int min, int max)
        {
            var args = Environment.GetCommandLineArgs();
            int i = Array.IndexOf(args, key);
            if (i >= 0 && i+1 < args.Length && int.TryParse(args[i+1], out int n) && n >= min && n <= max)
                return n;
            return fallback;
        }

        public void LoadStart(int number)
        {
            if (number < 1 || number > starts.Length) throw new ArgumentOutOfRangeException(nameof(number));
            SelectSigns(IsPace(number) ? 0 : 2);
            ResetAt(number);
        }

        public void SelectSigns(int mode)
        {
            if (mode < 0 || mode > 2) throw new ArgumentOutOfRangeException(nameof(mode));
            Signs = mode;
            normalSigns.SetActive(mode == 0);
            reversedSigns.SetActive(mode == 1);
        }

        public void ResetAt(int number)
        {
            if (number < 1 || number > starts.Length) throw new ArgumentOutOfRangeException(nameof(number));
            if (!body) body = GetComponent<CharacterController>();
            StartNumber = number;
            Transform start = starts[number - 1];
            body.enabled = false;
            transform.SetPositionAndRotation(start.position, Quaternion.identity);
            body.enabled = true;
            yaw = start.eulerAngles.y;
            pitch = Mathf.DeltaAngle(0, start.eulerAngles.x);
            SetView(yaw, Quaternion.Euler(pitch, 0, 0));
            Physics.SyncTransforms();
            Epoch++;
            segment++;
            if (log != null) WriteRow(Vector2.zero, Vector2.zero, 0, 0);
        }

        public void SetView(float yawDegrees, Quaternion localHead)
        {
            if (!(Mathf.Abs(yawDegrees) < 10000 && Mathf.Abs(Quaternion.Dot(localHead,localHead)-1) < .0001f))
                throw new ArgumentException("Expected finite yaw (degrees) and unit local head rotation.");
            basis.localRotation = Quaternion.Euler(0, yawDegrees, 0);
            eye.transform.localRotation = localHead;
        }

        // Command is a displacement, not a velocity. Return flags and read back XZ after each call.
        public CollisionFlags MoveWorld(Vector2 delta)
        {
            if (!(delta.sqrMagnitude <= 1f)) throw new ArgumentOutOfRangeException(nameof(delta));
            if (!body) body = GetComponent<CharacterController>();
            int count = Mathf.Max(1, Mathf.CeilToInt(delta.magnitude / .15f));
            Vector3 step = new Vector3(delta.x, 0, delta.y) / count;
            CollisionFlags hits = 0;
            for (int i=0; i<count; i++) hits |= body.Move(step);
            return hits;
        }

        // Return a new RGB24 image (Unity bottom row first), free of GUI and labels from the operator.
        public byte[] ReadRgb()
        {
            var old = RenderTexture.active;
            var previous = eye.targetTexture;
            var rt = RenderTexture.GetTemporary(Width, Height, 24, RenderTextureFormat.ARGB32,
                                               RenderTextureReadWrite.Linear, 4);
            var pixels = new Texture2D(Width, Height, TextureFormat.RGB24, false, true);
            try
            {
                eye.targetTexture = rt;
                eye.Render();
                RenderTexture.active = rt;
                pixels.ReadPixels(new Rect(0,0,Width,Height),0,0,false);
                return pixels.GetRawTextureData();
            }
            finally
            {
                eye.targetTexture = previous;
                RenderTexture.active = old;
                RenderTexture.ReleaseTemporary(rt);
                if (Application.isPlaying) Destroy(pixels); else DestroyImmediate(pixels);
            }
        }

        public void SavePng(string path)
        {
            var image = new Texture2D(Width,Height,TextureFormat.RGB24,false,true);
            try
            {
                image.LoadRawTextureData(ReadRgb());
                File.WriteAllBytes(path, image.EncodeToPNG());
            }
            finally { if (Application.isPlaying) Destroy(image); else DestroyImmediate(image); }
        }

        static string Output(string extension)
        {
            string dir = Path.Combine(Application.persistentDataPath, "Manual");
            Directory.CreateDirectory(dir);
            return Path.Combine(dir, DateTime.Now.ToString("yyyyMMdd-HHmmss-ffff", Inv) + extension);
        }

        void Toast(string message)
        {
            toast = message;
            toastUntil = Time.unscaledTime + 2.4f;
            Debug.Log(message);
        }

        void ToggleLog()
        {
            if (log != null) { CloseLog(); Toast("Trace saved"); return; }
            string path = Output(".csv");
            BeginTrace(path);
            Toast("Recording   " + path);
        }

        void BeginTrace(string path)
        {
            log = new StreamWriter(new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read));
            log.WriteLine("frame,elapsed_s,segment,start,sign_mode,dt_s,request_dx,request_dz,actual_dx,actual_dz,x,z,basis_yaw_deg,world_qx,world_qy,world_qz,world_qw,flags");
            t0 = Time.realtimeSinceStartupAsDouble;
            WriteRow(Vector2.zero, Vector2.zero, 0, 0);
        }

        void WriteRow(Vector2 command, Vector2 moved, CollisionFlags hits, float dt)
        {
            Quaternion q = eye.transform.rotation;
            log.WriteLine(string.Format(Inv, "{0},{1:F6},{2},{3},{4},{5:R},{6:R},{7:R},{8:R},{9:R},{10:R},{11:R},{12:R},{13:R},{14:R},{15:R},{16:R},{17}",
                Time.frameCount, Time.realtimeSinceStartupAsDouble-t0, segment, StartNumber, Signs, dt,
                command.x,command.y,moved.x,moved.y,XZ.x,XZ.y,basis.eulerAngles.y,q.x,q.y,q.z,q.w,(int)hits));
            if (Time.frameCount % 60 == 0) log.Flush();
        }

        void CloseLog() { log?.Dispose(); log = null; }
        void Unlock()
        {
            if (!looking) return;
            Cursor.lockState = CursorLockMode.None;
            Cursor.visible = true;
            looking = false;
        }
        void OnDisable() { Unlock(); CloseLog(); }
        void OnApplicationFocus(bool focused) { if (!focused) Unlock(); }

        static float Axis(KeyCode pos, KeyCode neg) =>
            (Input.GetKey(pos)?1:0) - (Input.GetKey(neg)?1:0);

        void Update()
        {
            if (external) { Unlock(); CloseLog(); return; }
            if (Input.GetKeyDown(KeyCode.Tab)) showHelp = !showHelp;
            if (Input.GetKeyDown(KeyCode.Escape))
            {
                Unlock();
                if (showHelp) showHelp=false; else if (!Application.isEditor) Application.Quit();
                return;
            }
            if (Input.GetKeyDown(KeyCode.L)) ToggleLog();
            if (Input.GetKeyDown(KeyCode.P)) { string path=Output(".png"); SavePng(path); Toast("PNG   " + path); }
            int reset = 0;
            for (int i=1; i<=10; ++i)
                if (Input.GetKeyDown((KeyCode)((int)KeyCode.Alpha0 + i%10))) reset=i;
            if (Input.GetKeyDown(KeyCode.F2)) reset=11;
            if (reset != 0) { LoadStart(reset); showHelp=false; return; }
            if (Input.GetKeyDown(KeyCode.R)) reset=StartNumber;
            if (Input.GetKeyDown(KeyCode.V))
            {
                SelectSigns((Signs+1)%3);
                reset=StartNumber;
            }
            if (reset != 0) { ResetAt(reset); showHelp=false; return; }

            if (Input.GetMouseButtonDown(1))
            {
                looking = true;
                Cursor.lockState = CursorLockMode.Locked;
                Cursor.visible = false;
            }
            if (!Input.GetMouseButton(1)) Unlock();
            float dt = Mathf.Min(Time.unscaledDeltaTime, .08f);
            yaw += Axis(KeyCode.RightArrow,KeyCode.LeftArrow)*85f*dt;
            pitch += Axis(KeyCode.DownArrow,KeyCode.UpArrow)*65f*dt;
            if (looking) { yaw += 2.05f*Input.GetAxisRaw("Mouse X"); pitch -= 2.05f*Input.GetAxisRaw("Mouse Y"); }
            yaw = Mathf.Repeat(yaw,360);
            pitch = Mathf.Clamp(pitch,-83,83);
            SetView(yaw, Quaternion.Euler(pitch,0,0));
            Vector3 wish = new Vector3(Axis(KeyCode.D,KeyCode.A),0,Axis(KeyCode.W,KeyCode.S));
            float speed = Input.GetKey(KeyCode.LeftControl) ? .55f : Input.GetKey(KeyCode.LeftShift) ? 2.65f : 1.45f;
            Vector3 delta = basis.rotation * wish.normalized * (speed*dt);
            var request = new Vector2(delta.x, delta.z);
            Vector2 before = XZ;
            CollisionFlags hits = MoveWorld(request);
            if (log != null) WriteRow(request, XZ-before, hits, dt);
        }

        void OnGUI()
        {
            if (external) return;
            if (showHelp && operatorCard)
            {
                float s=Mathf.Min(.6f,(Screen.height-32)/1024f,(Screen.width-32)/960f);
                Rect RectAt(float x,float y,float w,float h) => new Rect(16+x*s,16+y*s,w*s,h*s);
                GUI.DrawTexture(RectAt(0,0,960,1024),operatorCard);
                Event ev=Event.current;
                for(int i=0;i<12;i++)
                {
                    Rect button=RectAt(42+446*(i%2),230+79*(i/2),430,66);
                    if (!button.Contains(ev.mousePosition)) continue;
                    GUI.color=new Color(1,.91f,.62f,.15f);
                    GUI.DrawTexture(button, Texture2D.whiteTexture);
                    GUI.color=Color.white;
                    if (ev.type==EventType.MouseDown && ev.button==0)
                    {
                        if(i==11) ResetAt(StartNumber); else LoadStart(i+1);
                        showHelp=false;
                        ev.Use();
                    }
                }
                var status=new GUIStyle(GUI.skin.label){fontSize=Mathf.RoundToInt(24*s)};
                string pair=Signs==0?"A":Signs==1?"B":"OFF";
                GUI.Label(RectAt(43,942,892,68),$"S{StartNumber:00}     V  {pair}     REC  {(log==null?"OFF":"ON")}      XZ  {XZ:F2}      YAW  {yaw:F0}",status);
            }
            if (Time.unscaledTime < toastUntil)
                GUI.Box(new Rect(12,Screen.height-40,Screen.width-24,26), toast);
        }
    }
}
