using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using V=UnityEngine.Vector3;

namespace Canopy.Editor
{
    public static partial class CourtBuilder
    {
        static CourtRig CreateRig(Transform parent)
        {
            var loc=Fabric.Child(parent,"Repeatable starts");
            Transform Mark(string name,float x,float z,float yaw,float pitch=0)
            {
                var t=Fabric.Child(loc.transform,name,new V(x,0,z)).transform;
                t.rotation=Quaternion.Euler(pitch,yaw,0);
                return t;
            }
            var root=Fabric.Child(parent,"Visitor");
            var cc=root.AddComponent<CharacterController>();
            cc.radius=.5f; cc.height=1.80f; cc.center=new V(0,.915f,0);
            cc.minMoveDistance=0; cc.skinWidth=.012f; cc.stepOffset=.01f; cc.slopeLimit=35;
            var rig=root.AddComponent<CourtRig>();
            rig.operatorCard=Fabric.Import(Root+"Art/Operator.png",false);
            rig.basis=Fabric.Child(root.transform,"Heading").transform;
            var camera=Fabric.Child(rig.basis,"Eye",V.up*CourtRig.EyeHeight);
            camera.tag="MainCamera";
            rig.eye=camera.AddComponent<Camera>();
            rig.eye.fieldOfView=CourtRig.VerticalFov;
            rig.eye.nearClipPlane=.06f; rig.eye.farClipPlane=170;
            rig.eye.allowHDR=false; rig.eye.allowMSAA=true;
            rig.eye.clearFlags=CameraClearFlags.SolidColor;
            rig.eye.backgroundColor=new Color(.75f,.894f,.95f);
            rig.eye.useOcclusionCulling=false;
            rig.starts=new[] {
                Mark("01 Crossing",0,-6.66f,0),
                Mark("02 South wall",0,-10.57f,180),
                Mark("03 Alcove",-4.29f,-11.2f,-90),
                Mark("04 East threshold",-1.70f,3.91f,89),
                Mark("05 Exhibition panel",-1.23f,.71f,58),
                Mark("06 West threshold",-1.70f,3.91f,-88,-10),
                Mark("07 Courtyard",0,.12f,0,-4),
                Mark("08 West walk",-8.10f,-6.79f,0,17),
                Mark("09 East walk",8.10f,-6.79f,0,17),
                Mark("10 Ridges",-8.87f,4,90),
                Mark("11 Tides",8.87f,4,-90)
            };
            return rig;
        }

        // Explicit batch authoring only. Never replace an existing scene by opening the project.
        public static void Assemble()
        {
            CheckEnvironment();
            if (File.Exists(ScenePath) && Array.IndexOf(Environment.GetCommandLineArgs(),"-recreateCanopy")<0)
                throw new IOException("Scene exists. To regenerate in this isolated project, pass -recreateCanopy.");
            var scene=EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
            RenderSettings.skybox=null;
            var root=new GameObject("Canopy Court");
            var rig=CreateRig(root.transform);
            var visuals=Fabric.Child(root.transform,"Architecture");
            var shader=AssetDatabase.LoadAssetAtPath<Shader>(Root+"Materials/Court.shader");
            if (!shader || !shader.isSupported || ShaderUtil.ShaderHasError(shader))
                throw new InvalidOperationException("Court shader not supported.");
            var mat=Fabric.Store(new Material(shader){name="Court"},Root+"Materials/Court.mat");
            mat.SetTexture("_Prints",Fabric.Import(Root+"Art/Prints.png",false));
            new Fabric(mat,visuals.transform).Make(rig);
            rig.SelectSigns(rig.initialSigns);
            rig.ResetAt(rig.initialStart);
            EditorUtility.SetDirty(rig);
            AssetDatabase.SaveAssets();
            if(!EditorSceneManager.SaveScene(scene,ScenePath)) throw new IOException("Save failed.");
            EditorBuildSettings.scenes=new[] { new EditorBuildSettingsScene(ScenePath,true) };
            AssetDatabase.SaveAssets();
            Debug.Log("CANOPY assembly saved "+ScenePath);
            // Capture from a separate process after re-importing the saved mesh buffers.
        }

        public static CourtRig Load()
        {
            CheckEnvironment();
            var scene=EditorSceneManager.OpenScene(ScenePath,OpenSceneMode.Single);
            var rig=scene.GetRootGameObjects()[0].GetComponentInChildren<CourtRig>();
            if (!rig || !rig.eye || rig.starts.Length!=11) throw new InvalidOperationException("Bad rig.");
            return rig;
        }
        public static void Capture()
        {
            var rig=Load();
            Directory.CreateDirectory("Checks/Views");
            for(int i=1;i<=rig.starts.Length;i++)
            {
                rig.ResetAt(i); rig.SelectSigns(i==8||i==9?0:2);
                rig.SavePng($"Checks/Views/S{i:00}.png");
            }
            rig.ResetAt(1);
            rig.SetView(-90, Quaternion.identity); rig.SavePng("Checks/Views/West.png");
            rig.SetView(90, Quaternion.identity); rig.SavePng("Checks/Views/East.png");
            rig.LoadStart(7);
            rig.SetView(35,Quaternion.identity); rig.SavePng("Checks/Views/Court.png");
            rig.SetView(180,Quaternion.Euler(-14,0,0)); rig.SavePng("Checks/Views/Return.png");
            rig.LoadStart(2);
            rig.SetView(90,Quaternion.identity); rig.SavePng("Checks/Views/T_left.png");
            rig.SetView(270,Quaternion.identity); rig.SavePng("Checks/Views/T_right.png");
            rig.LoadStart(3);
            rig.SetView(90,Quaternion.identity); rig.SavePng("Checks/Views/S03_out.png");
            rig.LoadStart(5);
            for(int k=0;k<32;k++) rig.MoveWorld(Vector2.up*.1f);
            rig.SetView(90,Quaternion.identity);rig.SavePng("Checks/Views/S05_clear.png");
            rig.LoadStart(8);
            rig.SelectSigns(1); rig.SavePng("Checks/Views/S08_swap.png");
            rig.SelectSigns(2); rig.SavePng("Checks/Views/S08_plain.png");
            for(int s=-1;s<=1;s+=2) {
                rig.LoadStart(s<0?10:11);rig.SetView(0,Quaternion.identity);
                rig.SavePng("Checks/Views/Gallery"+(s<0?"1":"2")+".png");
            }
            Debug.Log("CANOPY captured all starts");
        }
    }
}
