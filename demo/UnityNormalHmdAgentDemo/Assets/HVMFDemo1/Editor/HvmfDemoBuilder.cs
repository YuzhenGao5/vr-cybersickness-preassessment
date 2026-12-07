using System;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using HvmfDemo1;
using NormalHmdAgentDemo;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace HvmfDemo1Editor
{
    // Additive integration: no original scene, script, resource or PlayerSettings edits.
    public static class HvmfDemoBuilder
    {
        private const string ScenePath="Assets/HVMFDemo1/HvmfDemo1.unity";
        [Serializable] private sealed class Status
        {
            public string status,unityVersion,executable,scene,startedUtc,finishedUtc,headModelSha256;
            public double buildSeconds; public ulong totalBytes; public int warningCount,errorCount;
            public float headGoldenError,headCombinedGoldenError;
            public bool originalBuildSettingsUnchanged=true,originalPlayerSettingsUnchanged=true;
        }
        private static string SourceRoot {get{return Path.GetFullPath(Path.Combine(Application.dataPath,"..","..","hvmf"));}}
        [MenuItem("HVMF/Prepare Shared Demo Data")]
        public static void PrepareData()
        {
            string source=Path.Combine(SourceRoot,"Trajectories"),target=Path.Combine(Application.streamingAssetsPath,"HvmfDemo1");
            string catalogPath=Path.Combine(source,"catalog.json");
            if(!File.Exists(catalogPath))throw new FileNotFoundException("Shared demo/hvmf/Trajectories/catalog.json is missing.");
            var catalog=JsonUtility.FromJson<ClipCatalog>(File.ReadAllText(catalogPath));
            if(catalog==null||catalog.clips==null||catalog.clips.Length==0)throw new InvalidDataException("Empty shared catalog.");
            Directory.CreateDirectory(Path.Combine(target,"clips"));
            foreach(var clip in catalog.clips)
            {
                if(!Regex.IsMatch(clip.path??"",@"^clips/[A-Za-z0-9_.-]+\.json$"))throw new InvalidDataException("Unsafe clip relative path.");
                string from=Path.Combine(source,clip.path);byte[] bytes=File.ReadAllBytes(from);
                string text=System.Text.Encoding.UTF8.GetString(bytes);
                if(Regex.IsMatch(text,"\"(?:initialHistory|historyRaw)\"\\s*:"))throw new InvalidDataException("Shared playback clips must omit real initialization history.");
                if(!text.Contains("\"velocityAvailable\""))throw new InvalidDataException("Explicit derivative availability is required.");
                File.WriteAllBytes(Path.Combine(target,clip.path),bytes);
            }
            File.Copy(catalogPath,Path.Combine(target,"catalog.json"),true);
            File.Copy(Path.Combine(SourceRoot,"Config","heading_config.json"),Path.Combine(target,"heading_config.json"),true);
            AssetDatabase.Refresh();
            Debug.Log("HVMF shared playback data prepared. StreamingAssets/HvmfDemo1 is a local build copy, not a second committed dataset.");
        }
        [MenuItem("HVMF/Open Shared Demo Scene")]
        public static void OpenDemoScene()
        {
            if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;
            PrepareData();EditorSceneManager.OpenScene(ScenePath);
        }
        [MenuItem("HVMF/Play Shared Demo")]
        public static void PlayDemo()
        {
            if(EditorApplication.isPlaying)return;
            if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;
            PrepareData();EditorSceneManager.OpenScene(ScenePath);EditorApplication.isPlaying=true;
        }
        public static void BuildWindows()
        {
            string build=Environment.GetEnvironmentVariable("HVMF_BUILD_OUTPUT"),statusPath=Environment.GetEnvironmentVariable("HVMF_BUILD_STATUS");
            if(string.IsNullOrWhiteSpace(build)||string.IsNullOrWhiteSpace(statusPath))throw new InvalidOperationException("Set HVMF_BUILD_OUTPUT and HVMF_BUILD_STATUS, or use demo/hvmf/build_hvmf_demo.ps1.");
            build=Path.GetFullPath(build);statusPath=Path.GetFullPath(statusPath);
            if(File.Exists(statusPath))throw new IOException("Choose a new build status path.");
            if(Directory.Exists(build)&&Directory.EnumerateFileSystemEntries(build).Any())throw new IOException("Build output must be a new or empty directory.");
            string assets=Path.GetFullPath(Application.dataPath)+Path.DirectorySeparatorChar;
            if((build+Path.DirectorySeparatorChar).StartsWith(assets,StringComparison.OrdinalIgnoreCase))throw new IOException("Build output cannot be inside Assets.");
            string start=DateTime.UtcNow.ToString("O");PrepareData();var head=NormalHmdLstmRuntime.LoadVerified();
            Directory.CreateDirectory(Path.GetDirectoryName(statusPath));
            HeadingGeometryChecks.Run(Path.Combine(Path.GetDirectoryName(statusPath),Path.GetFileNameWithoutExtension(statusPath)+"_geometry.json"));
            if(AssetDatabase.LoadAssetAtPath<Material>("Assets/HVMFDemo1/Resources/HvmfSurfaceMaterial.mat")==null)throw new InvalidOperationException("Added HVMF material is missing.");
            // BuildPlayerOptions supplies only this added scene; no global Build or Player Settings writes.
            Directory.CreateDirectory(build);string exe=Path.Combine(build,"HVMF_Collaborative_Demo.exe");
            var report=BuildPipeline.BuildPlayer(new BuildPlayerOptions{scenes=new[]{ScenePath},locationPathName=exe,target=BuildTarget.StandaloneWindows64,options=BuildOptions.None});
            var s=report.summary;var result=new Status{status=s.result==BuildResult.Succeeded?"PASS":"FAILED",unityVersion=Application.unityVersion,
                executable=Path.GetFileName(exe),scene=ScenePath,startedUtc=start,finishedUtc=DateTime.UtcNow.ToString("O"),buildSeconds=s.totalTime.TotalSeconds,totalBytes=s.totalSize,
                warningCount=s.totalWarnings,errorCount=s.totalErrors,headModelSha256=head.ExportSha256,headGoldenError=head.GoldenMaxAbsError,headCombinedGoldenError=head.CombinedStochasticGoldenMaxAbsError};
            File.WriteAllText(statusPath,JsonUtility.ToJson(result,true));
            if(s.result!=BuildResult.Succeeded)throw new InvalidOperationException("HVMF collaborative build failed.");
        }
    }
}
