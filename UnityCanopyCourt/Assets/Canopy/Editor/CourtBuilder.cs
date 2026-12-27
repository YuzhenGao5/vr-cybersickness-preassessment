using System;
using System.IO;
using UnityEngine;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;

namespace Canopy.Editor
{
    public static partial class CourtBuilder
    {
        public const string Root = "Assets/Canopy/", ScenePath = Root + "CanopyCourt.unity";
        public static void CheckEnvironment()
        {
            if (Application.unityVersion!="6000.2.9f1" || !File.Exists(Root+"Runtime/CourtRig.cs") ||
                !File.Exists(Root+"Editor/CourtBuilder.cs") || !Application.isBatchMode)
                throw new InvalidOperationException("Run from the isolated Canopy Court project in batch mode.");
            Debug.Log("CANOPY unity="+Application.unityVersion+" device="+SystemInfo.graphicsDeviceName);
        }

        public static void BuildWindows()
        {
            CheckEnvironment();
            string output = Environment.GetEnvironmentVariable("CANOPY_WINDOWS");
            if (string.IsNullOrWhiteSpace(output)) throw new ArgumentException("Set CANOPY_WINDOWS to a new directory.");
            output = Path.GetFullPath(output);
            if (Directory.Exists(output)) throw new IOException("Build requires a fresh destination.");
            Directory.CreateDirectory(output);
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
                scenes = new[] {ScenePath}, locationPathName = Path.Combine(output,"CanopyCourt.exe"),
                target = BuildTarget.StandaloneWindows64, options = BuildOptions.None
            }).summary;
            Debug.Log($"CANOPY build {report.result}, {report.totalWarnings} warnings, {report.totalErrors} errors, {report.totalSize} bytes.");
            if (report.result != BuildResult.Succeeded) throw new Exception("Build failed.");
        }
    }
}
