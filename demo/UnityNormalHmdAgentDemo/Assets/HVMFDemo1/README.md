# Additive HVMF collaborative demo

Open this existing Unity 6000.2.9f1 project, then choose **HVMF → Play Shared Demo**. The menu prepares the separate shared clips, opens only the added HvmfDemo1 scene and enters Play mode. **HVMF → Open Shared Demo Scene** prepares it without playing. Original Scenes, Scripts, Resources, Build Settings and Player Settings are unchanged. Keep this module in the same Assembly-CSharp as the existing internal runtime classes; do not add an asmdef without adapting that interface.

The default 60-second MCL8 clip is frozen-model pregenerated translation, played at 1x. All eight 60-second and eight 48-second members, including failures, remain selectable. This module does not run Python or train a model. The separate Engine provides inference. Formal scientific acceptance and this integration check are different claims.

Controls: **H** clean/details; **F** fixed/follow heading; **Space** pause; **C** overview. Details provide seek, clip/member selection and Translation Only / Combined / Rotation Only. Default Translation Only applies no legacy simulated head rotation. Rotation Only fixes Root at the clip's initial position and BaseHeading at world +Z; task status remains reference-clip status. Combined adds the existing simulated rotation stream. None is device tracking.

Hierarchy: `Root → TrackingOrigin → BaseHeading → ExtraHead → Camera`. Root maps `worldX=4+rawX`, `worldZ=-6+rawZ`, Y=0; one uncalibrated L maps to one scene unit. Eye height=1.65, vertical FOV=75. Clean/details have the same full camera viewport. Position uses unchanged adjacent native 10 Hz knots with linear interpolation, without path repair, speed multiplication or retiming.

BaseHeading uses only already-reached positions over the past 0.3 seconds. First 0.3 seconds holds +Z; it does not consume private initialization history. Algorithm `causal_zoh_v2_start_state_integrate_then_sample` and the original 60 Hz causal cache are unchanged: integrate the interval-start known state, then adopt endpoint input for the next interval. The frozen configuration uses SmoothDampAngle 0.35 s, maxSpeed 120 deg/s, hold threshold 0.05 L/s and resume threshold 0.075 L/s. These are engineering display settings, not human-motion thresholds. Held yaw freezes immediately and angular velocity is zero. Fixed mode keeps the independent follow candidate advancing; seek, pause and mode changes do not reset the private head RNG.

The existing NormalHmdAgentModel and runtime are referenced in-place. Its full 9D process remains internal; only rotation is applied, with no old root yaw, root translation or head local translation. The original head model includes real processed EyeNavGS seed windows and golden inputs, as disclosed in the repository's THIRD_PARTY_NOTICES. This contribution does not duplicate or change them. Locally produced head_native logs can include a real seed endpoint at index0; do not treat all such logs as privacy-screened upload artifacts.

Shared clips remove the real 20×2 initialization history. Early history-dependent metrics are null and have explicit availability flags: t0 increment/velocity are absent; acceleration is absent through t0.1; jerk and 0.3-second chord/path are absent through t0.2. UI displays **N/A**. JsonUtility's internal numeric placeholders are not observations; frame logs retain flags and missing signed velocity is JSON null. Generated positions and t≥0.1 increments remain unchanged. Raw 10 Hz jerk differs from rendered-frame derivatives.

Build from the repository root:

```powershell
./demo/hvmf/build_hvmf_demo.ps1
```

Pass `-UnityEditor`, `-OutputDirectory` and `-LogDirectory` to use other local paths. `-PrepareOnly` validates and copies `demo/hvmf/Trajectories/catalog.json`, its clips and `Config/heading_config.json` into the dedicated `Assets/StreamingAssets/HvmfDemo1` local build directory. Do not commit this duplicated data, Build, Library or Logs. The builder explicitly supplies only the added scene in BuildPlayerOptions and does not rewrite global settings. It validates the original head goldens and synthetic heading geometry before building.

Standalone arguments: `--heading movement_follow|fixed`, `--ui clean|diagnostic`, `--motion-mode translation|combined|rotation`, `--output <new-empty-directory>`, `--auto-quit`, optional `--clip <privacy-screened-json>`, `--capture-times 0,15,30,59.9,60`. Real-time 1x is default. `--audit-fixed60` uses an explicit audit sampling clock. `--auto-quit` is the tested endpoint exit path; prior manual WM_CLOSE shutdown timeout remains a known limitation. Use screen options such as `-screen-width 1280 -screen-height 720 -screen-fullscreen 0` without altering the project's settings.

Data and framework licenses remain those recorded by the repository; this addition does not establish a new project-wide open-source license.
