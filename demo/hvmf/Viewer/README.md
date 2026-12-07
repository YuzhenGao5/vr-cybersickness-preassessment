# Offline shared trajectory viewer

Open `index.html` directly. It uses local scripts only: no server, network, model execution, telemetry or uploads. `prepare_viewer.py` regenerates local JS wrappers from the separate privacy-screened `../Trajectories` JSON files; it does not generate motion or modify those files.

All 16 supplied MCL8 clips are retained: eight full 60-second walking members and eight 48-second cardinal-control members, including failures. The default member was selected before generation. This shared subset has no MCL7 clip; comparison remains unavailable unless a genuine compatible model pair is present. Fixed/follow/extra-head execution comparisons use actual imported Unity logs for the same shared clip SHA256.

Real initialization history is omitted. t0 increment/velocity, acceleration through t0.1, and jerk/0.3-second chord/path through t0.2 are null with explicit availability flags. **N/A and gaps mean unavailable, not zero motion**. All generated positions, t≥0.1 increments and final task outcomes are retained. Terminal speed acceptance concerns the last three overlapping 0.3-second chord windows and the frozen path cap, not every instantaneous sample.

Select `run_metadata.json` and `frames.jsonl` from one actual run together. The viewer checks shared clip ID/hash, configuration hash, modes and coordinate mapping before adding actual frames. The second import accepts another run of that same clip. Metadata matching is not an authenticity certificate. No Unity curves appear without supplied logs. Missing native metrics do not prevent deriving explicitly separate rendered-frame diagnostics from actual imported positions. Local raw head-seed logs are not part of this shared viewer.

The base heading adapter is a presentation rule, not a learned gaze model: only the last reached position and the position 0.3 seconds earlier are used; first 0.3 seconds holds +Z. At each deterministic 1/60-second step it integrates the target known at the interval start, then adopts the endpoint input. Hold <=0.05 L/s freezes yaw; resume >=0.075 L/s; SmoothDampAngle uses 0.35 s and 120 degrees/s. Fixed mode leaves the causal follow candidate running. Rotation Only applies fixed +Z while its reference motion candidate continues privately. Camera quaternion is BaseHeading × ExtraHead, with the existing legacy model supplying optional simulated ExtraHead only. No path is rotated or retimed. These settings do not establish human head behavior, comfort or cybersickness safety.

Scale stays one scene unit per source L, eye height1.65 and FOV75. Physical source calibration is not newly established. The software presentation and sharing checks do not change prior scientific acceptance outcomes.

`checks/privacy_signals.json` records executable null handling checks. Browser visual verification is recorded separately after actual inspection. Existing repository notices continue to govern reused material; no new blanket license is implied.
