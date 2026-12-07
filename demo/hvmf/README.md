# HVMF controlled translation: start here

This is the HVMF module's entrypoint on the independent `codex/hvmf-motion-engine-handoff` branch. The partner's root README and existing documents are unchanged. See [handoff scope](../../docs/hvmf/HANDOFF_STATUS.md) and [context for coding agents](../../docs/hvmf/AGENTS.md).

This contribution adds a callable frozen human-motion generator and a Unity presentation demo to the existing project. The generator samples motion under absolute horizontal position targets and terminal-speed bands, preserving actual state and randomness across tasks. Unity currently plays genuine model-pregenerated clips; it is not hard-real-time neural inference.

**Engineering handoff, not full scientific acceptance.** The selected MCL8 study passed 22/24 frozen gates. Strict return success was 89.12%, below the 90% gate; excessive-jerk burden decreased 97.6% against MCL7 on the same strict cohort. Human perception and cybersickness validity remain untested. The ordinary plan route reuses the MCL7 numerical law; the event interface provides the separate MCL8 transition mechanism.

## Watch the demonstration

Open [Viewer/index.html](Viewer/index.html) directly for the offline control/trajectory viewer. No server or Python is needed. All eight 60-second natural-walking members and all eight earlier 48-second cardinal-control members are included, including the earlier near-stop failures. This is a representative subset, not the whole historical archive.

For Unity 6000.2.9f1, open `demo/UnityNormalHmdAgentDemo` with Unity Hub and choose **HVMF → Play Shared Demo**. This uses only the added scene and references the existing head-motion assets. Alternatively, from the repository root:

```powershell
./demo/hvmf/build_hvmf_demo.ps1
```

The script prints a new Player path. Launch it with `--auto-quit` to finish after the 60-second default clip. The optional local Windows playback ZIP already contains one verified build; it is not part of the Git contribution.

Default: **Translation Only + movement-following BaseHeading**, with a clean first-person view. **H** shows/hides controls; **F** switches fixed/follow heading; **C** shows the overview; **Space** pauses. The detail panel exposes members, tasks, timeline, targets, actual position/speed, failures and Translation/Combined/Rotation modes. Fixed and follow heading use exactly the same translation. Rotation Only holds Root and BaseHeading fixed; Combined uses the original simulated head rotation, not real-device tracking.

The default member travels 40.787 source L in 60 seconds, mean 0.680 L/s, with gradual turns and predeclared speed-band changes. Native time is 1x, scale is one scene unit per source L, eye height 1.65 and FOV 75. Source metadata nominally describes metres, but per-record physical calibration remains unverified. No speed-up, path enlargement or motion repair was used. Terminal speed control is not arbitrary speed-curve tracking.

The original real human initialization is excluded from shared replay clips. Corresponding unavailable early derivatives are displayed as **N/A**, not fabricated zeros. The original generated positions, increments from t=0.1 onward, all tasks and outcomes remain unchanged.

## Generate new motion locally

Use a separate environment from the older project-wide requirements. Tested: Windows, Python 3.11.5, PyTorch 2.7.0+cu118 and NVIDIA RTX 4080 Laptop GPU. CUDA is required by this verified interface. CPU, Linux and cross-GPU bitwise identity are not claimed.

```powershell
py -3.11 -m venv .venv-hvmf
./.venv-hvmf/Scripts/python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu118
./.venv-hvmf/Scripts/python.exe -m pip install -r scripts/hvmf_motion_engine/requirements-inference.txt
./.venv-hvmf/Scripts/python.exe -E -s -B scripts/hvmf_motion_engine/run_plan.py --plan demo/hvmf/plans/synthetic12.json --output demo/hvmf/Generated/my_first_plan
```

Use a new output directory for each run. This calls the actual frozen model and retains eight members, raw arrays, request/state logs, failure status, hashes and clips. It does not replay the supplied 60-second sequence. The 12-second example uses explicitly artificial initial history and five predeclared straight requests; it is a small installation check, not a replacement for the historical demo or a new scientific study.

Edit a copy of `synthetic12.json` to author supported plans. Read the [input contract](../../docs/hvmf/INTEGRATION_GUIDE.md) before doing so: 10 Hz increments, 20-step history, 6-step blocks, 0.6–2.4 second requests, fixed fold-bound radii, absolute XZ goals, original deadlines and terminal bands. Keep state and RNG across requests. `planId` also affects the random namespace. The ordinary public API has no disk-resume method and no automatic retry or deadline extension.

Generated `clips/*.json` can be loaded with the Player's `--clip` argument. The built-in offline viewer covers the reviewed replay catalog; `Viewer/prepare_viewer.py` can rebuild it from a compatible catalog in a separate copy. A new generation is not automatically added to the reviewed release catalog or scientific evidence.

## Reading order

1. [Research overview](../../docs/hvmf/RESEARCH_OVERVIEW.md): why the methods exist, actual results and negative findings.
2. [Architecture](../../docs/hvmf/ARCHITECTURE.md): learned probabilities, mathematical conditioning and execution.
3. [Integration guide](../../docs/hvmf/INTEGRATION_GUIDE.md): exact state, request, coordinate, timing and failure contracts.
4. [Sharing and provenance](../../docs/hvmf/SHARING_AND_PROVENANCE.md), [verification](../../docs/hvmf/evidence/packaging_verification.json), and [future work](../../docs/hvmf/NEXT_STEPS.md).

No model was retrained or promoted for this handoff. Future LLM planning, coordinated active head observation, online Unity inference and cybersickness integration remain separate proposals.
