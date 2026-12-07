# Integrating the frozen HVMF executor

The public integration boundary is a persistent eight-member session receiving coarse absolute XZ targets and terminal-speed bands. The current implementation requires local CUDA PyTorch. Unity can display exported clips without running PyTorch; that playback route and an online model service are different integrations.

This guide documents the inspected API and the completed local packaging check. On the tested Windows/CUDA environment, the exported 12-second MCL8 fixture generated all 960 member-ticks and matched the original frozen engine's raw increments byte-for-byte. The synthetic event fixture independently completed 672 member-ticks. Both packaged calls ran with access to the private research workspace denied and no private-file read attempts. See [packaging verification](evidence/packaging_verification.json). Other machines remain subject to their own environment checks. Paths assume `scripts/hvmf_motion_engine/`, `models/hvmf/` and `demo/hvmf/`; no original workstation path is required.

## Input contract

| Field | Contract |
| --- | --- |
| `schemaVersion` | `hvmf-demo1-plan-1` |
| `fold` | `0` in this compact asset package |
| `trainingSeed` | `2901` or `2902`: selects learned weights; not sampling randomness |
| `noiseSeed` | Integer in the deterministic random-stream namespace |
| `members` | Exactly `8`; retain every member, including failures |
| `initialHistory` | Finite `20 x 2` XZ increments, oldest to newest, each spanning `0.1 s` |
| `initialPosition` | Finite absolute `[x,z]` world position in `L` |
| `sourceScale` | `0.04152921097194805`, fixed model displacement normalization |
| `localRadius` / `macroRadius` | Fixed `0.023660651185427786` / `0.0724774988094423 L`; not user-tunable acceptance margins |
| `totalTicks` | Positive multiple of 6, at most 1200 in this wrapper |
| `requests` | Increasing visibility times; one request at any six-tick boundary |

Each request has a unique descriptive `requestId`, integer `taskIndex` and `revision`, `visibleTick`, the original `deadlineTick`, finite absolute `target=[x,z]`, `0 <= speedLow < speedHigh`, `positionActive=true`, and `replacement`. Its remaining duration is `6`, `12`, `18` or `24` ticks: `0.6` to `2.4 s`. Six ticks are the native execution block, not a reason to reset history. A new task begins exactly at the preceding deadline and increments `taskIndex`; a replacement keeps that task index and deadline, increments the revision, and becomes visible only at its stated boundary.

The speed interval means **all three terminal 0.3-second chord windows**, together with the fixed reference path-speed allowance. It does not require every instantaneous sample or the whole task average to fall in that band. The endpoint criterion uses the original deadline and macro radius. The API supports joint position/speed requests; speed-only, arbitrary waiting durations, gaze-relative targets, obstacle avoidance and per-tick commands are not established public contracts.

`description`, `phaseLabel`, `plannedDirectionX/Z` and `hasPlannedDirection` are display metadata. They must come from the plan rather than be inferred from a successful output. They do not change the numerical law. The specialized visual-plan exporters preserve these fields; the legacy generic clip exporter contained old cycle labels, so a new general exporter must explicitly preserve the actual plan semantics.

## A legal synthetic plan and session call

This example constructs mathematical initial motion rather than copying a participant excerpt. Its packaged `synthetic12.json` counterpart has been executed for engineering verification; it has not passed a new human-validation study. Run only as an explicitly requested inference operation, with a fresh output directory.

```python
from pathlib import Path
import sys

repo = Path.cwd()
sys.path.insert(0, str(repo / "scripts/hvmf_motion_engine"))
from hvmf_engine import HvmfSession, validate_plan

plan = {
    "schemaVersion": "hvmf-demo1-plan-1",
    "planId": "synthetic_straight12",
    "fold": 0, "trainingSeed": 2902, "noiseSeed": 8401,
    "members": 8, "initialHistory": [[0.0, 0.06] for _ in range(20)],
    "initialPosition": [0.0, 0.0], "totalTicks": 120,
    "sourceScale": 0.04152921097194805,
    "localRadius": 0.023660651185427786,
    "macroRadius": 0.0724774988094423,
    "unitsPerL": 1.0, "sourceUnits": "L",
    "translationMode": "frozen_model_inference",
    "requests": [
        {
            "requestId": f"straight12/task{k}/revision0",
            "taskIndex": k, "revision": 0,
            "visibleTick": 24*k, "deadlineTick": 24*(k+1),
            "target": [0.0, 1.44*(k+1)],
            "speedLow": 0.55, "speedHigh": 0.65,
            "positionActive": True, "replacement": False,
            "description": "Predeclared straight request",
        }
        for k in range(5)
    ],
}
validate_plan(plan)                 # structural checks only; no model call
session = HvmfSession(plan, asset_root=repo / "models/hvmf", variant="MCL8")
requests = {r["visibleTick"]: r for r in plan["requests"]}
task_results = []
for tick in range(0, plan["totalTicks"], 6):
    if tick in requests:
        session.submit(requests[tick])
    current = session.advance()    # generates 6 ticks for all 8 members
    if current["taskOutcomeKnown"]:
        task_results.append(session.status())  # consume BEFORE next submit
raw = session.finish()             # checks final tick, frozen weights, zero updates
```

This calls the model; it does not replay stored trajectories. `advance()` returns a snapshot containing `history[8,20,2]`, `position[8,2]`, `velocity[8,2]`, `acceleration[8,2]`, `global_tick`, `random_cursor` and causal task status. Generated per-tick increments and diagnostic arrays are retained in the evidence returned by `finish()`. Do not derive six intermediate samples from the endpoint alone: consume the recorded increments/world positions when streaming to a renderer.

The collaboration CLI is:

```powershell
python scripts/hvmf_motion_engine/run_plan.py --plan demo/hvmf/plans/synthetic12.json --output runs/synthetic12_first --model MCL8
```

Its default asset root is `models/hvmf` relative to the repository, independent of the process working directory. `--plan` and `--output` are ordinary caller paths; the example assumes the repository root. The lower-level `hvmf_engine.py generate` command remains available with the same options and an explicit `--asset-root` override. Both accept structured plans. The old finite-text preset compiler is deliberately absent because its historical templates are not packaged; no LLM or external API is called. The included synthetic plan is fixed before any packaging run and must not be adjusted after viewing its outputs.

### Same-deadline update

A predeclared replacement can appear at tick 12 of task 0 with `visibleTick=12`, `deadlineTick=24`, `taskIndex=0`, `revision=1`, `replacement=true` and a new absolute target/band. Include that revision in the validated plan or validate an equivalent complete schedule before an online caller submits it. The task's actual starting position and random streams are retained; `deadlineTick` does not become `36`. No future request is passed into the current numerical execution context.

At tick 24, read `status()` before installing task 1. `SUCCESS` requires both endpoint and terminal-speed/path tests for that member. `FAILED` is retained as a result; the ordinary session does not automatically retry, extend the deadline or reset velocity. Calling `advance()` again without the next request raises `REQUEST_REQUIRED`. `constraintReleased` is always false on this public ordinary-stream route. Automatic expiry release exists only in the separately documented event mechanism.

## State, randomness and reproducibility

At each block, the state preserves the last 20 actual increments, absolute position and actual request origin; velocity and acceleration are derived from the last increments. `global_tick` and the logical native-tick random cursor both advance by 6. The latter is a logical sample position, not a count of every internal PCG random draw.

Each of eight members owns six independent PCG64 streams: `uniform`, `normal`, `categorical`, `speed`, `spatial_uniform`, `spatial_normal`. Their seed is the first eight SHA-256 bytes, little-endian, of

```text
HVMF-DEMO1/v1/{planId}/fold{fold}/training{trainingSeed}/noise{noiseSeed}/member{m}/{channel}
```

`trainingSeed`, `noiseSeed`, member index and plan ID must all be recorded. Changing `planId` changes randomness. Model label is intentionally absent from this namespace, permitting matched MCL7/MCL8 ordinary-law comparisons. Reproducibility means the same numeric assets, plan, software/hardware environment, random generator and draw consumption; NumPy's documented PCG64 compatibility does not by itself promise cross-device floating-point model equality. See [NumPy PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html).

The base API has no single public checkpoint/resume method. A complete future resume bundle must include every PCG64 `bit_generator.state`, history, world position, tick/cursor, installed request, task origin, command/evidence progress, plan/asset hashes and software versions. Restoring only the displayed position or reseeding at a task boundary does not resume the stream. No disk-restoration interface is included. Do not infer such support from `MotionState.snapshot()` alone.

## Output and Unity contract

Exported clips use `hvmf-demo1-clip-1`. A clip holds native `knots` including time zero, `tasks`, visible `updates`, training/noise/member identity, source bindings and control-plan metadata. Each knot is an object, not a two-dimensional array, to support Unity `JsonUtility`. Its X/Z position is the cumulative sum of raw float64 increments from the declared initial position.

Maintain these distinct quantities:

- Native velocity `d_t/0.1`, acceleration `(d_t-d_(t-1))/0.01`, jerk `(d_t-2*d_(t-1)+d_(t-2))/0.001`; the original history supplies the boundary differences.
- `chordSpeed3` and `pathSpeed3` computed from the actual trailing three increments.
- `tasks.terminalPathCap = speedHigh + gap_window_q95[bin]`, the reference cap for the terminal path windows.
- Initial task target/band and time-stamped replacement targets/bands. Do not show the final revised target before its visibility time.
- Original deadline, actual task result, failure and any genuine event-constraint-release flag. A view may hide future outcomes until the deadline without changing the stored audit record.

Keep native data and metrics separate from render interpolation, camera scale and orientation. The current piecewise-linear rendering and heading policy do not change the 10 Hz evidence. Other interpolators require separate display validation. Record interpolation and `unitsPerL` in renderer logs; do not present display-space derivatives as the model's native jerk. `BaseHeading` is fixed-world or movement-following yaw, and `ExtraHead` is the separate head contribution. `RotationOnly` should retain its declared fixed translation/base-heading policy rather than secretly following an inactive translation clip.

An online Unity adapter would request/queue blocks asynchronously, record model time separately from render time, preserve all eight streams internally, and display the preselected member. That adapter and its wall-clock latency/underflow policy need their own verification; a working offline viewer does not establish real-time service latency.

## Event mechanism and limits

The `event_smoke_example.py` engineering check executed the inherited `Runner.event_run` interface with a synthetic history and explicit independent namespace. Its contract is exactly 84 ticks and one of `SPEED_RETURN`, `JOINT_RETURN`, `LOW_CYCLE`. It is not the generic `HvmfSession.submit` API. `CONTINUOUS_HORIZON` retains original event failures while releasing expired spatial execution constraints. All eight members succeeded in this particular synthetic check, so it verifies callability but does **not** newly exercise failed-request release. That mechanism remains supported by the preserved code and separate historical evidence. `STATE_BRIDGE` additionally needs its derivative-reference asset, remains non-default, and was not exercised by this packaging smoke test. Neither check reproduces the historical human cohort or establishes human performance.

Do not expose arbitrary checkpoint paths, old training entrypoints, unsupported fold combinations or unchecked dynamic requests to a service caller. Do not use Python optimization mode because existing assertions enforce several contracts. Source normalization, model weights, deadlines, seeds and acceptance definitions are frozen model semantics, not presentation preferences.
