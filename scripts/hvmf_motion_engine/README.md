# Frozen HVMF inference interface

This directory contains the collaboration wrapper. It accepts a structured coarse plan and actually generates all eight stochastic members using the frozen assets in `../../models/hvmf`. It does not replay clips as model output and contains no training command.

From the repository root:

```powershell
python scripts/hvmf_motion_engine/run_plan.py --plan demo/hvmf/plans/synthetic12.json --output runs/synthetic12_first --model MCL8
```

Use a new output directory. The verified source environment is Windows with local CUDA PyTorch; CPU and Linux are not validated by the source handoff. Use the separate [HVMF environment instructions](../../demo/hvmf/README.md), not the older root requirements, and read the packaging verification for actual tested versions.

The packaged synthetic12 call generated all 960 member-ticks and matched the original frozen engine's raw output exactly while private-workspace reads were denied. The separate event call completed 672 member-ticks under the same access boundary. See [packaging verification](../../docs/hvmf/evidence/packaging_verification.json); these are interface checks, not new scientific acceptance.

The synthetic initial history is mathematically constructed, not a participant excerpt. Five absolute requests use original 2.4-second deadlines and terminal speed bands. All eight members remain in the output, including failures. This engineering fixture is not a human-performance benchmark.

`HvmfSession(plan, asset_root, variant)` provides `submit(request)`, `advance()`, `status()` and `finish()`. Each `advance()` executes six 0.1-second increments, retaining history and randomness. At a deadline, consume the result before submitting the next task. No automatic retry or deadline extension occurs.

Ordinary `MCL8` uses the selected MCL7 `HORIZON_VALID_UNPOOLED` numerical law. Its separate historical event mechanism implements expired spatial-constraint release while preserving the original failure. To run that engineering fixture explicitly:

```powershell
python scripts/hvmf_motion_engine/event_smoke_example.py --asset-root models/hvmf --output runs/event_smoke
```

The event fixture generates 84 ticks for all eight members from a fixed synthetic state. It uses an explicit random namespace and does not read historical human event cohorts. All eight members succeeded in the packaging run; that run did not newly trigger failed-request release. `STATE_BRIDGE` remains a separate non-default candidate even when its source and scalar reference are present, and was not exercised by that smoke test.

`clip_format.py` and `plan_metadata.py` serialize raw increments, native derivatives, true request descriptions, updates and deadline outcomes. They do not smooth, rotate or repair motion. The old text-template compiler is not exposed. A future LLM may produce validated requests; it is not a per-frame motion generator.

See [the integration guide](../../docs/hvmf/INTEGRATION_GUIDE.md) and [architecture](../../docs/hvmf/ARCHITECTURE.md) for exact contracts and scientific limits.
