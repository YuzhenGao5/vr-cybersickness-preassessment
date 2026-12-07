# Independent collaboration branch — 2026-12-07

The user authorized the prepared HVMF contribution to be committed and pushed to **`codex/hvmf-motion-engine-handoff`** in [YuzhenGao5/vr-cybersickness-preassessment](https://github.com/YuzhenGao5/vr-cybersickness-preassessment). The account `AiyanaLiRX97` has verified write permission; the repository is public. This is a branch handoff, not a merge into main or a new research stage. The commit containing this document is identified by Git; its own hash is not embedded recursively in its files.

Start at [the HVMF README](../../demo/hvmf/README.md). It links the offline viewer, Unity scene/build entry, callable model interface, research overview and exact contracts. The current module includes 14 frozen inference checkpoints, all eight 60-second walking members, all eight earlier 48-second control members including failures, a synthetic generation example and aggregate research evidence. The Windows Player ZIP and full private research archives remain local and are not included in Git.

## Preserving the partner project

The base is `79399501db852ba877685ea339990c0e3720c01b`. All existing Markdown documents, including the root README, remain unchanged. No root-level AGENTS file is added. HVMF instructions live in this module and its engine directory.

Only three existing non-document files need changes: `.gitignore` permits the reviewed minimal model export while excluding generated artifacts; `.gitattributes` preserves exact hash-bound asset bytes across checkouts; `scripts/check_release_package.py` recognizes an exact hash-bound HVMF model allowlist. Existing release checks remain active. The original Unity scenes, scripts, head assets, settings and packages are untouched. New Unity code is confined to `Assets/HVMFDemo1` and uses the existing head module in place.

The 2026-12-06 sealed local source and Windows packages remain unchanged. This branch omits their proposed root README edit and relocates their proposed root AGENTS instructions into HVMF-specific directories. Publication-status wording and the explanation of unshipped authoring helpers were updated only in newly added HVMF documents. `evidence/branch_document_projection.json` records original and current bindings; the original research extraction receipt remains historical evidence, not a newly claimed scientific replication.

## Verification and scientific status

The underlying runtime/data are the same assets already verified in [packaging verification](evidence/packaging_verification.json) and [actual Unity checks](evidence/UNITY_SHARED_PLAYBACK_VALIDATION.md). No model, target, seed, trajectory, threshold or scientific outcome changed for the upload. Use these read-only repository checks:

```powershell
python scripts/verify_hvmf_package.py
python scripts/check_release_package.py
```

The separate HVMF environment and actual generation command are documented in the module README. Original tests are retained. Native 10 Hz model evidence, render-frame motion and display heading remain separate. MCL8 remains **not promoted**: 22/24 gates passed, strict return success 89.12% is below 90%, and the 97.6% reduction in excessive-jerk burden has a control cost. Human perceptual realism and cybersickness validity remain untested.

After the authorized push and remote verification, stop. No automatic pull request, merge, model promotion, MCL9, head research, LLM implementation or cybersickness-model integration is included.
