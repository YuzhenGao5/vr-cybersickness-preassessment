# Runtime export audit

This records the read-only source audit used to prepare the collaboration export. The packaging owner subsequently exported the assets, verified retained numerical parameters exactly, and passed the ordinary-plan/event runtime checks recorded in [packaging verification](evidence/packaging_verification.json). That verification is separate from redistribution permission. Original sealed files remain untouched, and the export has its own hashes and manifest.

## Verified scope

The source bundle's vendor manifest contains 112 files. Its SHA-256 is `6719f00128779818790cb3e9d5053df85c422642d720b63bca7844653c8f92d0`. The inspected `hvmf_engine.py` SHA-256 is `85cd909df084bbccaa5b73b36e36c0ee0308bc9d5839e0923dc3ffb6920f7ed9`. All packaged `.pt` files were deserialized locally on CPU for key inspection; no forward pass, trajectory generation, optimizer update or training was performed in this audit.

The 112-file bundle is the dependency closure observed for the published ordinary-plan runtime. It is not the closure of every training, evaluation or experimental method present in those source files.

## Checkpoint export whitelist

These fields are actually consumed by the inspected loaders. Keep complete state dictionaries, including buffers. Within normalization dictionaries, retain the listed numerical fields. Preserve `selected_step` if present and used by a loader assertion. Model/fold/seed identity and original tensor hashes may be kept as non-identifying provenance, separately from the minimal numerical payload.

| Checkpoint family | Required payload | Loader |
| --- | --- | --- |
| GRU V1.3, fold0 seed1701 outer | `model`, `scale` | `hvmf_behavior_factorized/bf_common.py:backbone` |
| I2 GT, fold0 seed1701 | `adapter` | `hvmf_stage2_t1_temporal_organization/generate.py:load_frozen` |
| MCL3-L FLEX_SELECTIVE, seeds2901/2902 | `parent_state`, `parent_normalization.center`, `parent_normalization.scale`, `selected_state` | `hvmf_mcl3l/execute.py:load_model` |
| MCL4 DENSE, seeds2901/2902 | `selected_state`, `normalization.center`, `normalization.scale`; preserve optional `selected_step` | `hvmf_mcl4/execute.py:load_model` |
| MCL5 POSITION, seeds2901/2902 | `state` | `hvmf_mcl5/execute_candidate.py:load_selected` |
| CE1 B, CE2-T C, T2-S1 C, T2-J2 J adapters | `adapter`, `normalization.center`, `normalization.scale` | Corresponding `model.py:load_adapter` |
| T2-J1 C speed head | `head`, `normalization.center`, `normalization.scale`, `normalization.target_scale` | `hvmf_stage2_t2j1/middle_model.py:load_head` |
| T2-S1 B spatial subgoal head | `head`, `normalization.center`, `normalization.scale`, `normalization.target_scale` | `hvmf_stage2_t2s1/subgoal.py:load_head` |

Observed non-runtime fields contain participant identifiers, participant-specific results and historical data locations: `people`, `training_people`, `validation_people`, `outer_test_people`, `records`, `logs`, `diagnostic`, `draw_counts`, nested `schedule`, nested `parent`/`foundation` provenance, and `normalization.fit_people` / `normalization.inner_train_people`. MCL3-L stores participant-keyed validation dictionaries inside both `diagnostic` and `logs`. CE-family normalization metadata also stores training-person lists. Deleting only top-level identifiers is insufficient.

Optimizer states, training RNG snapshots, schedules, epoch logs, dual-training state and cached diagnostics are not used by the frozen inference loaders. Export with an explicit whitelist instead of a blacklist. The original checkpoints remain untouched. Re-serialization changes file hashes even when every inference tensor is identical: record original and exported SHA-256, compare every retained tensor and normalization value exactly, and update all exported manifest bindings that refer to the exported files. Do not reuse an original file hash for a sanitized file.

## JSON dependencies and removable metadata

Paths below are relative to `models/hvmf/results/human_view_motion_foundation/` in the proposed collaboration layout. The legacy paths inside `models/hvmf` must retain their relative structure.

| Asset | Runtime data to retain |
| --- | --- |
| `gru_mdn_v1_5_behavior_factorized_v1/foundation_checkpoint_manifest.json` | `fold0_seed1701_outer`: `path`, `binding`, `parameter_hash`; other identity fields optional. `scale` is actually read from the checkpoint. |
| `hvmf_i1_goal_conditioned_execution_v1/initialization_manifest.json` | `1701.hash`, used to check deterministic I2 initialization. |
| I2 `training_manifest.json` | `outer_models.GT_fold0_seed1701`: `checkpoint`, `binding`. |
| MCL3-L `training_FLEX_manifest.json` | `status=COMPLETE`; both selected fold0 model records: `checkpoint`, `binding`, `selected_step`. |
| MCL4 `training_DENSE_manifest.json` | `status=COMPLETE`; both fold0 records: `checkpoint`, `binding`, `selected_step=800`. |
| MCL4 `reference_manifest.json` | `folds.0.radii.macro`; keep `local` if exposing legacy radius loading. The wrapper supplies local radius explicitly. |
| MCL5 `calibration_POSITION_manifest.json` | `status=COMPLETE`; both fold0 records: `checkpoint`, `binding`, `selected_step=400`. |
| MCL5 `selection.json` | `status=FROZEN_BEFORE_NEW_OUTER`, `selected_arm=POSITION`, `selected_calibration_manifest.binding`. Recompute the latter after sanitizing that manifest. |
| CE1/CE2-T/T2-S1/T2-J2 adapter manifests | `status=COMPLETE`; selected fold0 model `checkpoint`, `binding`. |
| T2-J1 middle manifest | `status=COMPLETE`; `classifiers.C_fold0.{path,binding}` and `speed_heads.C_fold0.{checkpoint,binding}`. |
| T2-S1 subgoal manifest | `status=COMPLETE`; `models.B_fold0.{checkpoint,binding}`. |
| GO1 `condition_support.json` | `original_GT_support` records for fold0, fields `fold`, `class`, `available`. |
| T2-J1 `middle_classifiers/C_fold0.json` | States `0`,`1`: `classes`, `center`, `scale`, `W`, `intercept`. |
| MCL7 `dynamics/fold0_outer_train.json` | `beta`, `innovation_variance_native`; source scale and original binding may be retained as aggregate provenance. Remove training-person lists, person counts and source-window identifiers from public metadata. |
| MCL7 `human_reference/thresholds.json` | `references.outer.0.chord_tertile_edges`; `references.outer.0.cells.{0,1,2}.gap_window_q95` for normal runtime. Other aggregate thresholds may be kept for diagnostic reuse; remove `training_people`. |
| MCL2 `protocol.json`, `training_manifest.json` | Constructor hashes these files for provenance, without using their training payload on the inspected path. Replace with clearly labelled export provenance stubs only if the new export records their original bindings. Do not claim these are the complete historical protocols. |
| `v2/participant_split_manifest.json` | `hvmf_budget_extension/budget_common.py` reads `fit_people` at import to construct a legacy training constant. Use an explicitly labelled import-only stub with `fit_people: []`; the ordinary inference law does not use that training membership. This empty list must never be described as the historical split. Verify the actual import/open trace after export. |

All JSON families must be recursively scanned for absolute Windows paths, user names, participant IDs, recording/segment/window keys and authorization-attachment paths. A referenced file being unused numerically does not imply it can simply disappear: some constructors bind source/protocol files for provenance. Preserve the required path or explicitly adapt that non-scientific packaging code, with the change recorded.

## Ordinary streaming versus historical event mechanisms

`HvmfSession(..., variant='MCL8')` instantiates `CONTINUOUS_HORIZON`, but its `MotionState.context()` does not set `m8_context`. Therefore `MCL8.Runner.plan` delegates to the selected MCL7 `HORIZON_VALID_UNPOOLED` law. This is intentional reuse and was previously checked on matched ordinary streams. The public session does not automatically release a failed request: it reports the result at the original deadline and then requires another request.

The separate `MCL8.Runner.event_run` calls `transition_state.event_context`, sets `m8_context`, preserves the original event state machine and releases expired spatial constraints while retaining failure codes. Its inherited contract is three named event families and exactly 84 ticks, not arbitrary scene events. It needs a cohort containing `history`, `person` (a query label suffices for a new engineering fixture), `query_id`, `lower`, `upper`, `lower_open`, `upper_open`, `initial_speed`, `target`, and `radius`. Do not include real `human`, `recording` or participant fields in a public synthetic fixture: `metadata()` copies them when present.

With `namespace=None`, the historical event loop additionally opens saved BVA3 `actual/<family>/EVENT_IID/fold0.npz` to verify historical random tapes. A new engineering fixture must supply an explicit, recorded namespace through the existing API, or package the permitted historical evidence separately. It must not silently pretend to reproduce the original event cohort.

The optional `STATE_BRIDGE` branch requires two assets absent from the 112-file ordinary-stream export: `scripts/hvmf_mcl8/transition_probability.py` and `results/human_view_motion_foundation/hvmf_mcl8_continuous_transition_execution_v1/derivative_reference.json` (`folds.0.increment_second_difference_sigma`). It adds a finite-noise second-difference preference to the planned increment packet. The preference is an engineering hypothesis, not a guarantee of human dynamics. Packaging its code does not promote it to the selected default. Test and label that interface separately if exposed.

## Remaining portability constraints

- Local CUDA PyTorch is mandatory in the verified wrapper; CPU execution, Linux and different GPU/software versions are not established by the Windows checks.
- Several resource readers use Windows-only `psutil.memory_info().peak_wset`. Adapt resource reporting before claiming Linux support.
- Legacy modules embed machine-local `AUTH` constants. They are not ordinary inference inputs, but disclose local paths; replace export-only authorization locators with repository-relative provenance references, without invoking historical training `check()` methods.
- Dynamic imports mutate `sys.path` and use generic module names. Use one asset root per process; multiple independent engine copies in one interpreter are not isolated.
- Many validations use Python `assert`; do not run with `python -O`. A network-facing adapter needs explicit schema validation before calling `submit`.
- Trusted local checkpoints are loaded with `weights_only=False`. Never accept an arbitrary uploaded pickle checkpoint. An inference-only tensor format is a future packaging option requiring loader and exact-output verification.
- The 20-by-2 initial history in a plan is a real observed motion excerpt. Removing its participant identifier does not make it synthetic. Data redistribution permission and attribution must cover it, or it must be supplied locally. No replacement history was invented or generated in this audit.
- A byte-preserved scientific source tree includes research entrypoints. The published product interface should expose only inference, validation and documented diagnostic APIs. Presence of old scripts is not authorization to run training.

## Export acceptance checks

Record an original-to-export file mapping, verify every retained numerical parameter exactly, then run the already authorized packaging test through the public API with the same initial history, plan ID, training seed, noise seed and all eight members. Compare raw float64 increments and state/RNG/deadline behavior against the sealed baseline. Separately scan both structured metadata and checkpoint keys/values for retained identifiers and machine paths. Tensor equality, successful inference, privacy minimization and redistribution permission are four different checks.
