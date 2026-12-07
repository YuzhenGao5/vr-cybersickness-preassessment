# HVMF collaboration context

These instructions concern the added HVMF module only. Existing partner documents and other modules remain authoritative for their own scope.

Preserve the original repository instructions and evidence in [CONTRIBUTING.md](../../CONTRIBUTING.md), [LICENSE_STATUS.md](../../LICENSE_STATUS.md) and [docs/AI_HANDOFF.md](../AI_HANDOFF.md). The added HVMF module does not supersede the original scene-agent, head-motion or cybersickness work.

For HVMF, start with [demo/hvmf/README.md](../../demo/hvmf/README.md), then [research overview](RESEARCH_OVERVIEW.md), [architecture](ARCHITECTURE.md) and [integration guide](INTEGRATION_GUIDE.md). Inspect [NEXT_STEPS](NEXT_STEPS.md) as proposals, not execution authorization.

- Use the frozen `scripts/hvmf_motion_engine` public API and `models/hvmf` dependency bundle. Do not substitute a spline or hand-authored path for learned generation. Checkpoints contain required original learned parameters with non-runtime metadata removed; export hashes differ from original archive hashes.
- Preserve actual history, world position, task origin, all member RNG streams, deadlines, failures and evidence. Never reset at a task boundary or relabel an expired failure as success. `MotionState.snapshot()` is not a disk-resume API.
- Ordinary MCL8 plans use the selected MCL7 law; the fixed 84-tick event API is distinct. Do not claim the ordinary wrapper automatically releases failed constraints. Preserve Gaussian conditioning, AR2 horizon extension, path-speed checks and native units unless a separately authorized study justifies a change.
- Unity uses reviewed pregenerated motion at 1x. Root alone owns horizontal translation. BaseHeading is a presentation yaw; ExtraHead is existing simulated rotation. Neither is a new learned head model or device tracking.
- Never copy raw human data, real initialization histories, individual research results, authorization attachments, caches, original archives or credentials into a contribution. Locally produced head logs may contain a real seed endpoint. Only explicitly reviewed assets in the HVMF release manifest are permitted as exceptions to the historical no-checkpoint rule.
- Technical checks do not establish full human realism or cybersickness validity. Keep failed gates and cohort distinctions. Do not promote a model, merge branches, train, start MCL9, add an LLM or implement future proposals without explicit authorization.
- Changes should preserve the existing project and its original release hash checks. Run `python scripts/check_release_package.py`, relevant existing tests and the HVMF asset verifier before handoff. Use a separate local inference environment; do not replace root requirements or change existing Unity project settings.
