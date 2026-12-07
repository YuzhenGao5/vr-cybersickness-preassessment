# Research evidence bundle

Start with [RESEARCH_OVERVIEW.md](RESEARCH_OVERVIEW.md). It distinguishes research results, preserved failures, and the final Unity engineering demonstration. No new experiment, training, inference, or statistical resampling was performed to prepare this bundle.

- `evidence_ledger.json`: selected aggregate values and exact original JSON pointers; source hashes accompany each entry. Report-only claims have line locators. `derived` entries state their arithmetic explicitly.
- `source_sha256_bindings.json`: SHA-256 and byte length for each source in the private research archive. Project-relative paths are provenance locators; the complete private archive is not required to read this overview and is not implicitly included or cleared for distribution.
- `AGGREGATE_TABLES.md` and `aggregate_tables.json`: tables rendered from the ledger. Cohorts and endpoint definitions differ across tables.
- `figures/mcl8_return_tradeoff.{png,svg}` and its JSON: exact saved means and intervals for the strict 18-participant full-return cohort. Both figures were generated from aggregates; neither contains participant identities or trajectories.
- `research_validation.json`: the original 2026-12-06 extraction checks and deliverable hashes, preserved as historical evidence. Subsequent publication-status wording is recorded in `evidence/branch_document_projection.json`; the current branch files are bound by `release/hvmf_collaboration_v1.json` at the repository root.

Two local authoring helpers, `build_research_evidence.py` and `make_aggregate_artifacts.py`, remain in the private preparation archive and are not shipped here. They are not the motion engine. The first reads the original research archive; the second renders aggregate artifacts. Read the supplied final Markdown, JSON, PNG and SVG directly; neither authoring script is a runtime dependency.

The literature section includes verifiable paper and official implementation links, with access limitations. Citing an external repository does not imply that its implementation was executed or that its performance transfers to HMD translation.

This evidence bundle does not promote a model, alter the source reports, certify third-party redistribution rights or authorize a next research stage. The user separately authorized the independent collaboration branch described in [HANDOFF_STATUS.md](HANDOFF_STATUS.md). No new scientific inference, experiment or statistical recomputation was performed for that upload.
