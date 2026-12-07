# Frozen HVMF inference assets

This is an inference-only projection of the sealed DEMO1 / MCL7-MCL8 dependency closure: outer fold 0, control training seeds 2901 and 2902. It includes the actual learned GRU-MDN, adapters, joint temporal model, feedback models, classifiers, numerical normalization and calibrated controller statistics. It is not a new model or a retrained lightweight replacement.

`export_manifest.json` records original and exported file bindings. `tensor_inventory.json` records every retained numerical leaf. Training/participant metadata was removed from checkpoint containers, so container hashes changed; all retained numerical values were checked exactly. Required JSON bindings were rebuilt. Original archives remain unchanged and local.

The `scripts/` and `results/` subpaths are retained because existing relative loaders use them. This is not a dump of the research workspace. Some imported historical files also contain training/evaluation entrypoints; those entrypoints are unsupported here and their data are deliberately absent. `fit_people=[]` is an import-only privacy stub, not a training split. MCL2 provenance stubs explicitly identify their original hashes. Historical authorization paths and an unused evaluation exclusion label were removed from source constants without changing the inference AST.

Use only the public [engine entrypoints](../../scripts/hvmf_motion_engine/README.md). Do not train from this export, change hash checks, use `python -O`, or load untrusted pickle checkpoints. Use a separate process for each asset root because the historical modules use dynamic imports.

The ordinary continuous plan uses the frozen MCL7 probabilistic law under the MCL8 session wrapper. The separate named 84-tick MCL8 event fixture exposes the historical event transition mechanism. See [Architecture](../../docs/hvmf/ARCHITECTURE.md) for the distinction.

This repository does not yet specify a general first-party open-source license; see [license status](../../LICENSE_STATUS.md) and [HVMF sharing notes](../../docs/hvmf/SHARING_AND_PROVENANCE.md). A local collaboration package is not a grant to publish human data or change the scientific conclusions.
