# NOL-100 v0.10 — Corpus and accelerator preflight expansion

## Added

- 31-record Project Gutenberg candidate registry with unique IDs and preliminary metadata.
- Structural candidate audit that explicitly refuses to mark candidates research-ready.
- Expanded source manifest requirements: reviewer role, review date, jurisdiction, and rights evidence.
- Romania/EU copyright review notes and an adult-review requirement for Project Gutenberg sources.
- Current TorchTPU single-device profile using PyTorch's `tpu` device, BF16 autocast, optimizer steps, and HBM-capacity reporting.
- Separate legacy PyTorch/XLA profile for Kaggle TPU v3-8 environments where a compatible runtime remains available.
- Separate TPU preflight tools; TorchTPU preflight requires an XProf memory review rather than inventing peak memory usage.
- Kaggle notebook accelerator detection now allows a TPU profile-only branch and prevents accidental full training through the unported TPU trainer.

## Validation

- Candidate registry: 31 unique IDs; structural screen passes; zero rights reviews; not research-ready.
- CPU test suite: 65 tests pass.
- Python compileall: passes.
- Notebook JSON: parse validation required before release packaging.

## Explicit non-claims

- No Project Gutenberg texts were downloaded or approved for research use.
- No real research corpus exists yet.
- No CUDA GPU or TPU hardware was accessed in this environment.
- TorchTPU and legacy XLA profiles are code paths only until run on their respective physical hardware.
- The full training loop is not yet validated on TorchTPU, XLA, or distributed TPU.
