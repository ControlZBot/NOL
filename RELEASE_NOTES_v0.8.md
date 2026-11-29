# NOL-100 v0.8 — training readiness

This release advances the project from objective integration to verified end-to-end software smoke readiness.

## Included

- Full source tree from v0.7 with integrated negative-only training objectives.
- End-to-end data preparation, auditing, training, validation, checkpoint, and test-report pipeline.
- Exact checkpoint-resume reproducibility verified on a deterministic CPU smoke run.
- Set-mass singleton threshold corrected to match the existing 256-byte per-class margin.
- Profile runner now matches configured gradient accumulation and reports optimizer-step throughput, active fractions, gradient norms, and CUDA peak memory.
- Kaggle notebook updated to the v0.8 archive name and five-step target profiling.
- `TRAINING_READINESS.md` documents the current go/no-go gates and exact run commands.

## Verification

- 51 tests passed.
- Python compilation passed.
- Kaggle notebook JSON parsed successfully.
- Full target parameter count verified: 99,761,664.
- Matched component/objective configuration matrix validated.
- 1,024-byte-context CPU data-to-training smoke run completed with a 30-document synthetic fixture.
- 128-byte-context set-mass CPU smoke run completed.
- Checkpoint resume from step 2 reproduced the uninterrupted final weights exactly.
- Set-mass profiler smoke produced finite loss and gradients with all synthetic constraints active.
- Gradient-accumulation-aware profile path checked with accumulation=2.

## Not claimed

- No 100M-parameter research training has been run.
- No Kaggle GPU profile has been run.
- No real, license-reviewed research corpus has been assembled in this environment.
- No useful-language, generalization, or representation-learning result is claimed.

## First research run recommendation

Use `configs/nol100.yaml` (per-class log-probability margin) after supplying a reviewed corpus of at least 30 independent documents and passing the actual Kaggle GPU profile. The current set-mass adapter still receives singleton negative sets and is not yet a distinct multi-negative experiment.
