# NOL-100 v0.11 — GPU-primary readiness corrections

## Changes
- Made Kaggle CUDA GPU the primary training route; TPU v5e-8 is secondary and profile-only.
- Updated Kaggle notebook archive input to the v0.11 project artifact.
- Added `--require_cuda` to the GPU profiler and a `require_cuda` target-training contract so CPU fallback cannot masquerade as an accelerator run.
- Explicitly documented that the current trainer is single-GPU; multi-GPU DDP remains future work.
- Hardened research preflight: the full-scale gate now checks the fixed 99,761,664-parameter target directly, both for the configured model and the measured profile.
- Updated Kaggle TPU detection to require eight visible XLA devices before running its single-device profile. This is detection only, not distributed-training support.
- Replaced stale v3-8 readiness notes with v5e-8-specific, explicitly unverified requirements.

## Validation limits
- CPU tests and smoke runs can validate software paths only.
- No Kaggle GPU or TPU hardware was accessed here.
- No full-scale profile, distributed TPU run, or research training run is claimed.
- Corpus candidate rights review remains incomplete; the corpus gate remains closed.
