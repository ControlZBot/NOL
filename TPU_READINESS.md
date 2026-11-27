# TPU readiness — Kaggle TPU v5e-8

## Priority and scope

GPU is the primary training route. Kaggle TPU v5e-8 is a secondary route because TPU availability can involve long queues. It should be used when an allocation is available, not as a prerequisite for progress.

## Current implementation status

- A legacy PyTorch/XLA single-device profile script exists (`tools/profile_tpu.py`).
- The Kaggle notebook detects an XLA TPU runtime and checks for eight visible devices.
- The notebook runs only a disposable profile and stops; it does **not** claim distributed NOL training support.
- Eight-device detection is not proof of eight-core utilization.
- No v5e-8 hardware run, distributed throughput measurement, XProf trace, or TPU checkpoint-resume test has been performed in this development environment.

## Required before TPU research training

1. Confirm Kaggle reports the v5e-8 accelerator and all eight devices are visible.
2. Run the NOL target model on one core and verify operator compatibility.
3. Implement and test eight-core data parallel execution and replica-consistent initialization.
4. Measure compilation time separately from steady-state throughput.
5. Capture and inspect peak HBM use; do not infer it from device capacity.
6. Verify checkpoint save/resume and deterministic data partitioning.
7. Compare measured throughput against the GPU profile using the same model, corpus, objective, and effective batch.

Until these checks pass, TPU remains profile-only.
