# TPU v5e-8 readiness for NOL

**Status: TPU training code is implemented; actual TPU execution is not yet validated.** No TPU training job has been launched.

## Implemented code path

The English + logic profile uses `training/xla_language.py` and
`configs/run37_english_logic_tpu_v5e8.yaml`. The implementation includes:

- eight-replica PyTorch/XLA worker spawning and an explicit v5e-8 world-size check;
- identical model initialization across replicas before rank-specific random streams;
- distributed gradient reduction before adaptive clipping;
- XLA-resident clipping and finite-loss checks;
- BF16 autocast, bounded evaluation and a cumulative wall-clock budget;
- checkpoint contracts tied to config and dataset hashes, plus latest, best-validation and final checkpoint outputs;
- a CPU contract test suite and a Kaggle TPU notebook/workflow mode.

These are code-level contracts, not evidence that the TPU runtime compiles or executes every operation correctly.

## Required hardware validation

1. Confirm the Kaggle runtime exposes all eight intended TPU devices and record the exact PyTorch/XLA/runtime versions.
2. Run a one-step forward/backward preflight on the exact model and real prepared English + logic batches.
3. Verify replica-consistent initialization, gradient reduction and finite gradients.
4. Measure compilation time separately from steady-state step time; record median and p90 throughput and peak memory.
5. Exercise checkpoint save, reload and resume on all replicas, including optimizer and random state.
6. Generate outputs from the saved checkpoint and compare against an untrained baseline.
7. Only then authorize a bounded pilot. Do not infer throughput by multiplying a T4 result by eight.

## Corpus gate

The training notebook requires at least 1 GiB of raw English text, at least 30 reviewed source documents/shards, complete source provenance, disjoint source-item identities across splits, verified prepared-array hashes, and the logic dataset contract. The Wikimedia preparation notebook currently produces unreviewed source records; an adult/qualified reviewer must complete the rights review before the training notebook accepts the corpus.

## Decision rule

A green CPU CI run is necessary but not sufficient. The TPU path is ready for a bounded pilot only after the hardware preflight, checkpoint recovery and behavioral evaluation pass. Until then, report TPU execution as unvalidated.
