# TPU v5e-8 readiness for NOL

**Status: not yet runnable through the current NOL trainer.** This is an engineering
compatibility gate, not a model-quality gate. No TPU job has been launched.

## Hardware reality

A TPU v5e chip is specified at up to 197 BF16 TFLOPs with 16 GiB HBM. An eight-chip
host therefore has substantial aggregate compute and memory, but those peak BF16
figures are not directly comparable to a Tesla T4's FP32 throughput. They do not
predict NOL's end-to-end speed.

NOL's field network uses depthwise causal convolutions, cumulative-sum prefix
memory, gating, normalization, and a custom subtractive stream. Its performance
will depend on which operations compile efficiently, precision behavior, input
pipeline cost, and whether eight-way data parallelism is actually used. A model
that fits on one accelerator does not automatically become eight times faster
when replicated across eight devices.

## Current repository blockers

The validated procedural training path currently chooses CUDA when available
and otherwise CPU. It does not initialize an XLA device, launch one worker per
TPU core, synchronize distributed gradients, or aggregate distributed metrics.
The existing training workflow and Run #35 results are single-T4 CUDA results.
The TPU profile work in the repository is bring-up only, not a validated v5e-8
training implementation.

Consequently, running the existing command in a TPU notebook would not establish
that the model trained on the TPU. It could fall back to CPU or fail before the
first update.

## Required preflight before a full run

1. Confirm the runtime exposes all eight intended TPU devices; record runtime,
   framework, device topology, and versions.
2. Run a one-process-per-device smoke test and verify an all-reduce produces the
   same result on every worker.
3. Run the exact NOL model forward/backward on representative sequence lengths;
   check finite loss, finite gradients, and matching results against a CPU/CUDA
   reference within documented tolerances.
4. Verify the optimizer and adaptive per-parameter clipping path on the TPU
   backend. Do not silently substitute a different clipping rule.
5. Measure compilation time separately from steady-state step time. Benchmark
   enough warm steps to report median and p90 throughput.
6. Verify checkpoint save, reload, and resume across all workers, including
   optimizer state and RNG state. Confirm only one authoritative checkpoint is
   emitted and that it can be loaded by `tools/generate.py`.
7. Run a short bounded training preflight, then stop and inspect logs before
   authorizing the full training budget.

## Decision rule

Do not estimate the run duration by multiplying a T4 result by eight. Use the
measured steady-state throughput from the exact NOL training step. If the
distributed implementation or checkpoint recovery fails, use the already
validated single-GPU route for a bounded diagnostic rather than treating a
partial TPU run as a model result.

A TPU v5e-8 run becomes eligible after the above preflight passes. This document
does not claim that the current code already supports it.
