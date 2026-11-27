# GPU-first training readiness

## Priority

Kaggle CUDA GPU is the primary NOL target training route. The current trainer uses one CUDA GPU per run; multi-GPU DDP is not implemented. TPU v5e-8 remains optional because its current implementation is profile-only and eight-core training is not implemented. TPU work must not block the CUDA baseline.

## GPU release gate

1. Enable a Kaggle GPU and verify `torch.cuda.is_available()` and the actual device name.
2. Run the exact 103,659,376-parameter target profile with two warmup steps followed by at least five measured optimizer steps, using the configured gradient accumulation.
3. Require finite losses, finite nonzero gradients, matching config fingerprint, and measured memory headroom.
4. Calculate the optimizer-compute lower bound from measured step time. Separately measure or budget validation, checkpoint serialization, data loading, startup, and session interruptions; the profile does not include those costs.
5. Run a short real-corpus training/resume test before the full run.

Command:

```bash
python tools/profile_train.py --config configs/nol100.yaml --steps 5 --require_cuda --output profile_report.json
python tools/research_preflight.py --config configs/nol100.yaml --data_dir datasets/nol_negative --profile_report profile_report.json
```

The Kaggle notebook defaults to profile mode, so this check can be completed before any corpus is uploaded. The preflight runtime estimate is optimizer compute only and must not be presented as end-to-end wall-clock duration. A profile on a smaller model or CPU cannot pass the full-scale gate. No accelerator profile is claimed until it has actually run on hardware.

## Memory caveat

The target uses batch 1, sequence length 1,024, gradient accumulation 8, and activation checkpointing. The disposable profile uses the same model/config/optimizer schedule but synthetic inputs. An OOM is a valid result: record it, then investigate microbatch, precision, checkpointing, or optimizer-state memory without silently changing the target contract.


The unified constraint-field extension adds causal auxiliary computations to every NCFN layer. The updated target profile must use the current `configs/nol100.yaml` and must not reuse throughput or memory measurements from the earlier 99,761,664-parameter baseline. The trainer also enables curriculum scoring, adaptive negative-pressure weighting, and gradient-geometry diagnostics, but the disposable synthetic profile does not execute those paths. Their overhead must be measured separately or included in the runtime margin.
