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

## Measured target profile — 2026-11-27

The current 103,659,376-parameter configuration completed a disposable Kaggle GPU profile on a Tesla T4 (the Kaggle host exposed two T4 devices; this single-GPU trainer used CUDA device 0 only).

| Measurement | Result |
|---|---:|
| Model parameters | 103,659,376 |
| Context length | 1,024 bytes |
| Microbatch / accumulation | 1 / 8 |
| Warmup / measured optimizer steps | 2 / 5 |
| Peak allocated CUDA memory | 1.993 GiB |
| Peak reserved CUDA memory | 2.201 GiB |
| Device memory | 14.562 GiB |
| Free memory after profile | 12.218 GiB |
| Mean optimizer-step time | 2.2864 s |
| Input positions per second | 3,582.9 |
| Losses / gradient norms | finite; all measured steps had nonzero gradients |

The complete machine-readable report is preserved at [research/profiles/t4-target-2026-11-27.json](profiles/t4-target-2026-11-27.json). The profile used synthetic byte inputs and negative masks, performed disposable updates, and saved no model checkpoint. It did not exercise the real corpus loader, curriculum scoring, adaptive negative-pressure path, gradient-geometry tracker, validation, checkpoint serialization, or final test evaluation. The result establishes that the target model and configured microbatch/accumulation schedule fit on one T4 with substantial observed memory headroom; it does not establish end-to-end training speed or learning capability.

At the measured 2.2864 seconds per optimizer step, 10,000 steps imply approximately 6.35 hours of optimizer compute alone. Treat this as a lower bound. The actual run must measure all omitted costs and may need to resume from a checkpoint if it approaches the notebook session limit.

## Bounded procedural GPU experiment — 2026-11-27

A separate 100-step run used the full 103,659,376-parameter NCFN on one Tesla T4 with a generated finite-state dataset (768 examples across six rule signatures; rule signatures were held out across train, validation, and test). It completed and produced checkpoints plus an evaluation-only report. It was **not** language-model training, pathfinding training, or evidence of general reasoning.

The first held-out report showed:

| Metric | Result |
|---|---:|
| Mean forbidden-set probability mass | 0.6245% |
| Maximum forbidden-set probability mass | 0.7368% |
| Mean legal-state probability mass | 0.1006% |
| Mean probability outside task alphabet | 99.2749% |
| Held-out negative positions | 256 |
| Explicit negative classes | 2,633 |

This exposed a formulation bug: the original procedural labels marked only illegal symbols *inside* the finite-state alphabet, while the model's softmax covered all 256 byte IDs. The optimizer could therefore suppress the marked symbols while assigning nearly all probability to unrelated bytes. The low forbidden mass was not a successful task result.

The correction in `research/procedural-full-vocabulary-constraints` marks every output byte except the explicitly legal next-state bytes as negative. The dataset validator checks that exact 256-class complement. Evaluation now partitions probability into legal states, illegal states within the task alphabet, and bytes outside the alphabet, while total forbidden mass covers the latter two categories. This remains a negative-only objective: no legal byte is used as a positive target or rewarded.

The corrected formulation must pass the full software suite and a fresh bounded GPU experiment before any conclusions are drawn. The original 100-step run is retained as a diagnostic baseline and is not silently relabelled as a successful learning result.

## Long-run submission and collection

The Kaggle notebook session limit is 12 hours. The GitHub workflow therefore submits the approval-gated train run with a 43,200-second Kaggle timeout and exits without waiting for the entire training session. After the Kaggle run finishes, dispatch the workflow in collect mode to download its outputs. Profile and smoke modes continue to wait for completion and collect outputs in the same workflow run.

The train mode still requires a reviewed research dataset and explicit confirm_full_training=true. This workflow change does not authorize or start training.

## Memory caveat

The target uses batch 1, sequence length 1,024, gradient accumulation 8, and activation checkpointing. The disposable profile uses the same model/config/optimizer schedule but synthetic inputs. An OOM is a valid result: record it, then investigate microbatch, precision, checkpointing, or optimizer-state memory without silently changing the target contract.


The unified constraint-field extension adds causal auxiliary computations to every NCFN layer. The updated target profile must use the current `configs/nol100.yaml` and must not reuse throughput or memory measurements from the earlier 99,761,664-parameter baseline. The trainer also enables curriculum scoring, adaptive negative-pressure weighting, and gradient-geometry diagnostics, but the disposable synthetic profile does not execute those paths. Their overhead must be measured separately or included in the runtime margin.
