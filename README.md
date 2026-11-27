# Negative-Only Learning (NOL)

**Project:** NOL-100  
**Current engineering snapshot:** `0.11-gpu-primary-preflight`  
**Repository status:** Private research project  
**Research status:** Pre-training preparation

## Overview

Negative-Only Learning (NOL) is an experimental sequence-modeling research project. It investigates whether a randomly initialized model can develop useful internal structure when its optimization objective is driven exclusively by explicitly marked negative continuations.

The training objective reduces probability assigned to marked negatives. It does not identify a preferred continuation, provide a positive token target, or reward a designated alternative. Whether this form of feedback can produce useful sequence behavior remains an open experimental question.

The current implementation is the **NOL Constraint-Field Network (NCFN)**, a custom causal architecture. It is not based on Transformer blocks or self-attention.

## Research hypothesis and scope

The central hypothesis is that negative constraints may be sufficient to shape useful internal representations and context-dependent sequence behavior. This has not been demonstrated. A reduction in negative loss shows only that the model has reduced probability on the marked events under the selected objective; it does not, by itself, establish language capability, semantic understanding, or useful generation.

Intermediate experiments are evaluated against the properties the project is designed to investigate:

- satisfaction of marked negative constraints;
- transfer to held-out corruption families;
- sensitivity to context and counterfactual changes;
- causal consistency;
- stability of the field and inhibitory pathways;
- representation collapse and output-distribution collapse;
- reproducibility across seeds and checkpoint recovery.

Conventional language-model benchmarks are not used as interim development gates for this custom architecture.

## Current architecture

NCFN combines the following components:

1. **Byte-level representation.** The input vocabulary contains 256 byte values and one beginning-of-sequence symbol. The output layer scores only the 256 byte values; the special symbol is input-only.
2. **Multi-scale causal field.** Depthwise causal filters operate at kernel widths 3, 9, and 27 to provide local context at multiple scales.
3. **Prefix associative memory.** Gated values are accumulated with causal prefix sums, producing a normalized history-dependent state without self-attention.
4. **Subtractive inhibitory stream.** A learned proposal and gate form an explicit inhibitory contribution that is subtracted from the unconstrained field.
5. **Gated field update.** Nonlinear projection, residual updates, RMS normalization, and a gated channel transformation update the sequence state.

The current target configuration contains **99,761,664 trainable parameters**:

| Configuration field | Target value |
|---|---:|
| Model width | 768 |
| Field layers | 14 |
| Feed-forward expansion | 2x |
| Maximum sequence length | 1,024 bytes |
| Input vocabulary | 257 |
| Output vocabulary | 256 |
| Local filter kernels | 3, 9, 27 |
| Trainable parameters | 99,761,664 |

The parameter count is a verified configuration property, not evidence that the full-scale model has completed training.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the architecture specification and [`configs/nol100.yaml`](configs/nol100.yaml) for the target configuration.

## Negative-only optimization

The primary baseline uses a log-probability margin penalty over marked negative classes:

\\[
L = \\operatorname{mean}\\left[\\max\\left(0, \\log P_\\theta(y_n \\mid x) - \\log m\\right)\\right]
\\]

where `x` is the available context, `y_n` is a marked negative continuation, and the current baseline margin is:

\\[
m = 0.5 / 256 = 0.001953125.
\\]

The objective penalizes probability assigned to the marked class when it exceeds the margin. It does not reward any unmarked class as the correct answer. The aggregate negative-set objective and classic unlikelihood are retained as alternative objective implementations for controlled study.

The training contract is strict:

- each new experiment starts from fresh random initialization; resuming the same experiment from its checkpoint is permitted;
- the optimizer receives corrupted input sequences and negative masks;
- clean next-token cross-entropy, positive token targets, teacher-forced positive objectives, positive preference rewards, and positive fine-tuning are excluded;
- clean source text is used offline by the corruption generator and is not included as a training target;
- validation and checkpoint selection use the declared negative-only metrics;
- failures, null results, and signs of collapse must be reported.

## Data pipeline

The data pipeline constructs document-level train, in-distribution validation, out-of-distribution validation, and test splits before generating corrupted samples.

Current corruption families are:

- **Training:** byte substitution, repetition, and splicing;
- **Held-out validation:** shuffle and reversal transformations.

The prepared training arrays contain corrupted byte sequences and negative masks, together with metadata and provenance hashes. They do not contain clean target sequences for the optimizer.

A changed byte is not necessarily an invalid continuation in every context. The current corruption families are controlled perturbations, not a complete semantic model of invalidity. Improving negative-label validity is a central research requirement.

The 100M research configuration requires at least 30 independent source documents and a complete source manifest. The current candidate register contains 31 works, but **zero have completed rights review**. No approved research corpus has been assembled. Exact editions and relevant Romania/EU rights must be reviewed before use. See [`DATA_ACQUISITION.md`](DATA_ACQUISITION.md) and [`CORPUS_REVIEW.md`](CORPUS_REVIEW.md).

## Training and accelerator strategy

### Primary route: CUDA GPU

The primary target is a Kaggle CUDA GPU because GPU sessions are generally more accessible than queued TPU sessions. The current trainer supports **one CUDA GPU per run**. Multi-GPU distributed training is not implemented.

The target configuration uses a microbatch of 1, sequence length 1,024, gradient accumulation of 8, activation checkpointing, and 10,000 optimizer steps. Actual feasibility must be established with a profile on the assigned GPU; memory use and run duration must not be estimated from a smaller model or assumed from device specifications.

### Secondary route: Kaggle TPU v5e-8

Kaggle TPU v5e-8 is a secondary route and must not block GPU work. The current TPU path performs runtime/device detection and a disposable profile only. Eight visible devices do not establish eight-device training support. Distributed execution, throughput, memory profiling, checkpoint recovery, and numerical behavior remain unverified.

See [`GPU_READINESS.md`](GPU_READINESS.md) and [`TPU_READINESS.md`](TPU_READINESS.md).

## Current engineering status

The `0.11-gpu-primary-preflight` snapshot has the following verified properties:

- 66 automated tests pass in the supplied test suite;
- the architecture parameter count is verified at 99,761,664;
- CPU-scale data-to-training and checkpoint-recovery paths have been exercised;
- the target GPU preflight rejects CPU fallback and checks the fixed target parameter count;
- the Kaggle notebook contains separate GPU-primary and TPU-profile paths.

The following work has **not** been completed:

- no full-scale 99.76M training run has been performed;
- no physical Kaggle GPU profile has been captured;
- no physical Kaggle TPU v5e-8 profile has been captured;
- no multi-GPU or distributed TPU trainer has been validated;
- no research-ready, rights-reviewed corpus has been assembled;
- no capability claim has been established from trained model results.

The project remains in pre-training preparation. v1.0 is reserved until the research data and full-scale accelerator readiness gates are complete.

## Installation and software checks

Use a supported Python environment and install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the automated test suite from the repository root:

```bash
python -m pytest -q
```

Verify the target parameter count:

```bash
python tools/check_params.py
```

## Dataset preparation

Place reviewed UTF-8 text files in `raw_text/` and create a source manifest from [`data/source_manifest_template.csv`](data/source_manifest_template.csv). The manifest must record the source, access date, rights-review category, reviewer role, review date, jurisdiction, and evidence.

Prepare the dataset:

```bash
python -m data.prepare \\
  --input_dir raw_text \\
  --source_manifest sources.csv \\
  --output_dir datasets/nol_negative \\
  --seq_len 1024 \\
  --samples 100000 \\
  --seed 1337 \\
  --min_source_documents 30
```

Audit it before training:

```bash
python -m data.audit \\
  --data_dir datasets/nol_negative \\
  --min_source_documents 30 \\
  --require_source_provenance
```

The audit checks data shapes and types, negative-mask alignment, source and donor provenance, corruption-family boundaries, and document-level split isolation. A successful audit does not replace the human rights review.

## GPU profile and full-scale preflight

Run the target configuration on the actual assigned CUDA GPU:

```bash
python tools/profile_train.py \\
  --config configs/nol100.yaml \\
  --steps 5 \\
  --require_cuda \\
  --output profile_report.json
```

Then evaluate the dataset, target configuration, and profile report:

```bash
python tools/research_preflight.py \\
  --config configs/nol100.yaml \\
  --data_dir datasets/nol_negative \\
  --profile_report profile_report.json \\
  --output research_preflight.json
```

A CPU profile, reduced-size model, stale configuration fingerprint, invalid dataset, or insufficient memory headroom must not authorize the full-scale run. Start target training only after all research and accelerator gates pass:

```bash
python -m training.train \\
  --config configs/nol100.yaml \\
  --data_dir datasets/nol_negative
```

To resume the same run:

```bash
python -m training.train \\
  --config configs/nol100.yaml \\
  --data_dir datasets/nol_negative \\
  --resume runs/nol100/checkpoint_500.pt
```

## Repository contents

```text
NOL-100/
├── architecture/       # NCFN model and architecture implementation
├── objectives/         # Negative-only objective functions
├── data/               # Dataset construction, corruption, and provenance
├── training/           # Training loop, sampler, AMP, and checkpoints
├── evaluation/         # Context, counterfactual, and field diagnostics
├── configs/            # Smoke, target, and objective configurations
├── experiments/        # Objective geometry experiments and results
├── notebooks/          # Kaggle execution workflow
├── tests/              # Automated software and numerical tests
├── tools/              # Profiling, preflight, and experiment utilities
├── ARCHITECTURE.md
├── DATA_ACQUISITION.md
├── GPU_READINESS.md
├── TPU_READINESS.md
└── TRAINING_READINESS.md
```

## Private repository and distribution

This repository is maintained as private research work. No open-source licence has been granted. Do not redistribute, publish, or incorporate repository contents into another project without explicit authorization from the repository owner.

Large datasets, raw source documents, checkpoints, profile outputs, and run directories are excluded from version control by default. Keep source manifests and review records separate from the source corpus, and do not commit credentials or access tokens.
