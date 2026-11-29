# Run #35 — 32-state compositional scale-up

## Purpose

Run #34 had a 1,152-example training set: 24 seen rule-pair signatures with 48 unique contexts each. The 103.66M-parameter model received about 41.7 passes over this small set and showed a large train/held-out gap. Run #35 tests whether a larger, more diverse state/context space improves compositional transfer.

This is a **data/task scale-up diagnostic**, not a claim that the model will generalize better.

## Controlled settings

Keep the Run #34 model, objective, optimizer, seed, AGC settings, precision, and optimizer-step budget fixed:

- 103.66M NCFN, width 768, 14 layers, context length 27.
- Strict negative-set log-odds objective, mass budget 0.01.
- AdamW learning rate 3e-5, betas (0.9, 0.95), weight decay 0.001.
- FP32, no AMP; AGC factor 0.01; skip 1D parameters.
- 6,000 optimizer updates; effective batch size 8.
- Seed 1337.

Only the procedural state-space and dataset allocation change.

## Dataset

- State count: 32 (single-byte symbols A–Z and a–f).
- Preserve the same 24 seen step-pair signatures and 12 held-out recombinations.
- Train: 256 unique start/goal contexts per seen signature = **6,144** examples.
- Validation: 96 per seen signature = **2,304** examples.
- In-distribution test: 96 per seen signature = **2,304** examples.
- Held-out test: 96 per held-out signature = **1,152** examples.
- The seen-pair allocation uses 448 unique contexts per signature. Even/even pairs have 480 reachable ordered start/goal contexts in the 32-state graph, leaving a 32-context reserve.
- All splits must have disjoint contexts. Rule-pair signatures remain disjoint between seen and held-out partitions. Primitive step values 1–15 remain represented in both partitions.

The input context remains 27 bytes, so model sequence length and architecture do not change.

## Interpretation and diagnostic gates

For this 32-state task, scale the output-diversity check to at least **24 of 32 state symbols** represented as top-1 predictions, with no one class exceeding 20% of predictions. Retain the other existing diagnostic targets: held-out top-1 legal accuracy at least 70%, forbidden mass at most 10%, legal mass at least 90%, out-of-alphabet mass at most 1%, confidence/correctness gap at most 10 percentage points, and train/held-out top-1 gap at most 15 percentage points. These are engineering gates for this research task, not universal laws.

Run #34 presented 48,000 training examples over 1,152 unique examples (~41.7 dataset passes). Run #35 presents the same 48,000 examples over 6,144 unique contexts (~7.8 passes). This deliberately reduces repeated exposure while broadening state coverage. The state space also becomes harder, so compare per-rule metrics and forbidden mass, not just aggregate top-1.

Do not change the learning rate, AGC factor, architecture, objective, or step count in the same experiment. Do not start a 100k-step language run based on this synthetic task. If Run #35 improves, repeat with multiple seeds before treating the result as robust.

## Launch status and observed result

**Launched and completed on 2026-11-29.** GitHub Actions workflow #37 used this exact configuration on a single Kaggle Tesla T4 and completed all 6,000 optimizer updates. The collected report selected step 5,999 by validation negative-set loss.

| Split | Top-1 legal accuracy | Forbidden mass | Legal-state mass |
|---|---:|---:|---:|
| Train | 60.74% | 43.42% | 56.58% |
| Validation | 57.38% | 46.09% | 53.91% |
| In-distribution test | 57.68% | 45.94% | 54.06% |
| Held-out rules | 14.58% | 86.32% | 13.68% |

The larger data allocation improved validation and in-distribution accuracy relative to Run #34, but held-out-rule performance fell from 24.48% to 14.58%. This experiment does not support the hypothesis that this scale-up alone improves compositional transfer.

- [Run #37 workflow](https://github.com/ControlZBot/NOL/actions/runs/46286393690)
- [Collected artifact](https://github.com/ControlZBot/NOL/actions/runs/46286393690/artifacts/15323637621)
- [Detailed interpretation and limitations](../docs/RUN_34_35_RESULTS.md)

This is a synthetic finite-state task, not natural-language training. Results are one-seed diagnostics and require independent replication.
