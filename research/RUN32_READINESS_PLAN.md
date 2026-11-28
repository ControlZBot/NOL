# Run #32 — balanced rule-composition generalization

Status: prepared in source; NOT LAUNCHED.

## Research question

Does increasing the number and diversity of seen rule combinations improve the model's ability to suppress explicitly forbidden next-state bytes for unseen combinations of familiar primitive transition values?

Run #31 used six seen rule signatures and six held-out signatures. It reached 77.08% in-distribution top-1 legality at step 5,599, but only 26.56% on held-out rules. Its held-out top-1 accuracy and held-out negative-set loss peaked at different checkpoints. Run #32 increases compositional coverage while keeping the model, strict negative-only objective, optimizer, effective batch size, learning-rate schedule, and 6,000-step budget unchanged.

## Exact rule split

The state space remains 16 states, A through P. Each procedural rule is a pair of distinct step values from 1 through 15, interpreted modulo 16. The same 15 primitive values occur in both training and held-out partitions; pair combinations remain disjoint.

| Partition | Odd/odd | Even/even | Mixed parity | Total |
|---|---:|---:|---:|---:|
| Train / validation / in-distribution test | 8 | 8 | 8 | 24 |
| Held-out rules test | 4 | 4 | 4 | 12 |

The parity balance avoids making the held-out split a trivial coarse parity-distribution shift. The data generator validates pair uniqueness, train/held-out disjointness, primitive-value coverage, and parity balance before writing data.

## Dataset allocation

| Split | Rule signatures | Contexts per signature | Total examples |
|---|---:|---:|---:|
| Train | 24 | 48 | 1,152 |
| Validation | 24 | 32 | 768 |
| In-distribution test | 24 | 32 | 768 |
| Held-out rules test | 12 | 32 | 384 |

Every training rule pair has at least 112 reachable ordered start/goal contexts. For each seen pair, 48 + 32 + 32 contexts are allocated disjointly to train, validation, and in-distribution test. For each held-out pair, 32 contexts are allocated to the held-out test. The generator rejects insufficient context pools instead of reusing examples.

Dataset manifest version: procedural-goal-constraints-v3-rule-generalization.
Experiment profile: run32_balanced_rule_composition_v1.

## Fixed model and learning objective

- NCFN architecture unchanged: target configuration has 103,659,376 parameters, width 768, 14 layers, FFN multiplier 2, local kernels 3/9/27, and 27-byte context.
- No Transformer blocks or self-attention are introduced.
- Strict negative-only negative_set_log_odds objective remains unchanged, with mass budget 0.01.
- Every output byte except the explicitly legal next-state byte or bytes remains explicitly forbidden.
- No positive targets, cross-entropy, positive rewards, evaluator answers, or teacher-forced solution paths are sent to the optimizer.
- NAPS, TPU work, and language-corpus training are out of scope.

The objective pushes probability away from forbidden bytes. It does not choose among multiple legal bytes. High legal probability mass is therefore not equivalent to learning a unique correct action.

## Fixed optimizer and training budget

| Setting | Run #32 |
|---|---:|
| Optimizer | AdamW |
| Peak learning rate | 3e-5 |
| Warmup | 100 steps |
| Schedule | Cosine |
| Final LR ratio | 0.15 |
| Weight decay | 0.001 |
| Dropout | 0.05 |
| Microbatch | 4 |
| Gradient accumulation | 2 |
| Effective batch | 8 |
| Optimizer steps | 6,000 |
| Nominal example presentations | 48,000 |
| Approximate passes over 1,152 training examples | 41.67 |
| Gradient clipping | 1.0, held fixed |
| Precision | FP32, AMP disabled |
| Validation / checkpoint-selection interval | 200 steps |
| Full train/ID/held-out diagnostic interval | 600 steps |
| Periodic optimizer checkpoints | 1,500 steps |

Gradient clipping stays at 1.0 in this run to avoid confounding the data-diversity experiment. The trainer records whether each step was clipped and an estimated global clip scale. A separate controlled clipping ablation can follow after the generalization result is known.

Uniform epoch-shuffled sampling remains unchanged. Zero-gradient batches are counted explicitly. If a batch has no active constraint and produces no gradient, the trainer correctly skips the optimizer update rather than allowing stale Adam momentum to move parameters. No positive or fabricated labels are introduced, and no loss-aware resampling is added to this controlled experiment.

## Evaluation and checkpoint selection

Validation is measured every 200 steps for checkpoint selection. Full train, in-distribution test, and held-out-rule diagnostics run every 600 steps to keep expanded evaluation cost bounded. The trainer reports overall top-1 legal rate, legal-state probability mass, forbidden-set mass, out-of-alphabet mass, entropy, output-class diversity, per-rule accuracy and mass, macro-average rule accuracy, worst-rule accuracy, across-rule standard deviation, ten-bin confidence calibration, expected calibration error (ECE), and Brier score.

The legacy top1_confidence_accuracy_gap field remains for compatibility, but is explicitly documented as mean per-example absolute confidence/correctness error. It is not ECE.

Checkpoint selection is validation-only and uses the lowest validation negative-set loss. The trainer continuously saves the corresponding model weights to checkpoint_best_validation.pt and writes its step and score to best_validation.json. Held-out and in-distribution test metrics are diagnostics only and must not select checkpoints.

## Runner completion budget

Run #31 was stopped at the one-hour procedural Kaggle limit after 5,745 steps, before the configured 6,000. Run #32 increases the procedural Kaggle timeout to 5,400 seconds (90 minutes), while the GitHub Actions job remains bounded at 180 minutes. This is a longer bounded window, not a guarantee of worker allocation or completion.

## What counts as a meaningful outcome

The primary generalization summary is held-out macro per-rule top-1 legality and the per-rule distribution, with example-weighted held-out accuracy and legal probability mass reported alongside it.

A useful result should improve held-out performance across multiple rules, avoid a severe worst-rule collapse, preserve validation and in-distribution performance, maintain output diversity and low out-of-alphabet mass, and show a sensible validation trajectory. Held-out metrics remain untouched for checkpoint selection.

One seed is diagnostic only. Any broad claim of rule-generalization improvement should be repeated across at least three independent seeds.

## Explicit non-goals

- Do not launch the 100M-parameter natural-language main training run.
- Do not switch to TPU; the current TPU path is profile-only.
- Do not change NCFN architecture, strict negative-only objective, optimizer settings, learning rate, gradient clipping, or sampling policy in this run.
- Do not interpret finite-state task performance as evidence of language learning or general intelligence.
- Do not merge the open research PR automatically.

## Manual launch settings

After software CI passes, the user can manually run the Kaggle workflow with:
- Branch: research/negative-objective-diagnostics
- Mode: procedural
- Research dataset ID: blank
- Full-training confirmation: false

This commit only prepares the Run #32 source and tests. No Kaggle job is submitted.