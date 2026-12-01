# Negative-constraint objective matrix v1

**Status:** preregistered; not yet executed  
**Benchmark:** Run #35, 32-state procedural shortest-path constraints  
**Purpose:** test whether the central negative-only learning result survives objective changes and independent initialization seeds.

## Research question

Can NOL learn the local next-state exclusion task from negative constraints alone, and does the result transfer to held-out combinations of already-seen primitive step values?

This is a finite-state diagnostic, not a language-model or general-reasoning benchmark.

## Fixed benchmark

Use the existing Run #35 dataset without regeneration or edits:

- Dataset profile: `run35_state32_rule_composition_v1`
- Data-generation seed: 1337
- 32-state alphabet
- 24 seen rule signatures and 12 held-out rule combinations
- Train: 6,144 examples; validation: 2,304; in-distribution test: 2,304; held-out test: 1,152
- Every byte outside the oracle-verified shortest-path next-state set is explicitly marked negative.
- No positive answer, solution path, or correct next-state target is present in the optimizer's training arrays. Evaluator files remain separate.

The runner verifies the dataset profile and exact split sizes before creating any jobs. The dataset manifest SHA-256 is recorded in the experiment manifest. After collecting and extracting all three result archives into one directory, use `tools/summarize_procedural_objective_matrix.py --root <directory>` to generate per-seed rows and mean/sample-standard-deviation summaries.

## Conditions

Three objective conditions; all other model, optimizer, clipping, data, batch, and schedule settings are held fixed from `configs/run35_state32_data_scale_gpu.yaml`.

| Condition | Negative-only signal | Purpose |
|---|---|---|
| `negative_set_mass` | Penalize aggregate probability mass assigned to the forbidden set | Historical saturation-prone comparison |
| `negative_set_log_odds` | Penalize forbidden-vs-unmarked set log-odds | Current Run #35 baseline |
| `log_probability_margin` | Apply a per-forbidden-class probability margin | Per-class alternative |

Each condition is run with three independent initialization/training seeds: 1337, 2027, and 3037. The dataset itself remains fixed at seed 1337. Run one objective condition per Kaggle dispatch (three sequential seed runs per dispatch), then repeat for the other two conditions. The complete experiment is nine 6,000-step runs across three dispatches.

The three objectives do not have numerically comparable raw loss scales or identical gradient geometry. Do not rank conditions by training loss. Compare behavioral metrics.

## Preregistered measurements

Primary:
- Held-out-rule top-1 legal accuracy
- Held-out-rule mean forbidden-set probability mass

Secondary:
- In-distribution test top-1 legal accuracy and forbidden mass
- Legal-state probability mass
- Macro-average and worst-rule top-1 legal accuracy
- Output entropy, unique top-1 classes, and maximum top-1 class fraction
- Calibration and gradient/clipping diagnostics
- Change from each seed's own untrained starting metrics

Checkpoint selection uses validation loss for that condition only. In-distribution and held-out test metrics are evaluation-only and must not influence checkpoint selection, training, or hyperparameter changes.

## Interpretation rules

- Improvement on train and in-distribution test, but not held-out combinations: evidence of local constraint learning without compositional transfer.
- Improvement on held-out combinations across seeds, with reasonable output diversity: promising evidence that negative-only constraints support this specific recombination task.
- High confidence with high forbidden mass or collapsed output diversity: failure, even if the objective loss falls.
- No reliable improvement over each seed's untrained starting metrics: no evidence that the tested condition learns this task.
- Large seed-to-seed variation: inconclusive; report the variation rather than selecting the best seed.

Three seeds are a small replication set, not enough for broad statistical claims. A promising result would justify a follow-up experiment, not claims about language learning or general intelligence.

## Execution safeguards

- The runner refuses datasets that do not match the Run #35 profile and exact split counts.
- The Kaggle workflow pins the Run #35 config automatically and exposes one objective condition per dispatch.
- It writes one immutable config per objective/seed and records config and dataset hashes.
- Runs execute sequentially and stop on the first failure.
- Accelerator execution requires the explicit `--confirm_experiment` flag; `--dry_run` performs input validation and prints the nine planned jobs without starting training.
- No language corpus or TPU job is involved in this experiment.
