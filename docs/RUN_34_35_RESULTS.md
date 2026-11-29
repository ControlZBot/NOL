# Synthetic experiment results: Run #34 and Run #35

**Evaluation scope:** finite-state next-state legality under explicitly supplied symbolic rule descriptors.  
**Model:** NOL Constraint-Field Network, 103,659,376 parameters.  
**Objective:** strict negative-set log-odds, forbidden-mass budget 0.01.  
**Seeds:** 1337 for both runs; one seed each, so these are diagnostic observations rather than replicated findings.

These experiments did not train on natural language and did not provide positive next-state targets. The evaluator's legal-state set was used only for evaluation; optimizer inputs contained the declared negative sets.

## Summary comparison

| Metric | Run #34 (16 states) | Run #35 (32 states) |
|---|---:|---:|
| Unique training contexts | 1,152 | 6,144 |
| Validation examples | 768 | 2,304 |
| In-distribution test examples | 768 | 2,304 |
| Held-out-rule examples | 384 | 1,152 |
| Optimizer updates | 6,000 | 6,000 |
| Approximate training-set passes | 41.67 | 7.81 |
| Train top-1 legal accuracy | 63.28% | 60.74% |
| Validation top-1 legal accuracy | 27.47% | 57.38% |
| In-distribution top-1 legal accuracy | 29.04% | 57.68% |
| Held-out top-1 legal accuracy | 24.48% | **14.58%** |
| Held-out forbidden probability mass | 76.38% | **86.32%** |
| Held-out legal-state probability mass | 23.62% | **13.68%** |
| Held-out out-of-alphabet mass | 0.23% | 0.12% |
| Held-out confidence/correctness gap | 55.73 pp | **69.11 pp** |

The confidence/correctness gap is mean top-1 confidence minus top-1 correctness rate; it is a simple aggregate calibration diagnostic, not a full calibration analysis.

## Run #34 — 16-state baseline

Run #34 used 24 seen rule-pair signatures and 12 held-out recombinations, with 48 unique training contexts per seen signature. It completed all 6,000 optimizer updates on a Kaggle Tesla T4.

| Split | Top-1 legal accuracy | Forbidden mass | Legal-state mass | Out-of-alphabet mass |
|---|---:|---:|---:|---:|
| Train | 63.28% | 42.36% | 57.64% | 0.16% |
| Validation | 27.47% | 74.32% | 25.68% | 0.25% |
| In-distribution test | 29.04% | 73.35% | 26.65% | 0.27% |
| Held-out rules | 24.48% | 76.38% | 23.62% | 0.23% |

The best validation checkpoint was selected at step 2,599 using validation negative-set loss. Test splits were not used for checkpoint selection.

The workflow then failed in the separate representation-probe stage because the notebook subprocess could not import the `architecture` package. The training report and metrics had already been written and collected. Thus, Run #34 is a completed training experiment with an incomplete post-training workflow, not a successful end-to-end workflow.

- [Run #34 GitHub Actions record](https://github.com/ControlZBot/NOL/actions/runs/46203131028)
- [Run #34 collected artifact](https://github.com/ControlZBot/NOL/actions/runs/46203131028/artifacts/15288289779)

## Run #35 — 32-state scale-up

Run #35 kept the Run #34 architecture, objective, optimizer, learning-rate schedule, clipping recipe, precision, seed, and 6,000-update budget fixed. It changed the state-space size and the number of unique contexts.

| Split | Samples | Top-1 legal accuracy | Forbidden mass | Legal-state mass | Out-of-alphabet mass |
|---|---:|---:|---:|---:|---:|
| Train | 6,144 | 60.74% | 43.42% | 56.58% | 0.13% |
| Validation | 2,304 | 57.38% | 46.09% | 53.91% | 0.13% |
| In-distribution test | 2,304 | 57.68% | 45.94% | 54.06% | 0.13% |
| Held-out rules | 1,152 | 14.58% | 86.32% | 13.68% | 0.12% |

Additional observations:

- The best validation checkpoint was selected at step 5,999 using validation negative-set loss. Test splits were not used for checkpoint selection.
- 31 of the 32 state symbols appeared as top-1 predictions on the held-out split. The largest single top-1 class accounted for 6.34% of held-out predictions.
- Mean held-out top-1 confidence was 75.08% while top-1 correctness was 14.58%, a 69.11 percentage-point gap.
- No optimizer step had a zero gradient. At least one eligible parameter tensor was clipped on each of the 6,000 steps; the mean fraction of eligible parameter tensors clipped was 34.94%.
- The post-training representation probe completed. It is a separate evaluation-only ridge readout and does not update NOL parameters. Since the task places symbolic rule descriptors directly in the input, probe decodability is not evidence that NOL inferred the rules from demonstrations.

- [Run #35 GitHub Actions record](https://github.com/ControlZBot/NOL/actions/runs/46286393690)
- [Run #35 collected artifact](https://github.com/ControlZBot/NOL/actions/runs/46286393690/artifacts/15323637621)

## Interpretation

Run #35 improved validation and in-distribution top-1 legality by roughly 28 percentage points relative to Run #34. However, held-out-rule top-1 legality fell by roughly 9.9 percentage points, held-out forbidden mass rose by roughly 10 percentage points, and confidence calibration worsened.

The 32-state model therefore learned behavior that transferred better to unseen contexts within seen rule signatures, but it did not compose the rules reliably when the rule-pair signature itself was held out. The current evidence points to compositional generalization and confidence calibration as major failure modes.

This does not prove that the architecture is incapable of learning such behavior. It also does not justify expecting that longer training, more parameters, or a new objective will solve it. Those are hypotheses that require controlled experiments.

## Limitations

1. Each run used one seed. Results may be seed-sensitive.
2. The benchmark is synthetic and finite-state, with a known evaluator grammar.
3. The task context is 27 bytes, not a 1,024-byte natural-language context.
4. Rule descriptors are explicit in the input; this is not the Run #33 demonstration-only inference setup.
5. The benchmark's legal-state set is a task-level evaluation concept. The objective only penalizes explicit negatives; it does not positively reward a particular legal symbol.
6. No language-model capability can be inferred from these numbers.
