# Negative-only procedural diagnostic: corrected experiment

## Why the previous run was inconclusive

The first full-vocabulary run removed the out-of-alphabet escape route, but the held-out test still assigned about 83% probability to forbidden states. That result showed failure, but the experiment mixed two separate questions:

1. Can the objective learn local transition exclusions at all?
2. Can the network generalize to rule combinations absent from training?

The old train, validation, and test splits used different rule signatures. A failure on test therefore could not distinguish basic learning failure from compositional generalization failure.

The earlier sampler also generated start/goal pairs independently per split. With a small finite state space and large `per_rule`, contexts could repeat across splits, creating hidden evaluation leakage.

## Changes in this branch

- Train, validation, and in-distribution test now share the same rule signatures but use disjoint start/goal contexts.
- A separate `held_out_test` split contains unseen rule signatures. This isolates rule-composition generalization.
- The finite-state alphabet is expanded to 16 states, providing 240 possible ordered start/goal pairs per rule signature.
- Pair contexts are generated once per rule signature, shuffled, and allocated as disjoint slices. The generator rejects a requested `per_rule` value that would exhaust the unique context pool.
- The GPU notebook uses 64 examples per rule signature: 192 train, 192 validation, 192 in-distribution test, and 192 held-out-rule test examples.
- The diagnostic run is 300 optimizer steps rather than 100, with evaluations every 50 steps.
- The report records starting metrics, training history, and final metrics for train, validation, in-distribution test, and held-out-rule test.
- Evaluation now reports negative-set loss, forbidden mass, legal mass, illegal in-alphabet mass, out-of-alphabet mass, top-1 legality, top-1 confidence, legal-class count, and entropy at the constrained final position.
- A gradient-direction test verifies that the implemented negative-set objective actually pushes probability away from marked classes and toward unmarked classes in a controlled example.

## Interpretation guide

- **Train improves, validation and in-distribution test improve:** evidence that the objective and model learn this finite rule task.
- **Train improves, in-distribution evaluation does not:** likely memorization or insufficient representation/generalization.
- **In-distribution evaluation improves, held-out-rule evaluation does not:** basic exclusion learning works, but compositional rule generalization remains unsolved.
- **None improve:** the current objective, optimizer, or architecture is not learning even this controlled task; do not scale it to language training.

The held-out-rule split is a harder secondary test, not the only pass/fail criterion.

## Scope and limits

This remains a synthetic local next-state legality experiment. It is not pathfinding, language training, or evidence of general reasoning. The objective remains strict negative-only: no positive next-byte targets, cross-entropy, positive rewards, or answer-path supervision are introduced.

No full language-model training is authorized by this experiment. A successful finite-state result would justify further investigation, not establish that negative-only learning can learn natural language.


## Runner integrity safeguard

The first automated attempt at this corrected experiment still mounted the previous Kaggle source version: the CLI had only reported that a new dataset version was being created when the notebook was submitted. The run therefore used the old 100-step configuration and old split design, and its result is not evidence about this branch.

The runner now waits for `kaggle datasets status --format json` to report the dataset version as ready before submitting the kernel. The source archive also contains `BUILD_INFO.json` with the exact Git commit SHA, and the notebook refuses to train unless that SHA matches the value injected by the GitHub workflow. This prevents a stale source mount from silently producing another misleading experiment.

## Result: corrected full-vocabulary run (2026-11-27)

GitHub Actions run [46056112199](https://github.com/ControlZBot/NOL/actions/runs/46056112199) completed the intended 300-step diagnostic on a Tesla T4. The Kaggle notebook verified the mounted source SHA as `cb14ea24bd4ad3226a524954fcac4e26ad60dfd1`. The report is evaluation-only and was not used for checkpoint selection.

Final results:

| Split | Forbidden mass | Legal-state mass | Top-1 legal rate | Top-1 confidence |
|---|---:|---:|---:|---:|
| Train | 87.50% | 12.50% | 12.50% | 99.99% |
| Validation | 86.98% | 13.02% | 13.02% | 99.99% |
| In-distribution test | 87.50% | 12.50% | 12.50% | 99.99% |
| Held-out rules | 90.63% | 9.37% | 9.38% | 99.99% |

The initial held-out forbidden mass was 99.27%, so the model did move probability into the task alphabet. However, the final output entropy was only about 0.00147 nats, and the top-1 confidence was about 99.99%. The model became extremely concentrated while still selecting forbidden outcomes on most examples. Training loss dropped early and then largely plateaued; this is not evidence of successful rule learning.

### Diagnosed optimization failure

The aggregate probability-mass loss uses a global softmax. When nearly all probability has collapsed onto one forbidden class, the derivative of the forbidden mass with respect to that dominant logit approaches zero. The remaining unmarked classes also have near-zero probability, so their gradients become tiny. This creates a saturation trap: the model can remain confidently wrong while the negative-only gradient nearly disappears.

The next bounded experiment changes only the objective geometry. The proposed `negative_set_log_odds` loss penalizes:

`logsumexp(forbidden logits) - logsumexp(unmarked logits)`

against the log-odds threshold implied by the same `mass_budget`. Its zero-loss boundary is mathematically the same forbidden-mass budget, but its group-normalized gradient does not vanish merely because the global softmax has saturated on a forbidden class. It still uses only explicit negative labels and their unmarked complement; it adds no positive target, cross-entropy, reward, or solution-path supervision.

The code adds a regression test comparing gradients at a deliberately saturated example, plus top-1 class-distribution metrics to expose any remaining output collapse. This is a hypothesis to test, not a claim that the new objective will solve the task. The next GPU run should be a matched 300-step objective comparison on the same synthetic splits. Do not start it until the updated CI passes and the user explicitly authorizes another GPU run.


## Follow-up audit findings

The archived run report for run 46056112199 confirms the saturation mechanism quantitatively. With the old set-mass objective, the global gradient norm fell from 0.4818 at step 0 to 0.00130 at step 9 and approximately 0.00010 by step 19, while the evaluated forbidden mass remained about 87.5% on train and 87.0% on validation. The loss oscillated between approximately 4.03 and 4.61 because most examples were fully saturated while a smaller subset had reached the zero-loss region. This is stronger evidence for gradient starvation than the final metrics alone.

A separate evaluation-design issue was found: two of the held-out rule signatures introduced parity-gating semantics that never appeared in training. Those cases were not fair tests of recombining known rule features. The held-out set now uses unseen step-size combinations within the same rule grammar, leaving parity as a future separately trained-and-held-out operator experiment.

The procedural trainer now rejects zero-gradient steps and records AMP scale/update status. Regression coverage also exercises the 254-forbidden/2-unmarked saturated case and checks that a real NCFN negative-only backward pass reaches the embedding, local field, prefix memory, inhibitory stream, unified constraint field, field projection, feed-forward path, and final normalization.


The archived step trace also shows abrupt update instability: gradient norms rose from 0.48 at step 0 to 14.30 at step 6, then fell to 0.00228 at step 7 as the batch loss jumped to 4.605 (the near-saturated forbidden-mass ceiling). This supports reducing the procedural diagnostic peak learning rate from 1e-4 to 3e-5 and extending warmup from 20 to 30 steps for the next log-odds run. This is a conservative optimization adjustment motivated by the observed trace, not a proven fix; the next run must log gradient norms and forbidden/legal mass together.

## Next controlled diagnostic: balanced rule recombination

Run #28 established that the log-odds objective can make gradual progress without the
old global-softmax saturation failure, but the original dataset used only three seen
step-size pairs. The next diagnostic changes the procedural rule split while retaining
the same optimizer-step budget, model, objective, and approximately the same sample
count.

- Seen pairs: (1,2), (2,3), (3,4), (4,5), (5,6), (1,6).
- Held-out pairs: (1,3), (2,4), (3,5), (4,6), (1,5), (2,6).
- Every primitive step value 1 through 6 occurs exactly twice in each group.
- Train, validation, and in-distribution test each contain 6 × 32 = 192 examples;
  held-out-rule test also contains 6 × 32 = 192 examples.
- This matches the prior 192-example training-set size while doubling the number
  of seen rule signatures from three to six.
- The objective remains strict negative-only negative_set_log_odds; no positive
  target, answer path, reward, or cross-entropy is added.
- Held-out-rule metrics are now recorded at every evaluation interval. They are
  evaluation-only and must not affect gradients, optimizer settings, or checkpoint
  selection.

This is a controlled test of whether broader exposure to primitive rule values and
more seen combinations improves transfer to unseen pairings. It is not evidence of
general reasoning or language learning. Do not launch the GPU run until CI passes
and the user explicitly authorizes it.


## Extended Run #31 plan (2026-11-28)

The next GPU diagnostic extends the training horizon because the previous
1,000-step ceiling did not establish whether the measured trend had plateaued.
The extended run is still an experiment, not main language-model training.

### Data coverage

- Six seen rule signatures and six held-out recombinations remain unchanged.
- Each seen rule signature has 240 reachable, distinct start/goal contexts.
- Allocate 176 contexts per seen signature to training, 32 to validation, and
  32 to the in-distribution test. This uses all 240 contexts without overlap.
- Training therefore contains 6 × 176 = 1,056 unique contexts.
- Validation and in-distribution test each contain 6 × 32 = 192 examples.
- Held-out-rule test contains 6 × 32 = 192 examples and remains unseen by the
  optimizer.
- Held-out metrics remain evaluation-only and cannot control optimizer updates
  or checkpoint selection.

### Longer optimization horizon

- 6,000 optimizer steps, with effective batch size 8 (microbatch 4 × accumulation 2).
- 48,000 nominal training-example presentations, approximately 45.45 passes
  through the 1,056 unique training contexts.
- Peak learning rate 3e-5, 100-step linear warmup, then cosine decay to 15% of peak.
- Dropout 0.05 and AdamW weight decay 0.001 are mild regularization hypotheses,
  not established improvements.
- Evaluate all four splits every 200 steps; save optimizer/model checkpoints
  every 1,500 steps.
- Record gradient-group norms every 50 steps to reduce diagnostic GPU
  synchronization overhead.
- The report records the configured optimizer-step count, unique training
  contexts, effective batch size, nominal example presentations, approximate
  dataset passes, and learning-rate endpoints.
- The Kaggle collector retains test_report.json, metrics.jsonl, and
  data_contract.json so the step-by-step trace is available alongside final
  metrics when the output files are published.

### What this run can establish

The longer horizon can reveal whether in-distribution and held-out performance
continue improving after step 1,000, plateau, or deteriorate. The larger
training split removes unused contexts from the finite rule-pair pool. Neither
change guarantees better results: longer optimization may overfit, and mild
regularization may help or hurt. Keep the 70% held-out accuracy and other
readiness gates as measured criteria, not promised outcomes.

This experiment still does not establish language learning. The 100,000-step
main run is a separate, corpus-dependent milestone and remains blocked until
the full natural-language data, rights review, negative-label audit, target
preflight, and checkpoint-resume requirements pass.

### TPU readiness boundary

The current TPU notebook path is profile-only. Eight-core TPU training,
distributed optimizer synchronization, XLA-specific checkpoint/restart, and
measured TPU memory/throughput have not been implemented or verified. A
100,000-step TPU run must not be scheduled until those engineering gates pass.
