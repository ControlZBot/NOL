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
