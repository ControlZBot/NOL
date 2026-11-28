# Run #33 design: contextual constraint inference from negative demonstrations

Status: design specification only. No generator, configuration, or launch is
enabled by this document.

## Question

Can NOL transfer a constraint to a new query when the context contains
forbidden-only examples, rather than a symbolic header that directly names the
transition steps?

## Proposed record

A context is a sequence of structured byte records:

- Demonstration header: source state and goal state.
- Demonstration negatives: an explicit list of forbidden next-state bytes.
- Query header: a new source and goal, without the rule-step descriptor.
- Query supervision: the query's explicitly forbidden next-byte set only.

The demonstration records contain no legal successor, positive action, next
state, route, or solution path. The optimizer receives only the query negative
set. Demonstrations are generated from independently sampled contexts under
the same hidden rule family.

## Leakage controls

1. Keep each rule signature and demonstration-context family in a documented
   split manifest.
2. Hold out rule combinations for compositional transfer; separately reserve a
   test where rule families are absent from training if reachable support
   allows it.
3. Ensure query contexts never occur among demonstrations or other splits.
4. Keep evaluator-only shortest paths and legal-set metadata out of the training
   loader and optimizer.
5. Hash every generated record and preserve the generator seed.
6. Verify forbidden sets against the formal transition rules before writing.
7. Do not treat unobserved moves as forbidden unless the formal generator
   explicitly certifies them as invalid.
8. Keep demonstration construction byte-level and deterministic; version the
   serialization format.

## Length schedule

Build semantically meaningful contexts at 64, 128, and 256 bytes by varying the
number of prior demonstrations, not by padding. Each length profile is a
separate dataset contract and configuration. Measure whether performance depends
on relevant demonstrations far back in the context by adding controlled
position/permutation tests.

## Evaluation

Report in-distribution and held-out rule combinations separately, plus
per-rule forbidden mass, legal mass, top-1 legality, entropy, calibration,
context-ablation deltas, and performance as the relevant demonstration moves
farther from the query.

This is still a finite formal-task experiment. It can test contextual
constraint transfer; it cannot establish natural-language learning or general
reasoning.

## Gate

Do not launch until the data generator, data audit, split-leakage tests, NOL-only
optimizer contract, and CPU smoke test all pass.
