# NOL-100 v0.7 research proposal: aggregate negative-set constraints

## Why investigate this

The current per-class hinge objective penalizes each marked negative class when
its probability exceeds a margin. With `k` marked negatives and per-class
margin `m`, the total probability assigned to the marked set can still be as
large as roughly `k*m` while every individual term is inactive. Conversely,
when many negatives are sampled, summing per-class losses changes gradient
scale with the number of sampled negatives. This makes comparisons across
corruption families and mask densities harder to interpret.

This proposal adds an **alternative objective**, not a replacement, and keeps
the defining constraint: no clean token target, positive label, teacher
forcing objective, or reward for a specific alternative is introduced.

## Candidate objective

For context `x` and a set of marked negative classes `N(x)`:

`L_set(x) = relu(log(sum_{j in N(x)} P(j|x)) - log(epsilon))`

where `epsilon` is the tolerated aggregate probability mass for the marked set.
The objective constrains the *set* rather than each class independently. It
still cannot tell the model which unmarked class is correct; softmax
normalization means gradients may redistribute mass among unmarked classes,
but none is designated as a target.

## Important caveat

This does not solve the semantic-negative problem. Corrupted bytes may still be
valid continuations. A set-mass objective can be more internally coherent while
optimizing bad labels more consistently. Dataset validity remains a separate
research bottleneck.

## Required controlled comparison

Run the existing per-class hinge and set-mass objective on identical:

- initial checkpoints (paired seeds),
- document-level train/validation/test splits,
- negative masks and corruption schedule,
- optimizer, batch order, token/context budgets, and update count.

Tune each objective only on the validation split. Keep the final test split
sealed until the objective and checkpoint-selection procedure are frozen.

## Measurements

Report per seed, not only pooled means:

1. aggregate probability mass on marked negatives;
2. per-negative probability distribution and maximum negative probability;
3. held-out ID and OOD negative-set mass;
4. calibration against the uniform baseline and a no-training baseline;
5. entropy and effective support of the output distribution;
6. gradient norm before clipping and clipping frequency;
7. loss by corruption family and by negative-set cardinality;
8. context-specificity controls (same negative set under matched vs mismatched contexts);
9. representation and inhibitory-stream intervention diagnostics;
10. variance across at least three seeds.

Do not use conventional language-model benchmarks as interim gates. They do
not test the intended negative-only mechanism and are not the project objective.

## Go/no-go criteria for a GPU pilot

A short pilot is justified only after:

- the objective passes numerical and gradient tests;
- data audit confirms document isolation and provenance;
- no clean target leaks into the optimizer path;
- all objective variants use identical data and update budgets;
- resume tests reproduce sample order and optimizer state;
- a disposable synthetic profile records peak memory and step time;
- checkpoint and final-test isolation are verified.

A successful software pilot is not evidence of learned capability. Any claim of
learning requires multi-seed held-out results against explicit baselines.

## Current status

The aggregate set-mass objective is now integrated into the training loop
through `objectives/set_mass.py`. The existing data format still yields
singleton negative sets, so multi-negative group learning is not yet exercised
by the trainer. The synthetic geometry probe uses arbitrary multi-class masks
to inspect the general mathematical objective, not model training.

## Geometry probe result (synthetic logits, not training)

`experiments/objective_geometry.py` evaluates uniform 256-class logits with
negative-set sizes 1, 2, 4, 8, 16, 32, 64, and 128. It confirms an important
threshold mismatch: with aggregate budget 0.01, the set-mass objective is
inactive for 1 and 2 negatives because their total uniform mass is below 1%.
The per-class baseline with margin 0.5/256 is active even for one negative.
For cardinalities 4 and above, uniform logits make the two objectives' gradient
norms equal under the current *mean-per-marked-class* baseline. This is a
symmetry result, not evidence that the objectives are generally equivalent.

Therefore, a paired training comparison must not treat `epsilon=0.01` as a
neutral translation of the per-class margin. We should run at least two
aggregate-budget policies:

- fixed aggregate budget (tests a fixed forbidden-set probability ceiling);
- cardinality-aware budget, explicitly declared before training (tests a
  threshold tied to negative-set size).

Report the fraction of positions with zero loss as well as mean loss; otherwise
an aggregate objective can appear stable simply because many examples are
below its activation threshold. The deterministic probe output is saved in
`objective_geometry.json`.
