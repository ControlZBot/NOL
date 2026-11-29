# Procedural experiment matrix (prepared, not launched)

All configs use Run #32's exact v3 dataset contract, seed 1337, model width/depth,
6,000 optimizer steps, batch/accumulation, FP32, gradient clip 1.0, evaluation
cadence, and checkpoint-selection rule unless an explicitly named parameter
changes. Each config writes to a unique output directory. None is automatically
selected by Run #32.

## Objective comparison

Run each config separately against the same generated dataset and seed:

| Config | Objective intervention |
|---|---|
| objective_negative_set_mass.yaml | Aggregate negative-set mass |
| procedural_gpu.yaml | Aggregate negative-set log-odds baseline |
| objective_log_probability_margin.yaml | Per-negative log-probability margin |
| objective_unlikelihood.yaml | Negative unlikelihood |
| objective_per_class_hinge.yaml | Per-class negative hinge |
| objective_log_odds_temperature_1_5.yaml | Log-odds temperature 1.5 |

These objectives have different mathematical scales and, in some cases, different
zero-loss geometry. Matching data, steps, and seed makes the comparison
reproducible but does not make the objectives' effective optimization pressure
identical. Report raw held-out forbidden mass, legal mass, top-1 legality,
macro/worst-rule metrics, calibration, gradient norms, and active fraction;
do not rank by raw training loss across different objectives.

Temperature is an objective-only intervention. Model predictions and reported
probability diagnostics remain computed from unscaled logits.

## Architecture ablations

Four one-component-at-a-time configs remove local multiscale field, prefix
memory, inhibitory stream, or unified constraint field. These are matched
retraining ablations, not inference-time interventions. Compare every ablation
to a full-architecture run with the same data contract and seed.

## Gradient-group learning rates

The trainer now creates named AdamW parameter groups (core, embedding,
inhibitory_stream). The base learning rate follows the Run #32 schedule and
the two named multipliers are applied independently. Two configs test 0.25x
embedding LR and 0.25x inhibitory-stream LR, each in isolation. Keep these
separate from the architecture ablations.

## Rule weighting and curriculum

Run #32's sampler gives each of the 24 training rule signatures exactly 48
examples, so rule counts are already equal. Adding inverse-frequency weights
would be redundant for this dataset and would risk changing the experiment
without evidence. The report now asserts and records this balance.

A difficulty curriculum is intentionally not activated. Use the per-rule
validation curves to identify persistent weak rules first. A rule's top-1 rate
is an observed difficulty measure, not a causal explanation; avoid curriculum
sampling based only on one checkpoint. A follow-up should compare uniform
sampling against a preregistered curriculum using multiple seeds.

## Position diagnostics

The current task places negative labels only at the final context position.
The trainer exports a by-position report, but only for supervised positions;
it explicitly records that all other positions are unlabeled and not scored.
Do not interpret the missing positions as zero error.

## Rule-representation probe

tools/probe_procedural_representations.py extracts final-position activations
from the embedding and every NCFN layer. A separate closed-form ridge readout,
fit only on the training split, predicts the 15 primitive step-membership labels
and 256-byte forbidden-set labels. It reports validation, in-distribution test,
and held-out-composition metrics. It never updates NOL parameters and is not
part of the negative-only objective.

Important limitation: Run #32 contains explicit symbolic rule descriptors in
the context prefix. Decodability from hidden states demonstrates that
information is represented/accessible; it does not demonstrate that NOL inferred
the rules from demonstrations. Run #33 needs a separate demonstration-only
context dataset with the symbolic rule header removed.

## Longer-context plan

Do not change only max_seq_len or pad the 27-byte context to 64/128/256 and
call that long-range learning. The task must require using information from
earlier sequence positions. The next dataset profile should concatenate multiple
negative-only demonstrations and a query, with explicit record boundaries,
verified provenance, and only forbidden-set labels on the query target. No
positive next-state examples, solution paths, or answer targets may enter the
optimizer. Lengths 64, 128, and 256 should be separate controlled profiles,
after the 27-byte baseline is measured.

## Reproducibility

A single seed is diagnostic. The same configs should be repeated at three
independent seeds before broad claims. Run #32 remains unchanged and is not
silently converted into any ablation or objective sweep.
