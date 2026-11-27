# NOL run #31 diagnostic and main-training readiness plan

## Purpose

Run #31 is a procedural, goal-conditioned, strict negative-only diagnostic. It is not natural-language pretraining and does not authorize the 103.66M-parameter main run. The optimizer receives only corrupted/task context and explicitly forbidden byte IDs. Evaluator-only legal answers and paths remain outside optimizer inputs.

## Run #31 configuration

- Six seen rule signatures for train/validation/in-distribution test; six held-out recombinations for held-out-rule evaluation.
- 96 unique training contexts per seen rule signature: 576 optimizer examples total.
- 32 unique examples per rule for validation, in-distribution test, and held-out-rule test: 192 each.
- Contexts remain disjoint across splits; held-out rule signatures remain unseen during training.
- Full 103.66M NCFN, width 768, 14 layers, 27-byte procedural context.
- Strict negative_set_log_odds objective, mass budget 0.01, FP32.
- Batch 4, gradient accumulation 2, 1,500 optimizer steps, warmup 30, learning rate 3e-5.
- Evaluate every 100 steps; save checkpoints every 500 steps.
- 12,000 sample presentations over 576 examples, approximately 20.8 passes. Run #30 had 8,000 presentations over 384 examples, also approximately 20.8 passes.

## Measurements

Record at initialization, every evaluation checkpoint, and final:
- training, validation, in-distribution test, and held-out-rule test;
- top-1 legal rate, mean legal probability mass, mean forbidden-set probability mass;
- out-of-alphabet probability mass and illegal-in-alphabet mass;
- confidence, confidence-versus-correctness gap, entropy and quantiles;
- unique top-1 classes and maximum class fraction;
- per-rule sample count, top-1 legal rate, legal/forbidden/out-of-alphabet mass, unique outputs, and maximum class fraction;
- optimizer loss, gradient norms by module, update-applied flag, and learning rate.

Held-out metrics remain evaluation-only. They must not be used for gradients, adaptive optimizer control, or checkpoint selection.

## Proposed readiness gates

These are project engineering gates for the procedural benchmark, not universal scientific thresholds.

| Metric | Initialization reference | Required final result |
|---|---:|---:|
| Held-out top-1 legal rate | Random-init reference; usually near 0% | >=70% |
| Held-out forbidden-set mass | Near 99% under a roughly uniform 256-way head | <=10% |
| Held-out legal-state mass | Near 1% or less initially | >=90% |
| Held-out out-of-alphabet mass | Roughly 93.75% for a uniform 256-way head with 16 in-alphabet bytes | <=1% |
| Validation top-1 legal rate | Measured, not assumed | >=75% |
| In-distribution test top-1 legal rate | Measured, not assumed | >=75% |
| Train-to-held-out top-1 gap | Not meaningful before learning | <=15 percentage points |
| Held-out output diversity | Random-init reference | >=12 distinct classes, max class fraction <=20% |
| Confidence calibration gap | Measured at initialization | <=10 percentage points |
| Reproducibility | One seed is diagnostic only | All primary gates repeated across 3 independent seeds |

The initialization values above are theoretical uniform-head references, not promised exact measurements. The actual randomly initialized model's baseline must be recorded from the run itself. Legal-state mass and forbidden-set mass should sum to approximately 100%; out-of-alphabet mass is a subset of forbidden mass, not an additional disjoint category.

A result is not ready merely because training accuracy or loss looks good. Held-out generalization and output validity are the primary gates.

## Interpretation of run #31

Run #31 changes training-set size and total optimizer steps together while preserving approximately the same number of passes through the data. Its purpose is to test whether a larger unique sample pool improves generalization with richer per-rule diagnostics. It is still a single-seed diagnostic, not final proof.

If training and in-distribution metrics improve but held-out rules do not, do not increase steps blindly. Investigate rule-composition generalization, objective underdetermination, and output distribution before another training-scale increase.

## Main natural-language training data: current blocker

The full natural-language corpus is not ready.

- The repository contains a shortlist of 31 candidate works.
- Zero candidate editions have completed rights review; none is approved for the research corpus.
- There is no approved 30-document source manifest and no audited 100,000-sample, 1,024-byte natural-language dataset.
- The intended first corpus requires at least 30 independent documents, exact-edition rights review for Romania/EU with an appropriate adult reviewer, complete provenance records, document-level splits before corruption generation, and a successful strict dataset audit.
- Candidate listings or US public-domain labels do not establish that an edition is usable in Romania/EU.
- The intended dataset builder target is 100,000 samples at 1,024 bytes, with approximately 80/10/10 document-level train/validation/test splits. Actual counts must be taken from the generated manifest.

## Main-training go/no-go

Do not start the 10,000-step 103.66M natural-language run until:
1. Run #31's source changes pass full CI and the GPU experiment completes.
2. Procedural gates are met and replicated across three seeds.
3. At least 30 independent source documents have completed exact-edition Romania/EU rights review with an adult reviewer.
4. The full natural-language dataset is prepared and its provenance, split independence, corruption-family balance, fallback rate, and leakage audits pass.
5. The 103.66M target GPU profile and checkpoint-resume tests pass on the exact final commit.
6. The user explicitly authorizes the main run.

NAPS is outside the scope of run #31.
