# Run #34 — Run #31 recipe with adaptive gradient clipping

## Purpose

Run #31 achieved strong in-distribution procedural legality but weak held-out rule performance. Its global gradient-norm threshold of 1.0 clipped approximately 98.7% of updates. Run #33 also clipped every update under the same global threshold. These observations justify testing a parameter-relative clipping method; they do not prove global clipping caused the generalization failure.

Run #34 keeps the NOL architecture, strict negative-only objective, optimizer, learning-rate schedule, and FP32 precision from the successful procedural line while changing the clipping method only.

## Dataset and comparison caveat

This profile uses the current v3 balanced rule-composition dataset from the Run #32 pipeline: 24 seen rule pairs and 12 held-out recombinations. It does **not** reproduce Run #31's original six-seen/six-held-out split. Results should therefore be compared with Run #31 as contextual evidence, not as a perfectly paired ablation.

Expected v3 split sizes are 1,152 train, 768 validation, 768 in-distribution test, and 384 held-out test examples.

## Fixed recipe

- NCFN: 103,659,376 parameters, width 768, 14 layers, FFN multiplier 2, kernels 3/9/27, context length 27.
- Objective: strict negative-only `negative_set_log_odds`, mass budget 0.01.
- AdamW: peak LR 3e-5, betas (0.9, 0.95), epsilon 1e-8, weight decay 0.001.
- Effective batch: microbatch 4 × accumulation 2.
- 6,000 optimizer steps; 100-step warmup; cosine schedule; minimum LR ratio 0.15.
- FP32; AMP disabled.
- Validation every 200 steps; full train/ID/held-out diagnostics every 600; resumable checkpoints every 1,500.

## Clipping change

Replace global norm clipping at 1.0 with parameter-wise adaptive gradient clipping (AGC):

- Relative threshold factor: 0.01.
- Parameter-norm floor: 1e-3.
- Skip one-dimensional bias and normalization parameters.
- Record pre/post global gradient norm, number/fraction of eligible tensors clipped, mean/minimum clip scale, and module-level gradient norms.

AGC clips each eligible tensor relative to its own parameter norm, avoiding a single global threshold whose behavior depends strongly on total model size. It is an experiment, not a guaranteed improvement.

## Interpretation

A successful run must show finite gradients, optimizer updates, sensible per-tensor clip fractions/scales, and improvement in validation and held-out legality without output collapse. Report top-1 legal accuracy, legal/forbidden probability mass, out-of-alphabet mass, per-rule macro/worst accuracy, and output diversity.

Do not claim the clipping issue is fixed solely because the run completes. Compare the observed AGC diagnostics with Run #31/#33 global-clipping diagnostics. Held-out metrics remain evaluation-only and cannot select checkpoints.

This is a bounded procedural experiment, not the natural-language main training run. Do not start the main run or merge PR #7 automatically.
