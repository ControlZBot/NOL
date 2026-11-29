> **Historical note:** This file preserves the v0.6-alpha research snapshot. It predates the unified NCFN field and the Run #34 / Run #35 procedural experiments. For current status and verified results, use [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) and [docs/RUN_34_35_RESULTS.md](docs/RUN_34_35_RESULTS.md).

# NOL-100 research notes — v0.6-alpha

## Research stance

NOL-100 is not being developed as a conventional LLM whose intermediate quality is judged by standard language-model benchmarks. The architecture is a custom causal field system. Its internal behavior, stability, constraint transfer, and eventual end-to-end capabilities are the relevant objects of study. External comparisons, if ever useful, belong to a separate finished-system evaluation and are not development gates.

## Strict definition of negative-only

- Fresh random initialization.
- Every optimizer loss term is a penalty on explicitly designated negative events.
- No positive token target, teacher-forced clean continuation, next-token cross-entropy, preference reward, or positive fine-tuning.
- A clean text corpus is used only offline to construct corruption examples. The optimizer receives only corrupted inputs, negative target IDs at changed positions, and masks.
- Validation is negative-only. No clean-data metric is allowed to select checkpoints in strict runs.

## Architecture hypothesis: NOL Constraint-Field Network (NCFN)

The model is deliberately non-Transformer and has no attention layers.

1. Byte embedding initializes a sequence of state vectors.
2. Multi-scale causal depthwise filters create local field responses at several receptive fields.
3. Gated prefix associative memory aggregates past state information via cumulative sums.
4. An inhibitory stream constructs a learned proposal and gate, then is explicitly subtracted from local and memory fields.
5. A nonlinear field projection and gated channel update refine the state.
6. A byte readout supplies candidate continuation scores, allowing the negative objective to penalize marked continuations.

Target configuration: width 768, 14 field layers, FFN multiplier 2, local kernels 3/9/27, fixed 257-symbol input vocabulary (256 bytes + BOS) and 256-byte-only output vocabulary, context 1,024 bytes. Verified instantiated count: **99,761,664 trainable parameters**. There are zero `MultiheadAttention` modules.

This is a research architecture, not a claim of novelty or superiority. A literature review is still needed before claiming originality. Full equations are in `ARCHITECTURE.md`.

## Primary objective

`L_margin = mean(relu(log P_theta(y_negative | context) - log(margin)))`

With 256 output symbols, initial margin is `0.5 / 256`. The hinge gives a nonzero gradient near uniform random initialization while ceasing to penalize a negative continuation once its probability falls below the margin. This is an engineering hypothesis and must be compared to the classic unlikelihood ablation.

Classic unlikelihood:

`L_unlikelihood = mean(-log(1 - P_theta(y_negative | context)))`

Both objectives are negative-only. Neither selects or rewards a correct alternative. Softmax redistribution can still make other outcomes relatively more probable; that is not equivalent to positive supervision. Negative-only does not mean each scalar weight must monotonically decrease: gradient descent can move individual weights in either numeric direction while reducing the negative penalty.

## Data protocol

- Obtain legally usable public-domain plain-text documents.
- Record provenance and license review separately.
- Split source documents into train/validation/test before generating corruptions.
- Train corruption families: substitution, repetition, splice.
- OOD validation families: shuffle, reverse.
- Test split: a mixture, sourced from test-only documents.
- Save corrupted token arrays, negative masks, and source/corruption metadata only.
- The exact byte positions changed by the generator are the only positions marked as negative.

Potential failure: synthetic corruption is not semantic invalidity. A changed byte can remain a valid continuation. This dataset tests negative constraint learning against controlled perturbations, not general language understanding.

## Internal evaluation (not conventional LLM benchmarking)

1. Negative constraint reduction on held-out documents.
2. Transfer from seen to unseen corruption families.
3. Context-conditioned suppression rather than global suppression of byte IDs.
4. Causal invariance to future-token changes.
5. Feature effective rank, active channels, feature norm, output entropy.
6. Parameter/gradient stability and representation collapse.
7. Multiple fresh random seeds and fixed training budgets.

A reduction in training negative probability alone is not success. A strong result requires held-out constraint transfer and non-collapsed, context-sensitive internal states. Generation tests are diagnostic only and must not be interpreted as proof of language competence.

## Known theoretical limitation

A set of forbidden events does not uniquely determine a desired distribution. Many uninformative distributions can avoid a finite set of negatives. A model can satisfy a negative objective by becoming repetitive, random, or degenerate. The architecture may impose useful inductive biases, but it does not remove this underdetermination. This is the central scientific risk rather than an implementation detail.

## Current implementation validation

The local framework passes 25 unit tests. The 99,761,664-parameter NCFN and three full-size component ablations instantiate and report parameter counts. The complete target model completed a 16-position CPU forward/backward smoke pass with finite gradients and a separate one-example negative-only SGD update at 8 positions that reduced the marked byte probability from 0.0027223 to 0.0026693. The 99.76M target has not been trained at the full 1,024-position context. A 250,176-parameter CPU smoke configuration completed 20 training steps at 1,024-byte context, and its checkpoint resumed from step 10 with exactly 20 unique metric rows. The tiny smoke counterfactual test did not favor the original byte (2/12 pairs); this is not meaningful evidence about the 100M model, but it is recorded without filtering.

No 100M GPU training has been run yet. The code path is ready for accelerator profiling, not evidence that the learning hypothesis works.

## Immediate next work

- Validate the data generator with document-level split tests.
- Run smoke training end to end.
- Profile actual Kaggle GPU throughput and memory.
- Add context-specific evaluation and per-layer inhibition/state diagnostics.
- Compare negative objectives as separate runs, never blended in one run.
- Only then allocate 100M GPU time.


## v0.6 engineering controls

Research runs now require at least 30 unique source documents by default. The dataset auditor verifies source/donor provenance, metadata-to-mask consistency, OOD-family isolation, document split separation, and stored-array integrity. Training records a manifest fingerprint and refuses resume if the dataset, model, objective, optimizer, or seed changes. A matched full-scale unlikelihood objective ablation is available. These controls improve experimental validity; they do not resolve the underdetermination of negative-only learning.
