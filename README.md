# Negative-Only Learning (NOL)

NOL is a sequence-learning framework built around negative-only supervision. During optimization, the model is penalized for assigning probability to continuations marked as negative. It is not given a correct next-token target or a reward for selecting a preferred alternative.

The current network design is the **NOL Constraint-Field Network (NCFN)**, a causal, byte-level architecture built from multi-scale local filters, prefix associative memory, and a subtractive inhibitory pathway.

## NCFN architecture

NCFN processes byte sequences using the following components:

1. **Byte representation** — The input vocabulary contains 256 byte values and a beginning-of-sequence symbol. The output layer predicts over the 256 byte values.
2. **Multi-scale causal field** — Depthwise causal filters with kernel widths of 3, 9, and 27 capture local patterns over different ranges.
3. **Prefix associative memory** — Gated values are accumulated with causal prefix sums to form a history-dependent state without self-attention.
4. **Inhibitory pathway** — A learned proposal and gate produce an explicit contribution that is subtracted from the field.
5. **Gated field update** — Nonlinear projection, channel gating, residual updates, and RMS normalization update the sequence representation.
6. **Unified constraint field** — A low-rank causal subsystem combines multi-timescale memory, conflict sensing, relationship propagation, predictive state, feature-group competition, resonance, and consolidation.

NCFN does not use Transformer blocks or self-attention. An explicit relational-closure utility supports controlled symmetry/transitivity experiments; it is not natural-language parsing and does not provide optimizer targets.

### Reference configuration

| Parameter | Value |
|---|---:|
| Model width | 768 |
| Field layers | 14 |
| Feed-forward expansion | 2× |
| Maximum sequence length | 1,024 bytes |
| Input vocabulary | 257 |
| Output vocabulary | 256 |
| Local filter kernels | 3, 9, 27 |
| Trainable parameters | 103,659,376 |

## Negative-only objective

The baseline objective penalizes probability assigned to a marked negative continuation when it exceeds a specified margin:

\[
\mathcal{L}_{neg}
=
\operatorname{mean}
\left[
\max\left(0,\log P_\theta(y_{neg}\mid x)-\log m\right)
\right]
\]

Here, \(x\) is the available context, \(y_{neg}\) is a continuation labelled as negative, and the baseline margin is:

\[
m = \frac{0.5}{256} = 0.001953125
\]

The loss specifies which events should be suppressed. It does not designate any unmarked event as correct, and it does not directly reward probability assigned to alternatives. Aggregate negative-set and unlikelihood objectives are available as alternative formulations for comparison.

## Data pipeline

The data pipeline splits source documents before generating corrupted sequences. Its current corruption operations include:

- **Training:** byte substitution, repetition, and splicing.
- **Held-out evaluation:** shuffling and reversal.

The training input consists of corrupted byte sequences and aligned negative masks, with metadata used to track source and donor provenance. The default research mask marks only the first changed byte in each sequence, so its prediction context remains identical to the original source prefix. Clean source text is used by the preparation process to construct examples; it is not supplied to the optimizer as a positive next-token target.

A byte-level change is not necessarily an invalid continuation in every context. These corruption operations create controlled negative examples, but they do not establish semantic invalidity on their own. The quality and context-dependence of negative labels are therefore important parts of the research.

## Research subsystems

### Procedural constraint experiments

`data/procedural_constraints.py` generates finite-state transition tasks with explicit rules and multiple forbidden next-state symbols. The procedural trainer validates the rule metadata and checks every marked negative against the declared transition rule before optimization. Evaluator-only solution paths are stored separately from optimizer-side arrays and metadata.

The procedural output head predicts all 256 byte IDs, while each task defines a much smaller finite-state alphabet. Therefore, the optimizer-side negative set must contain the complete complement of the legal next-state IDs across the **entire 256-byte output vocabulary**, not merely the illegal symbols inside the task alphabet. The dataset validator enforces this exact complement and rejects missing, duplicated, or rule-invalid labels.

The procedural objective suppresses probability mass assigned to all explicitly forbidden byte IDs. It does not reward a particular legal transition or teach a path to the goal. The evaluator separately reports total forbidden-set mass, legal-state mass, illegal in-alphabet mass, and out-of-alphabet mass. Low forbidden mass alone is not evidence of task-solving ability.

### Neural Activation Pathway Search

The NAPS prototype evolves latent activation states through a bounded number of recurrent steps and candidate branches. When attached to NCFN, it reuses an existing constraint-field layer rather than creating a second copy of its weights. Current diagnostics describe activation trajectories; learned ranking, pruning, merging, answer decoding, independent verification, and end-to-end training integration remain future work.

### Experience memory

`training/experience_memory.py` provides append-only SQLite-WAL storage for provenance-bearing episodic records, with scope, verification status, optional embeddings, and deterministic record IDs. It is external runtime infrastructure, not a neural memory layer or optimizer objective. A worker coordinator and automatic embedding generation are not implemented.

## Model evaluation

Evaluation focuses on the behavior implied by the negative-only objective and the NCFN architecture. Relevant measurements include:

- probability assigned to marked negative continuations;
- transfer to corruption types not used during training;
- sensitivity to changes in context;
- consistency under controlled or counterfactual input changes;
- stability of the field and inhibitory pathways;
- representation and output-distribution collapse;
- reproducibility across random seeds and checkpoint recovery.

A reduction in negative loss shows that the model has learned to suppress the marked events under the objective. By itself, it does not demonstrate that the model has learned useful sequence behavior.

## Software dependencies

The implementation uses Python and PyTorch for tensor operations, automatic differentiation, and model execution. The network architecture, negative-only objectives, data preparation, training logic, and evaluation procedures are defined by the NOL project.
