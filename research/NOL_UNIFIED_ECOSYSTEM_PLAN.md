# NOL Unified Ecosystem — Architecture and Research Plan

**Status:** Design baseline; not yet implemented or experimentally validated  
**Target line:** v0.16 research  
**Parent:** v0.15 parallel experience system  
**Purpose:** Freeze the current direction, define one coherent framework, and provide the implementation plan before any further training.

## 1. Project direction

NOL is one unified AI research ecosystem. It is not a collection of separately maintained NOL-C, NOL-H, or other model forks.

The ecosystem has one shared:
- neural architecture and parameterization;
- training and experiment framework;
- data and provenance pipeline;
- checkpoint, evaluation, and reproducibility infrastructure;
- inference runtime and reasoning interface.

Research experiments may enable or disable objective terms, architectural subsystems, runtime mechanisms, or supervision channels through explicit configuration. These are **experiment profiles over one framework**, not separate products or incompatible model families.

The original negative-only learning hypothesis remains a first-class baseline. It is not a permanent restriction on every experiment in the ecosystem. Any non-negative learning signal must be explicit, separately logged, and attributable in results. Never describe a hybrid result as evidence that strict negative-only learning alone produced the capability.

## 2. Locked design decisions

1. Preserve the custom NOL Constraint-Field Network (NCFN) lineage; do not replace it with a Transformer or add self-attention as a default design.
2. Keep random initialization for foundational training experiments. No pretrained language model weights are silently imported.
3. Preserve strict negative-only optimization as the reference experiment and scientific hypothesis.
4. Build one configurable training framework that can run strict-negative and explicitly declared alternative experiments.
5. Make Neural Activation Pathway Search (NAPS) a first-class research subsystem, designed to work with the shared neural core rather than being tied to one objective.
6. Treat recurrent latent computation as a candidate mechanism; do not assume it solves puzzles until controlled experiments demonstrate that.
7. Do not include adaptive-thinking/difficulty-gated capability as a required feature. NOL should have its designed reasoning capability available by default. Ordinary engineering optimizations for memory and throughput remain allowed.
8. Keep parallel exploration, persistent experience records, and parallel gradient optimization conceptually distinct, while allowing them to cooperate through the unified runtime.
9. Keep the model a language model. Reasoning mechanisms extend how it processes and solves tasks; they do not replace language input/output.
10. No full training, Kaggle smoke run, or PR merge is authorized by this design document.

## 3. Unified system architecture

### A. Neural core

The NCFN remains the shared learned sequence model. Existing components include byte representations, multi-scale causal fields, prefix associative memory, inhibitory pathway, gated updates, normalization, readout, and the v0.14 unified constraint field.

New neural mechanisms must be integrated as optional, measurable subsystems with:
- explicit tensor shapes and causal guarantees;
- documented parameter and compute costs;
- isolated unit tests;
- ablation support;
- checkpoint compatibility or an explicit migration;
- evidence that gradients reach intended parameters.

### B. NAPS — Neural Activation Pathway Search

**Research hypothesis:** a network may solve some unfamiliar structured problems more effectively by iteratively evolving and exploring internal activation states, rather than relying only on a single feed-forward pass or retrieved answer.

NAPS is not a mechanism for literally inspecting source code, reading its own weights as text, or magically extracting answers from arbitrary hidden neurons. It operates on neural activation states and learned transformations.

#### Proposed computation

Let the neural core produce an initial latent state:

`h_0 = E_\theta(x)`

A recurrent transition reuses learned parameters to evolve that state:

`h_{t+1} = F_\theta(h_t, c, q_t)`

where:
- `h_t` is the current latent activation state;
- `c` is the encoded input/context;
- `q_t` is an optional branch-specific state or constraint summary;
- `F_\theta` is a shared learned transition, not a newly copied network at every iteration.

A pathway is a sequence of latent states `(h_0, h_1, ..., h_T)`. Pathway exploration may maintain multiple candidate trajectories from a shared initial representation. Branches may be forked, compared, merged, or pruned by an explicit mechanism.

This is recurrent computation and latent-state search. It is not automatically equivalent to biological neural activity or human cognition.

#### Proposed NAPS components

1. **Activation-state interface:** capture selected internal states without exposing or copying the full parameter set.
2. **Shared recurrent transition:** evolve latent states using reused weights and bounded iteration.
3. **Branch manager:** maintain a small configurable set of alternative trajectories; avoid unbounded tree expansion.
4. **Pathway comparison:** compare states using learned compatibility signals and, where available, explicit task constraints.
5. **Constraint feedback:** allow the current task's constraints to influence subsequent latent transitions.
6. **State deduplication:** detect equivalent or near-equivalent states where a valid representation permits it.
7. **Convergence and termination:** stop on a justified condition or compute budget. Stability alone is not proof of correctness.
8. **Readout:** decode a candidate answer from a selected state, then validate it independently when a verifier is available.

Do not assume sparse activation is automatically faster. Treat sparsity as an optional optimization to benchmark against dense execution. Likewise, do not assume that higher activation magnitude means a better pathway.

#### Critical limitation

Activation patterns from random weights do not inherently encode useful puzzle-solving knowledge. NAPS needs learned representations, suitable transition dynamics, and a way to evaluate candidate states. Negative-only training may or may not provide enough information to develop those properties. This is a central experimental question, not a settled conclusion.

### C. Reasoning and task runtime

The runtime is part of the planned NOL system, not an afterthought. It should provide:
- NAPS invocation and state management;
- structured problem context and constraints;
- optional parallel exploration workers;
- experience-memory retrieval with provenance;
- optional tool adapters for external verification;
- a consistent interface to the neural core.

There is no required adaptive-thinking mode or difficulty gate. The designed reasoning capability is available by default. Compute limits are safety and resource controls, not capability tiers.

### D. Experience memory

The v0.15 SQLite-WAL store is an initial external episodic-memory implementation. It is not learned neural memory and is not yet a complete runtime integration.

Keep:
- immutable records and provenance;
- explicit unverified/candidate/verified/refuted states;
- scope-aware retrieval;
- distinction between a remembered answer and a reusable method;
- validation before an experience is promoted to a reusable procedure.

Memory retrieval must not silently become positive optimizer supervision in a strict-negative experiment.

### E. Unified training and objective framework

Implement one trainer and one model interface. Objectives should be composable through explicit, named configuration entries, with strict provenance for every signal.

The framework must support:
- **strict-negative profile:** only the existing negative-only objective contributes to parameter updates;
- **research profiles:** may add explicitly declared structural, relational, consistency, or positive outcome signals;
- per-term loss logging and gradient attribution where practical;
- reproducible seeds, data splits, sampler state, and checkpoint/resume;
- objective-level and subsystem-level ablations.

A profile is an experiment configuration, not a different NOL architecture. Do not hide positive labels, answer targets, reward signals, or successful-outcome supervision inside data preparation, memory retrieval, or runtime scoring.

The framework should not assume that all objectives can safely be summed. Each term needs a defined mathematical meaning, scale, gradient behavior, and ablation. Conflicting objectives must be measurable rather than silently blended.

## 4. Training hypotheses to compare

All experiments use the same framework and compatible architecture definitions wherever possible.

| Experiment profile | Purpose | What it can establish |
|---|---|---|
| Strict negative-only | Preserve the original hypothesis | What the negative-only objective achieves under controlled conditions |
| Negative-only + NAPS | Test recurrent pathway exploration with strict-negative weights | Whether NAPS improves task solving without adding positive optimizer signals |
| Explicit structural signals | Test whether declared structural guidance improves representations | Whether those signals help, separately from negative-only learning |
| Hybrid objective | Test whether limited positive/verified outcomes unlock additional capability | What the broader learning ecosystem can achieve, without attributing it solely to negative-only learning |

These are configurations and experiment records in one framework. They are not NOL-C/NOL-H forks.

## 5. Experimental program

### Phase 0 — Design and audit
- Freeze this plan and record assumptions.
- Inspect existing NCFN, v0.14 constraint-field code, and v0.15 experience-memory code.
- Identify integration points and conflicts before implementation.
- Resolve or explicitly document known v0.14 test and implementation gaps.
- Do not launch training.

### Phase 1 — NAPS mathematical and software prototype
- Specify exact state shapes, transition equations, branch semantics, and termination behavior.
- Implement a small isolated recurrent-state prototype before integrating it into the full 100M model.
- Test deterministic behavior, finite values, gradient flow, causal/context isolation, and checkpoint round trips.
- Compare one trajectory against multiple trajectories at equal total compute.
- Verify that branch comparison does not accidentally use the known answer.

### Phase 2 — Controlled puzzle experiments
- Generate procedural puzzles with known solutions and held-out structures.
- Separate answer retrieval from method transfer and genuinely new deductions.
- Test unseen symbol assignments and structural variations.
- Compare feed-forward NCFN, recurrent single-path NAPS, and multi-path NAPS.
- Measure accuracy, compute, memory, convergence, invalid-answer rate, and reproducibility.
- Include adversarial cases where activation stability points to an incorrect answer.

### Phase 3 — Unified training integration
- Integrate NAPS behind the shared model/runtime interfaces.
- Implement objective registry and per-signal provenance.
- Verify strict-negative runs contain no positive optimizer targets or reward leakage.
- Verify alternative profiles are explicitly labeled and independently reproducible.
- Test checkpoint/resume across recurrent state and branch state.

### Phase 4 — Full-system audit
- Run the full software test suite and static checks.
- Audit data rights, source provenance, split integrity, and negative-label validity.
- Verify accelerator profile on Kaggle without treating synthetic profiling as research training.
- Perform an authorized reviewed-data smoke test only after all gates pass.
- Do not begin the 10,000-step target run until separately authorized.

## 6. Required measurements and failure criteria

NAPS should be considered useful only if it demonstrates improvement over a matched-compute baseline on held-out tasks. Required measurements:
- exact solution correctness;
- generalization to unseen puzzle structures;
- performance at equal total compute;
- number of recurrent steps and explored branches;
- peak memory and wall-clock latency;
- sensitivity to branch count and termination settings;
- repeatability across seeds;
- false convergence and confident incorrect solutions;
- contribution of recurrent states to the final decoded answer.

Ablations must include:
- no recurrence;
- recurrence with one path;
- multiple paths;
- no constraint feedback;
- no branch comparison;
- no experience retrieval;
- strict-negative vs explicitly declared alternative objective profiles.

If NAPS does not outperform a matched-compute baseline, simplify or reject the mechanism. Do not preserve it merely because it is novel.

## 7. Known risks

- Negative-only constraints underdetermine a unique correct answer in general.
- A negative byte label may still be a valid continuation in context.
- Recurrent dynamics can converge to unhelpful fixed points, oscillate, or amplify noise.
- Multi-path exploration can multiply compute and memory costs.
- A learned pathway score can reward internally consistent but incorrect states.
- External memory can retrieve misleading experiences or leak answers from evaluation data.
- Structural or positive auxiliary signals can change the scientific question; record them explicitly.
- Symbolic closure utilities do not demonstrate that the neural network learned relational reasoning.
- Human-brain analogies are inspiration, not evidence of biological equivalence.

## 8. Feature freeze and change control

The current architecture and capability direction is frozen for the next implementation phase. Do not add unrelated feature families while implementing this plan. A newly discovered issue may justify a correction; a genuinely important new idea must first be documented with its motivation, expected benefit, cost, and experiment before being added.

The next work is implementation, integration, testing, and audit—not another round of feature brainstorming.

## 9. Current repository work and boundaries

The v0.13 provenance, v0.14 unified constraint architecture, v0.15 experience-memory work, and Kaggle automation remain separate draft research PRs until reviewed. This plan is a new draft research increment. No PR is merged by this plan.

No accelerator run, reviewed-data smoke test, full training run, or merge is authorized by this document.


## 10. Learning-signal strategy: negative, positive, and combined experiments

The ecosystem does not assume that one supervision philosophy must solve every learning problem. It uses one training framework with explicit, auditable objective profiles and schedules.

### Reference negative objective

Preserve the current strict-negative objective as the reference hypothesis. It penalizes probability assigned to marked negative continuations. It does not identify a unique correct alternative and must not be described as doing so.

### Positive objective candidate

The first positive-learning comparison should be a conventional causal next-byte cross-entropy objective using clean next-byte targets. This is a deliberately clear baseline, not a commitment to use it in every experiment.

Positive targets provide information about which continuation occurred in the training data. This can fill information gaps that negative constraints alone cannot resolve, but it changes the learning hypothesis and may introduce memorization, dataset bias, or interference with previously learned representations.

### Schedules to compare

Implement these as schedules/profiles in the same trainer, not separate model forks:

1. **Negative-only reference:** optimize only the current negative objective.
2. **Positive-only reference:** optimize causal next-byte cross-entropy from random initialization, using the same architecture and comparable data/compute where feasible. This isolates what positive supervision contributes.
3. **Sequential negative → positive:** train a defined negative-only phase, then continue from that checkpoint with positive next-byte learning. Measure retention and forgetting of negative-phase behavior.
4. **Joint objective:** optimize a declared weighted combination of negative and positive losses on the same training schedule. Log each component separately and measure gradient interaction.
5. **Alternating schedule:** alternate explicitly bounded negative and positive phases or batches. Measure oscillation, interference, and retention.
6. **Optional staged return:** if sequential learning forgets earlier behavior, test revisiting negative constraints after positive learning. This is an experiment, not an assumed fix.

For every profile:
- record the exact objective terms, weights, schedule, data provenance, and optimizer state;
- use matched initializations and comparable compute for fair comparisons;
- evaluate both positive-task performance and negative-constraint compliance;
- measure forgetting before and after each phase;
- include multiple seeds;
- never attribute a hybrid result to strict negative-only learning.

Do not assume loss magnitudes are comparable. Before combining terms, inspect scale, gradient norms, direction conflicts, and sensitivity to weights. A combined loss is not automatically better than staged training.

## 11. What kind of sequence generation and training NOL uses

### Default: causal autoregressive byte prediction

The current NCFN design is a causal byte-level sequence model with a 256-byte output vocabulary. Its natural baseline generation method is autoregressive: predict a byte distribution from the preceding context, select/sample a byte, append it to the context, and repeat.

During positive next-byte training, the model receives a sequence prefix and is trained against the actual next byte at each eligible position (teacher-forced causal training). The target at a position is the next byte, not the current input byte.

During strict-negative training, the same causal architecture receives corrupted/context sequences and the negative objective penalizes designated forbidden continuation bytes. It does not receive a clean positive next-byte target in that strict-negative profile.

At inference, the baseline language-generation path is byte-by-byte autoregressive decoding. Bytes are not words or tokens: UTF-8 characters and words may span multiple bytes. Decoding can therefore require multiple byte steps to produce a human-readable character or word.

### NAPS: iterative latent computation before/during readout

NAPS adds recurrent latent-state evolution and optional pathway branching. This is a different computational process from diffusion over a corrupted text sequence. It may refine internal representations over multiple recurrent steps before a candidate byte distribution is read out. The first prototype should test this independently of changing the output-generation objective.

### Diffusion and denoising: separate research direction, not the default

Diffusion-style text generation usually requires a defined corruption/noising process and a model trained to denoise or reconstruct partially corrupted sequences over iterative steps. It is not simply another name for recurrent neural computation.

The current causal byte-level NCFN and negative-only objective do not constitute a text diffusion model. A genuine diffusion/denoising experiment would need a carefully specified corruption schedule, training target, attention/causality policy, sampling procedure, and evaluation. It may also require a distinct readout or sequence-training path.

Keep diffusion/denoising as a possible later experiment within the unified framework, but do not replace the current autoregressive baseline or delay the first model for it. Compare it only after the basic model and NAPS experiments are measurable.

## 12. Future experimental feature: Dream Consolidation

**Status: future / experimental; explicitly out of scope for the first model.**

Dream Consolidation is a proposed offline learning and consolidation process that runs while the deployed AI is inactive. It would use experiences and information accumulated during active operation to produce persistent improvements that remain available in later sessions.

The intended idea is not merely to replay recent conversation data or perform ordinary blind fine-tuning. The research goal is to investigate whether the system can:
- organize accumulated experiences;
- extract reusable patterns, procedures, and relationships;
- identify repeated or mutually reinforcing evidence;
- distinguish verified information from uncertain or contradictory records;
- consolidate selected knowledge into persistent representations or model parameters;
- preserve previous capabilities and provide rollback/versioning.

This is not yet a specified algorithm. Possible implementations could involve memory consolidation, replay with provenance, representation consolidation, parameter updates, or combinations. These alternatives must be compared rather than assumed equivalent.

Required safeguards and research questions:
- no automatic training on every raw conversation;
- explicit data retention and user/privacy controls;
- provenance and verification checks before consolidation;
- held-out regression tests and forgetting measurements;
- isolated snapshots, rollback, and versioned updates;
- protection against poisoning, false memories, and contradictory experiences;
- clear separation between memory storage and actual parameter learning.

Dream Consolidation is not part of the first NOL model, first training run, or current implementation gate. Keep it listed as a future experimental direction only.
