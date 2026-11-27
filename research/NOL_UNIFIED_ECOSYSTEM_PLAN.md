# NOL Unified Ecosystem — Architecture and Research Plan

**Status:** Implementation in progress; NAPS activation inspection is integrated at prototype level; procedural sparse negative-only training is wired into the unified trainer; tests/CI pending  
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

Research experiments may enable or disable architectural subsystems, runtime mechanisms, and explicitly negative-only objective variants through configuration. These are **experiment profiles over one framework**, not separate products or incompatible model families. The current learning boundary does not include positive supervision channels.

The first model and the current NOL learning plan remain strictly negative-only. Positive targets, positive rewards, and hybrid objectives are out of scope. Future changes to this boundary require a separate explicit decision; they are not implicit experiment profiles.

## 2. Locked design decisions

1. Preserve the custom NOL Constraint-Field Network (NCFN) lineage; do not replace it with a Transformer or add self-attention as a default design.
2. Keep random initialization for foundational training experiments. No pretrained language model weights are silently imported.
3. Preserve strict negative-only optimization as the reference experiment and scientific hypothesis.
4. Build one configurable training framework whose current first-model profiles all use negative-only signals. Objective variants must be explicit, independently logged, and ablatable.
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

1. **Activation-state interface:** `NOLFieldNetwork.forward_activation_trace()` exposes the embedding state and each actual NCFN layer output as a causal activation stack. This is an explicit inspection boundary; NAPS does not read model weights as text.
2. **Shared recurrent transition:** `NOLFieldNetwork.make_naps(layer_index, ...)` binds NAPS to the exact selected `ConstraintFieldLayer` object. Each branch reuses that layer's existing weights; it does not create a duplicate transition network. The owning NCFN remains responsible for optimizer and checkpoint ownership.
3. **Branch manager:** maintain a small configurable set of alternative trajectories; avoid unbounded tree expansion. Current prototype uses fixed branch count and bounded steps.
4. **Pathway inspection:** record activation mean/RMS/max-absolute and step-to-step changes as descriptive diagnostics only. These statistics are not correctness scores.
5. **Activation interventions:** `inspect_feature_intervention()` can suppress selected latent channels at a chosen layer and measure downstream feature/logit changes. This estimates causal contribution under that intervention, but channel meaning may be distributed and context-dependent.
6. **Constraint feedback and pathway comparison:** remain gated future implementation; only explicit task constraints or independently verified signals may rank/reject candidates.
7. **State deduplication and convergence:** remain future work; stability alone is not proof of correctness.
8. **Readout:** decode a candidate from a selected state and validate independently when a verifier is available.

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

Implement one trainer and one model interface. Negative-only objective variants should be selected through explicit, named configuration entries, with strict provenance for every forbidden outcome or violated constraint.

The framework must support:
- **strict-negative profiles:** only explicitly forbidden outcomes or violated constraints contribute to parameter updates;
- multiple negative-only objective variants, with no positive next-byte targets, positive cross-entropy, or reward-based success signals;
- per-term loss logging and gradient attribution where practical;
- reproducible seeds, data splits, sampler state, and checkpoint/resume;
- objective-level and subsystem-level ablations.

A profile is an experiment configuration, not a different NOL architecture. Do not hide positive labels, answer targets, reward signals, or successful-outcome supervision inside data preparation, memory retrieval, or runtime scoring.

The framework should not assume that all objectives can safely be summed. Each term needs a defined mathematical meaning, scale, gradient behavior, and ablation. Conflicting objectives must be measurable rather than silently blended.

## 4. Training hypotheses to compare

All experiments use the same framework and compatible architecture definitions wherever possible.

| Experiment profile | Purpose | What it can establish |
|---|---|---|
| Strict negative-only reference | Preserve the original hypothesis | What the reference negative-only objective achieves under controlled conditions |
| Negative-only objective variants | Compare local, unlikelihood, multi-negative set, and sequence-level forbidden-outcome penalties | Which explicitly negative-only objective behaves best under controlled conditions |
| Negative-only + NAPS | Test recurrent pathway exploration without positive optimizer signals | Whether NAPS improves held-out task solving at matched compute |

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
- **Initial implementation added:** `architecture/naps.py` provides a bounded recurrent prototype with branch codes, one shared transition reused across steps, and a trajectory tensor. `tests/test_naps.py` covers shape, finite values, gradients, deterministic state-dict restoration, input validation, and causal position isolation.
- This initial prototype deliberately has no learned pathway ranking, pruning, merging, convergence detector, answer readout, verifier, or training integration. It is not yet a complete search algorithm.
- Extend and evaluate the isolated prototype before considering integration into the full 100M model.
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
- reference negative-only objective vs separately tested negative-only objective variants.

If NAPS does not outperform a matched-compute baseline, simplify or reject the mechanism. Do not preserve it merely because it is novel.

## 7. Known risks

- Negative-only constraints underdetermine a unique correct answer in general.
- A negative byte label may still be a valid continuation in context.
- Recurrent dynamics can converge to unhelpful fixed points, oscillate, or amplify noise.
- Multi-path exploration can multiply compute and memory costs.
- A learned pathway score can reward internally consistent but incorrect states.
- External memory can retrieve misleading experiences or leak answers from evaluation data.
- Weak or ambiguous negative labels can make the learning problem underdetermined; reject labels that are not supported by explicit rules or careful validity review.
- Symbolic closure utilities do not demonstrate that the neural network learned relational reasoning.
- Human-brain analogies are inspiration, not evidence of biological equivalence.

## 8. Feature freeze and change control

The current architecture and capability direction is frozen for the next implementation phase. Do not add unrelated feature families while implementing this plan. A newly discovered issue may justify a correction; a genuinely important new idea must first be documented with its motivation, expected benefit, cost, and experiment before being added.

The next work is implementation, integration, testing, and audit—not another round of feature brainstorming.

## 9. Current repository work and boundaries

The v0.13 provenance, v0.14 unified constraint architecture, v0.15 experience-memory work, and Kaggle automation remain separate draft research PRs until reviewed. This plan is a new draft research increment. No PR is merged by this plan.

No accelerator run, reviewed-data smoke test, full training run, or merge is authorized by this document.



## 10. Negative-only learning strategy and experimental objective families

**First-model training remains strictly negative-only.** Positive next-byte targets, positive cross-entropy, reward-based success signals, and hybrid objectives are excluded from the current first-model plan. This is a deliberate research boundary, not a claim that positive learning is universally undesirable.

The unified framework may investigate multiple negative-only objective families. They must all preserve the rule that optimizer updates are driven by explicitly identified forbidden outcomes or violated constraints, not by hidden positive answer targets.

### Reference objective: local forbidden-continuation penalty

Retain the current negative-only objective as the reference:

`L_neg = mean(relu(log P_theta(y_neg | context) - log(margin)))`

The model is penalized when a designated forbidden continuation receives probability above the configured margin. This does not identify which alternative continuation is correct.

### Candidate negative-only experiments

1. **Multi-negative set constraints:** mark multiple forbidden byte candidates at a position or context. Define set-mass and per-class variants carefully; test their behavior when the negative set is large or incomplete.
2. **Sequence-level forbidden-pattern constraints:** penalize probability assigned to explicitly forbidden short sequences or patterns, rather than only individual byte continuations. Specify how sequence probability is estimated and avoid exponential enumeration.
3. **Relational constraint penalties:** penalize neural states or outputs that violate explicitly supplied relations, ordering rules, or consistency constraints. These signals must be documented as structural constraints, not positive answer labels.
4. **NAPS trajectory exclusion:** investigate whether recurrent activation trajectories associated with explicitly detected violations can be suppressed or diverted. This is experimental; it must not assume that activation magnitude or stability indicates correctness.
5. **Counterfactual negative constraints:** create controlled alternative contexts and mark only outcomes known to violate a stated rule. Audit each negative label because a merely different answer is not necessarily invalid.
6. **Constraint propagation across positions:** test whether a detected violation can be attributed to relevant earlier/later latent states without incorrectly penalizing valid context.

These are candidate experiments, not approved claims of capability. Start with one mechanism at a time, implement objective-specific tests, and compare each against the reference objective at matched compute.

### Strict requirements

- No clean next-byte targets in the strict-negative profile.
- No positive cross-entropy or hidden reward signal.
- No treating an unobserved alternative as automatically forbidden.
- Record negative-label provenance, source context, corruption type, and validity review.
- Keep objective terms independently logged and ablatable.
- If a signal rewards a desired answer rather than penalizing a demonstrably forbidden outcome, it is not part of the strict-negative profile.
- A negative-only objective can be underdetermined; report that limitation rather than silently adding positive supervision.

## 11. Sequence generation, training, and inference

### Default generation: causal autoregressive bytes

The current NCFN is a causal byte-level sequence model with a 256-byte output vocabulary. Its first-model generation path is autoregressive:

1. Encode the available byte context.
2. Compute the next-byte distribution.
3. Select or sample a byte.
4. Append that byte to the context.
5. Repeat until a stopping condition is reached.

This is byte-by-byte generation, not word-by-word generation. UTF-8 characters and words may span multiple bytes.

### What the current negative-only training does

Training and generation are related but not identical.

For each training batch, the data pipeline supplies corrupted/context byte sequences, negative-position masks, and designated forbidden byte IDs. The model processes the causal context and produces byte distributions at the relevant positions. The optimizer applies the negative-only objective to the marked forbidden continuations.

There is no clean positive next-byte target in this reference profile. The model is not rewarded for choosing a particular surviving byte merely because it was not marked negative.

The data pipeline's clean source material is used offline to construct and audit corruption/provenance records; it is not passed to the optimizer as a positive target. The validity of each negative label remains a major research concern: a substituted byte may still be a valid continuation.

### NAPS: recurrent latent computation

NAPS is an additional internal computation mechanism. It can iteratively evolve latent states and explore candidate pathways before a readout is selected. It does not by itself change the objective into diffusion or positive learning.

The first NAPS prototype should be evaluated separately from the sequence-generation objective. It must demonstrate measurable benefit at matched compute before integration into the first-model training configuration.

### Diffusion and denoising: separate future experiment

Text diffusion generally corrupts sequences and trains a model to reconstruct or denoise them over iterative steps. Standard denoising objectives provide positive information about the desired reconstruction. That is not compatible with the current strict-negative-only boundary unless a genuinely negative-only alternative is carefully formulated—and a negative-only denoising objective may remain underdetermined.

Therefore:
- diffusion is not the first-model training or generation method;
- do not call recurrent NAPS computation "diffusion";
- keep diffusion/denoising as a separate future research direction;
- require a precise objective, corruption schedule, inference procedure, and fair comparison before implementation.

### First-model decision

The first model uses **causal autoregressive byte generation with the strict negative-only training objective**, while NAPS is prototyped and evaluated as a separate recurrent latent-computation subsystem. This is a custom combination: conventional autoregressive decoding does not make the learning objective conventional.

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
