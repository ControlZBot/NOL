# NOL v0.15 — Parallel Experience and Model-Level Capabilities

## Scope

This proposal extends the v0.14 research line without replacing NCFN or changing its negative-only objective. It separates three systems that must not be conflated:

1. **Parallel optimization:** multiple devices compute gradients for the same parameter set.
2. **Parallel exploration:** independent workers investigate different tasks, hypotheses, puzzle branches, or constraint subsets.
3. **Persistent experience memory:** workers publish provenance-bearing records that later workers can retrieve.

The first is conventional distributed training infrastructure. The second and third are the more novel direction proposed here. They can be developed independently.

## 1. Parallel exploration architecture

### Worker roles

A coordinator dispatches independent work units to isolated workers. A work unit contains:
- a task identifier and scope;
- the current state and explicit constraints;
- a bounded compute/time budget;
- a unique worker/run identifier;
- a required output schema.

Workers may explore different decompositions, search branches, or hypotheses concurrently. They do not directly overwrite shared model parameters.

### Synchronization

Workers publish completed or intermediate records to an append-only experience store. The coordinator:
- deduplicates records;
- checks provenance and scope;
- marks records as candidate, verified, refuted, or unverified;
- decides which records may be retrieved by later workers.

This avoids asynchronous workers racing to mutate a shared model and producing stale or order-dependent optimizer updates.

### Memory lifecycle

An experience record stores:
- task key and scope;
- compact description of the situation;
- discovered relation, method, or partial result;
- status and verification evidence;
- provenance and originating run;
- optional representation embedding;
- tags and deterministic record ID.

Records are immutable. Corrections create a new record linked by provenance rather than silently rewriting history. Unverified records must remain visibly unverified.

### Retrieval

Retrieval first uses exact task/scope matches. When a compatible embedding is available, cosine similarity can rank related experiences. Retrieval is advisory: the worker must check whether the assumptions and domain match the current problem.

The initial SQLite-WAL implementation in `training/experience_memory.py` supports concurrent process-safe writes, idempotency, scoped retrieval, optional embedding similarity, and explicit verification status. It is an external episodic store, not learned neural memory.

### Learning boundary

Retrieval does not itself update NOL's weights. It supplies prior context to a worker. If a later research phase uses retrieved experiences to create optimizer targets or reward successful answers, that is a separate supervision channel and must be declared.

The negative-only baseline remains unchanged. This system can still investigate whether a model learns reusable constraint structure while external memory reduces repeated search.

## 2. Puzzle-solving and relational transfer

A puzzle task should be represented as:
- state;
- legal transitions;
- explicit constraints;
- current assumptions;
- candidate deductions;
- contradictions;
- proof/provenance chain.

Parallel workers can explore different branches. The coordinator can merge deductions only when their assumptions are compatible. A deduction should carry its parent facts and rule, so an incorrect branch can be traced and discarded.

Evaluation must distinguish:
- retrieval of a previously solved puzzle;
- transfer of a method to a structurally similar puzzle;
- derivation of a new consequence;
- generalization to a new domain or larger problem.

The strongest evidence is successful transfer when surface symbols and exact answers are changed.

## 3. Parallel optimization is a separate option

If multiple accelerators are available, DistributedDataParallel (DDP) can synchronize gradients from different data shards. This accelerates optimization but does not mean the model is independently solving multiple tasks or accumulating experiences.

Recommended sequence:
1. establish single-device correctness and profile;
2. implement DDP with deterministic shard/sampler state;
3. compare gradient equivalence against a single-device reference;
4. only then combine DDP with parallel exploration workers.

Do not use asynchronous parameter updates as the first implementation: stale gradients can make runs difficult to reproduce and diagnose.

## 4. Finished-model capabilities — separate from NCFN architecture

These are inference/runtime capabilities, not new NCFN layers. They should be designed as a modular model runtime so NOL can remain a language model while behaving differently from a conventional one.

### A. Adaptive deliberation

Estimate task difficulty and uncertainty, then allocate more reasoning steps or compute to difficult tasks. Easy tasks should not incur the same cost as hard ones. The runtime must enforce a compute budget and stop condition.

### B. Branching thought search

Generate multiple candidate approaches, explore them independently, compare their constraint consistency, and merge only supported conclusions. This is a search procedure, not evidence that the model has an inner human-like thought process.

### C. Persistent episodic memory

Remember previous tasks, attempts, discoveries, and verified outcomes. Retrieve by task similarity and context. Keep raw episodes separate from consolidated reusable rules.

### D. Semantic/relational memory

Store entities, relations, assumptions, and derivation chains in a structured representation. Support symmetry, transitivity, equivalence, ordering, exclusion, and contradiction checks only where their formal assumptions are declared.

### E. Self-checking and uncertainty

Allow the model to identify missing assumptions, conflicting evidence, low-confidence deductions, and cases where it should abstain or request clarification. Confidence must be calibrated against held-out outcomes rather than treated as truth.

### F. Dynamic tool use

Select tools based on task needs: code execution, symbolic solvers, search, calculators, data inspection, or domain-specific tools. Tool results must be treated as evidence with provenance, not automatically trusted.

### G. Task decomposition and orchestration

Break a large task into subproblems, dispatch them to parallel workers, track dependencies, and combine results. Maintain a shared task graph and prevent duplicate work.

### H. Internal workspace / world-state model

Maintain a compact representation of the current problem state and update it after each action or observation. For puzzles this is a board/state; for research it is hypotheses, evidence, and unresolved questions.

### I. Multiple operating modes

Expose task modes such as direct response, deliberate reasoning, research, puzzle/search, coding, and interactive tool operation. Modes should change runtime policy and compute allocation, not secretly switch model weights.

### J. Incremental skill acquisition

When a verified method repeatedly succeeds, store it as a reusable procedure. Test it on changed inputs before promoting it from episode to skill. This is not equivalent to changing model weights; optional later distillation would be a separately evaluated learning phase.

## 5. Relationship to positive learning

Pure negative constraints generally underdetermine a unique answer: many outputs may avoid all known forbidden outcomes. Search, memory, and inference can reduce uncertainty without adding positive training targets, but they do not remove this information-theoretic limitation.

A later system may use external success signals, preference judgments, or verified task outcomes. That would be a deliberate post-training or runtime selection stage, not something to hide inside the negative-only experiment.

Keep two research tracks:
- **NOL-N:** strictly negative-only parameter optimization.
- **NOL-System:** NOL-N plus retrieval, search, tools, and explicit external verification.

Compare them separately. A capable NOL-System would not, by itself, prove that negative-only optimization produced every capability.

## 6. Required experiments

1. Memory retrieval precision: relevant vs misleading retrieved episodes.
2. Duplicate-work reduction: repeated task families with and without memory.
3. Transfer: changed symbols, changed surface wording, same underlying structure.
4. Branch exploration: parallel vs serial search at equal total compute.
5. Contradiction handling: conflicting worker reports and assumption mismatch.
6. Memory poisoning resistance: inject plausible but false candidate records and verify they are not promoted.
7. Reproducibility: same seed, worker schedule, and memory snapshot.
8. Ablation: no memory, exact-match memory, embedding retrieval, and verified-only retrieval.
9. DDP equivalence: distributed gradients vs single-device reference.
10. Strict-negative audit: confirm that memory retrieval does not silently enter the optimizer as positive supervision.

## 7. Known v0.14 gaps to close before training

- The neural conflict score is a learned activation interaction, not a formal contradiction detector.
- Neural propagation currently connects adjacent latent positions, not arbitrary graph edges.
- The long-timescale field is a learned transform, not persistent cross-session memory.
- Feature competition encourages specialization but does not prove disentangled representations.
- The symbolic closure utility is a reference implementation, not a learned capability.
- The held-out neural relational generalization benchmark still needs implementation.
- Gradient geometry is a coarse diagnostic sketch and its history currently resets on resume.
- The curriculum's rarity score is a sampling proxy, not semantic difficulty.
- The current auxiliary field needs targeted tests for causal behavior, finite values, gradient flow, ablation behavior, and parameter-count accounting.

No training should begin until these gaps are either fixed or explicitly accepted as limitations, the complete software suite passes, and the final data/provenance audit is complete.
