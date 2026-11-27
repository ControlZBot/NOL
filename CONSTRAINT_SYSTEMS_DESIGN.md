# Unified Constraint Systems — NOL v0.14 Design

## Scope and compatibility

This extension augments the existing NOL Constraint-Field Network (NCFN). It does not replace byte embeddings, causal multi-scale filters, prefix associative memory, the subtractive inhibitory stream, gated channel updates, RMS normalization, or the byte readout. It adds one low-rank auxiliary constraint field to each existing field layer.

The primary optimization objective remains negative-only. No clean continuation, preferred alternative, positive reward, or pretrained representation is introduced.

Let the existing layer state be (X \in \mathbb{R}^{B\times T\times D}). The auxiliary field first computes:

`Z = W_e LayerNorm(X)`

where the auxiliary width is (d_c = max(16, floor(D/8))). All temporal operations are causal.

## A. Unified Constraint Field

### 1. Adaptive Constraint Activity

`A = tanh(W_c Z) * sigmoid(W_a Z)`

A learned proposal is gated by context-dependent activity. This is the Adaptive Constraint Field: it regulates how strongly the auxiliary system contributes at each position. It does not identify a feature as semantically good or bad.

### 2. Multi-Timescale Constraint Memory

For windows (k \in \{3,9,27\}), compute an inclusive causal moving average:

`M_k(t) = (1 / min(k,t+1)) * sum_{i=max(0,t-k+1)}^t A(i)`

The three memories expose short-, medium-, and long-range constraint activity without attention matrices or future access.

### 3. Constraint Resonance

`R = M_3 * M_9 + M_9 * M_27 + M_3 * M_27`

Elementwise cross-scale interactions amplify recurring activity shared by different timescales. Whether this creates useful representations is an empirical question.

### 4. Conflict Detection

Two independent learned feature channels are computed:

`P = tanh(W_p Z); N = tanh(W_n Z)`

`C = sigmoid(mean(P * N, channels)); C_state = tanh(W_cx(P * N))`

These channels allow the system to represent competing activations. They are not hard-coded logical positive/negative labels. A high conflict score is not proof of a formal contradiction.

### 5. Constraint Propagation

`Q_t = tanh(W_r A_t)`

`Prop_t = tanh(W_prop(Q_t * Q_{t-1}))`

The first position receives a zero previous state. This provides a causal route for related constraint activity to propagate between adjacent latent positions.

### 6. Predictive Constraint State

`Pred_t = tanh(W_pred M_27(t-1))`

Only the previous position's slow state is used. This is a predictive latent contribution, not a supervised next-token prediction target.

### 7. Representation Competition / Self-Organization

`g = softmax(W_gate Z)`

`Comp = sum_j g_j * W_group_j A`

Each learned group has a separate projection. Competition encourages different groups to specialize, but does not guarantee semantic disentanglement.

### 8. Field Consolidation

`Consolidated = tanh(W_cons M_27)`

The slow field is transformed into a persistent contribution. The model's trainable parameters retain learned structure through ordinary optimization; this mechanism does not write new weights online.

### 9. Context-Adaptive Pressure

`Pressure = sigmoid(W_pressure Z + C)`

The combined auxiliary state is gated by context. This changes the auxiliary field's influence, not the sign or type of supervision.

### 10. Unified Output and NCFN Hook

`U = A + alpha_r R + alpha_c C_state + alpha_p Prop + alpha_s Consolidated + Pred + Comp`

`Delta_constraint = W_out(tanh(U) * Pressure)`

The layer adds this delta to the existing unconstrained-minus-inhibitory field before the original field projection:

`F = tanh(W_field(Local + PrefixMemory - Inhibition + Delta_constraint))`

The original residual and gated channel update then proceed unchanged.

## B. Explicit Relational Inference Research Utility

The neural constraint field learns latent interactions. Separately, `nol.relations.derive_constraint_closure` supplies a transparent symbolic reference for controlled experiments. It is deliberately not connected to the optimizer.

Supported declared rules:

| Input facts | Derived fact | Assumption |
|---|---|---|
| not_equal(A,B) | not_equal(B,A) | Inequality is symmetric |
| mutually_excludes(A,B) | mutually_excludes(B,A) | The relation is explicitly mutual |
| precedes(A,B), precedes(B,C) | precedes(A,C) | Strict ordering is transitive |
| not_before(A,B), not_equal(A,B) | precedes(B,A) | Only when total_order=True |
| not_after(A,B), not_equal(A,B) | precedes(A,B) | Only when total_order=True |
| minimum_of(A, D), B in declared domain D | precedes(A,B) | Only when total_order=True and D is explicitly supplied |
| maximum_of(A, D), B in declared domain D | precedes(B,A) | Only when total_order=True and D is explicitly supplied |

Strict-order cycles produce self-precedence contradictions. The engine does not infer that a cat is an apple, parse arbitrary prose, infer category membership, or invent an ordering from a negative byte label.

This gives us a ground-truth reference for testing symmetry, transitivity, longer chains, and contradiction detection. It does not demonstrate that the neural model has learned those rules. Neural relational generalization must be measured independently on withheld combinations.

## C. Training-Side Systems

### 1. Adaptive Negative Pressure

For each marked negative continuation with current probability (p_i), use uniform-byte probability (p_0=1/256) as the reference:

`w_i = clip(p_i / p_0, w_min, w_max)^gamma`

The weighted margin loss is:

`L = mean_i(w_i * relu(log(p_i) - log(margin)))`

Weights are detached from autograd. This remains active for the target's batch-size-one, singleton-negative microbatches. It only changes relative pressure on already-marked negatives; it does not reward alternatives.

### 2. Constraint Curriculum

The sampler computes each row's average negative-byte rarity from the training split:

`rarity(y) = -log((count(y)+1)/(N+256))`

It initially samples from the lower-rarity portion, then gradually expands the eligible subset toward the full dataset according to optimizer-step progress. The curriculum changes ordering only; it does not alter labels. Rarity is a coverage proxy, not a semantic difficulty measure.

The sampler stores its permutation, cursor, progress, and initial fraction for exact checkpoint recovery. It requires the existing `num_workers=0` setting.

### 3. Gradient Relationship Geometry

For each parameter, flatten its gradient and divide it into a fixed number of chunks. Average each chunk to form a compact signature. Signatures are aggregated by layer, then cosine similarity is measured against the previous optimizer step.

This is a low-cost diagnostic sketch, not the exact cosine between full gradient vectors. It never modifies gradients or optimizer updates. Its history resets on resume; that affects diagnostics only.

### 4. Inhibitory Plasticity

Parameters under each layer's existing inhibitory stream are assigned to a dedicated AdamW parameter group. The group's learning rate is multiplied by `inhibitory_lr_multiplier`. The current target uses 1.0, preserving a neutral baseline until controlled sweeps justify another value.

## D. Feature Mapping

| Earlier proposal | v0.14 implementation |
|---|---|
| Adaptive Constraint Field | Adaptive activity and context pressure |
| Constraint Conflict Detection | Learned interacting channels and conflict state |
| Multi-Timescale Memory | Causal moving averages |
| Constraint Propagation | Adjacent-position latent propagation |
| Self-Organizing Representation Separation | Feature-group projections and competition |
| Constraint Resonance | Cross-timescale multiplicative interactions |
| Inhibitory Plasticity | Dedicated optimizer parameter group |
| Field Consolidation | Slow-field projection |
| Constraint Topology | Explicit relation closure reference utility |
| Predictive Constraint State | Shifted slow-state projection |
| Representation Competition | Softmax-gated group projections |
| Adaptive Negative Pressure | Detached probability-based negative weights |
| Constraint Curriculum | Checkpointable rarity-based sampler |
| Negative Gradient Geometry | Layerwise gradient-signature diagnostics |
| Unseen Combination Evaluation | Relational closure tests and planned held-out neural evaluations |

## E. Safety and Research Boundaries

- The architecture remains causal; future tokens cannot affect earlier positions.
- The auxiliary field does not add attention or Transformer blocks.
- The symbolic closure utility does not supply training labels.
- The negative-only objective remains the sole optimizer supervision.
- A byte corruption is not automatically a semantically invalid continuation.
- Conflict scores, latent relationships, and feature specialization are hypotheses, not established capabilities.
- All new mechanisms require ablations, multiple seeds, and measured accelerator profiling.
- No full training should begin until software CI, architecture checks, data rights review, real-data smoke/resume, and the final bug audit pass.
