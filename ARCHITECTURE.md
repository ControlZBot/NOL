# NOL Constraint-Field Network (NCFN) — architecture specification

## Design intent

The NCFN is a custom causal sequence architecture for investigating negative-only learning. It is not a Transformer variant: there are no query/key/value attention matrices, attention heads, attention weights, or Transformer blocks.

The byte readout gives the system a way to assign scores to possible next symbols. That output interface does not define the internal architecture. The central representation is a stack of local, associative, and subtractive field updates.

## State and operators

Let the input byte IDs be embedded as:

`X_0 = Embedding(bytes)`

Each layer receives a state `X` shaped `[batch, time, channels]`.

### 1. Multi-scale local field

For odd kernels `K = {3, 9, 27}`, apply a depthwise causal convolution independently per channel. Left padding ensures position `t` can only depend on positions `<= t`.

`Local(X)_t = sum_k alpha[k, channel] * CausalDepthwiseConv_k(RMSNorm(X))_t`

The scale coefficients are normalized with a softmax over kernel scales separately for each channel.

### 2. Prefix associative memory

Project the normalized state into write values and gates:

`V_t = tanh(W_v X_t)`

`G_t = sigmoid(W_g X_t)`

Then compute the gated prefix average:

`Memory_t = sum_{i<=t}(G_i * V_i) / (sum_{i<=t}(G_i) + epsilon)`

This is a causal associative summary implemented with cumulative sums. It has no attention matrix and no token-to-token softmax.

### 3. Subtractive inhibitory stream

Combine the current normalized state and associative memory:

`C_t = X_t + Memory_t`

`I_t = sigmoid(W_ig C_t) * tanh(W_iv C_t)`

The inhibitory proposal is explicitly subtracted from the unconstrained field. It is a learned interaction stream; it is not hard-coded to always reduce vector norm.

### 4. Field update

`F_t = tanh(W_f(Local_t + Memory_t - I_t))`

`X'_t = X_t + W_o F_t`

### 5. Gated channel update

`U_t = silu(W_gate RMSNorm(X'_t)) * W_value RMSNorm(X'_t)`

`X_next = X'_t + W_down U_t`

The stack repeats this field update 14 times in the original configuration. When enabled, a low-rank unified constraint field is added inside each layer before the field projection. A tied byte embedding/readout produces scores for the 256 byte values only. BOS is input-only; there is no EOS or PAD token in the training sequence arrays, and no special token can become a candidate output.

## Parameter budget

Target configuration:

| Setting | Value |
|---|---:|
| Input vocabulary | 257 (256 bytes + BOS) |
| Output vocabulary | 256 (byte IDs only) |
| Width | 768 |
| Field layers | 14 |
| Gated update multiplier | 2 |
| Local kernels | 3, 9, 27 |
| Maximum model input | 1,024 positions |
| Trainable parameters | **103,659,376** (with the unified constraint field enabled) |
| Self-attention modules | **0** |

The count is measured from the instantiated PyTorch module, not estimated from a formula.

## Negative-only update interface

At each selected position, the data generator supplies a corrupted continuation byte and a boolean negative mask. The loss is applied only where the mask is true:

`L = mean(relu(log P_theta(byte_negative | prefix) - log(margin)))`

There is no clean target term. A masked position receives a penalty for assigning probability to its designated corrupted byte. The model is not told which alternative should be emitted.

"Negative-only" describes the supervision signal, not the sign of each scalar parameter update. Gradient descent can increase some parameter values and decrease others while reducing the negative-only objective.

## What the architecture does not guarantee

- It does not guarantee language learning or coherent generation.
- It does not turn a finite set of forbidden examples into a unique desired distribution.
- It does not guarantee that the inhibitory stream is useful merely because it exists.
- It does not guarantee that increasing parameters improves results.

Every custom component is a hypothesis to test with ablations and independent random seeds.

## Component ablations

The configuration exposes three switches so each proposed mechanism can be removed independently:

- `use_local_field`
- `use_prefix_memory`
- `use_inhibitory_stream`

Small-context-length smoke ablation configs are supplied under `configs/ablations/`. These are intended to test code paths and isolate component effects before spending GPU time on full-scale runs. Ablations must use the same negative-only data protocol and multiple seeds; their results should be interpreted within NOL's own architecture.


## Unified constraint field extension

The research configuration enables a low-rank auxiliary field inside each existing NCFN layer. It is additive: local causal fields, prefix associative memory, explicit subtractive inhibition, gated channel updates, and the byte readout remain intact.

The auxiliary field projects each layer state into a compact latent width (default: max(16, width/8)) and combines these mechanisms:

| Mechanism | Implementation | Intended hypothesis |
|---|---|---|
| Adaptive constraint activity | Learned proposal and activity gate | Modulate constraint-related features by context |
| Multi-timescale memory | Causal moving averages over configured windows | Preserve short-, medium-, and long-range regularities |
| Conflict detection | Interaction between two learned feature channels | Detect internally competing constraint signals |
| Constraint propagation | Causal interaction with the preceding latent state | Carry related activity forward without future access |
| Predictive constraint state | Shifted slow state projected into the current field | Provide a prior-position estimate |
| Representation competition | Softmax competition between learned feature groups | Encourage feature specialization |
| Constraint resonance | Multiplicative interactions between timescales | Amplify recurring cross-scale structure |
| Field consolidation | Learned projection of the slow field | Preserve persistent activity patterns |
| Context-adaptive pressure | Learned gate over the combined auxiliary field | Regulate the auxiliary contribution |

These names describe architectural hypotheses. In particular, the learned channels are not known semantic positive/negative labels, and conflict activation is not a proof of logical contradiction.

The auxiliary field is low-rank to limit the parameter increase. With the 768-wide, 14-layer target, the expected parameter count is 103,659,376. The instantiated parameter-count tool is authoritative and must be run before profiling.

## Relational inference research utility

`nol.relations.derive_constraint_closure` provides a separate, explicit symbolic evaluation utility. It supports only declared rules:

- Symmetry for `not_equal` and explicitly mutual `mutually_excludes`.
- Transitivity for strict `precedes`.
- Detection of strict-order cycles as contradictions.

It does not parse natural language, infer category membership, or feed derived facts into the optimizer. This separation lets us test whether NOL's learned representations exhibit relational generalization without silently giving the model symbolic answers during training. The utility is an oracle/reference for controlled experiments, not evidence that the neural network has learned these rules.

## Negative-only adaptive pressure

The target configuration enables detached hard-negative weighting for the margin objective. At each batch, already-marked forbidden continuations are weighted according to their current probability relative to other marked continuations. Weights are normalized to mean one over selected positions and clipped to configured bounds.

This changes relative emphasis only among negative labels. It does not create positive targets, reward an alternative byte, or change which positions are supervised. It is a batch-local adaptive mechanism, not a persistent memory of violations across optimizer steps.

## Training-side mechanisms

- **Constraint curriculum:** an optional checkpointable sampler gradually expands the eligible training subset from lower to higher negative-byte rarity. Rarity is only a sampling/coverage proxy, not a semantic difficulty label. Its permutation, cursor, and progress are stored in checkpoints. The target config enables it with an initial 25% subset.
- **Adaptive negative pressure:** a detached, batch-local weighting scheme gives greater relative weight to currently higher-probability forbidden continuations. It is calibrated against the uniform byte probability, so it remains active even with one negative per microbatch, and never rewards alternatives. It is enabled for the target margin objective.
- **Inhibitory plasticity:** inhibitory-stream parameters use a dedicated AdamW parameter group with an independent learning-rate multiplier. The target uses a neutral multiplier of 1.0 until controlled sweeps justify a different value.
- **Gradient geometry:** an optional per-layer sketch tracks cosine similarity between successive optimizer-step gradient signatures. It is diagnostic only and never modifies gradients. The signature is an approximation based on per-parameter chunk means, not an exact full-gradient cosine. The target config enables 16 chunks.

These mechanisms are experimental. Curriculum ordering can change which negative examples are seen early; adaptive pressure changes relative emphasis among negative labels; gradient geometry adds measurement overhead. Their effects must be isolated with ablations and multiple seeds before interpreting any training result.


## Neural Activation Pathway Search (NAPS) prototype

NAPS is a separate, bounded research utility; it is not another layer in the ordinary NCFN forward pass and is not part of the current negative-only training objective. It accepts an already-causal NCFN activation tensor shaped `[batch, time, dim]`, adds one learned branch code per candidate pathway, and evolves each branch for a fixed number of steps. When attached to an NCFN, it reuses the exact selected `ConstraintFieldLayer` object and its parameters; a small standalone transition exists for isolated mechanism tests.

The returned trajectory has shape `[steps + 1, batch, branches, time, dim]`. The prototype does not rank, prune, merge, or verify pathways; it does not decode an answer or determine correctness. Its causal behavior depends on receiving causal features and using a causal shared layer. The current procedural trainer does not train NAPS end-to-end or use it to alter the loss.

See [the NAPS prototype note](research/NAPS_PROTOTYPE.md) for the implementation boundary, tests, planned evaluations, and evidence required before deeper integration.
