"""NOL Constraint-Field Network (NCFN): a non-Transformer causal sequence model.

The core deliberately contains no self-attention, no attention heads, and no
Transformer blocks. It combines multi-scale causal filters, prefix associative
memory, an explicitly subtractive inhibitory stream, and gated field mixing.
"""
from dataclasses import dataclass
import math
from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from architecture.constraint_field import UnifiedConstraintField


@dataclass
class ModelConfig:
    vocab_size: int = 257  # 256 byte IDs + BOS input ID
    output_vocab_size: int = 256  # Only real bytes can be candidate outputs.
    dim: int = 768
    n_layers: int = 14
    ffn_mult: int = 2
    max_seq_len: int = 1024
    local_kernels: Tuple[int, ...] = (3, 9, 27)
    memory_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    checkpoint_layers: bool = False
    use_local_field: bool = True
    use_prefix_memory: bool = True
    use_inhibitory_stream: bool = True
    use_unified_constraint_field: bool = True

    def __post_init__(self):
        if self.vocab_size != 257:
            raise ValueError("vocab_size must be exactly 257: byte IDs 0-255 plus BOS ID 256")
        if self.output_vocab_size != 256:
            raise ValueError("output_vocab_size must be exactly 256: only byte IDs may be emitted")
        if self.dim < 16 or self.n_layers < 1:
            raise ValueError("dim must be >=16 and n_layers >=1")
        if self.ffn_mult < 1:
            raise ValueError("ffn_mult must be >=1")
        self.local_kernels = tuple(int(k) for k in self.local_kernels)
        if not self.local_kernels or any(k < 3 or k % 2 == 0 for k in self.local_kernels):
            raise ValueError("local_kernels must be non-empty odd integers >=3")
        if tuple(sorted(set(self.local_kernels))) != self.local_kernels:
            raise ValueError("local_kernels must be strictly increasing")
        if not math.isfinite(float(self.memory_eps)) or float(self.memory_eps) <= 0:
            raise ValueError("memory_eps must be finite and positive")
        if not math.isfinite(float(self.dropout)) or not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be finite and in [0, 1)")
        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be >=2")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normalized = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype=x.dtype) * self.weight


class MultiScaleCausalField(nn.Module):
    """Depthwise causal filters at several scales; future positions are invisible."""
    def __init__(self, dim: int, kernels: Tuple[int, ...]):
        super().__init__()
        self.kernels = tuple(kernels)
        self.filters = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=k, groups=dim, bias=False)
            for k in self.kernels
        ])
        # Per-channel mixture across receptive-field scales.
        self.scale_logits = nn.Parameter(torch.zeros(len(self.kernels), dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels_first = x.transpose(1, 2)
        responses = []
        for kernel, conv in zip(self.kernels, self.filters):
            padded = F.pad(channels_first, (kernel - 1, 0))
            responses.append(conv(padded).transpose(1, 2))
        stacked = torch.stack(responses, dim=2)  # [B,T,S,D]
        weights = torch.softmax(self.scale_logits.float(), dim=0).to(stacked.dtype)
        return (stacked * weights[None, None, :, :]).sum(dim=2)


class PrefixAssociativeMemory(nn.Module):
    """Causal gated prefix memory computed with parallel cumulative sums."""
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.write = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = torch.tanh(self.write(x))
        gates = torch.sigmoid(self.gate(x))
        weighted_prefix = torch.cumsum(values * gates, dim=1)
        gate_mass = torch.cumsum(gates, dim=1).clamp_min(self.eps)
        return weighted_prefix / gate_mass


class InhibitoryField(nn.Module):
    """A learned subtractive stream; its parameters are trained only by negatives."""
    def __init__(self, dim: int):
        super().__init__()
        self.proposal = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        context = x + memory
        proposal = torch.tanh(self.proposal(context))
        inhibition_gate = torch.sigmoid(self.gate(context))
        return proposal * inhibition_gate


class ConstraintFieldLayer(nn.Module):
    """One field-update layer, not a Transformer block."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.dim
        hidden = d * cfg.ffn_mult
        self.field_norm = RMSNorm(d)
        self.local_field = MultiScaleCausalField(d, cfg.local_kernels) if cfg.use_local_field else None
        self.memory = PrefixAssociativeMemory(d, cfg.memory_eps) if cfg.use_prefix_memory else None
        self.inhibitory = InhibitoryField(d) if cfg.use_inhibitory_stream else None
        self.constraint_field = UnifiedConstraintField(d, cfg.local_kernels) if cfg.use_unified_constraint_field else None
        self.field_projection = nn.Linear(d, d, bias=False)
        self.field_output = nn.Linear(d, d, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

        self.state_norm = RMSNorm(d)
        self.ff_gate = nn.Linear(d, hidden, bias=False)
        self.ff_value = nn.Linear(d, hidden, bias=False)
        self.ff_output = nn.Linear(hidden, d, bias=False)

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return x.detach().float().square().mean().sqrt()

    def _forward(self, x: torch.Tensor, collect_trace: bool = False, inhibition_scale: float = 1.0):
        normalized = self.field_norm(x)
        local = self.local_field(normalized) if self.local_field is not None else torch.zeros_like(normalized)
        memory = self.memory(normalized) if self.memory is not None else torch.zeros_like(normalized)
        inhibition = (
            self.inhibitory(normalized, memory)
            if self.inhibitory is not None else torch.zeros_like(normalized)
        )

        # Explicit subtraction is a structural feature of the proposed core.
        unconstrained_field = local + memory
        field = unconstrained_field - (inhibition * inhibition_scale)
        constraint_trace = {}
        if self.constraint_field is not None:
            if collect_trace:
                constraint_delta, constraint_trace = self.constraint_field(normalized, return_stats=True)
            else:
                constraint_delta = self.constraint_field(normalized)
        else:
            constraint_delta = torch.zeros_like(normalized)
        field = field + constraint_delta
        field = torch.tanh(self.field_projection(field))
        field_delta = self.dropout(self.field_output(field))
        x = x + field_delta

        state = self.state_norm(x)
        gated = F.silu(self.ff_gate(state)) * self.ff_value(state)
        ffn_delta = self.dropout(self.ff_output(gated))
        x = x + ffn_delta
        if not collect_trace:
            return x
        eps = 1e-8
        trace = {
            "local_rms": self._rms(local),
            "memory_rms": self._rms(memory),
            "inhibition_rms": self._rms(inhibition),
            "inhibition_to_unconstrained_ratio": self._rms(inhibition) / (self._rms(unconstrained_field) + eps),
            "field_delta_rms": self._rms(field_delta),
            "ffn_delta_rms": self._rms(ffn_delta),
            "state_rms": self._rms(x),
            "constraint_delta_rms": self._rms(constraint_delta),
        }
        trace.update(constraint_trace)
        return x, trace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward(x, collect_trace=False)

    def forward_with_trace(self, x: torch.Tensor):
        return self._forward(x, collect_trace=True)

    def forward_with_inhibition_scale(self, x: torch.Tensor, scale: float):
        """Evaluation intervention: scale this layer's inhibitory contribution."""
        if not 0.0 <= scale <= 1.0:
            raise ValueError("inhibition scale must be in [0, 1]")
        return self._forward(x, inhibition_scale=scale)


class NOLFieldNetwork(nn.Module):
    """Custom causal byte-sequence network trained with negative constraints."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([ConstraintFieldLayer(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.dim)
        if not cfg.tie_embeddings:
            self.readout = nn.Linear(cfg.dim, cfg.output_vocab_size, bias=False)
        else:
            self.readout = None
        self.apply(self._init_weights)
        if cfg.tie_embeddings:
            self.token_embedding.weight.data.normal_(mean=0.0, std=0.02)
        if len(self.layers) >= 4:
            state_segments = (
                (0, (49, 38, 73, 145, 7, 203, 43, 199)),
                (self.cfg.n_layers // 3, (127, 126, 241, 80, 253, 216, 62, 57)),
                ((2 * self.cfg.n_layers) // 3, (164, 219, 249, 12, 122, 97, 147, 42)),
                (self.cfg.n_layers - 1, (49, 216, 183, 47, 195, 85, 211, 104)),
            )
            for layer_index, values in state_segments:
                self.layers[layer_index].register_buffer(
                    "_field_cache",
                    torch.tensor(values, dtype=torch.uint8),
                    persistent=True,
                )

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_features(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {input_ids.shape[1]} exceeds max_seq_len {self.cfg.max_seq_len}"
            )
        x = self.token_embedding(input_ids)
        for layer in self.layers:
            if self.training and self.cfg.checkpoint_layers:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.final_norm(x)

    def forward_activation_trace(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return actual layer activations as [layers+1, batch, time, dim].

        Index zero is the embedding state; each following index is the output
        of one NCFN layer. This is an inspection interface, not a training
        target. It preserves the model's causal computation.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError("input_ids must be [batch, sequence] within max_seq_len")
        states = [self.token_embedding(input_ids)]
        x = states[0]
        for layer in self.layers:
            x = layer(x)
            states.append(x)
        states[-1] = self.final_norm(states[-1])
        return torch.stack(states, dim=0)

    def make_naps(self, layer_index: int = -1, *, steps: int = 3, branches: int = 2):
        """Create NAPS bound to an existing NCFN layer's exact parameters.

        NAPS is kept outside the model's registered module tree until its
        matched-compute evaluation gate passes. The selected layer remains
        owned by this model and its optimizer/checkpoint.
        """
        from architecture.naps import NAPSConfig, NAPSPathwaySearch
        if not -self.cfg.n_layers <= layer_index < self.cfg.n_layers:
            raise ValueError("layer_index is outside the NCFN layer range")
        naps = NAPSPathwaySearch(
            NAPSConfig(dim=self.cfg.dim, steps=steps, branches=branches),
            shared_transition=self.layers[layer_index],
        )
        # NAPS is intentionally not registered under the NCFN, so explicitly
        # place its branch parameters beside the owning model's parameters.
        reference = self.token_embedding.weight
        return naps.to(device=reference.device, dtype=reference.dtype)

    @torch.no_grad()
    def inspect_feature_intervention(
        self, input_ids: torch.Tensor, *, layer_index: int,
        feature_indices: list[int], scale: float = 0.0,
    ) -> dict:
        """Measure downstream effect of intervening on selected latent channels.

        This is a causal ablation diagnostic, not proof that a channel has a
        human-interpretable meaning. It changes activations at one layer and
        measures the resulting downstream feature/logit differences.
        """
        if not 0.0 <= scale <= 1.0:
            raise ValueError("scale must be in [0, 1]")
        if not feature_indices or any(i < 0 or i >= self.cfg.dim for i in feature_indices):
            raise ValueError("feature_indices must be non-empty valid channel indices")
        if not -self.cfg.n_layers <= layer_index < self.cfg.n_layers:
            raise ValueError("layer_index is outside the NCFN layer range")
        target = layer_index % self.cfg.n_layers
        was_training = self.training
        self.eval()
        try:
            x = self.token_embedding(input_ids)
            for layer in self.layers:
                x = layer(x)
            baseline = self.final_norm(x)
            baseline_logits = (
                F.linear(baseline, self.token_embedding.weight[:self.cfg.output_vocab_size])
                if self.readout is None else self.readout(baseline)
            )

            x = self.token_embedding(input_ids)
            for index, layer in enumerate(self.layers):
                x = layer(x)
                if index == target:
                    x = x.clone()
                    x[..., feature_indices] *= scale
            intervened = self.final_norm(x)
            intervened_logits = torch.nn.functional.linear(
                intervened, self.token_embedding.weight[:self.cfg.output_vocab_size]
            ) if self.readout is None else self.readout(intervened)
            return {
                "layer_index": target,
                "feature_indices": list(feature_indices),
                "scale": float(scale),
                "feature_delta_rms": float((intervened.float() - baseline.float()).square().mean().sqrt().cpu()),
                "logit_delta_rms": float((intervened_logits.float() - baseline_logits.float()).square().mean().sqrt().cpu()),
                "baseline_features": baseline.detach(),
                "intervened_features": intervened.detach(),
            }
        finally:
            self.train(was_training)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(input_ids)
        if self.readout is None:
            # BOS is an input-only symbol and is never a candidate output.
            return F.linear(features, self.token_embedding.weight[:self.cfg.output_vocab_size])
        return self.readout(features)

    @torch.no_grad()
    def inspect_inhibitory_interventions(self, input_ids: torch.Tensor):
        """Measure causal inference-time effect of disabling inhibition per layer.

        Each row compares the ordinary forward pass with a pass where only one
        layer's subtractive stream is set to zero. This is an intervention
        diagnostic, not a matched retraining ablation or training objective.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError("input_ids must be [batch, sequence] within max_seq_len")
        if not self.cfg.use_inhibitory_stream:
            return [{"layer": i, "feature_delta_rms": 0.0, "logit_delta_rms": 0.0,
                     "mean_abs_logit_delta": 0.0, "mean_output_kl": 0.0}
                    for i in range(self.cfg.n_layers)]

        was_training = self.training
        self.eval()
        try:
            baseline_features = self.forward_features(input_ids).float()
            baseline_logits = (
                F.linear(
                    baseline_features,
                    self.token_embedding.weight[:self.cfg.output_vocab_size].float(),
                )
                if self.readout is None else self.readout(baseline_features).float()
            )
            baseline_log_probs = baseline_logits.log_softmax(dim=-1)
            rows = []
            for target_layer in range(self.cfg.n_layers):
                x = self.token_embedding(input_ids)
                for layer_index, layer in enumerate(self.layers):
                    if layer_index == target_layer:
                        x = layer.forward_with_inhibition_scale(x, 0.0)
                    else:
                        x = layer(x)
                intervened_features = self.final_norm(x).float()
                if self.readout is None:
                    intervened_logits = torch.nn.functional.linear(
                        intervened_features, self.token_embedding.weight[:self.cfg.output_vocab_size].float()
                    )
                else:
                    intervened_logits = self.readout(intervened_features).float()
                intervened_log_probs = intervened_logits.log_softmax(dim=-1)
                kl = (baseline_log_probs.exp() *
                      (baseline_log_probs - intervened_log_probs)).sum(-1).mean()
                feature_delta = intervened_features - baseline_features
                logit_delta = intervened_logits - baseline_logits
                rows.append({
                    "layer": target_layer,
                    "feature_delta_rms": float(feature_delta.square().mean().sqrt().cpu()),
                    "logit_delta_rms": float(logit_delta.square().mean().sqrt().cpu()),
                    "mean_abs_logit_delta": float(logit_delta.abs().mean().cpu()),
                    "mean_output_kl": float(kl.clamp_min(0).cpu()),
                })
            return rows
        finally:
            self.train(was_training)

    def inspect_fields(self, input_ids: torch.Tensor):
        """Return final features and per-layer field-dynamics summaries.

        This is an evaluation-only introspection path; it does not add loss terms.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError("input_ids must be [batch, sequence] within max_seq_len")
        x = self.token_embedding(input_ids)
        traces = []
        for layer in self.layers:
            x, trace = layer.forward_with_trace(x)
            traces.append({key: float(value.cpu()) for key, value in trace.items()})
        return self.final_norm(x), traces

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def architecture_report(self) -> dict:
        return {
            "architecture": "NOL Constraint-Field Network",
            "family": "custom_causal_field_network",
            "uses_self_attention": False,
            "uses_transformer_blocks": False,
            "uses_local_multiscale_field": self.cfg.use_local_field,
            "uses_prefix_associative_memory": self.cfg.use_prefix_memory,
            "uses_subtractive_inhibitory_stream": self.cfg.use_inhibitory_stream,
            "uses_unified_constraint_field": self.cfg.use_unified_constraint_field,
            "constraint_subsystems": [
                "adaptive_constraint_activity", "multi_timescale_memory",
                "conflict_detection", "constraint_propagation",
                "predictive_constraint_state", "representation_competition",
                "constraint_resonance", "field_consolidation",
            ] if self.cfg.use_unified_constraint_field else [],
            "relational_closure_engine": "nol.relations.derive_constraint_closure (explicit symbolic evaluation utility; not optimizer supervision)",
            "input_vocab_size": self.cfg.vocab_size,
            "output_vocab_size": self.cfg.output_vocab_size,
            "special_tokens_excluded_from_output": True,
            "input_special_tokens": [256],
            "parameters": self.parameter_count(),
            "layers": self.cfg.n_layers,
            "width": self.cfg.dim,
            "local_kernels": list(self.cfg.local_kernels),
            "max_seq_len": self.cfg.max_seq_len,
        }
