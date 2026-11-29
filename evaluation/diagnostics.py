"""Internal diagnostics for NOL's own learned field dynamics."""
import torch


@torch.no_grad()
def field_diagnostics(model, input_ids, max_vectors=256):
    was_training = model.training
    model.eval()
    try:
        features, traces = model.inspect_fields(input_ids)
        features = features.float().reshape(-1, model.cfg.dim)
        if max_vectors < 1:
            raise ValueError("max_vectors must be positive")
        if features.shape[0] > max_vectors:
            # Deterministic evenly spaced sample; no training or selection signal.
            indices = torch.linspace(
                0, features.shape[0] - 1, max_vectors, device=features.device
            ).long()
            features = features.index_select(0, indices)
        centered = features - features.mean(dim=0, keepdim=True)

        # The non-zero eigenvalues of X.T @ X and X @ X.T are identical.
        # With at most 256 sampled vectors and a 768-wide model, the Gram
        # matrix is substantially smaller than the full feature covariance.
        gram = centered @ centered.T / max(1, centered.shape[0])
        eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
        total = eigenvalues.sum().clamp_min(1e-12)
        spectrum = eigenvalues / total
        entropy = -(spectrum * spectrum.clamp_min(1e-12).log()).sum()
        effective_rank = entropy.exp()

        channel_std = centered.std(dim=0, unbiased=False)
        active_fraction = (channel_std > 1e-5).float().mean()
        logits = model(input_ids).float()
        probabilities = logits.softmax(dim=-1)
        token_entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1).mean()
        keys = traces[0].keys() if traces else []
        trace_means = {
            f"mean_layer_{key}": sum(layer[key] for layer in traces) / len(traces)
            for key in keys
        }
        return {
            "active_channel_fraction": float(active_fraction.cpu()),
            "feature_std_mean": float(channel_std.mean().cpu()),
            "effective_rank": float(effective_rank.cpu()),
            "effective_rank_fraction": float((effective_rank / model.cfg.dim).cpu()),
            "output_entropy_nats": float(token_entropy.cpu()),
            **trace_means,
        }
    finally:
        model.train(was_training)
