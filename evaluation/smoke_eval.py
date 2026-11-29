"""Offline negative-only evaluation; never used for gradient updates."""
import torch


@torch.no_grad()
def negative_probability(model, input_ids, targets, mask):
    was_training = model.training
    model.eval()
    try:
        logits = model(input_ids)
        probs = logits.float().softmax(-1)
        selected_mask = mask.to(device=probs.device, dtype=torch.bool)
        selected_targets = targets.to(device=probs.device, dtype=torch.long)
        selected = probs[selected_mask].gather(
            -1, selected_targets[selected_mask].unsqueeze(-1)
        ).squeeze(-1)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean()
        return {
            "count": int(selected.numel()),
            "mean_negative_probability": float(selected.mean()) if selected.numel() else float("nan"),
            "max_negative_probability": float(selected.max()) if selected.numel() else float("nan"),
            "output_entropy_nats": float(entropy),
        }
    finally:
        model.train(was_training)
