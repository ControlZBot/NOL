"""Low-overhead sketch of layerwise gradient-direction relationships.

This is diagnostic only: it never changes gradients, loss, optimizer state, or
parameter updates. The signature is a coarse per-parameter chunk-mean sketch,
not an exact cosine over the full model gradient vector.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class GradientGeometryTracker:
    def __init__(self, chunks: int = 16):
        if chunks < 2:
            raise ValueError("chunks must be >= 2")
        self.chunks = int(chunks)
        self.previous = {}

    def _group_name(self, name: str) -> str:
        parts = name.split(".")
        return ".".join(parts[:2]) if parts[0] == "layers" and len(parts) > 1 else parts[0]

    def observe(self, model):
        grouped = {}
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            flat = parameter.grad.detach().float().reshape(-1)
            pieces = torch.tensor_split(flat, min(self.chunks, max(1, flat.numel())))
            signature = torch.stack([piece.mean() for piece in pieces])
            if signature.numel() < self.chunks:
                signature = F.pad(signature, (0, self.chunks - signature.numel()))
            key = self._group_name(name)
            grouped.setdefault(key, []).append(signature)

        similarities = []
        next_previous = {}
        for key, signatures in grouped.items():
            current = torch.stack(signatures).mean(dim=0).cpu()
            previous = self.previous.get(key)
            if previous is not None:
                denom = current.norm() * previous.norm()
                if float(denom) > 1e-12:
                    similarities.append(float(F.cosine_similarity(
                        current.unsqueeze(0), previous.unsqueeze(0)
                    ).item()))
            next_previous[key] = current
        self.previous = next_previous
        return {
            "gradient_geometry_mean_cosine": (
                sum(similarities) / len(similarities) if similarities else float("nan")
            ),
            "gradient_geometry_groups": len(similarities),
        }
