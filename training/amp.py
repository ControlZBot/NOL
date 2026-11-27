"""Version-compatible automatic mixed-precision scaler construction."""
import torch


def make_grad_scaler(enabled: bool):
    """Use the unified AMP API when available, otherwise the CUDA legacy API."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            # Older torch releases exposed GradScaler without the device argument.
            try:
                return torch.amp.GradScaler(enabled=enabled)
            except TypeError:
                pass
    return torch.cuda.amp.GradScaler(enabled=enabled)
