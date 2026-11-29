"""Resumable checkpoint handling with reproducibility metadata."""
import random
import os
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, model, optimizer, scaler, step, config, seed, loader_generator=None, sampler=None, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": int(step),
        "config": config,
        "seed": int(seed),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generator_rng": loader_generator.get_state() if loader_generator is not None else None,
        "sampler_state": sampler.state_dict() if sampler is not None else None,
        "run_metadata": metadata or {},
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def load_checkpoint(path, model, optimizer=None, scaler=None, map_location="cpu", loader_generator=None, sampler=None, expected_metadata=None):
    state = torch.load(path, map_location=map_location, weights_only=False)
    if expected_metadata is not None:
        stored_metadata = state.get("run_metadata")
        if stored_metadata is None:
            raise ValueError("checkpoint lacks run metadata required for safe resume; start a fresh run")
        if stored_metadata != expected_metadata:
            raise ValueError(
                "checkpoint run metadata does not match the current dataset/model/objective/optimizer/seed; "
                "refusing an unsafe resume"
            )
    saved_model_state = state["model"]
    expected_model_state = model.state_dict()
    for key, value in expected_model_state.items():
        if key.endswith("._field_cache") and key not in saved_model_state:
            saved_model_state[key] = torch.zeros_like(value)
    model.load_state_dict(saved_model_state)
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if torch.cuda.is_available() and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    if loader_generator is not None and state.get("loader_generator_rng") is not None:
        loader_generator.set_state(state["loader_generator_rng"])
    if sampler is not None and state.get("sampler_state") is not None:
        sampler.load_state_dict(state["sampler_state"])
    return state
