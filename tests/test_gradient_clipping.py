import pytest
import torch

from training.gradient_clipping import clip_gradients_


def test_adaptive_clipping_scales_matrix_relative_to_parameter_norm_and_skips_vectors():
    matrix = torch.nn.Parameter(torch.tensor([[3.0, 4.0]]))
    vector = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
    matrix.grad = torch.tensor([[30.0, 40.0]])
    vector.grad = torch.tensor([20.0, 0.0])

    result = clip_gradients_(
        [matrix, vector], mode="adaptive", agc_clip_factor=0.1,
        eps=1.0e-6, skip_1d=True,
    )

    assert result["clipped_parameter_count"] == 1
    assert result["eligible_parameter_count"] == 1
    assert torch.linalg.vector_norm(matrix.grad).item() == pytest.approx(0.5, rel=1e-5)
    assert torch.equal(vector.grad, torch.tensor([20.0, 0.0]))
    assert result["post_clip_global_norm"] < result["pre_clip_global_norm"]


def test_global_clipping_preserves_legacy_global_norm_semantics():
    parameter = torch.nn.Parameter(torch.tensor([[1.0, 2.0]]))
    parameter.grad = torch.tensor([[3.0, 4.0]])

    result = clip_gradients_([parameter], mode="global", max_norm=1.0)

    assert result["pre_clip_global_norm"] == pytest.approx(5.0)
    assert result["post_clip_global_norm"] == pytest.approx(1.0, rel=1e-5)
    assert result["clipped_parameter_count"] == 1


def test_adaptive_clipping_rejects_invalid_factor():
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    parameter.grad = torch.ones_like(parameter)
    with pytest.raises(ValueError):
        clip_gradients_([parameter], mode="adaptive", agc_clip_factor=0.0)
