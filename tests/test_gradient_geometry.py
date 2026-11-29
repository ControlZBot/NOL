import torch

from training.gradient_geometry import GradientGeometryTracker


def test_gradient_geometry_tracker_observes_repeatable_layer_signatures():
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
    tracker = GradientGeometryTracker(chunks=8)
    x = torch.randn(4, 8)
    model(x).square().mean().backward()
    first = tracker.observe(model)
    assert first["gradient_geometry_groups"] == 0
    model.zero_grad(set_to_none=True)
    model(x).square().mean().backward()
    second = tracker.observe(model)
    assert second["gradient_geometry_groups"] > 0
    assert -1.00001 <= second["gradient_geometry_mean_cosine"] <= 1.00001
