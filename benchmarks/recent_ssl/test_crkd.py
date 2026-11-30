import torch

from benchmarks.recent_ssl.train_crkd_spider import (
    class_semantic_distillation,
    cross_knowledge_distillation,
    low_entropy_consistency,
)


def test_crkd_losses_are_finite() -> None:
    batch, classes, height, width, channels = 2, 20, 16, 16, 8
    weak = torch.randn(batch, classes, height, width)
    strong = torch.randn_like(weak, requires_grad=True)
    perturbed = torch.randn_like(weak, requires_grad=True)
    strong_features = torch.randn(batch, channels, height, width, requires_grad=True)
    perturbed_features = torch.randn_like(strong_features, requires_grad=True)
    labels = torch.randint(0, classes, (batch, height, width))
    valid = torch.ones_like(labels, dtype=torch.bool)
    csd = class_semantic_distillation(
        strong_features, labels, (strong_features, perturbed_features), labels, valid
    )
    lec = low_entropy_consistency(strong, perturbed)
    cpkd, cfkd, included = cross_knowledge_distillation(
        weak, strong, perturbed, strong_features, perturbed_features, 0.0
    )
    loss = csd + lec + cpkd + cfkd
    assert torch.isfinite(loss)
    assert 0.0 <= float(included) <= 1.0
    loss.backward()


def test_crkd_empty_confidence_is_safe() -> None:
    shape = (1, 20, 8, 8)
    weak = torch.zeros(shape)
    strong = torch.randn(shape, requires_grad=True)
    perturbed = torch.randn(shape, requires_grad=True)
    features = torch.randn(1, 4, 8, 8, requires_grad=True)
    cpkd, cfkd, included = cross_knowledge_distillation(
        weak, strong, perturbed, features, features.clone(), 0.8
    )
    assert float(included) == 0.0
    assert float(cpkd) == 0.0
    assert float(cfkd) == 0.0

