import copy
from types import SimpleNamespace

import torch
from torch import nn

from utils.mean_teacher import MeanTeacher, mean_teacher_step, segmentation_loss, weighted_dice
from utils.utils import DiceLoss

CLASSES = 4


class Branch(nn.Module):
    def __init__(self, with_text):
        super().__init__()
        self.visual, self.guided = (nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                                                  nn.Conv2d(8, CLASSES, 1)) for _ in range(2))
        if with_text:
            self.text_encoder = nn.Linear(3, 3).requires_grad_(False)

    def forward(self, x):
        x = x[0] if isinstance(x, list) else x
        return self.visual(x), self.guided(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch1, self.branch2 = Branch(True), Branch(False)

    def forward(self, data, step=1):
        return self.branch1(data) if step == 1 else self.branch2(data)


def batch(n=2):
    return (*torch.randn(3, n, 1, 16, 16), {}, {})


def test_teacher_is_an_independent_ema_sharing_only_the_text_encoder():
    net = Net()
    teacher = MeanTeacher(net, 0.9)
    assert teacher.model.branch1.text_encoder is net.branch1.text_encoder
    start = copy.deepcopy(net.state_dict())
    with torch.no_grad():
        for p in net.branch2.parameters():
            p.add_(1.0)
    teacher.steps = 1000  # past the warm-up
    teacher.update(net)
    key = "branch2.guided.0.weight"
    assert torch.allclose(teacher.model.state_dict()[key], start[key] + 0.1, atol=1e-6)
    assert not any(p.requires_grad for p in teacher.model.parameters())
    assert net.branch2.guided[0].weight.requires_grad
    net.load_state_dict(teacher.model.state_dict(), strict=True)  # checkpoints stay compatible


def test_unweighted_dice_matches_the_original_when_all_classes_are_present():
    logits, target = torch.randn(2, CLASSES, 16, 16), torch.randint(CLASSES, (2, 16, 16))
    assert torch.allclose(weighted_dice(logits, target), DiceLoss(CLASSES)(logits, target, softmax=True), atol=1e-5)


def test_zero_confidence_gives_zero_loss_and_ignores_the_label():
    logits, target = torch.randn(1, CLASSES, 8, 8, requires_grad=True), torch.randint(CLASSES, (1, 8, 8))
    loss = segmentation_loss(logits, target, torch.zeros(1, 8, 8))
    loss.backward()
    assert loss.item() == 0 and logits.grad.abs().sum() == 0


def test_lower_confidence_gives_a_proportionally_lower_loss():
    logits, target = torch.randn(1, CLASSES, 8, 8), torch.randint(CLASSES, (1, 8, 8))
    full, low = (segmentation_loss(logits, target, torch.full((1, 8, 8), c)) for c in (1.0, 0.1))
    assert torch.allclose(low, 0.1 * full, atol=1e-5)


def test_step_starts_supervised_and_trains_only_the_student():
    torch.manual_seed(0)
    net, args = Net(), SimpleNamespace(num_classes=CLASSES, pseudo_confidence=0.0)
    teacher = MeanTeacher(net, 0.99)
    target = torch.randint(CLASSES, (2, 16, 16))
    early = mean_teacher_step(net, teacher, batch(), batch(), target, 0, args)
    supervised = early["loss_sup_l"] + early["loss_sup_r"]
    assert (early["total"] - supervised).abs() < 0.02 * supervised
    late = mean_teacher_step(net, teacher, batch(), batch(), target, 100, args)
    args.unsup_weight = 0.0
    control = mean_teacher_step(net, teacher, batch(), batch(), target, 100, args)
    assert torch.equal(control["total"], control["loss_sup_l"] + control["loss_sup_r"])
    late["total"].backward()
    for name, p in net.named_parameters():
        assert (p.grad is not None and torch.isfinite(p.grad).all()) or "text_encoder" in name, name
    assert all(p.grad is None for p in teacher.model.parameters())
