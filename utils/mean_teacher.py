"""``ssl_strategy: mean_teacher``: cross pseudo supervision with an EMA teacher.

Differences from the legacy CPS loop in ``trainer.py``:

* pseudo-labels come from an EMA copy of the network in eval mode, not from the
  noisy student of the same step;
* the teacher sees the original view, the student a strong intensity view of the
  same unlabeled slice (geometry is unchanged);
* cross supervision uses unlabeled slices only (labeled ones have their GT),
  is weighted by the teacher's confidence and ramps up from zero;
* the visual outputs are also supervised with GT on labeled slices.

The paper's regional design is kept: the left branch learns boundaries from the
right one, the right branch learns interiors from the left one.
"""
import copy

import torch
import torch.nn.functional as F

from dataset.strong_aug import strong_intensity
from utils.ramps import sigmoid_rampup
from utils.utils import get_boundary_and_interior_masks


class MeanTeacher:
    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError("ema_decay must be in (0, 1)")
        # The text encoder is frozen: share it instead of storing a second copy.
        text_encoder = getattr(model.branch1, "text_encoder", None)
        # The teacher's eval() reaches the shared encoder, so make that explicit: the
        # student also reads text without dropout (as with freeze_text_eval: true).
        memo = {}
        if text_encoder is not None:
            text_encoder.freeze_eval = True
            memo[id(text_encoder)] = text_encoder
        self.model = copy.deepcopy(model, memo)
        shared = {id(p) for p in model.parameters()}
        for parameter in self.model.parameters():
            if id(parameter) not in shared:
                parameter.requires_grad_(False)
        self.decay = decay
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(self.decay, 1 - 1 / (self.steps + 1))
        for ema, value in zip(self.model.parameters(), model.parameters()):
            if ema is not value:
                ema.lerp_(value, 1 - decay)
        for ema, value in zip(self.model.buffers(), model.buffers()):
            if ema is not value:
                ema.copy_(value)

    @torch.no_grad()
    def pseudo_labels(self, image, lf, hf, text, text2):
        """(labels, confidence) of the left and right text-guided outputs."""
        self.model.eval()
        _, left = self.model([torch.cat([image, lf], dim=1), text, text2], step=1)
        _, right = self.model(torch.cat([image, hf], dim=1), step=2)
        return tuple(labels_and_confidence(logits) for logits in (left, right))


def labels_and_confidence(logits):
    confidence, labels = torch.softmax(logits.float(), dim=1).max(dim=1)
    return labels, confidence


def weighted_dice(logits, target, weight=None):
    """The Dice loss of ``utils.DiceLoss`` with an optional pixel weight.

    Classes absent from the target are skipped: in the original they add a
    constant of about 1 with a negligible gradient."""
    prob = torch.softmax(logits, dim=1)
    onehot = F.one_hot(target.long(), logits.shape[1]).movedim(-1, 1).to(prob)
    weight = torch.ones_like(prob[:, :1]) if weight is None else weight[:, None]
    dims = (0, 2, 3)
    size = (weight * onehot).sum(dims)
    dice = 2 * (weight * prob * onehot).sum(dims) / ((weight * prob ** 2).sum(dims) + size).clamp_min(1e-5)
    present = size > 0
    return (1 - dice)[present].mean() if present.any() else logits.sum() * 0


def segmentation_loss(logits, target, weight=None, region=None):
    """0.4 CE + 0.6 Dice. CE is limited to ``region``; both are confidence-weighted.

    Neither term is renormalised by the confidence, so uncertain batches contribute
    less: CE is divided by the region size and Dice (a ratio, in which a common
    weight cancels) is scaled by the mean weight."""
    ce = F.cross_entropy(logits, target.long(), reduction="none")
    region = torch.ones_like(ce) if region is None else region
    pixel = region if weight is None else region * weight
    dice = weighted_dice(logits, target, weight)
    if weight is not None:
        dice = dice * weight.mean()
    return 0.4 * (ce * pixel).sum() / region.sum().clamp_min(1) + 0.6 * dice


def mean_teacher_step(model, teacher, labeled, unlabeled, target, epoch, args):
    """Loss dictionary for one batch; ``total`` is the value to backpropagate.

    ``labeled`` / ``unlabeled`` are (image, lf, hf, text, text2).
    """
    image, lf, hf, text, text2 = labeled
    u_image, u_lf, u_hf, u_text, u_text2 = unlabeled
    (label_l, conf_l), (label_r, conf_r) = teacher.pseudo_labels(*unlabeled)
    threshold = float(getattr(args, "pseudo_confidence", 0.6))
    weight_l, weight_r = (c * (c >= threshold) for c in (conf_l, conf_r))
    with torch.autocast(u_image.device.type, enabled=False):
        s_image, s_lf, s_hf = strong_intensity(u_image, u_lf, u_hf)

    sup_l = model([torch.cat([image, lf], dim=1), text, text2], step=1)
    sup_r = model(torch.cat([image, hf], dim=1), step=2)
    unsup_l = model([torch.cat([s_image, s_lf], dim=1), u_text, u_text2], step=1)
    unsup_r = model(torch.cat([s_image, s_hf], dim=1), step=2)
    # bfloat16 logits (amp) are too coarse for the losses.
    (sup_l, sup_r, unsup_l, unsup_r) = ([o.float() for o in pair] for pair in (sup_l, sup_r, unsup_l, unsup_r))

    boundary_r, _ = get_boundary_and_interior_masks(label_r, num_classes=args.num_classes, kernel_size=5)
    _, interior_l = get_boundary_and_interior_masks(label_l, num_classes=args.num_classes, kernel_size=5)
    visual = float(getattr(args, "visual_sup_weight", 0.5))
    losses = {
        "loss_sup_l": segmentation_loss(sup_l[1], target) + visual * segmentation_loss(sup_l[0], target),
        "loss_sup_r": segmentation_loss(sup_r[1], target) + visual * segmentation_loss(sup_r[0], target),
        "loss_cps_l": segmentation_loss(unsup_l[1], label_r, weight_r, boundary_r),
        "loss_cps_r": segmentation_loss(unsup_r[1], label_l, weight_l, interior_l),
        "loss_unsup_l": segmentation_loss(unsup_l[0], label_l, weight_l),
        "loss_unsup_r": segmentation_loss(unsup_r[0], label_r, weight_r),
    }
    # unsup_weight 0 = supervised-only control with the same network, data and EMA.
    ramp = float(getattr(args, "unsup_weight", 1.0)) * sigmoid_rampup(epoch, float(getattr(args, "cps_rampup_epochs", 40)))
    losses["total"] = (losses["loss_sup_l"] + losses["loss_sup_r"]
                       + ramp * (losses["loss_cps_l"] + losses["loss_cps_r"])
                       + 0.25 * ramp * (losses["loss_unsup_l"] + losses["loss_unsup_r"]))
    losses["confident_l"], losses["confident_r"] = (w.gt(0).float().mean() for w in (weight_l, weight_r))
    return losses
