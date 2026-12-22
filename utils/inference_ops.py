"""Inference-time options shared by ``test_slice``, the entry points and
``scripts/compare_inference.py``. They need no retraining.

YAML keys (the defaults reproduce the original behaviour exactly):

* ``eval_upsample``: ``legacy`` = argmax at network size, then nearest zoom;
  ``logits`` = bilinear upsampling of the softmax probabilities, then argmax.
* ``eval_ensemble``: weight w of branch 2 in (1-w)*p_branch1_text + w*p_branch2_text.
* ``label_grid``: the grid on which *training* labels were resized (a property of
  the checkpoint, not a tuning knob). Only ``eval_upsample: logits`` uses it.
"""
import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import zoom

UPSAMPLE_MODES = ("legacy", "logits")
# Position inside network pixel j at which its training label was read:
# gt[floor((j + phase) * scale)] (torch 'nearest' / 'nearest-exact').
LABEL_GRID_PHASE = {"legacy": 0.0, "exact": 0.5}


@dataclass(frozen=True)
class InferenceOptions:
    upsample: str = "legacy"
    ensemble: float = 0.0
    label_grid: str = "legacy"

    def __post_init__(self):
        if self.upsample not in UPSAMPLE_MODES:
            raise ValueError(f"eval_upsample must be one of {UPSAMPLE_MODES}, got {self.upsample!r}")
        if self.label_grid not in LABEL_GRID_PHASE:
            raise ValueError(f"label_grid must be one of {tuple(LABEL_GRID_PHASE)}, got {self.label_grid!r}")
        if not 0 <= self.ensemble <= 1:
            raise ValueError(f"eval_ensemble must be in [0, 1], got {self.ensemble!r}")

    @classmethod
    def from_config(cls, cfg):
        return cls(upsample=getattr(cfg, "eval_upsample", "legacy"),
                   ensemble=float(getattr(cfg, "eval_ensemble", 0.0)),
                   label_grid=getattr(cfg, "label_grid", "legacy"))


def network_probabilities(net, image, lf, hf, text, with_branch2=False):
    """Softmax probabilities [1, C, h, w] of the text-guided outputs: (branch 1, branch 2 or None)."""
    text1 = {k: text[k].cuda() for k in ("input_ids", "attention_mask")}
    text2 = {k: text[k + "2"].cuda() for k in ("input_ids", "attention_mask")}
    net.eval()
    with torch.no_grad():
        _, out = net([torch.cat([image, lf], dim=1), text1, text2], training=False)
        prob1, prob2 = torch.softmax(out, dim=1), None
        if with_branch2:
            _, out_pixel = net(torch.cat([image, hf], dim=1), step=2)
            prob2 = torch.softmax(out_pixel, dim=1)
    return prob1, prob2


def native_to_network(native_size, network_size, label_grid):
    """Fractional network coordinate of every native pixel, inverting the label resize.

    Network pixel j was trained with gt[floor((j + phase) * scale)]. Flooring reads,
    on average, slightly before (j + phase) * scale, so that mean offset is
    measured and undone. For non-integer scales this is (i + 0.5) / scale for
    'legacy' and the usual half-pixel rule for 'exact', up to a small fraction of a pixel.
    """
    scale = native_size / network_size
    j = np.arange(network_size)
    source = np.floor((j + LABEL_GRID_PHASE[label_grid]) * scale)
    return (np.arange(native_size) - (source - j * scale).mean()) / scale


def _interpolate_axis(prob, coordinates, dim):
    """Linear interpolation along ``dim`` with border padding."""
    last = prob.shape[dim] - 1
    coordinates = np.clip(coordinates, 0, last)
    low = np.floor(coordinates).astype(np.int64)
    high = np.minimum(low + 1, last)
    shape = [1] * prob.ndim
    shape[dim] = -1
    weight = torch.as_tensor(coordinates - low, dtype=prob.dtype, device=prob.device).view(shape)
    low, high = (torch.as_tensor(index, device=prob.device) for index in (low, high))
    return prob.index_select(dim, low) * (1 - weight) + prob.index_select(dim, high) * weight


def predict_native(prob1, prob2, native_shape, options):
    """Combine the branches and return the label map (numpy) at ``native_shape``."""
    prob = prob1 if options.ensemble == 0 else (1 - options.ensemble) * prob1 + options.ensemble * prob2
    prob = prob.as_tensor() if hasattr(prob, "as_tensor") else prob  # MONAI MetaTensor
    if options.upsample == "logits":
        for dim, size in zip((2, 3), native_shape):
            prob = _interpolate_axis(prob, native_to_network(size, prob.shape[dim], options.label_grid), dim)
    labels = torch.argmax(prob, dim=1).squeeze(0).cpu().numpy()
    if labels.shape != tuple(native_shape):
        labels = zoom(labels, [n / m for n, m in zip(native_shape, labels.shape)], order=0)
    return labels


def save_prediction(prediction, folder, case):
    """Write ``<case>_pred.png``: transposed back from PILReader's (x, y), flipped vertically."""
    image = Image.fromarray(np.transpose(prediction.astype(np.uint8), (1, 0)))
    image.transpose(Image.FLIP_TOP_BOTTOM).save(os.path.join(folder, case.split('.')[0] + "_pred.png"))


def eval_loader(args, split):
    """The slice DataLoader used for evaluation (native-size labels, no augmentation)."""
    from torch.utils.data import DataLoader

    from dataset.dataset_frequency_text import Spider_dataset

    dataset = Spider_dataset(image_path=args.root_path,
                             image_size=args.image_size,
                             mode=split,
                             num_classes=args.num_classes,
                             tokenizer=args.bert_type,
                             text_length=args.text_length,
                             text_subdir=getattr(args, "text_subdir", "text"),
                             strict_text=getattr(args, "strict_text", None))
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1)


def checkpoint_path(args):
    suffix = "_final_model.pth" if getattr(args, "final_test_only", False) else "_best_model.pth"
    return os.path.join(args.output_dir, args.model_name + suffix)
