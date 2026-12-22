"""Validation-only LF/HF error measurements; ground truth never changes predictions."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter


FIELDS = ("epoch", "iteration", "sample", "branch", "view", "region", "wrong", "pixels")
REGIONS = ("boundary", "foreground_interior", "background_interior")


def reference_regions(target, radius=2):
    """A common GT boundary band, with foreground/background interiors separated.

    Radius is in pixels on the evaluation grid. Nearest padding does not invent
    a boundary at the image frame. Class-to-class interfaces count as boundaries.
    """
    target = np.asarray(target)
    if target.ndim != 2 or not np.issubdtype(target.dtype, np.integer):
        raise ValueError("Expected an integer H x W reference label map")
    if target.size == 0 or np.any(target < 0):
        raise ValueError("Empty maps and negative/ignore labels are not supported")
    if not isinstance(radius, int) or isinstance(radius, bool) or radius < 1:
        raise ValueError("Boundary radius must be a positive integer")
    size = 2 * radius + 1
    boundary = maximum_filter(target, size=size, mode="nearest") != minimum_filter(
        target, size=size, mode="nearest"
    )
    return {
        "boundary": boundary,
        "foreground_interior": (target != 0) & ~boundary,
        "background_interior": (target == 0) & ~boundary,
    }


def error_counts(prediction, target, regions):
    prediction = np.asarray(prediction)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and reference must use the same evaluation grid")
    wrong = prediction != target
    return {
        name: (int(np.count_nonzero(wrong & mask)), int(np.count_nonzero(mask)))
        for name, mask in regions.items()
    }


class RegionHistory:
    """One immutable evaluation protocol and append-only, per-slice counts per run."""

    def __init__(self, directory, metadata):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "protocol.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        self.path = self.directory / "region_errors.csv"
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=FIELDS).writeheader()
        self.last_epoch = -1

    def append(self, epoch, iteration, measurements):
        if epoch <= self.last_epoch:
            raise ValueError("Epochs must increase; do not combine different training runs")
        if not measurements:
            raise ValueError("Validation produced no measurements")
        with self.path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            for measurement in measurements:
                writer.writerow(dict(measurement, epoch=epoch, iteration=iteration))
        self.last_epoch = epoch


def measure_model(model, loader, radius=2, exact_grid=False):
    """Evaluate both visual and guided outputs on the same fixed validation set.

    Uses branch step=1/2, since the ordinary inference API only returns LF.
    Existing dataset prompts are passed through unchanged; provenance belongs in
    protocol.json. No assumption is made that these prompts are GT-independent.
    """
    import torch

    device = next(model.parameters()).device
    training_states = [(module, module.training) for module in model.modules()]
    measurements = []
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                image = batch["image"].to(device)
                lf = batch["lf"].to(device)
                hf = batch["hf"].to(device)
                text = batch["text"]
                t1 = {key: text[key].to(device) for key in ("input_ids", "attention_mask")}
                t2 = {key: text[key + "2"].to(device) for key in ("input_ids", "attention_mask")}
                predictions = {
                    "LF": model([torch.cat([image, lf], dim=1), t1, t2], step=1),
                    "HF": model(torch.cat([image, hf], dim=1), step=2),
                }
                # Only now inspect GT, after both branches have predicted.
                target_tensor = batch["label"].detach()
                # The existing valid transform keeps GT at native resolution.
                # Evaluate on the model grid and resize GT with nearest only.
                grid = predictions["LF"][0].shape[-2:]
                if target_tensor.ndim == 3:
                    target_tensor = target_tensor.unsqueeze(1)
                if target_tensor.shape[-2:] != grid:
                    target_tensor = torch.nn.functional.interpolate(
                        target_tensor.float(), size=grid, mode="nearest-exact" if exact_grid else "nearest"
                    ).long()
                target = target_tensor.cpu().numpy()
                if target.ndim == 4 and target.shape[1] == 1:
                    target = target[:, 0]
                if target.ndim != 3:
                    raise ValueError("Expected validation labels of shape B x 1 x H x W")
                maps = {}
                for branch, outputs in predictions.items():
                    if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
                        raise ValueError("Expected (visual, guided) outputs from each branch")
                    for view, logits in zip(("visual", "guided"), outputs):
                        if logits.shape[-2:] != grid:
                            raise ValueError("Both branches must use the same output grid")
                        if not torch.isfinite(logits).all():
                            raise ValueError("Non-finite logits in " + branch + " " + view)
                        maps[branch, view] = logits.argmax(dim=1).detach().cpu().numpy()
                for index, sample in enumerate(batch["file_name"]):
                    gt = target[index]
                    regions = reference_regions(gt, radius)
                    for (branch, view), predictions_map in maps.items():
                        for region, (wrong, pixels) in error_counts(
                            predictions_map[index], gt, regions
                        ).items():
                            measurements.append(dict(
                                sample=sample, branch=branch, view=view,
                                region=region, wrong=wrong, pixels=pixels,
                            ))
    finally:
        for module, was_training in training_states:
            module.training = was_training
    return measurements


def summarize(rows, view="guided"):
    """Pixel-pooled error over a fixed set; empty regions remain NaN, never zero."""
    totals = {}
    seen = set()
    supports = {}
    for row in rows:
        if row["view"] != view:
            continue
        epoch = int(row["epoch"])
        branch, region, sample = row["branch"], row["region"], row["sample"]
        identity = epoch, branch, region, sample
        if identity in seen:
            raise ValueError("Duplicate measurements: use a CSV from a single run")
        seen.add(identity)
        wrong, pixels = int(row["wrong"]), int(row["pixels"])
        if not 0 <= wrong <= pixels:
            raise ValueError("Invalid error counts")
        supports.setdefault((epoch, branch, region), {})[sample] = pixels
        aggregate = totals.setdefault((epoch, branch, region), [0, 0])
        aggregate[0] += wrong
        aggregate[1] += pixels
    if not totals:
        raise ValueError("No measurements for view " + view)
    epochs = sorted({key[0] for key in totals})
    for region in REGIONS:
        reference = supports.get((epochs[0], "LF", region))
        if reference is None:
            raise ValueError("Missing LF measurements for " + region)
        for epoch in epochs:
            for branch in ("LF", "HF"):
                if supports.get((epoch, branch, region)) != reference:
                    raise ValueError("Both branches/epochs must use identical samples and GT regions")
    return {
        key: (wrong / pixels if pixels else float("nan"))
        for key, (wrong, pixels) in totals.items()
    }


def plot_history(csv_path, output_stem=None, view="guided", include_background=False):
    """Plot unsmoothed measurements only, and export PNG/PDF plus a summary CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv_path = Path(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        summary = summarize(list(csv.DictReader(stream)), view)
    epochs = sorted({key[0] for key in summary})
    names = REGIONS if include_background else REGIONS[:2]
    stem = Path(output_stem) if output_stem else csv_path.parent / ("region_errors_" + view)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 3.8), squeeze=False)
    for ax, region in zip(axes[0], names):
        for branch, color, marker in (("LF", "#0072B2", "o"), ("HF", "#D55E00", "s")):
            values = [100 * summary[epoch, branch, region] for epoch in epochs]
            ax.plot(epochs, values, label=branch + "-enhanced", color=color,
                    marker=marker, markersize=3, linewidth=1.5)
        ax.set_title(region.replace("_", " ").capitalize())
        ax.set_xlabel("Training epoch")
        ax.set_ylabel("Misclassified pixels (%)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("Validation errors | " + view + " outputs | GT-defined regions")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(str(stem) + "." + extension, dpi=200, bbox_inches="tight")
    plt.close(fig)
    with Path(str(stem) + "_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "region", "lf_error", "hf_error", "lf_minus_hf"))
        for epoch in epochs:
            for region in REGIONS:
                lf, hf = summary[epoch, "LF", region], summary[epoch, "HF", region]
                writer.writerow((epoch, region, lf, hf, lf - hf))
    return stem


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="region_errors.csv from ONE training run")
    parser.add_argument("--output-stem")
    parser.add_argument("--view", choices=("visual", "guided"), default="guided")
    parser.add_argument("--include-background", action="store_true")
    args = parser.parse_args()
    print(plot_history(args.csv, args.output_stem, args.view, args.include_background))
