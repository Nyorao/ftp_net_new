"""Bounded GPU integration check; outputs are checkpoint diagnostics, not a learning curve."""

import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from config import load_cfg_from_cfg_file
from dataset.dataset_frequency_text import Spider_dataset
from model.model_ftp import CPS
from utils.region_diagnostics import FIELDS, REGIONS, measure_model, summarize
from utils.utils import DiceLoss, get_boundary_and_interior_masks


def plot_checkpoint(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    results = report["metrics"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, region in zip(axes, REGIONS):
        values = [100 * results["guided"][region][b] for b in ("LF", "HF")]
        ceiling = max(max(values) * 1.3, 0.01)
        for j, (value, color) in enumerate(zip(values, ("#0072B2", "#D55E00"))):
            ax.bar(j, value, color=color, width=0.55)
            ax.text(j, value + ceiling * 0.025, f"{value:.3f}%", ha="center")
        ax.set_xticks([0, 1], ["LF", "HF"])
        ax.set_title(region.replace("_", " ").capitalize())
        ax.set_ylabel("Misclassified pixels (%)")
        ax.set_ylim(0, ceiling)
    fig.suptitle(f"Checkpoint snapshot | guided outputs | {report['validation_samples']} {report.get('split', 'valid')} slices")
    fig.text(0.5, 0.015, "Text: " + report["prompt_source"] + " | Panel scales differ",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(output / ("checkpoint_region_errors." + extension), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ftp_net_region_diagnostics.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=32, help="0 evaluates the full valid split")
    parser.add_argument("--prompt-source", default="existing files; provenance unverified")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--labeled-index", type=int, default=0)
    parser.add_argument("--optimizer-step", action="store_true",
                        help="Also verify one AdamW update on training data; do not save weights")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must match --gpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = load_cfg_from_cfg_file(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    model = CPS(
        in_chans=cfg.in_chans, num_classes=cfg.num_classes, bert_type=cfg.bert_type,
        txt_emb=torch.load(cfg.text_emb_path, map_location="cpu").cuda(),
        text_length=cfg.text_length, vision_type=cfg.vision_type,
    ).cuda()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"), strict=True)
    dataset_args = dict(image_path=cfg.root_path, image_size=cfg.image_size,
                        num_classes=cfg.num_classes, tokenizer=cfg.bert_type,
                        text_length=cfg.text_length,
                        text_subdir=getattr(cfg, "text_subdir", "text"),
                        strict_text=getattr(cfg, "strict_text", None))
    valid = Spider_dataset(mode=args.split, **dataset_args)
    if not len(valid):
        raise ValueError("Validation set is empty")
    if args.samples < 0:
        raise ValueError("samples must be nonnegative")
    indices = (np.linspace(0, len(valid) - 1, min(args.samples, len(valid)), dtype=int).tolist()
               if args.samples else list(range(len(valid))))
    loader = DataLoader(Subset(valid, indices), batch_size=1, shuffle=False, num_workers=0)
    model.train()
    states = [module.training for module in model.modules()]
    measurements = measure_model(model, loader, radius=cfg.region_boundary_radius)
    assert states == [module.training for module in model.modules()]
    rows = [dict(row, epoch=0, iteration=0) for row in measurements]
    with (output / "checkpoint_region_errors.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        # The training epoch of a bare best-model state_dict is unknown.
        writer.writerows(dict(row, epoch="", iteration="") for row in rows)
    results = {}
    for view in ("visual", "guided"):
        values = summarize(rows, view)
        results[view] = {region: {branch: values[0, branch, region]
                                 for branch in ("LF", "HF")} for region in REGIONS}
    print("CHECKPOINT VALIDATION:", json.dumps(results), flush=True)

    # Exercise the supervised, cross-frequency and intra-branch backward paths
    # with two training slices; use GT only for the first (labeled) example.
    train = Spider_dataset(mode="train", augmentation=getattr(cfg, "augmentation", None),
                           labeled_count=cfg.labelnum, **dataset_args)
    labeled_index, unlabeled_index = args.labeled_index, int(cfg.labelnum)
    if not 0 <= labeled_index < unlabeled_index:
        raise ValueError("labeled-index must belong to the original labeled subset")
    if not 0 < unlabeled_index < len(train):
        raise ValueError("Invalid labeled/unlabeled split for the smoke test")
    batch = next(iter(DataLoader(Subset(train, [labeled_index, unlabeled_index]),
                                batch_size=2, shuffle=False, num_workers=0)))
    image, lf, hf = (batch[key].cuda() for key in ("image", "lf", "hf"))
    text = batch["text"]
    t1 = {key: text[key].cuda() for key in ("input_ids", "attention_mask")}
    t2 = {key: text[key + "2"].cuda() for key in ("input_ids", "attention_mask")}
    model.train()
    model.zero_grad(set_to_none=True)
    vl, gl = model([torch.cat([image, lf], 1), t1, t2], step=1)
    vh, gh = model(torch.cat([image, hf], 1), step=2)
    for logits in (vl, gl, vh, gh):
        assert torch.isfinite(logits).all(), "Non-finite logits"
    yl, yh = gl.detach().argmax(1), gh.detach().argmax(1)
    boundary, _ = get_boundary_and_interior_masks(yh, cfg.num_classes, 5)
    _, interior = get_boundary_and_interior_masks(yl, cfg.num_classes, 5)
    ce = torch.nn.functional.cross_entropy
    dice = DiceLoss(cfg.num_classes)
    gt = batch["label"][:1, 0].cuda().long()
    supervised = sum(0.4 * ce(p[:1], gt) + 0.6 * dice(p[:1], gt, softmax=True)
                     for p in (gl, gh))
    cross = (0.4 * (ce(gl, yh, reduction="none") * boundary).sum() / (boundary.sum() + 1e-8)
             + 0.4 * (ce(gh, yl, reduction="none") * interior).sum() / (interior.sum() + 1e-8)
             + 0.6 * dice(gl, yh, softmax=True) + 0.6 * dice(gh, yl, softmax=True))
    intra = sum(0.4 * ce(p[1:], y[1:]) + 0.6 * dice(p[1:], y[1:], softmax=True)
                for p, y in ((vl, yl), (vh, yh)))
    loss = supervised + cross + 0.25 * intra
    assert torch.isfinite(loss), "Non-finite loss"
    loss.backward()
    gradients = {}
    for name, branch in (("LF", model.branch1), ("HF", model.branch2)):
        grads = [p.grad for p in branch.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), "Non-finite/missing gradients"
        gradients[name] = sum(float(g.detach().square().sum()) for g in grads) ** 0.5
        assert gradients[name] > 0, "Zero gradients"
    updates = {}
    if args.optimizer_step:
        for name, branch in (("LF", model.branch1), ("HF", model.branch2)):
            probe = next(p for p in branch.parameters()
                         if p.requires_grad and p.grad is not None and p.grad.abs().max() > 0)
            before = probe.detach().clone()
            optimizer = torch.optim.AdamW(branch.parameters(), lr=cfg.base_lr,
                                          weight_decay=0.05, eps=1e-5, betas=(0.9, 0.999))
            optimizer.step()
            assert all(torch.isfinite(p).all() for p in branch.parameters()), "Non-finite weights"
            updates[name] = float((probe.detach() - before).abs().max())
            assert updates[name] > 0, "Optimizer did not change the probe parameter"
            del optimizer, before
    # These metrics precede the optional training update; no checkpoint is overwritten.
    report = dict(
        kind="checkpoint snapshot and backward integration test; NOT a training curve",
        checkpoint=str(Path(args.checkpoint).resolve()), gpu=torch.cuda.get_device_name(0),
        physical_gpu=args.gpu, split=args.split, validation_samples=len(indices), validation_total=len(valid),
        sample_names=[valid.image_list[i] for i in indices], boundary_radius=cfg.region_boundary_radius,
        prompt_source=args.prompt_source, metrics=results,
        loss=float(loss.detach()), gradient_norms=gradients,
        optimizer_steps=int(args.optimizer_step), parameter_max_updates=updates,
        training_sample_names=batch["file_name"],
        augmentation={key: batch[key].tolist() for key in
                      ("rare_aug_applied", "aug_crop", "text2_dropped", "rare_retention_ratio") if key in batch},
        peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 2**20,
        elapsed_seconds=time.monotonic() - started,
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    plot_checkpoint(report, output)
    print("GPU TEST PASSED:", json.dumps({k: v for k, v in report.items() if k != "sample_names"}), flush=True)


if __name__ == "__main__":
    main()
