"""SPIDER reproduction adapter for CRKD (CMIG, 2026).

The public CRKD repository currently omits the CRKD training entry points
listed in its README.  This adapter therefore reuses the released UNet_KD and
FeaturePerturbation modules and implements the four losses visible in the
paper/repository framework: CSD, LEC, CPKD, and CFKD.  Run metadata records
this distinction; results must be described as a reproduction, not as an
execution of the authors' unreleased training script.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

from benchmarks.recent_ssl.common import (
    DEFAULT_ROOT,
    DEFAULT_SPINESEG_ROOT,
    NUM_CLASSES,
    DiceCELoss,
    TwoStreamBatchSampler,
    append_jsonl,
    evaluate_dice,
    save_checkpoint,
    seed_everything,
    slice_dataset_class,
    worker_init_fn,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_FILE = REPO_ROOT / "external_baselines/CRKD/networks/unet.py"
UPSTREAM_COMMIT = "684b0c3d923871e4366daa851995283640fd0070"


def load_upstream_symbols() -> tuple[type[nn.Module], type[nn.Module]]:
    spec = importlib.util.spec_from_file_location("crkd_official_unet", UPSTREAM_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {UPSTREAM_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNet_KD, module.FeaturePerturbation


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    mask = mask.to(values.dtype)
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(1)
    return (values * mask).sum() / mask.expand_as(values).sum().clamp_min(1.0)


def _class_prototypes(features: Tensor, labels: Tensor, valid: Tensor) -> dict[int, Tensor]:
    """Return equally weighted per-class feature centroids present in a batch."""

    prototypes: dict[int, Tensor] = {}
    for class_id in range(NUM_CLASSES):
        mask = (labels == class_id) & valid
        if mask.any():
            vectors = features.permute(0, 2, 3, 1)[mask]
            prototypes[class_id] = F.normalize(vectors.mean(dim=0), dim=0)
    return prototypes


def class_semantic_distillation(
    labeled_features: Tensor,
    labeled_labels: Tensor,
    unlabeled_features: tuple[Tensor, Tensor],
    pseudo_labels: Tensor,
    confidence_mask: Tensor,
) -> Tensor:
    labeled = _class_prototypes(
        labeled_features,
        labeled_labels,
        torch.ones_like(labeled_labels, dtype=torch.bool),
    )
    losses: list[Tensor] = []
    for branch in unlabeled_features:
        unlabeled = _class_prototypes(branch, pseudo_labels, confidence_mask)
        for class_id in sorted(labeled.keys() & unlabeled.keys()):
            # Labeled class semantics are the transfer target.
            losses.append(1.0 - F.cosine_similarity(
                unlabeled[class_id].unsqueeze(0),
                labeled[class_id].detach().unsqueeze(0),
            ).mean())
    if not losses:
        return labeled_features.sum() * 0.0
    return torch.stack(losses).mean()


def low_entropy_consistency(strong_logits: Tensor, fp_logits: Tensor) -> Tensor:
    strong = torch.softmax(strong_logits, dim=1)
    perturbed = torch.softmax(fp_logits, dim=1)
    aggregate = 0.5 * (strong + perturbed)
    entropy = -(aggregate.clamp_min(1e-6) * aggregate.clamp_min(1e-6).log()).sum(dim=1)
    reliability = (1.0 - entropy / math.log(NUM_CLASSES)).clamp(0.0, 1.0).detach()
    target = aggregate.detach()
    discrepancy = 0.5 * ((strong - target).square() + (perturbed - target).square())
    return _masked_mean(discrepancy, reliability)


def cross_knowledge_distillation(
    weak_logits: Tensor,
    strong_logits: Tensor,
    fp_logits: Tensor,
    strong_features: Tensor,
    fp_features: Tensor,
    confidence_threshold: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reliability-aware bidirectional pixel and feature transfer."""

    with torch.no_grad():
        weak_probability = torch.softmax(weak_logits, dim=1)
        confidence, pseudo = weak_probability.max(dim=1)
        valid = confidence >= confidence_threshold
        strong_error = F.cross_entropy(strong_logits, pseudo, reduction="none")
        fp_error = F.cross_entropy(fp_logits, pseudo, reduction="none")
        strong_teaches = valid & (strong_error <= fp_error)
        fp_teaches = valid & ~strong_teaches

    strong_log_probability = F.log_softmax(strong_logits, dim=1)
    fp_log_probability = F.log_softmax(fp_logits, dim=1)
    strong_probability = torch.softmax(strong_logits, dim=1)
    fp_probability = torch.softmax(fp_logits, dim=1)

    fp_from_strong = -(strong_probability.detach() * fp_log_probability).sum(dim=1)
    strong_from_fp = -(fp_probability.detach() * strong_log_probability).sum(dim=1)
    pixel_loss = (
        _masked_mean(fp_from_strong, strong_teaches)
        + _masked_mean(strong_from_fp, fp_teaches)
    ) * 0.5

    strong_normalized = F.normalize(strong_features, dim=1)
    fp_normalized = F.normalize(fp_features, dim=1)
    fp_feature_error = (fp_normalized - strong_normalized.detach()).square()
    strong_feature_error = (strong_normalized - fp_normalized.detach()).square()
    feature_loss = (
        _masked_mean(fp_feature_error, strong_teaches)
        + _masked_mean(strong_feature_error, fp_teaches)
    ) * 0.5
    included = valid.float().mean()
    return pixel_loss, feature_loss, included


def sigmoid_rampup(epoch: int, length: int) -> float:
    if length <= 0:
        return 1.0
    clipped = float(np.clip(epoch, 0, length))
    phase = 1.0 - clipped / length
    return float(np.exp(-5.0 * phase * phase))


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CRKD reproduction on Spider/SpineSeg 2D slices")
    parser.add_argument("--dataset", choices=["spider", "spineseg"], default="spider")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "external_baselines/CRKD/outputs/crkd_spider_seed42",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--label-count", type=int)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--labeled-batch-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--confidence-threshold", type=float, default=0.8)
    parser.add_argument("--lambda-csd", type=float, default=0.1)
    parser.add_argument("--lambda-lec", type=float, default=1.0)
    parser.add_argument("--lambda-cpkd", type=float, default=1.0)
    parser.add_argument("--lambda-cfkd", type=float, default=0.1)
    parser.add_argument("--consistency-weight", type=float, default=0.1)
    parser.add_argument("--rampup-epochs", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _take(iterable, count: int):
    for index, value in enumerate(iterable):
        if index >= count:
            return
        yield value


def main() -> None:
    args = get_args()
    if args.dataset == "spineseg" and args.data_root == DEFAULT_ROOT:
        args.data_root = DEFAULT_SPINESEG_ROOT
    if args.label_count is None:
        # 55/138 training cases = 693 slices (39.83%).  Keeping whole cases
        # avoids putting different slices of one subject in both SSL streams.
        args.label_count = 1492 if args.dataset == "spider" else 693
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        handlers=[logging.FileHandler(args.output_dir / "train.log"), logging.StreamHandler()],
    )

    dataset_class = slice_dataset_class(args.dataset)
    train_set = dataset_class(
        args.data_root, "train", args.image_size, augment=True, return_strong=True
    )
    valid_set = dataset_class(args.data_root, "valid", args.image_size)
    if not 0 < args.label_count < len(train_set):
        raise ValueError("label-count must split train into non-empty labeled/unlabeled sets")
    sampler = TwoStreamBatchSampler(
        range(args.label_count),
        range(args.label_count, len(train_set)),
        args.batch_size,
        args.batch_size - args.labeled_batch_size,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        generator=generator,
        persistent_workers=args.num_workers > 0,
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=1,
        num_workers=min(args.num_workers, 2),
        pin_memory=True,
    )

    model_class, perturbation_class = load_upstream_symbols()
    model = model_class(in_chns=1, class_num=NUM_CLASSES).to(device)
    feature_perturbation = perturbation_class().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=1e-4
    )
    criterion = DiceCELoss(NUM_CLASSES)
    total_steps = args.epochs * len(train_loader)
    metadata = {
        "method": "CRKD-reproduction",
        "dataset": args.dataset,
        "paper_year": 2026,
        "implementation_status": "authors' CRKD train scripts absent; framework reconstructed",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_model_file": str(UPSTREAM_FILE),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    config_name = "resume_config.json" if args.resume else "run_config.json"
    (args.output_dir / config_name).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    best_dice = -1.0
    step = 0
    start_epoch = 1
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError("--resume requires a full checkpoint produced by this adapter")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_dice = float(checkpoint.get("best_dice", -1.0))
        step = int(checkpoint.get("step", 0))
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        if start_epoch > args.epochs:
            raise ValueError(
                f"Checkpoint epoch {start_epoch - 1} already reaches requested epochs {args.epochs}"
            )
        logging.info(
            "resumed checkpoint=%s completed_epoch=%d step=%d best_val_dice=%.6f",
            args.resume, start_epoch - 1, step, best_dice,
        )
    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_rows: list[dict[str, float]] = []
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            strong = batch["strong"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            labeled = slice(0, args.labeled_batch_size)
            unlabeled = slice(args.labeled_batch_size, args.batch_size)

            labeled_logits, labeled_features = model(image[labeled])
            weak_encoder_features = model.encoder(image[unlabeled])
            weak_logits, _ = model.decoder(weak_encoder_features)
            strong_logits, strong_features = model(strong[unlabeled])
            perturbed_encoder_features = [
                feature_perturbation(feature) for feature in weak_encoder_features
            ]
            fp_logits, fp_features = model.decoder(perturbed_encoder_features)

            supervised = criterion(labeled_logits, label[labeled])
            with torch.no_grad():
                weak_probability = torch.softmax(weak_logits, dim=1)
                weak_confidence, pseudo = weak_probability.max(dim=1)
                confidence_mask = weak_confidence >= args.confidence_threshold

            csd = class_semantic_distillation(
                labeled_features,
                label[labeled],
                (strong_features, fp_features),
                pseudo,
                confidence_mask,
            )
            lec = low_entropy_consistency(strong_logits, fp_logits)
            cpkd, cfkd, included = cross_knowledge_distillation(
                weak_logits,
                strong_logits,
                fp_logits,
                strong_features,
                fp_features,
                args.confidence_threshold,
            )
            unsupervised = (
                args.lambda_csd * csd
                + args.lambda_lec * lec
                + args.lambda_cpkd * cpkd
                + args.lambda_cfkd * cfkd
            )
            ramp = args.consistency_weight * sigmoid_rampup(epoch - 1, args.rampup_epochs)
            loss = supervised + ramp * unsupervised

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            learning_rate = args.learning_rate * (1.0 - step / total_steps) ** 0.9
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            values = {
                "loss": float(loss.item()),
                "supervised": float(supervised.item()),
                "csd": float(csd.item()),
                "lec": float(lec.item()),
                "cpkd": float(cpkd.item()),
                "cfkd": float(cfkd.item()),
                "included": float(included.item()),
                "ramp": float(ramp),
            }
            epoch_rows.append(values)
            if step == 1 or step % 20 == 0:
                logging.info(
                    "epoch=%d step=%d loss=%.6f sup=%.6f csd=%.6f lec=%.6f "
                    "cpkd=%.6f cfkd=%.6f included=%.6f ramp=%.6f",
                    epoch, step, values["loss"], values["supervised"], values["csd"],
                    values["lec"], values["cpkd"], values["cfkd"], values["included"],
                    values["ramp"],
                )
            if args.max_steps and step >= args.max_steps:
                break

        should_evaluate = epoch % args.eval_interval == 0 or (
            args.max_steps and step >= args.max_steps
        )
        if should_evaluate:
            evaluation_loader = (
                valid_loader if not args.max_val_batches else _take(valid_loader, args.max_val_batches)
            )
            summary = evaluate_dice(model, evaluation_loader, device)
            row = {
                "epoch": epoch,
                "step": step,
                "train": {
                    key: float(np.mean([values[key] for values in epoch_rows]))
                    for key in epoch_rows[0]
                },
                "val_mean_dice": summary.mean_dice,
                "val_per_class_dice": summary.per_class,
                "elapsed_seconds": time.time() - started,
            }
            append_jsonl(args.output_dir / "metrics.jsonl", row)
            logging.info(
                "validation epoch=%d step=%d mean_dice=%.6f",
                epoch, step, summary.mean_dice,
            )
            if summary.mean_dice > best_dice:
                best_dice = summary.mean_dice
                save_checkpoint(
                    args.output_dir / "best.pth", model, optimizer, epoch, step, best_dice, metadata
                )
            save_checkpoint(
                args.output_dir / "last.pth", model, optimizer, epoch, step, best_dice, metadata
            )
        if args.max_steps and step >= args.max_steps:
            break

    logging.info(
        "completed steps=%d best_val_dice=%.6f duration_seconds=%.1f",
        step, best_dice, time.time() - started,
    )


if __name__ == "__main__":
    main()
