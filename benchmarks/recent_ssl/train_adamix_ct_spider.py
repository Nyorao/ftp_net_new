"""Spider adapter for AdaMix-CT (Medical Image Analysis, 2026).

The UNet is imported from the public upstream commit.  The 2D AdaMix operation
is transcribed here because the upstream module imports an optional 3D-only
``unfoldNd`` dependency at module import time; the equations and defaults are
kept unchanged for the 2D path.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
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
UPSTREAM_FILE = REPO_ROOT / "external_baselines/AdaMix/models/unet.py"
UPSTREAM_COMMIT = "85361fb91cf43a69a158d41dfa9e7ee9fce36db9"


def load_upstream_model() -> type[torch.nn.Module]:
    spec = importlib.util.spec_from_file_location("adamix_official_unet", UPSTREAM_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {UPSTREAM_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNetorg


class AdaMix2D:
    def __init__(
        self,
        total_steps: int,
        image_size: int,
        patch_size: int,
        topk: int,
        probability: float = 0.5,
    ) -> None:
        if image_size % patch_size:
            raise ValueError("image-size must be divisible by patch-size")
        self.kernel = image_size // patch_size
        self.image_size = image_size
        self.topk = topk
        self.probability = probability
        self.total_steps = total_steps

    @torch.no_grad()
    def __call__(
        self,
        original_image: Tensor,
        auxiliary_image: Tensor,
        original_label: Tensor,
        auxiliary_label: Tensor,
        original_confidence: Tensor,
        auxiliary_confidence: Tensor,
        curriculum_logits: Tensor,
        step: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if torch.rand((), device=original_image.device) >= self.probability:
            return original_image, original_label, original_confidence

        losses = self._dice_loss(curriculum_logits, original_label)
        age = self._sigmoid_rampup(step, self.total_steps)
        choose_high_confidence = losses < age
        weights = 1.0 - losses / (age + 1e-5)

        batch, channels = original_image.shape[:2]
        kernel = self.kernel
        stride = kernel
        original_confidence_patches = F.unfold(original_confidence.unsqueeze(1), kernel, stride=stride)
        auxiliary_confidence_patches = F.unfold(auxiliary_confidence.unsqueeze(1), kernel, stride=stride)
        original_scores = original_confidence_patches.mean(dim=1)
        auxiliary_scores = auxiliary_confidence_patches.mean(dim=1)
        original_image_patches = F.unfold(original_image, kernel, stride=stride)
        auxiliary_image_patches = F.unfold(auxiliary_image, kernel, stride=stride)
        original_label_patches = F.unfold(original_label.unsqueeze(1).float(), kernel, stride=stride)
        auxiliary_label_patches = F.unfold(auxiliary_label.unsqueeze(1).float(), kernel, stride=stride)

        for batch_index in range(batch):
            count = min(self.topk, abs(int(self.topk * float(weights[batch_index]))))
            if count == 0:
                continue
            descending = bool(choose_high_confidence[batch_index])
            original_order = torch.argsort(original_scores[batch_index], descending=descending)
            auxiliary_order = torch.argsort(auxiliary_scores[batch_index], descending=not descending)
            destination = original_order[:count]
            source = auxiliary_order[:count]
            original_image_patches[batch_index, :, destination] = auxiliary_image_patches[batch_index, :, source]
            original_label_patches[batch_index, :, destination] = auxiliary_label_patches[batch_index, :, source]
            original_confidence_patches[batch_index, :, destination] = auxiliary_confidence_patches[batch_index, :, source]

        image = F.fold(original_image_patches, (self.image_size, self.image_size), kernel, stride=stride)
        label = F.fold(original_label_patches, (self.image_size, self.image_size), kernel, stride=stride).squeeze(1).long()
        confidence = F.fold(original_confidence_patches, (self.image_size, self.image_size), kernel, stride=stride).squeeze(1)
        return image, label, confidence

    @staticmethod
    def _dice_loss(logits: Tensor, target: Tensor) -> Tensor:
        target_one_hot = F.one_hot(target.long(), NUM_CLASSES).permute(0, 3, 1, 2).float()
        probability = torch.softmax(logits, dim=1)
        intersection = (probability * target_one_hot).sum(dim=(2, 3))
        union = (probability + target_one_hot).sum(dim=(2, 3))
        return 1.0 - ((2.0 * intersection) / (union + 1e-5)).mean(dim=1)

    @staticmethod
    def _sigmoid_rampup(current: int, length: int) -> float:
        if length == 0:
            return 1.0
        current = float(np.clip(current, 0, length))
        phase = 1.0 - current / length
        return float(np.exp(-5.0 * phase * phase))


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AdaMix-CT on Spider/SpineSeg 2D slices")
    parser.add_argument("--dataset", choices=["spider", "spineseg"], default="spider")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_runs/adamix_ct_spider"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=8, help="number of patches along each image axis")
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--label-count", type=int)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--labeled-batch-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--confidence-threshold", type=float, default=0.95)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _logits(model: torch.nn.Module, image: Tensor) -> Tensor:
    return model(image)["out"]


def _pseudo(logits: Tensor) -> tuple[Tensor, Tensor]:
    probability = torch.softmax(logits, dim=1)
    return probability.argmax(dim=1), probability.max(dim=1).values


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
    valid_loader = DataLoader(valid_set, batch_size=1, num_workers=min(args.num_workers, 2), pin_memory=True)
    model_class = load_upstream_model()
    student1 = model_class(in_channels=1, num_classes=NUM_CLASSES).to(device)
    student2 = model_class(in_channels=1, num_classes=NUM_CLASSES).to(device)
    optimizer1 = torch.optim.AdamW(student1.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))
    optimizer2 = torch.optim.AdamW(student2.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))
    criterion = DiceCELoss(NUM_CLASSES)
    total_steps = args.epochs * len(train_loader) if not args.max_steps else min(args.max_steps, args.epochs * len(train_loader))
    curriculum_steps = max(1, total_steps // 4)
    mixers = [AdaMix2D(curriculum_steps, args.image_size, args.patch_size, args.topk) for _ in range(4)]
    metadata = {
        "method": "AdaMix-CT",
        "dataset": args.dataset,
        "paper_year": 2026,
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_model_file": str(UPSTREAM_FILE),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    best_dice = -1.0
    step = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        student1.train()
        student2.train()
        epoch_losses: list[float] = []
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            strong = batch["strong"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            labeled = slice(0, args.labeled_batch_size)
            unlabeled = slice(args.labeled_batch_size, args.batch_size)
            image_l, image_u = image[labeled], image[unlabeled]
            strong_l, strong_u = strong[labeled], strong[unlabeled]
            label_l = label[labeled]
            perm_l = torch.randperm(image_l.shape[0], device=device)
            perm_u = torch.randperm(image_u.shape[0], device=device)

            with torch.no_grad():
                s1_l_weak, s1_u_weak = _logits(student1, image_l), _logits(student1, image_u)
                s2_l_weak, s2_u_weak = _logits(student2, image_l), _logits(student2, image_u)
                s1_l_strong, s1_u_strong = _logits(student1, strong_l), _logits(student1, strong_u)
                s2_l_strong, s2_u_strong = _logits(student2, strong_l), _logits(student2, strong_u)
                _, s1_l_conf = _pseudo(s1_l_weak)
                s1_u_pseudo, s1_u_conf = _pseudo(s1_u_weak)
                _, s2_l_conf = _pseudo(s2_l_weak)
                s2_u_pseudo, s2_u_conf = _pseudo(s2_u_weak)

            s1_mix_l, s1_label_l, _ = mixers[0](
                strong_l, strong_l[perm_l], label_l, label_l[perm_l],
                s1_l_conf, s1_l_conf[perm_l], s1_l_strong, step,
            )
            s1_mix_u, s2_label_u, s2_conf_u = mixers[1](
                strong_u, strong_u[perm_u], s2_u_pseudo, s2_u_pseudo[perm_u],
                s2_u_conf, s2_u_conf[perm_u], s1_u_strong, step,
            )
            s2_mix_l, s2_label_l, _ = mixers[2](
                strong_l, strong_l[perm_l], label_l, label_l[perm_l],
                s2_l_conf, s2_l_conf[perm_l], s2_l_strong, step,
            )
            s2_mix_u, s1_label_u, s1_conf_u = mixers[3](
                strong_u, strong_u[perm_u], s1_u_pseudo, s1_u_pseudo[perm_u],
                s1_u_conf, s1_u_conf[perm_u], s2_u_strong, step,
            )

            optimizer1.zero_grad(set_to_none=True)
            optimizer2.zero_grad(set_to_none=True)
            s1_l_logits, s1_u_logits = _logits(student1, s1_mix_l), _logits(student1, s1_mix_u)
            s2_l_logits, s2_u_logits = _logits(student2, s2_mix_l), _logits(student2, s2_mix_u)
            supervised_loss = 0.5 * (criterion(s1_l_logits, s1_label_l) + criterion(s2_l_logits, s2_label_l))
            s1_mask = (s2_conf_u >= args.confidence_threshold).float()
            s2_mask = (s1_conf_u >= args.confidence_threshold).float()
            unsupervised_loss = 0.5 * (
                criterion(s1_u_logits, s2_label_u.detach(), s1_mask)
                + criterion(s2_u_logits, s1_label_u.detach(), s2_mask)
            )
            loss = 0.5 * (supervised_loss + unsupervised_loss)
            loss.backward()
            optimizer1.step()
            optimizer2.step()
            step += 1
            epoch_losses.append(float(loss.item()))
            if step == 1 or step % 20 == 0:
                included = 0.5 * (s1_mask.mean() + s2_mask.mean())
                logging.info(
                    "epoch=%d step=%d loss=%.6f supervised=%.6f unsupervised=%.6f included=%.6f",
                    epoch, step, loss.item(), supervised_loss.item(), unsupervised_loss.item(), included.item(),
                )
            if args.max_steps and step >= args.max_steps:
                break

        should_evaluate = epoch % args.eval_interval == 0 or (args.max_steps and step >= args.max_steps)
        if should_evaluate:
            evaluation_loader = valid_loader if not args.max_val_batches else _take(valid_loader, args.max_val_batches)
            summary = evaluate_dice(student1, evaluation_loader, device, output_key="out")
            row = {
                "epoch": epoch,
                "step": step,
                "train_loss": float(np.mean(epoch_losses)),
                "val_mean_dice": summary.mean_dice,
                "val_per_class_dice": summary.per_class,
                "elapsed_seconds": time.time() - started,
            }
            append_jsonl(args.output_dir / "metrics.jsonl", row)
            logging.info("validation epoch=%d step=%d mean_dice=%.6f", epoch, step, summary.mean_dice)
            if summary.mean_dice > best_dice:
                best_dice = summary.mean_dice
                save_checkpoint(args.output_dir / "best.pth", student1, optimizer1, epoch, step, best_dice, metadata)
            save_checkpoint(args.output_dir / "last.pth", student1, optimizer1, epoch, step, best_dice, metadata)
        if args.max_steps and step >= args.max_steps:
            break
    logging.info("completed steps=%d best_val_dice=%.6f duration_seconds=%.1f", step, best_dice, time.time() - started)


def _take(iterable, count: int):
    for index, value in enumerate(iterable):
        if index >= count:
            return
        yield value


if __name__ == "__main__":
    main()
