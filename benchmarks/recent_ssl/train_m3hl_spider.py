"""Spider adapter for the public MICCAI 2025 M3HL implementation.

Upstream model source: external_baselines/M3HL/code/networks/unet.py
The upstream tree is imported without modification.  This file changes only
the dataset, class count, image/block size, logging, and validation protocol.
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
from scipy import ndimage
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from benchmarks.recent_ssl.common import (
    DEFAULT_ROOT,
    NUM_CLASSES,
    DiceCELoss,
    SpiderSliceDataset,
    TwoStreamBatchSampler,
    append_jsonl,
    evaluate_dice,
    masked_mix_loss,
    save_checkpoint,
    seed_everything,
    worker_init_fn,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_FILE = REPO_ROOT / "external_baselines/M3HL/code/networks/unet.py"
UPSTREAM_COMMIT = "19151b314775cd7a6bd1d2099ed834616e9bbdb2"


def load_upstream_model() -> type[torch.nn.Module]:
    spec = importlib.util.spec_from_file_location("m3hl_official_unet", UPSTREAM_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {UPSTREAM_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNet_HL


def random_block_mask(batch: int, size: int, block_size: int, device: torch.device) -> torch.Tensor:
    if size % block_size:
        raise ValueError("image_size must be divisible by block_size")
    grid = size // block_size
    positions = [(row, col) for row in range(grid) for col in range(grid)]
    masked = len(positions) // 2
    mask = torch.ones(batch, size, size, device=device)
    for index in range(batch):
        for row, col in random.sample(positions, masked):
            mask[index, row * block_size : (row + 1) * block_size,
                 col * block_size : (col + 1) * block_size] = 0
    return mask


@torch.no_grad()
def largest_component_pseudo(logits: torch.Tensor) -> torch.Tensor:
    """Generalize the upstream ACDC largest-component filter to 19 classes."""

    pseudo = logits.argmax(dim=1).cpu().numpy().astype(np.int16)
    filtered = np.zeros_like(pseudo)
    for batch_index in range(pseudo.shape[0]):
        for class_id in range(1, NUM_CLASSES):
            components, count = ndimage.label(pseudo[batch_index] == class_id)
            if count:
                sizes = np.bincount(components.ravel())
                sizes[0] = 0
                filtered[batch_index][components == sizes.argmax()] = class_id
    return torch.from_numpy(filtered).to(logits.device, dtype=torch.long)


@torch.no_grad()
def ema_update(model: torch.nn.Module, teacher: torch.nn.Module, alpha: float) -> None:
    for teacher_parameter, model_parameter in zip(teacher.parameters(), model.parameters()):
        teacher_parameter.mul_(alpha).add_(model_parameter, alpha=1.0 - alpha)
    for teacher_buffer, model_buffer in zip(teacher.buffers(), model.buffers()):
        teacher_buffer.copy_(model_buffer)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M3HL on Spider 2D slices")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_runs/m3hl_spider"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--block-size", type=int, default=56)
    parser.add_argument("--label-count", type=int, default=1492)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--labeled-batch-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means no additional step cap")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--unlabeled-weight", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-lcc", action="store_true", help="Disable upstream-style LCC pseudo-label filtering")
    return parser.parse_args()


def main() -> None:
    args = get_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        handlers=[logging.FileHandler(args.output_dir / "train.log"), logging.StreamHandler()],
    )

    train_set = SpiderSliceDataset(args.data_root, "train", args.image_size, augment=True)
    valid_set = SpiderSliceDataset(args.data_root, "valid", args.image_size)
    if not 0 < args.label_count < len(train_set):
        raise ValueError("label-count must split the training set into two non-empty parts")
    if args.labeled_batch_size % 2 or (args.batch_size - args.labeled_batch_size) % 2:
        raise ValueError("M3HL requires even labeled and unlabeled sub-batches")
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
    model = model_class(in_chns=1, class_num=NUM_CLASSES).to(device)
    # Match the public M3HL training script: construct the detached EMA network
    # independently, then update it from the student after every optimizer step.
    teacher = model_class(in_chns=1, class_num=NUM_CLASSES).to(device)
    teacher.requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=1e-4)
    criterion = DiceCELoss(NUM_CLASSES)
    metadata = {
        "method": "M3HL",
        "paper_year": 2025,
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_model_file": str(UPSTREAM_FILE),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    labeled_half = args.labeled_batch_size // 2
    unlabeled_half = (args.batch_size - args.labeled_batch_size) // 2
    best_dice = -1.0
    step = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            image_l_a = image[:labeled_half]
            image_l_b = image[labeled_half : args.labeled_batch_size]
            image_u_a = image[args.labeled_batch_size : args.labeled_batch_size + unlabeled_half]
            image_u_b = image[args.labeled_batch_size + unlabeled_half :]
            label_l_a = label[:labeled_half]
            label_l_b = label[labeled_half : args.labeled_batch_size]

            with torch.no_grad():
                teacher_u_a, teacher_high_a, teacher_low_a = teacher(image_u_a)
                teacher_u_b, teacher_high_b, teacher_low_b = teacher(image_u_b)
                if args.no_lcc:
                    pseudo_a = teacher_u_a.argmax(dim=1)
                    pseudo_b = teacher_u_b.argmax(dim=1)
                else:
                    pseudo_a = largest_component_pseudo(teacher_u_a)
                    pseudo_b = largest_component_pseudo(teacher_u_b)
                mask = random_block_mask(labeled_half, args.image_size, args.block_size, device)

            mixed_u = image_u_a * mask.unsqueeze(1) + image_l_a * (1.0 - mask.unsqueeze(1))
            mixed_l = image_l_b * mask.unsqueeze(1) + image_u_b * (1.0 - mask.unsqueeze(1))
            logits_u, high_u, low_u = model(mixed_u)
            logits_l, high_l, low_l = model(mixed_l)

            loss_u = masked_mix_loss(
                logits_u, pseudo_a, label_l_a, mask, criterion,
                args.unlabeled_weight, 1.0,
            )
            loss_l = masked_mix_loss(
                logits_l, label_l_b, pseudo_b, mask, criterion,
                1.0, args.unlabeled_weight,
            )
            loss_low = sum(
                F.l1_loss(source, target)
                for source in (low_u, low_l)
                for target in (teacher_low_a, teacher_low_b)
            ) / 4.0
            loss_high = sum(
                1.0 - F.cosine_similarity(source.flatten(1), target.flatten(1)).mean()
                for source in (high_u, high_l)
                for target in (teacher_high_a, teacher_high_b)
            ) / 4.0
            loss = 0.5 * (loss_u + loss_l) + 0.5 * (loss_low + loss_high)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema_update(model, teacher, args.ema_decay)
            step += 1
            epoch_losses.append(float(loss.item()))
            if step == 1 or step % 20 == 0:
                logging.info(
                    "epoch=%d step=%d loss=%.6f mix_u=%.6f mix_l=%.6f low=%.6f high=%.6f",
                    epoch, step, loss.item(), loss_u.item(), loss_l.item(), loss_low.item(), loss_high.item(),
                )
            if args.max_steps and step >= args.max_steps:
                break

        should_evaluate = epoch % args.eval_interval == 0 or (args.max_steps and step >= args.max_steps)
        if should_evaluate:
            evaluation_loader = valid_loader
            if args.max_val_batches:
                evaluation_loader = _take(valid_loader, args.max_val_batches)
            summary = evaluate_dice(model, evaluation_loader, device)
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
            save_checkpoint(args.output_dir / "last.pth", model, optimizer, epoch, step, best_dice, metadata)
            if summary.mean_dice > best_dice:
                best_dice = summary.mean_dice
                save_checkpoint(args.output_dir / "best.pth", model, optimizer, epoch, step, best_dice, metadata)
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
