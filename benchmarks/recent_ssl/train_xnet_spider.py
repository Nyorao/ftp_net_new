"""Single-GPU SPIDER adapter for the official ICCV 2023 XNet."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from benchmarks.recent_ssl.common import (
    DEFAULT_ROOT,
    NUM_CLASSES,
    append_jsonl,
    save_checkpoint,
    seed_everything,
    worker_init_fn,
)
from benchmarks.recent_ssl.xnet_spider import (
    FixedClassDiceLoss,
    UPSTREAM_COMMIT,
    UPSTREAM_FILE,
    XNetSpiderDataset,
    evaluate_xnet_branches,
    load_xnet_class,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="XNet ICCV 2023 on SPIDER 2D slices")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "external_baselines/XNet/outputs/xnet_spider_seed42",
    )
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--wavelet", default="db2")
    parser.add_argument("--label-count", type=int, default=1492)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--unsupervised-weight", type=float, default=5.0)
    parser.add_argument("--rampup-epochs", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--step-size", type=int, default=50)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def _take(iterable, count: int):
    for index, value in enumerate(iterable):
        if index >= count:
            return
        yield value


def _learning_rate(args: argparse.Namespace, epoch: int) -> float:
    warmup = min(1.0, epoch / max(1, args.warmup_epochs))
    completed_after_warmup = max(0, epoch - args.warmup_epochs)
    decays = completed_after_warmup // args.step_size
    return args.learning_rate * warmup * (args.gamma ** decays)


def main() -> None:
    args = get_args()
    if args.accumulation_steps < 1:
        raise ValueError("accumulation-steps must be at least 1")
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        handlers=[logging.FileHandler(args.output_dir / "train.log"), logging.StreamHandler()],
    )

    all_train = XNetSpiderDataset(args.data_root, "train", args.image_size)
    if not 0 < args.label_count < len(all_train):
        raise ValueError("label-count must create non-empty labeled and unlabeled subsets")
    labeled_indices = range(args.label_count)
    unlabeled_indices = range(args.label_count, len(all_train))
    labeled_set = XNetSpiderDataset(
        args.data_root, "train", args.image_size, labeled_indices, True, args.wavelet
    )
    unlabeled_set = XNetSpiderDataset(
        args.data_root, "train", args.image_size, unlabeled_indices, True, args.wavelet
    )
    valid_set = XNetSpiderDataset(args.data_root, "valid", args.image_size, wavelet=args.wavelet)

    labeled_generator = torch.Generator().manual_seed(args.seed)
    labeled_sampler = RandomSampler(
        labeled_set,
        replacement=True,
        num_samples=len(unlabeled_set),
        generator=labeled_generator,
    )
    labeled_loader = DataLoader(
        labeled_set,
        batch_size=args.batch_size,
        sampler=labeled_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        persistent_workers=args.num_workers > 0,
    )
    unlabeled_loader = DataLoader(
        unlabeled_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        persistent_workers=args.num_workers > 0,
    )
    valid_loader = DataLoader(
        valid_set, batch_size=1, num_workers=min(args.num_workers, 2), pin_memory=True
    )

    model = load_xnet_class()(in_channels=1, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    criterion = FixedClassDiceLoss(NUM_CLASSES)
    use_amp = device.type == "cuda" and not args.no_amp
    # The default AMP scale (65536) overflows this unusually large 326M-parameter
    # network before the first update on a 16 GB A4000. Start conservatively.
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp, init_scale=128.0)
    metadata = {
        "method": "XNet-ICCV2023-SPIDER-adapter",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_model_file": str(UPSTREAM_FILE),
        "adaptation": {
            "input_channels": 1,
            "classes": NUM_CLASSES,
            "frequency_views": f"{args.wavelet} low/high components",
            "single_gpu_microbatch": args.batch_size,
            "gradient_accumulation_steps": args.accumulation_steps,
            "effective_batch_per_stream": args.batch_size * args.accumulation_steps,
            "fixed_class_one_hot": True,
            "amp": use_amp,
        },
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    step = 0
    optimizer_updates = 0
    best_dice = -1.0
    started = time.time()
    total_steps = args.epochs * math.ceil(len(unlabeled_set) / args.batch_size)
    logging.info(
        "model_parameters=%d labeled=%d unlabeled=%d valid=%d amp=%s total_steps=%d",
        sum(parameter.numel() for parameter in model.parameters()),
        len(labeled_set), len(unlabeled_set), len(valid_set), use_amp, total_steps,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        lr = _learning_rate(args, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        unsupervised_weight = args.unsupervised_weight * min(
            1.0, epoch / max(1, args.rampup_epochs)
        )
        epoch_rows: list[dict[str, float]] = []
        optimizer.zero_grad(set_to_none=True)
        num_microbatches = min(len(labeled_loader), len(unlabeled_loader))

        for batch_index, (labeled_batch, unlabeled_batch) in enumerate(
            zip(labeled_loader, unlabeled_loader)
        ):
            unlabeled_low = unlabeled_batch["low"].to(device, non_blocking=True)
            unlabeled_high = unlabeled_batch["high"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                unlabeled_output1, unlabeled_output2 = model(unlabeled_low, unlabeled_high)
                pseudo1 = unlabeled_output1.detach().argmax(dim=1)
                pseudo2 = unlabeled_output2.detach().argmax(dim=1)
                unsupervised = (
                    criterion(unlabeled_output1, pseudo2)
                    + criterion(unlabeled_output2, pseudo1)
                )
                weighted_unsupervised = unsupervised_weight * unsupervised
            scaler.scale(weighted_unsupervised / args.accumulation_steps).backward()

            labeled_low = labeled_batch["low"].to(device, non_blocking=True)
            labeled_high = labeled_batch["high"].to(device, non_blocking=True)
            target = labeled_batch["label"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                labeled_output1, labeled_output2 = model(labeled_low, labeled_high)
                supervised1 = criterion(labeled_output1, target)
                supervised2 = criterion(labeled_output2, target)
                supervised = supervised1 + supervised2
                loss = supervised + weighted_unsupervised
            scaler.scale(supervised / args.accumulation_steps).backward()
            step += 1
            should_update = (
                (batch_index + 1) % args.accumulation_steps == 0
                or batch_index + 1 == num_microbatches
                or (args.max_steps and step >= args.max_steps)
            )
            amp_step_skipped = False
            if should_update:
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                amp_step_skipped = scaler.get_scale() < scale_before
                optimizer.zero_grad(set_to_none=True)
                optimizer_updates += int(not amp_step_skipped)

            values = {
                "loss": float(loss.item()),
                "supervised_branch1": float(supervised1.item()),
                "supervised_branch2": float(supervised2.item()),
                "unsupervised": float(unsupervised.item()),
                "unsupervised_weight": float(unsupervised_weight),
                "learning_rate": float(lr),
                "amp_scale": float(scaler.get_scale()),
                "amp_step_skipped": float(amp_step_skipped),
                "optimizer_update": float(should_update and not amp_step_skipped),
            }
            epoch_rows.append(values)
            if step == 1 or step % 20 == 0:
                logging.info(
                    "epoch=%d step=%d loss=%.6f sup1=%.6f sup2=%.6f unsup=%.6f "
                    "unsup_weight=%.6f lr=%.6f amp_scale=%.1f skipped=%s updates=%d",
                    epoch, step, values["loss"], values["supervised_branch1"],
                    values["supervised_branch2"], values["unsupervised"],
                    values["unsupervised_weight"], values["learning_rate"],
                    values["amp_scale"], bool(values["amp_step_skipped"]),
                    optimizer_updates,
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
            branch1, branch2 = evaluate_xnet_branches(model, evaluation_loader, device)
            selected_branch = 1 if branch1[0] >= branch2[0] else 2
            selected_dice = max(branch1[0], branch2[0])
            row = {
                "epoch": epoch,
                "step": step,
                "train": {
                    key: float(np.mean([item[key] for item in epoch_rows]))
                    for key in epoch_rows[0]
                },
                "val_branch1_mean_dice": branch1[0],
                "val_branch1_per_class_dice": branch1[1],
                "val_branch2_mean_dice": branch2[0],
                "val_branch2_per_class_dice": branch2[1],
                "selected_branch": selected_branch,
                "selected_mean_dice": selected_dice,
                "elapsed_seconds": time.time() - started,
            }
            append_jsonl(args.output_dir / "metrics.jsonl", row)
            logging.info(
                "validation epoch=%d step=%d branch1=%.6f branch2=%.6f selected=%d",
                epoch, step, branch1[0], branch2[0], selected_branch,
            )
            checkpoint_metadata = dict(metadata)
            checkpoint_metadata["selected_branch"] = selected_branch
            if selected_dice > best_dice:
                best_dice = selected_dice
                save_checkpoint(
                    args.output_dir / "best.pth", model, optimizer, epoch, step,
                    best_dice, checkpoint_metadata,
                )
            save_checkpoint(
                args.output_dir / "last.pth", model, optimizer, epoch, step,
                best_dice, checkpoint_metadata,
            )
        if args.max_steps and step >= args.max_steps:
            break

    logging.info(
        "completed steps=%d optimizer_updates=%d best_val_dice=%.6f duration_seconds=%.1f",
        step, optimizer_updates, best_dice, time.time() - started,
    )


if __name__ == "__main__":
    main()
