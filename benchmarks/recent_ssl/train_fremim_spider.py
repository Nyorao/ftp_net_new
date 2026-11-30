"""Two-stage FreMIM pre-training and SPIDER segmentation fine-tuning."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Callable

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from benchmarks.recent_ssl.common import (
    DEFAULT_ROOT,
    NUM_CLASSES,
    DiceCELoss,
    SpiderSliceDataset,
    append_jsonl,
    seed_everything,
    worker_init_fn,
)
from benchmarks.recent_ssl.fremim_spider import (
    UPSTREAM_COMMIT,
    UPSTREAM_MODEL_FILE,
    FocalFrequencyLoss2D,
    FreMIMPretrainModel,
    FreMIMSegmentationModel,
    fremim_pretrain_loss,
    transfer_pretrained_encoder,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FreMIM SPIDER adaptation")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "external_baselines/FreMIM/outputs/fremim_spider_seed42",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--label-count", type=int, default=1492)
    parser.add_argument("--pretrain-epochs", type=int, default=250)
    parser.add_argument("--finetune-epochs", type=int, default=200)
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument("--pretrain-batch-size", type=int, default=0)
    parser.add_argument("--finetune-batch-size", type=int, default=0)
    parser.add_argument("--target-memory-fraction", type=float, default=0.92)
    parser.add_argument("--pretrain-effective-batch", type=int, default=64)
    parser.add_argument("--pretrain-lr", type=float, default=1e-4)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--mask-ratio", type=float, default=0.25)
    parser.add_argument("--pass-band", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--skip-memory-probe", action="store_true")
    return parser.parse_args()


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "train.log"), logging.StreamHandler()],
        force=True,
    )


def poly_lr(base_lr: float, update: int, total_updates: int, power: float = 0.9) -> float:
    return base_lr * (1.0 - min(update, total_updates) / max(total_updates, 1)) ** power


def configure_lr(optimizer: torch.optim.Optimizer, value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = value


def audit_dataset(data_root: Path, label_count: int) -> dict[str, object]:
    counts: dict[str, int] = {}
    for split, expected in (("train", 3732), ("valid", 418), ("test", 481)):
        images = sorted((data_root / split / "image").glob("*.png"))
        labels = sorted((data_root / split / "label").glob("*.png"))
        if len(images) != len(labels):
            raise ValueError(f"{split}: image/label count mismatch {len(images)}/{len(labels)}")
        if len(images) != expected:
            raise ValueError(f"{split}: expected {expected} slices, found {len(images)}")
        counts[split] = len(images)
    names = sorted(path.name for path in (data_root / "train/image").glob("*.png"))
    observed: set[int] = set()
    for name in names[:label_count]:
        label = np.asarray(Image.open(data_root / "train/label" / name), dtype=np.int64)
        classes = np.unique(label)
        if classes.min() < 0 or classes.max() >= NUM_CLASSES:
            raise ValueError(f"Invalid class IDs in {name}: {classes.tolist()}")
        observed.update(int(value) for value in classes)
    missing = sorted(set(range(1, NUM_CLASSES)) - observed)
    if missing:
        raise ValueError(f"First {label_count} labeled slices miss foreground classes: {missing}")
    return {
        "split_counts": counts,
        "labeled_count": label_count,
        "unlabeled_pretrain_count": counts["train"] - label_count,
        "labeled_classes": sorted(observed),
    }


def _probe_once(
    model_factory: Callable[[], nn.Module], stage: str, batch_size: int,
    image_size: int, device: torch.device, amp: bool, pass_band: int,
) -> tuple[bool, int, int, str | None]:
    model: nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = model_factory().to(device).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
        image = torch.rand(batch_size, 1, image_size, image_size, device=device)
        target = torch.randint(0, NUM_CLASSES, (batch_size, image_size, image_size), device=device)
        with torch.cuda.amp.autocast(enabled=amp):
            if stage == "pretrain":
                prediction = model(image)
                loss, _ = fremim_pretrain_loss(
                    prediction, image, FocalFrequencyLoss2D(pass_band).to(device)
                )
            else:
                loss = DiceCELoss()(model(image), target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        return True, allocated, reserved, None
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        return False, torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device), str(error)
    finally:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()


def auto_batch_size(
    model_factory: Callable[[], nn.Module], stage: str, image_size: int,
    device: torch.device, amp: bool, pass_band: int, target_fraction: float,
    metrics_path: Path,
) -> int:
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    _, total = torch.cuda.mem_get_info(device_index)
    target = int(total * target_fraction)
    candidates = [2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64]
    selected = 1
    for batch_size in candidates:
        ok, allocated, reserved, error = _probe_once(
            model_factory, stage, batch_size, image_size, device, amp, pass_band
        )
        append_jsonl(metrics_path, {
            "event": "memory_probe", "stage": stage, "batch_size": batch_size,
            "success": ok, "peak_allocated_bytes": allocated,
            "peak_reserved_bytes": reserved, "total_memory_bytes": total,
            "target_fraction": target_fraction, "error": error,
        })
        logging.info(
            "%s memory probe batch=%d ok=%s allocated=%.2fGiB reserved=%.2fGiB",
            stage, batch_size, ok, allocated / 2**30, reserved / 2**30,
        )
        if not ok or reserved > target:
            break
        selected = batch_size
    if selected < 1:
        raise RuntimeError(f"No safe {stage} batch size found")
    logging.info("Selected %s micro-batch=%d (target %.0f%% GPU memory)", stage, selected, target_fraction * 100)
    return selected


@torch.no_grad()
def validate(
    model: nn.Module, loader: DataLoader, device: torch.device,
    amp: bool, max_batches: int = 0,
) -> dict[str, object]:
    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.float64)
    for index, batch in enumerate(loader):
        if max_batches and index >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        target = batch["label"].long()
        with torch.cuda.amp.autocast(enabled=amp):
            prediction = model(image).argmax(dim=1).cpu()
        flat = target.reshape(-1) * NUM_CLASSES + prediction.reshape(-1)
        confusion += torch.bincount(flat, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    per_class: list[float | None] = []
    predicted_classes: list[int] = []
    for class_id in range(1, NUM_CLASSES):
        true_positive = confusion[class_id, class_id].item()
        ground_truth = confusion[class_id].sum().item()
        predicted = confusion[:, class_id].sum().item()
        if predicted > 0:
            predicted_classes.append(class_id)
        per_class.append(None if ground_truth + predicted == 0 else 2 * true_positive / (ground_truth + predicted))
    finite = [value for value in per_class if value is not None and math.isfinite(value)]
    return {
        "mean_dice": float(np.mean(finite)) if finite else 0.0,
        "per_class_dice": per_class,
        "predicted_foreground_classes": predicted_classes,
        "prediction_pixels": [int(confusion[:, class_id].sum()) for class_id in range(NUM_CLASSES)],
    }


def save_last(
    path: Path, stage: str, model: nn.Module, optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler, epoch: int, update: int,
    best_value: float, metadata: dict[str, object],
) -> None:
    torch.save({
        "stage": stage, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(), "epoch": epoch, "update": update,
        "best_value": best_value, "metadata": metadata,
    }, path)


def save_best(
    path: Path, stage: str, model: nn.Module, epoch: int,
    value: float, metadata: dict[str, object],
) -> None:
    torch.save({
        "stage": stage, "model": model.state_dict(), "epoch": epoch,
        "best_value": value, "metadata": metadata,
    }, path)


def train_pretrain(
    args: argparse.Namespace, device: torch.device, batch_size: int,
    metrics_path: Path, metadata: dict[str, object], amp: bool,
) -> Path:
    output = args.output_dir
    best_path, last_path = output / "pretrain_best.pth", output / "pretrain_last.pth"
    dataset = SpiderSliceDataset(args.data_root, "train", args.image_size, augment=True)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
        worker_init_fn=worker_init_fn, generator=generator,
    )
    accumulation = max(1, math.ceil(args.pretrain_effective_batch / batch_size))
    batches_per_epoch = args.max_train_batches or len(loader)
    updates_per_epoch = math.ceil(batches_per_epoch / accumulation)
    total_updates = args.pretrain_epochs * updates_per_epoch
    model = FreMIMPretrainModel(
        args.image_size, mask_ratio=args.mask_ratio, use_checkpoint=not args.no_checkpoint
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.pretrain_lr, weight_decay=args.weight_decay, amsgrad=False
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    start_epoch, update, best_loss = 0, 0, float("inf")
    if last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device)
        if checkpoint.get("stage") == "pretrain":
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint.get("scaler", {}))
            start_epoch = int(checkpoint["epoch"])
            update = int(checkpoint["update"])
            best_loss = float(checkpoint["best_value"])
            logging.info("Resumed FreMIM pretraining at epoch %d", start_epoch)
    if start_epoch >= args.pretrain_epochs and best_path.is_file():
        return best_path

    criterion = FocalFrequencyLoss2D(args.pass_band).to(device)
    for epoch in range(start_epoch, args.pretrain_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running, seen = 0.0, 0
        torch.cuda.reset_peak_memory_stats(device)
        begin = time.time()
        for batch_index, batch in enumerate(loader):
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
            image = batch["image"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp):
                prediction = model(image)
                loss, parts = fremim_pretrain_loss(prediction, image, criterion)
                scaled_loss = loss / accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite pretraining loss: {float(loss)}")
            scaler.scale(scaled_loss).backward()
            is_last = batch_index + 1 == min(len(loader), args.max_train_batches or len(loader))
            if (batch_index + 1) % accumulation == 0 or is_last:
                lr = poly_lr(args.pretrain_lr, update, total_updates)
                configure_lr(optimizer, lr)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                update += 1
            running += float(loss.detach())
            seen += 1
        epoch_loss = running / max(seen, 1)
        row = {
            "event": "epoch", "stage": "pretrain", "epoch": epoch + 1,
            "update": update, "loss": epoch_loss, "last_loss_parts": parts,
            "lr": optimizer.param_groups[0]["lr"], "micro_batch": batch_size,
            "accumulation_steps": accumulation,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "seconds": time.time() - begin,
        }
        append_jsonl(metrics_path, row)
        logging.info("pretrain epoch=%d/%d loss=%.6f update=%d peak=%.2fGiB",
                     epoch + 1, args.pretrain_epochs, epoch_loss, update,
                     row["peak_reserved_bytes"] / 2**30)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_best(best_path, "pretrain_best", model, epoch + 1, best_loss, metadata)
        save_last(last_path, "pretrain", model, optimizer, scaler, epoch + 1, update, best_loss, metadata)
    return best_path


def train_finetune(
    args: argparse.Namespace, device: torch.device, batch_size: int,
    pretrain_path: Path, metrics_path: Path, metadata: dict[str, object], amp: bool,
) -> Path:
    output = args.output_dir
    best_path, last_path = output / "finetune_best.pth", output / "finetune_last.pth"
    train_set = SpiderSliceDataset(
        args.data_root, "train", args.image_size, indices=range(args.label_count), augment=True
    )
    valid_set = SpiderSliceDataset(args.data_root, "valid", args.image_size)
    generator = torch.Generator().manual_seed(args.seed + 1)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
        worker_init_fn=worker_init_fn, generator=generator,
    )
    valid_loader = DataLoader(
        valid_set, batch_size=batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=args.num_workers > 0,
        worker_init_fn=worker_init_fn,
    )
    model = FreMIMSegmentationModel(
        args.image_size, num_classes=NUM_CLASSES, use_checkpoint=not args.no_checkpoint
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.finetune_lr, weight_decay=args.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    start_epoch, update, best_dice = 0, 0, -1.0
    transfer_report: dict[str, object] | None = None
    if last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device)
        if checkpoint.get("stage") == "finetune":
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint.get("scaler", {}))
            start_epoch = int(checkpoint["epoch"])
            update = int(checkpoint["update"])
            best_dice = float(checkpoint["best_value"])
            logging.info("Resumed FreMIM fine-tuning at epoch %d", start_epoch)
    else:
        pretrain = torch.load(pretrain_path, map_location="cpu")
        transfer_report = transfer_pretrained_encoder(model, pretrain["model"])
        (output / "transfer_report.json").write_text(
            json.dumps(transfer_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logging.info("Transferred %d FreMIM tensors", transfer_report["transferred_tensor_count"])
    if start_epoch >= args.finetune_epochs and best_path.is_file():
        return best_path

    criterion = DiceCELoss(NUM_CLASSES)
    batches_per_epoch = args.max_train_batches or len(train_loader)
    total_updates = args.finetune_epochs * batches_per_epoch
    for epoch in range(start_epoch, args.finetune_epochs):
        model.train()
        running, seen = 0.0, 0
        torch.cuda.reset_peak_memory_stats(device)
        begin = time.time()
        for batch_index, batch in enumerate(train_loader):
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
            image = batch["image"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = criterion(model(image), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite fine-tuning loss: {float(loss)}")
            scaler.scale(loss).backward()
            configure_lr(optimizer, poly_lr(args.finetune_lr, update, total_updates))
            scaler.step(optimizer)
            scaler.update()
            update += 1
            running += float(loss.detach())
            seen += 1
        epoch_loss = running / max(seen, 1)
        validation = None
        if (epoch + 1) % args.val_interval == 0 or epoch + 1 == args.finetune_epochs:
            validation = validate(model, valid_loader, device, amp, args.max_val_batches)
            dice = float(validation["mean_dice"])
            if dice > best_dice:
                best_dice = dice
                save_best(best_path, "finetune_best", model, epoch + 1, best_dice, metadata)
        row = {
            "event": "epoch", "stage": "finetune", "epoch": epoch + 1,
            "update": update, "loss": epoch_loss, "validation": validation,
            "best_valid_dice": best_dice, "lr": optimizer.param_groups[0]["lr"],
            "micro_batch": batch_size,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "seconds": time.time() - begin,
        }
        append_jsonl(metrics_path, row)
        logging.info("finetune epoch=%d/%d loss=%.6f valid=%s best=%.6f peak=%.2fGiB",
                     epoch + 1, args.finetune_epochs, epoch_loss,
                     None if validation is None else validation["mean_dice"], best_dice,
                     row["peak_reserved_bytes"] / 2**30)
        save_last(last_path, "finetune", model, optimizer, scaler, epoch + 1, update, best_dice, metadata)
    return best_path


def main() -> None:
    args = parse_args()
    setup_logging(args.output_dir)
    if args.image_size % 32:
        raise ValueError("SwinUNETR image size must be divisible by 32")
    if not 0 < args.target_memory_fraction < 1:
        raise ValueError("target-memory-fraction must lie in (0,1)")
    seed_everything(args.seed, deterministic=False)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("FreMIM full reproduction requires a CUDA GPU")
    audit = audit_dataset(args.data_root, args.label_count)
    amp = not args.no_amp
    metrics_path = args.output_dir / "metrics.jsonl"
    status_path = args.output_dir / "pipeline_status.log"
    metadata: dict[str, object] = {
        "method": "FreMIM SPIDER adaptation", "upstream_commit": UPSTREAM_COMMIT,
        "upstream_model_file": str(UPSTREAM_MODEL_FILE), "data_root": str(args.data_root),
        "image_size": args.image_size, "num_classes": NUM_CLASSES,
        "label_count": args.label_count, "pretrain_image_count": audit["split_counts"]["train"],
        "seed": args.seed, "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(), "hostname": platform.node(),
        "official_code_loss_weights": [1.0, 1.3], "paper_reported_semantic_alpha": 3,
        "frequency_channels": 48, "pass_band": args.pass_band,
        "mask_ratio": args.mask_ratio, "amp": amp,
        "gradient_checkpointing": not args.no_checkpoint,
        "test_access_policy": "test is evaluated once only after training by wrapper",
        "dataset_audit": audit,
    }
    args_dict = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.output_dir / "run_config.json").write_text(
        json.dumps({"arguments": args_dict, "metadata": metadata}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with status_path.open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%F %T')} START pid={os.getpid()}\n")
    try:
        pretrain_factory = lambda: FreMIMPretrainModel(
            args.image_size, mask_ratio=args.mask_ratio, use_checkpoint=not args.no_checkpoint
        )
        finetune_factory = lambda: FreMIMSegmentationModel(
            args.image_size, num_classes=NUM_CLASSES, use_checkpoint=not args.no_checkpoint
        )
        if args.pretrain_batch_size > 0:
            pretrain_batch = args.pretrain_batch_size
        elif args.skip_memory_probe:
            pretrain_batch = 1
        else:
            pretrain_batch = auto_batch_size(
                pretrain_factory, "pretrain", args.image_size, device, amp,
                args.pass_band, args.target_memory_fraction, metrics_path,
            )
        if args.finetune_batch_size > 0:
            finetune_batch = args.finetune_batch_size
        elif args.skip_memory_probe:
            finetune_batch = 1
        else:
            finetune_batch = auto_batch_size(
                finetune_factory, "finetune", args.image_size, device, amp,
                args.pass_band, args.target_memory_fraction, metrics_path,
            )
        metadata.update({"pretrain_micro_batch": pretrain_batch, "finetune_micro_batch": finetune_batch})
        config = json.loads((args.output_dir / "run_config.json").read_text(encoding="utf-8"))
        config["metadata"] = metadata
        (args.output_dir / "run_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pretrain_path = train_pretrain(args, device, pretrain_batch, metrics_path, metadata, amp)
        best_path = train_finetune(
            args, device, finetune_batch, pretrain_path, metrics_path, metadata, amp
        )
        with status_path.open("a", encoding="utf-8") as stream:
            stream.write(f"{time.strftime('%F %T')} TRAINING_COMPLETE best={best_path}\n")
    except Exception as error:
        logging.exception("FreMIM pipeline failed")
        with status_path.open("a", encoding="utf-8") as stream:
            stream.write(f"{time.strftime('%F %T')} FAILED {type(error).__name__}: {error}\n")
        raise


if __name__ == "__main__":
    main()
