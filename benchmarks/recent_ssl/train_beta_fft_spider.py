"""Faithful SPIDER adaptation of beta-FFT (CVPR 2025).

The public implementation is ACDC-specific and evaluates the test split while
training.  This adapter keeps the released U-Net and method losses, but uses
the established SPIDER split, 20 classes, validation-only model selection,
resumable two-stage checkpoints, and a size-safe FFT operation.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
from pathlib import Path
import time
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

from benchmarks.recent_ssl.beta_fft_spider import (
    UPSTREAM_COMMIT,
    UPSTREAM_MODEL_FILE,
    beta_fft_interpolate,
    create_model,
    dice_ce_loss,
    mixed_dice_ce_loss,
    polynomial_learning_rate,
    rectangular_cutmix_mask,
    soft_dice_loss,
    update_ema,
)
from benchmarks.recent_ssl.common import (
    DEFAULT_ROOT,
    NUM_CLASSES,
    SpiderSliceDataset,
    TwoStreamBatchSampler,
    append_jsonl,
    seed_everything,
    worker_init_fn,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="beta-FFT adaptation for SPIDER")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "external_baselines/beta-FFT/outputs/beta_fft_spider_seed42",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--fft-radius", type=int, default=26)
    parser.add_argument("--label-count", type=int, default=1492)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--labeled-batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=3)
    parser.add_argument("--pretrain-steps", type=int, default=10000)
    parser.add_argument("--selftrain-steps", type=int, default=30000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--base-lr", type=float, default=0.01)
    parser.add_argument("--unlabeled-weight", type=float, default=0.5)
    parser.add_argument("--consistency", type=float, default=0.1)
    parser.add_argument("--consistency-rampup", type=float, default=200.0)
    parser.add_argument("--ema-alpha", type=float, default=0.99)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--skip-collapse-guard", action="store_true")
    return parser.parse_args()


def validate_arguments(args: argparse.Namespace, train_length: int) -> None:
    if args.batch_size % 2 or args.labeled_batch_size % 2:
        raise ValueError("batch-size and labeled-batch-size must both be even")
    if args.batch_size <= args.labeled_batch_size:
        raise ValueError("batch-size must include non-empty labeled and unlabeled streams")
    if args.batch_size - args.labeled_batch_size != args.labeled_batch_size:
        raise ValueError("beta-FFT requires equal labeled and unlabeled micro-batches")
    if args.accumulation_steps < 1:
        raise ValueError("accumulation-steps must be positive")
    if not 0 < args.label_count < train_length:
        raise ValueError("label-count must split train into non-empty streams")
    if args.pretrain_steps < 1 or args.selftrain_steps < 1:
        raise ValueError("both training stages must have at least one optimizer step")
    if args.eval_interval < 1:
        raise ValueError("eval-interval must be positive")


def infinite_batches(loader: DataLoader) -> Iterator[dict[str, Tensor | list[str]]]:
    while True:
        yield from loader


def sigmoid_rampup(current: float, rampup_length: float) -> float:
    if rampup_length <= 0:
        return 1.0
    current = float(np.clip(current, 0.0, rampup_length))
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


@torch.no_grad()
def validate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
) -> dict[str, object]:
    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.float64)
    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)  # type: ignore[union-attr]
        target = batch["label"].long()  # type: ignore[union-attr]
        prediction = model(image).argmax(dim=1).cpu()
        flat = target.reshape(-1) * NUM_CLASSES + prediction.reshape(-1)
        confusion += torch.bincount(flat, minlength=NUM_CLASSES**2).reshape(
            NUM_CLASSES, NUM_CLASSES
        )
    per_class: list[float | None] = []
    predicted_classes: list[int] = []
    for class_id in range(1, NUM_CLASSES):
        true_positive = confusion[class_id, class_id].item()
        ground_truth = confusion[class_id, :].sum().item()
        predicted = confusion[:, class_id].sum().item()
        if predicted:
            predicted_classes.append(class_id)
        per_class.append(
            None if ground_truth + predicted == 0 else 2.0 * true_positive / (ground_truth + predicted)
        )
    finite = [value for value in per_class if value is not None and math.isfinite(value)]
    return {
        "mean_dice": float(np.mean(finite)) if finite else float("nan"),
        "per_class_dice": per_class,
        "predicted_foreground_classes": predicted_classes,
        "prediction_pixels": [int(confusion[:, class_id].sum()) for class_id in range(NUM_CLASSES)],
    }


def save_pretrain_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_dice: float,
    metadata: dict[str, object],
) -> None:
    torch.save(
        {
            "phase": "pretrain",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "pretrain_step": step,
            "best_pretrain_dice": best_dice,
            "metadata": metadata,
        },
        path,
    )


def save_selftrain_last(
    path: Path,
    model1: nn.Module,
    model2: nn.Module,
    ema_model: nn.Module,
    optimizer1: torch.optim.Optimizer,
    optimizer2: torch.optim.Optimizer,
    step: int,
    best_dice: float,
    best_branch: int,
    metadata: dict[str, object],
) -> None:
    torch.save(
        {
            "phase": "selftrain",
            "model1": model1.state_dict(),
            "model2": model2.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer1": optimizer1.state_dict(),
            "optimizer2": optimizer2.state_dict(),
            "selftrain_step": step,
            "best_dice": best_dice,
            "best_branch": best_branch,
            "metadata": metadata,
        },
        path,
    )


def save_selected_best(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_dice: float,
    branch: int,
    metadata: dict[str, object],
) -> None:
    selected_metadata = dict(metadata)
    selected_metadata.update({"selected_branch": branch, "selftrain_step": step})
    torch.save(
        {
            "phase": "selftrain_best",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "best_dice": best_dice,
            "metadata": selected_metadata,
        },
        path,
    )


def move_batch(batch: dict[str, Tensor | list[str]], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    image = batch["image"].to(device, non_blocking=True)  # type: ignore[union-attr]
    strong = batch["strong"].to(device, non_blocking=True)  # type: ignore[union-attr]
    label = batch["label"].to(device, non_blocking=True).long()  # type: ignore[union-attr]
    return image, strong, label


def selftrain_micro_loss(
    model1: nn.Module,
    model2: nn.Module,
    ema_model: nn.Module,
    image: Tensor,
    strong: Tensor,
    label: Tensor,
    labeled_batch_size: int,
    unlabeled_weight: float,
    consistency_weight: float,
    fft_radius: int,
) -> tuple[Tensor, dict[str, float]]:
    labeled_sub = labeled_batch_size // 2
    unlabeled_sub = (image.shape[0] - labeled_batch_size) // 2
    img_a = image[:labeled_sub]
    img_b = image[labeled_sub:labeled_batch_size]
    uimg_a = image[labeled_batch_size : labeled_batch_size + unlabeled_sub]
    uimg_b = image[labeled_batch_size + unlabeled_sub :]
    lab_a = label[:labeled_sub]
    lab_b = label[labeled_sub:labeled_batch_size]

    img_a_s = strong[:labeled_sub]
    img_b_s = strong[labeled_sub:labeled_batch_size]
    uimg_a_s = strong[labeled_batch_size : labeled_batch_size + unlabeled_sub]
    uimg_b_s = strong[labeled_batch_size + unlabeled_sub :]

    with torch.no_grad():
        pre_a = ema_model(uimg_a)
        pre_b = ema_model(uimg_b)
        pre_a_s = ema_model(uimg_a_s)
        pre_b_s = ema_model(uimg_b_s)
        plab_a = pre_a.argmax(dim=1)
        plab_b = pre_b.argmax(dim=1)
        plab_a_s = pre_a_s.argmax(dim=1)
        plab_b_s = pre_b_s.argmax(dim=1)
        loss_mask = rectangular_cutmix_mask(
            labeled_sub, image.shape[-2], image.shape[-1], image.device
        )
        image_mask = loss_mask.unsqueeze(1)

    net_input_unl_1 = uimg_a * image_mask + img_a * (1.0 - image_mask)
    net_input_l_1 = img_b * image_mask + uimg_b * (1.0 - image_mask)
    net_input_1 = torch.cat([net_input_unl_1, net_input_l_1], dim=0)
    net_input_unl_2 = uimg_a_s * image_mask + img_a_s * (1.0 - image_mask)
    net_input_l_2 = img_b_s * image_mask + uimg_b_s * (1.0 - image_mask)
    net_input_2 = torch.cat([net_input_unl_2, net_input_l_2], dim=0)

    out_unl_1 = model1(net_input_unl_1)
    out_l_1 = model1(net_input_l_1)
    out_1 = torch.cat([out_unl_1, out_l_1], dim=0)
    out_soft_1 = torch.softmax(out_1, dim=1)
    unl_dice_1, unl_ce_1 = mixed_dice_ce_loss(
        out_unl_1, plab_a, lab_a, loss_mask, unlabeled_weight, 1.0
    )
    l_dice_1, l_ce_1 = mixed_dice_ce_loss(
        out_l_1, lab_b, plab_b, loss_mask, 1.0, unlabeled_weight
    )

    out_unl_2 = model2(net_input_unl_2)
    out_l_2 = model2(net_input_l_2)
    out_2 = torch.cat([out_unl_2, out_l_2], dim=0)
    out_soft_2 = torch.softmax(out_2, dim=1)
    unl_dice_2, unl_ce_2 = mixed_dice_ce_loss(
        out_unl_2, plab_a_s, lab_a, loss_mask, unlabeled_weight, 1.0
    )
    l_dice_2, l_ce_2 = mixed_dice_ce_loss(
        out_l_2, lab_b, plab_b_s, loss_mask, 1.0, unlabeled_weight
    )

    cps1 = soft_dice_loss(out_soft_1, out_soft_2.detach().argmax(dim=1))
    cps2 = soft_dice_loss(out_soft_2, out_soft_1.detach().argmax(dim=1))

    mix_shape = (unlabeled_sub, 1, 1, 1)
    mix_factors = torch.as_tensor(
        np.random.beta(0.1, 0.1, size=mix_shape), dtype=image.dtype, device=image.device
    )
    mixed_unlabeled = uimg_a * (1.0 - mix_factors) + uimg_b * mix_factors
    mixed_input = torch.cat([image[:labeled_batch_size], mixed_unlabeled], dim=0)
    mixed_output = model1(mixed_input)
    supervised_mix, _, _ = dice_ce_loss(
        mixed_output[:labeled_batch_size], label[:labeled_batch_size]
    )
    with torch.no_grad():
        # The public script accidentally uses pre_a twice; pre_b is the intended second target.
        mixed_teacher = (
            torch.softmax(pre_a, dim=1) * (1.0 - mix_factors)
            + torch.softmax(pre_b, dim=1) * mix_factors
        )
    consistency_mix = F.mse_loss(
        torch.softmax(mixed_output[labeled_batch_size:], dim=1), mixed_teacher
    ) * consistency_weight

    strong_factors = torch.as_tensor(
        np.random.beta(0.1, 0.1, size=mix_shape), dtype=image.dtype, device=image.device
    )
    # The public script accidentally uses uimg_a_s twice; use the intended uimg_b_s term.
    mixed_unlabeled_s = uimg_a_s * (1.0 - strong_factors) + uimg_b_s * strong_factors
    mixed_input_s = torch.cat([strong[:labeled_batch_size], mixed_unlabeled_s], dim=0)
    mixed_output_s = model1(mixed_input_s)
    supervised_mix_s, _, _ = dice_ce_loss(
        mixed_output_s[:labeled_batch_size], label[:labeled_batch_size]
    )
    with torch.no_grad():
        mixed_teacher_s = (
            torch.softmax(pre_a_s, dim=1) * (1.0 - strong_factors)
            + torch.softmax(pre_b_s, dim=1) * strong_factors
        )
    consistency_mix_s = F.mse_loss(
        torch.softmax(mixed_output_s[labeled_batch_size:], dim=1), mixed_teacher_s
    ) * consistency_weight

    fft_images = beta_fft_interpolate(net_input_1, net_input_2, fft_radius)
    fft_soft_1 = torch.softmax(model1(fft_images), dim=1)
    fft_soft_2 = torch.softmax(model2(fft_images), dim=1)
    fft_cps1 = soft_dice_loss(fft_soft_1, fft_soft_2.detach().argmax(dim=1))
    fft_cps2 = soft_dice_loss(fft_soft_2, fft_soft_1.detach().argmax(dim=1))

    model1_dice = unl_dice_1 + l_dice_1
    model1_ce = unl_ce_1 + l_ce_1
    model2_dice = unl_dice_2 + l_dice_2
    model2_ce = unl_ce_2 + l_ce_2
    model1_loss = 0.5 * (model1_dice + model1_ce) + cps1 + fft_cps1
    model2_loss = 0.5 * (model2_dice + model2_ce) + cps2 + fft_cps2
    total = (
        model1_loss
        + model2_loss
        + supervised_mix
        + consistency_mix
        + supervised_mix_s
        + consistency_mix_s
    )
    metrics = {
        "loss": float(total.detach()),
        "model1_loss": float(model1_loss.detach()),
        "model2_loss": float(model2_loss.detach()),
        "cps": float((cps1 + cps2).detach()),
        "fft_cps": float((fft_cps1 + fft_cps2).detach()),
        "beta_supervised": float((supervised_mix + supervised_mix_s).detach()),
        "beta_consistency": float((consistency_mix + consistency_mix_s).detach()),
        "consistency_weight": float(consistency_weight),
    }
    return total, metrics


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

    train_set = SpiderSliceDataset(
        args.data_root, "train", args.image_size, augment=True, return_strong=True
    )
    valid_set = SpiderSliceDataset(args.data_root, "valid", args.image_size)
    validate_arguments(args, len(train_set))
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
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        pin_memory=True,
    )
    batches = infinite_batches(train_loader)
    metadata: dict[str, object] = {
        "method": "beta-FFT-CVPR2025-SPIDER-adapter",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_model_file": str(UPSTREAM_MODEL_FILE),
        "license_status": "public repository; no LICENSE file found at pinned commit",
        "adapter_changes": [
            "20 classes and SPIDER labeled/unlabeled split",
            "224x224 input and FFT radius 26",
            "removed ACDC largest-connected-component pseudo-label postprocessing",
            "removed all test-set access during training",
            "corrected pre_b and uimg_b_s repeated-input typos",
            "micro-batch 8 with three-step gradient accumulation",
        ],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": str(device),
        },
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    config_name = "resume_config.json" if args.resume else "run_config.json"
    (args.output_dir / config_name).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    started = time.time()
    resume_state = torch.load(args.resume, map_location=device) if args.resume else None
    resume_phase = resume_state.get("phase") if isinstance(resume_state, dict) else None
    if resume_state is not None and resume_phase not in {"pretrain", "selftrain"}:
        raise ValueError("--resume must point to a beta-FFT pretrain/selftrain last checkpoint")

    pretrain_best_path = args.output_dir / "pretrain_best.pth"
    pretrain_last_path = args.output_dir / "pretrain_last.pth"
    unified_last_path = args.output_dir / "last.pth"

    if resume_phase != "selftrain":
        pretrain_model = create_model(device, NUM_CLASSES)
        pretrain_optimizer = torch.optim.SGD(
            pretrain_model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=1e-4
        )
        pretrain_step = 0
        best_pretrain_dice = -1.0
        if resume_phase == "pretrain":
            pretrain_model.load_state_dict(resume_state["model"], strict=True)
            pretrain_optimizer.load_state_dict(resume_state["optimizer"])
            pretrain_step = int(resume_state["pretrain_step"])
            best_pretrain_dice = float(resume_state.get("best_pretrain_dice", -1.0))
            logging.info(
                "resumed phase=pretrain step=%d best_val_dice=%.6f",
                pretrain_step,
                best_pretrain_dice,
            )
        pretrain_optimizer.zero_grad(set_to_none=True)
        while pretrain_step < args.pretrain_steps:
            window_metrics: list[dict[str, float]] = []
            for _ in range(args.accumulation_steps):
                image, _, label = move_batch(next(batches), device)
                half = args.labeled_batch_size // 2
                first, second = image[:half], image[half : args.labeled_batch_size]
                first_label, second_label = label[:half], label[half : args.labeled_batch_size]
                loss_mask = rectangular_cutmix_mask(
                    half, args.image_size, args.image_size, device
                )
                image_mask = loss_mask.unsqueeze(1)
                mixed_image = first * image_mask + second * (1.0 - image_mask)
                logits = pretrain_model(mixed_image)
                dice, ce = mixed_dice_ce_loss(
                    logits, first_label, second_label, loss_mask, 1.0, 1.0
                )
                loss = 0.5 * (dice + ce)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite pretrain loss at step {pretrain_step + 1}")
                (loss / args.accumulation_steps).backward()
                window_metrics.append(
                    {"loss": float(loss.detach()), "dice": float(dice.detach()), "ce": float(ce.detach())}
                )
            pretrain_optimizer.step()
            pretrain_optimizer.zero_grad(set_to_none=True)
            pretrain_step += 1
            learning_rate = polynomial_learning_rate(args.base_lr, pretrain_step, args.pretrain_steps)
            for group in pretrain_optimizer.param_groups:
                group["lr"] = learning_rate
            if pretrain_step == 1 or pretrain_step % 20 == 0:
                logging.info(
                    "stage=pretrain step=%d/%d loss=%.6f dice=%.6f ce=%.6f lr=%.8f",
                    pretrain_step,
                    args.pretrain_steps,
                    np.mean([row["loss"] for row in window_metrics]),
                    np.mean([row["dice"] for row in window_metrics]),
                    np.mean([row["ce"] for row in window_metrics]),
                    learning_rate,
                )
            should_validate = (
                pretrain_step % args.eval_interval == 0 or pretrain_step == args.pretrain_steps
            )
            if should_validate:
                validation = validate_model(
                    pretrain_model, valid_loader, device, args.max_val_batches
                )
                row = {
                    "stage": "pretrain",
                    "step": pretrain_step,
                    "learning_rate": learning_rate,
                    "validation": validation,
                    "elapsed_seconds": time.time() - started,
                }
                append_jsonl(args.output_dir / "metrics.jsonl", row)
                current_dice = float(validation["mean_dice"])
                logging.info(
                    "stage=pretrain validation step=%d mean_dice=%.6f predicted_classes=%s",
                    pretrain_step,
                    current_dice,
                    validation["predicted_foreground_classes"],
                )
                if current_dice > best_pretrain_dice:
                    best_pretrain_dice = current_dice
                    save_pretrain_checkpoint(
                        pretrain_best_path,
                        pretrain_model,
                        pretrain_optimizer,
                        pretrain_step,
                        best_pretrain_dice,
                        metadata,
                    )
                save_pretrain_checkpoint(
                    pretrain_last_path,
                    pretrain_model,
                    pretrain_optimizer,
                    pretrain_step,
                    best_pretrain_dice,
                    metadata,
                )
                save_pretrain_checkpoint(
                    unified_last_path,
                    pretrain_model,
                    pretrain_optimizer,
                    pretrain_step,
                    best_pretrain_dice,
                    metadata,
                )
                pretrain_model.train()

        best_pretrain = torch.load(pretrain_best_path, map_location=device)
        pretrain_state = best_pretrain["model"]
        pretrain_optimizer_state = best_pretrain["optimizer"]
        pretrain_model.load_state_dict(pretrain_state, strict=True)
        guard_validation = validate_model(
            pretrain_model, valid_loader, device, args.max_val_batches
        )
        if not args.skip_collapse_guard:
            foreground_coverage = len(guard_validation["predicted_foreground_classes"])
            if float(guard_validation["mean_dice"]) < 0.05 or foreground_coverage < 4:
                raise RuntimeError(
                    "pretrain collapse guard failed: "
                    f"mean_dice={guard_validation['mean_dice']} "
                    f"predicted_foreground_classes={guard_validation['predicted_foreground_classes']}"
                )
        del pretrain_model, pretrain_optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        pretrain_state = None
        pretrain_optimizer_state = None

    model1 = create_model(device, NUM_CLASSES)
    model2 = create_model(device, NUM_CLASSES)
    ema_model = create_model(device, NUM_CLASSES, ema=True)
    optimizer1 = torch.optim.SGD(
        model1.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=1e-4
    )
    optimizer2 = torch.optim.SGD(
        model2.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=1e-4
    )
    selftrain_step = 0
    best_dice = -1.0
    best_branch = 0
    if resume_phase == "selftrain":
        model1.load_state_dict(resume_state["model1"], strict=True)
        model2.load_state_dict(resume_state["model2"], strict=True)
        ema_model.load_state_dict(resume_state["ema_model"], strict=True)
        optimizer1.load_state_dict(resume_state["optimizer1"])
        optimizer2.load_state_dict(resume_state["optimizer2"])
        selftrain_step = int(resume_state["selftrain_step"])
        best_dice = float(resume_state.get("best_dice", -1.0))
        best_branch = int(resume_state.get("best_branch", 0))
        logging.info(
            "resumed phase=selftrain step=%d best_val_dice=%.6f branch=%d",
            selftrain_step,
            best_dice,
            best_branch,
        )
    else:
        assert pretrain_state is not None and pretrain_optimizer_state is not None
        model1.load_state_dict(pretrain_state, strict=True)
        model2.load_state_dict(pretrain_state, strict=True)
        ema_model.load_state_dict(pretrain_state, strict=True)
        optimizer1.load_state_dict(pretrain_optimizer_state)
        optimizer2.load_state_dict(pretrain_optimizer_state)

    optimizer1.zero_grad(set_to_none=True)
    optimizer2.zero_grad(set_to_none=True)
    while selftrain_step < args.selftrain_steps:
        model1.train()
        model2.train()
        ema_model.train()
        window_metrics = []
        consistency_weight = 5.0 * args.consistency * sigmoid_rampup(
            selftrain_step // 150, args.consistency_rampup
        )
        for _ in range(args.accumulation_steps):
            image, strong, label = move_batch(next(batches), device)
            loss, values = selftrain_micro_loss(
                model1,
                model2,
                ema_model,
                image,
                strong,
                label,
                args.labeled_batch_size,
                args.unlabeled_weight,
                consistency_weight,
                args.fft_radius,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite selftrain loss at step {selftrain_step + 1}")
            (loss / args.accumulation_steps).backward()
            window_metrics.append(values)
        optimizer1.step()
        optimizer2.step()
        optimizer1.zero_grad(set_to_none=True)
        optimizer2.zero_grad(set_to_none=True)
        selftrain_step += 1
        update_ema(model1, ema_model, args.ema_alpha)
        learning_rate = polynomial_learning_rate(args.base_lr, selftrain_step, args.selftrain_steps)
        for optimizer in (optimizer1, optimizer2):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
        if selftrain_step == 1 or selftrain_step % 20 == 0:
            means = {
                key: float(np.mean([row[key] for row in window_metrics]))
                for key in window_metrics[0]
            }
            logging.info(
                "stage=selftrain step=%d/%d loss=%.6f model1=%.6f model2=%.6f "
                "cps=%.6f fft_cps=%.6f beta_sup=%.6f beta_cons=%.6f lr=%.8f",
                selftrain_step,
                args.selftrain_steps,
                means["loss"],
                means["model1_loss"],
                means["model2_loss"],
                means["cps"],
                means["fft_cps"],
                means["beta_supervised"],
                means["beta_consistency"],
                learning_rate,
            )
        should_validate = (
            selftrain_step % args.eval_interval == 0 or selftrain_step == args.selftrain_steps
        )
        if should_validate:
            validation1 = validate_model(model1, valid_loader, device, args.max_val_batches)
            validation2 = validate_model(model2, valid_loader, device, args.max_val_batches)
            row = {
                "stage": "selftrain",
                "step": selftrain_step,
                "learning_rate": learning_rate,
                "model1_validation": validation1,
                "model2_validation": validation2,
                "elapsed_seconds": time.time() - started,
            }
            append_jsonl(args.output_dir / "metrics.jsonl", row)
            logging.info(
                "stage=selftrain validation step=%d model1_dice=%.6f model2_dice=%.6f",
                selftrain_step,
                validation1["mean_dice"],
                validation2["mean_dice"],
            )
            candidates = (
                (1, model1, optimizer1, float(validation1["mean_dice"])),
                (2, model2, optimizer2, float(validation2["mean_dice"])),
            )
            for branch, model, optimizer, candidate_dice in candidates:
                if candidate_dice > best_dice:
                    best_dice = candidate_dice
                    best_branch = branch
                    save_selected_best(
                        args.output_dir / "best.pth",
                        model,
                        optimizer,
                        selftrain_step,
                        best_dice,
                        best_branch,
                        metadata,
                    )
            save_selftrain_last(
                unified_last_path,
                model1,
                model2,
                ema_model,
                optimizer1,
                optimizer2,
                selftrain_step,
                best_dice,
                best_branch,
                metadata,
            )

    logging.info(
        "completed pretrain_steps=%d selftrain_steps=%d best_val_dice=%.6f branch=%d "
        "duration_seconds=%.1f",
        args.pretrain_steps,
        selftrain_step,
        best_dice,
        best_branch,
        time.time() - started,
    )


if __name__ == "__main__":
    main()
