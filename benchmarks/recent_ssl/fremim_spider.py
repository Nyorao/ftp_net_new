"""FreMIM (WACV 2024) model adaptation for 2-D SPIDER segmentation.

The upstream repository only releases the frequency-domain pre-training model.
This module keeps that encoder and bilateral aggregation decoder intact while
removing its hard-coded four-channel/128-pixel assumptions.  A standard
SwinUNETR decoder is attached for the downstream 20-class task.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from monai.networks.blocks import UnetOutBlock, UnetrUpBlock


REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = REPO_ROOT / "external_baselines/FreMIM"
UPSTREAM_MODEL_FILE = UPSTREAM_ROOT / "models/Swin_UNTER/pretrain_frequency_2d.py"
UPSTREAM_COMMIT = "67c1c0c5bcd6c070559f085bc16d879eccc962cb"


def _load_upstream_swinunetr():
    """Load the incomplete upstream ``models`` package without its broken init."""

    saved = {name: sys.modules.get(name) for name in ("models", "models.head")}
    try:
        package = types.ModuleType("models")
        package.__path__ = [str(UPSTREAM_ROOT / "models")]
        sys.modules["models"] = package
        head_spec = importlib.util.spec_from_file_location(
            "models.head", UPSTREAM_ROOT / "models/head.py"
        )
        if head_spec is None or head_spec.loader is None:
            raise ImportError("Cannot load the official FreMIM frequency head")
        head_module = importlib.util.module_from_spec(head_spec)
        sys.modules["models.head"] = head_module
        head_spec.loader.exec_module(head_module)

        model_spec = importlib.util.spec_from_file_location(
            "fremim_upstream_pretrain_frequency_2d", UPSTREAM_MODEL_FILE
        )
        if model_spec is None or model_spec.loader is None:
            raise ImportError("Cannot load the official FreMIM SwinUNETR")
        model_module = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_module)
        return model_module.SwinUNETR
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


OfficialPretrainSwinUNETR = _load_upstream_swinunetr()


def mask_foreground_pixel(image: Tensor, ratio: float, token: Tensor) -> Tensor:
    """Single/multi-channel, device-safe equivalent of the released masker."""

    if ratio <= 0:
        return image
    batch, channels, height, width = image.shape
    flat = image.permute(1, 0, 2, 3).reshape(channels, -1)
    # Preserve the released definition: a pixel is foreground only when all
    # input channels are non-zero.  With SPIDER's one channel this is image!=0.
    foreground = torch.all(flat != 0, dim=0)
    candidates = torch.nonzero(foreground, as_tuple=False).flatten()
    count = int(candidates.numel() * ratio)
    if count == 0:
        return image
    selected = candidates[torch.randperm(candidates.numel(), device=image.device)[:count]]
    mask = torch.zeros(flat.shape[1], dtype=torch.bool, device=image.device)
    mask[selected] = True
    masked = torch.where(mask.unsqueeze(0), token.reshape(channels, 1), flat)
    return masked.reshape(channels, batch, height, width).permute(1, 0, 2, 3)


class FreMIMPretrainModel(nn.Module):
    """Official FreMIM backbone/BAD with dynamic SPIDER masking and intensity."""

    def __init__(
        self,
        image_size: int = 224,
        in_channels: int = 1,
        feature_size: int = 48,
        frequency_channels: int = 48,
        mask_ratio: float = 0.25,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.model = OfficialPretrainSwinUNETR(
            img_size=(image_size, image_size),
            in_channels=in_channels,
            out_channels=in_channels,
            feature_size=feature_size,
            frequency_channels=frequency_channels,
            whether_mask=True,
            pixel_mask_rate=mask_ratio,
            spatial_dims=2,
            use_checkpoint=use_checkpoint,
        )
        # Replace the released [4,1] token with the SPIDER input-channel count.
        self.model.pixel_mask_token = nn.Parameter(torch.ones(in_channels, 1))
        self.mask_ratio = mask_ratio

    def forward(self, image: Tensor) -> list[Tensor]:
        model = self.model
        masked = mask_foreground_pixel(image, self.mask_ratio, model.pixel_mask_token)
        factor = 0.1
        scale = torch.empty(
            image.shape[0], image.shape[1], 1, image.shape[3],
            device=image.device, dtype=image.dtype,
        ).uniform_(1.0 - factor, 1.0 + factor)
        shift = torch.empty_like(scale).uniform_(-factor, factor)
        masked = masked * scale + shift

        hidden = model.swinViT(masked, model.normalize)
        enc0 = model.encoder1(masked)
        enc1 = model.encoder2(hidden[0])
        enc2 = model.encoder3(hidden[1])
        enc3 = model.encoder4(hidden[2])
        bottleneck = model.encoder10(hidden[4])
        dec3 = model.decoder5(bottleneck, hidden[3])
        dec2 = model.decoder4(dec3, enc3)
        # cuFFT cannot process non-power-of-two 224x224 tensors in fp16.  Keep
        # the official BAD operation, but execute its FFT branch in fp32.
        with torch.cuda.amp.autocast(enabled=False):
            reconstruction = [feature.float() for feature in (enc0, enc1, enc2, dec2)]
            return model.frequency_decoders(reconstruction)


class FocalFrequencyLoss2D(nn.Module):
    """Size/device-safe form of the released FreMIM focal frequency loss."""

    def __init__(self, pass_band: int = 10, alpha: float = 1.0, log_matrix: bool = True):
        super().__init__()
        self.pass_band = pass_band
        self.alpha = alpha
        self.log_matrix = log_matrix

    def _filtered_spectrum(self, image: Tensor, manner: str) -> Tensor:
        spectrum = torch.fft.fftshift(
            torch.fft.fft2(image, dim=(-2, -1), norm="ortho"), dim=(-2, -1)
        )
        height, width = image.shape[-2:]
        radius = min(self.pass_band, height // 2, width // 2)
        center_h, center_w = height // 2, width // 2
        low_mask = torch.zeros((1, 1, height, width), device=image.device, dtype=image.dtype)
        low_mask[
            :, :, center_h - radius : center_h + radius, center_w - radius : center_w + radius
        ] = 1
        if manner == "high":
            spectrum = spectrum * (1 - low_mask)
        elif manner == "low":
            spectrum = spectrum * low_mask
        else:
            raise ValueError(f"Unknown frequency manner: {manner}")
        return torch.view_as_real(spectrum)

    def forward(self, prediction: Tensor, target: Tensor, manner: str) -> Tensor:
        if target.shape[-2:] != prediction.shape[-2:]:
            target = F.adaptive_avg_pool2d(target, prediction.shape[-2:])
        pred_freq = self._filtered_spectrum(prediction, manner)
        target_freq = self._filtered_spectrum(target, manner)
        squared = (pred_freq - target_freq).square()
        amplitude = torch.sqrt(squared[..., 0] + squared[..., 1]).pow(self.alpha)
        if self.log_matrix:
            amplitude = torch.log1p(amplitude)
        normalizer = amplitude.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        weights = (amplitude / normalizer).clamp(0, 1).detach()
        distance = squared[..., 0] + squared[..., 1]
        return (weights * distance).mean()


def fremim_pretrain_loss(
    predictions: list[Tensor], target: Tensor, criterion: FocalFrequencyLoss2D
) -> tuple[Tensor, dict[str, float]]:
    high = criterion(predictions[0], target, "high")
    low = criterion(predictions[1], target, "low")
    # The released training script uses [1.0, 1.3].  This differs from the
    # alpha=3 prose in the paper and is deliberately retained for code fidelity.
    total = high + 1.3 * low
    return total, {"high_frequency_loss": float(high.detach()), "low_frequency_loss": float(low.detach())}


class FreMIMSegmentationModel(nn.Module):
    """Full SwinUNETR segmentation network initialized from FreMIM pretraining."""

    def __init__(
        self,
        image_size: int = 224,
        in_channels: int = 1,
        num_classes: int = 20,
        feature_size: int = 48,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        base = OfficialPretrainSwinUNETR(
            img_size=(image_size, image_size),
            in_channels=in_channels,
            out_channels=in_channels,
            feature_size=feature_size,
            # The released CLI default (16) is inconsistent with its 48-channel
            # high-resolution BAD feature and crashes on forward.  The official
            # executable example uses 48, which is the shape-correct setting.
            frequency_channels=48,
            whether_mask=True,
            pixel_mask_rate=0.25,
            spatial_dims=2,
            use_checkpoint=use_checkpoint,
        )
        self.normalize = base.normalize
        self.swinViT = base.swinViT
        self.encoder1 = base.encoder1
        self.encoder2 = base.encoder2
        self.encoder3 = base.encoder3
        self.encoder4 = base.encoder4
        self.encoder10 = base.encoder10
        self.decoder5 = base.decoder5
        self.decoder4 = base.decoder4
        self.decoder3 = UnetrUpBlock(
            spatial_dims=2, in_channels=feature_size * 4, out_channels=feature_size * 2,
            kernel_size=3, upsample_kernel_size=2, norm_name="instance", res_block=True,
        )
        self.decoder2 = UnetrUpBlock(
            spatial_dims=2, in_channels=feature_size * 2, out_channels=feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name="instance", res_block=True,
        )
        self.decoder1 = UnetrUpBlock(
            spatial_dims=2, in_channels=feature_size, out_channels=feature_size,
            kernel_size=3, upsample_kernel_size=2, norm_name="instance", res_block=True,
        )
        self.out = UnetOutBlock(spatial_dims=2, in_channels=feature_size, out_channels=num_classes)

    def forward(self, image: Tensor) -> Tensor:
        hidden = self.swinViT(image, self.normalize)
        enc0 = self.encoder1(image)
        enc1 = self.encoder2(hidden[0])
        enc2 = self.encoder3(hidden[1])
        enc3 = self.encoder4(hidden[2])
        bottleneck = self.encoder10(hidden[4])
        dec3 = self.decoder5(bottleneck, hidden[3])
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        return self.out(self.decoder1(dec0, enc0))


def transfer_pretrained_encoder(
    segmentation_model: FreMIMSegmentationModel, pretrain_state: dict[str, Tensor]
) -> dict[str, object]:
    """Transfer all shared encoder/upper-decoder tensors with shape checks."""

    target = segmentation_model.state_dict()
    prefixes = (
        "swinViT.", "encoder1.", "encoder2.", "encoder3.", "encoder4.",
        "encoder10.", "decoder5.", "decoder4.",
    )
    transferred: dict[str, Tensor] = {}
    skipped: list[str] = []
    for source_key, value in pretrain_state.items():
        key = source_key.removeprefix("module.").removeprefix("model.")
        if key.startswith(prefixes) and key in target and target[key].shape == value.shape:
            transferred[key] = value
        elif key.startswith(prefixes):
            skipped.append(source_key)
    result = segmentation_model.load_state_dict(transferred, strict=False)
    if not any(key.startswith("swinViT.") for key in transferred):
        raise RuntimeError("No FreMIM Swin encoder tensors were transferred")
    return {
        "transferred_tensor_count": len(transferred),
        "skipped_shared_keys": skipped,
        "missing_after_partial_load": result.missing_keys,
        "unexpected_after_partial_load": result.unexpected_keys,
    }


def create_fremim_segmentation_model(
    device: torch.device | str, image_size: int = 224, num_classes: int = 20,
    use_checkpoint: bool = False,
) -> FreMIMSegmentationModel:
    return FreMIMSegmentationModel(
        image_size=image_size, num_classes=num_classes, use_checkpoint=use_checkpoint
    ).to(device)
