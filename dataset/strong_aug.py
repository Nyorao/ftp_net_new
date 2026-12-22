"""Strong intensity augmentation for teacher-student training (batched, any device).

CutMix is intentionally absent. A level (e.g. L2 vs. L3) is defined by its position
in the L5/S1 -> T9 sequence, not by local appearance; pasting a box from another
patient repeats, drops or reorders levels, and the sample-level text prompt then
describes neither half.
"""
import torch
import torch.nn.functional as F


def _uniform(batch, low, high, like, generator, prob=1.0, neutral=0.0):
    """[B,1,1,1] draws from U(low, high), replaced by ``neutral`` with probability 1-prob."""
    device = generator.device if generator is not None else like.device
    value, keep = torch.rand(2, batch, 1, 1, 1, device=device, generator=generator)
    value = torch.where(keep < prob, low + (high - low) * value, neutral)
    return value.to(like)


def _noise(x, generator):
    device = generator.device if generator is not None else x.device
    return torch.randn(x.shape, device=device, generator=generator).to(x)


def _gamma(x, gamma):
    """Monotone contrast change that keeps each sample's mean and std."""
    low, high = x.amin((1, 2, 3), keepdim=True), x.amax((1, 2, 3), keepdim=True)
    y = ((x - low) / (high - low).clamp_min(1e-6)).clamp(0, 1) ** gamma
    y = (y - y.mean((1, 2, 3), keepdim=True)) / y.std((1, 2, 3), keepdim=True).clamp_min(1e-6)
    y = y * x.std((1, 2, 3), keepdim=True) + x.mean((1, 2, 3), keepdim=True)
    return torch.where(gamma == 1, x, y)


def _blur(x, sigma, radius=3):
    """Separable Gaussian blur with one sigma per sample; sigma 0 = unchanged."""
    batch, size = x.shape[0], 2 * radius + 1
    offsets = torch.arange(-radius, radius + 1).to(x)
    kernel = torch.exp(-0.5 * (offsets / sigma.view(-1, 1).clamp_min(1e-3)) ** 2)
    kernel = kernel / kernel.sum(1, keepdim=True)
    y = F.pad(x.transpose(0, 1), (radius,) * 4, mode="replicate")
    y = F.conv2d(y, kernel.view(batch, 1, size, 1), groups=batch)
    y = F.conv2d(y, kernel.view(batch, 1, 1, size), groups=batch)
    return y.transpose(0, 1)


@torch.no_grad()
def strong_intensity(image, lf, hf, generator=None):
    """Per-sample strong intensity change of z-scored [B,1,H,W] views; geometry is
    unchanged, so weak-view pseudo-labels stay valid pixel by pixel.

    One set of parameters per sample is shared by the three views, following what a
    change of the source slice does to its Haar bands: contrast scales all of them;
    brightness and gamma act on image and lf only (hf holds differences); blur acts
    on all; white noise enters lf at half amplitude (LL averages 2x2 pixels).
    """
    b = image.shape[0]
    gamma = torch.exp(_uniform(b, -0.4, 0.4, image, generator, prob=0.5))
    contrast = _uniform(b, 0.7, 1.3, image, generator, prob=0.8, neutral=1.0)
    brightness = _uniform(b, -0.3, 0.3, image, generator, prob=0.8)
    sigma = _uniform(b, 0.3, 1.0, image, generator, prob=0.5)
    noise_std = _uniform(b, 0.0, 0.15, image, generator, prob=0.5)

    image = _blur(_gamma(image, gamma), sigma) * contrast + brightness
    lf = _blur(_gamma(lf, gamma), sigma) * contrast + brightness
    hf = _blur(hf, sigma) * contrast
    return (image + noise_std * _noise(image, generator),
            lf + 0.5 * noise_std * _noise(lf, generator),
            hf + noise_std * _noise(hf, generator))
