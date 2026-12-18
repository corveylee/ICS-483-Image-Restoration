"""Pretrained learned methods (inference only).

Each method takes a 2D float32 image and returns one of the same shape.
DnCNN and SwinIR: noise conditions only. DPIR: every condition.
All models are 1-channel. Tensors have shape (1, 1, H, W).
"""
from functools import lru_cache

import deepinv as dinv
import numpy as np
import torch

from degrade import CONDITIONS, gaussian_kernel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=None)
def load_dncnn():
    # default weights were trained at noise level 2/255
    model = dinv.models.DnCNN(
        in_channels=1, out_channels=1, depth=20, nf=64,
        pretrained="download", device=DEVICE)
    return model.eval()


@lru_cache(maxsize=None)
def load_swinir(sigma):
    model = dinv.models.SwinIR(
        in_chans=1, pretrained="download", pretrained_noise_level=sigma)
    return model.eval().to(DEVICE)


@lru_cache(maxsize=None)
def load_drunet():
    model = dinv.models.DRUNet(
        in_channels=1, out_channels=1, pretrained="download")
    return model.eval().to(DEVICE)


def to_tensor(y):
    """(H, W) array to (1, 1, H, W) tensor."""
    t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    return t[None, None].to(DEVICE)


def to_image(t):
    """(1, 1, H, W) tensor to (H, W) array."""
    return t[0, 0].detach().cpu().numpy().astype(np.float32)


def methods_for(condition):
    blur_std, _ = CONDITIONS[condition]
    return ["dncnn", "swinir", "dpir"] if blur_std == 0 else ["dpir"]


@torch.no_grad()
def run(method, y, condition):
    blur_std, sigma = CONDITIONS[condition]
    if method not in methods_for(condition):
        raise ValueError(f"{method} is not used for {condition}")
    if method == "dncnn":
        out = load_dncnn()(to_tensor(y), sigma / 255.0)
    elif method == "swinir":
        out = load_swinir(sigma)(to_tensor(y))
    elif blur_std == 0:
        out = load_drunet()(to_tensor(y), sigma / 255.0)
    else:
        physics = dinv.physics.BlurFFT(
            img_size=(1, *y.shape),
            filter=to_tensor(gaussian_kernel(blur_std)), device=DEVICE)
        model = dinv.optim.DPIR(
            sigma=sigma / 255.0, denoiser=load_drunet(), device=DEVICE)
        out = model(to_tensor(y), physics)
    if out.shape != (1, 1, *y.shape):
        raise RuntimeError(f"{method} returned shape {tuple(out.shape)}")
    return to_image(out)