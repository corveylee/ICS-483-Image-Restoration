"""Classical restoration methods.

Every method takes a 2D float32 image and returns one of the same shape.

Parameters come from results/classical_params.json (made by tune.py).
"""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from skimage import restoration

from degrade import CONDITIONS, gaussian_kernel

PARAMS_PATH = "results/classical_params.json"

def gaussian(y, std):
    return cv2.GaussianBlur(y, (0, 0), std)


def bilateral(y, sigma_color, sigma_space):
    return cv2.bilateralFilter(y.astype(np.float32), -1, sigma_color, sigma_space)


def nlm(y, h, sigma):
    """sigma is the known noise level on the [0, 1] scale; h scales with it."""
    out = restoration.denoise_nl_means(
        y, h=h * sigma, sigma=sigma, patch_size=7, patch_distance=10,
        fast_mode=True)
    return out.astype(np.float32)


def wiener(y, blur_std, K):
    """From scratch: X = conj(H) Y / (|H|^2 + K), circular boundaries."""
    psf = gaussian_kernel(blur_std)
    kh, kw = psf.shape
    padded = np.zeros(y.shape)
    padded[:kh, :kw] = psf
    # move the kernel center to (0, 0) so the output is not shifted
    padded = np.roll(padded, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    H = np.fft.fft2(padded)
    X = np.conj(H) * np.fft.fft2(y) / (np.abs(H) ** 2 + K)
    return np.real(np.fft.ifft2(X)).astype(np.float32)

def methods_for(condition):
    blur_std, sigma = CONDITIONS[condition]
    if blur_std == 0:
        return ["gaussian", "bilateral", "nlm"]
    return ["gaussian", "wiener"]


@lru_cache(maxsize=None)
def load_params(path=PARAMS_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run src/tune.py first.")
    return json.loads(Path(path).read_text())


def run(method, y, condition, params=None):
    """Single entry point for run.py. Uses the tuned JSON unless params is given."""
    if params is None:
        params = load_params()[condition][method]
    blur_std, sigma = CONDITIONS[condition]
    if method == "gaussian":
        return gaussian(y, **params)
    if method == "bilateral":
        return bilateral(y, **params)
    if method == "nlm":
        return nlm(y, sigma=sigma / 255.0, **params)
    if method == "wiener":
        return wiener(y, blur_std, **params)
    raise ValueError(f"Unknown method: {method}")