"""PSNR, SSIM and LPIPS for 2D grayscale float images in [0, 1].
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


@lru_cache(maxsize=None)
def _lpips_model(device):
    import lpips
    return lpips.LPIPS(net="alex").to(device).eval()


def lpips_distance(clean, restored, device="cpu"):
    import torch

    def prep(x):
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        return (t[None, None].repeat(1, 3, 1, 1) * 2 - 1).to(device)

    with torch.no_grad():
        return _lpips_model(device)(prep(clean), prep(restored)).item()


def evaluate(clean, restored, use_lpips=True, device="cpu"):
    if clean.shape != restored.shape:
        raise ValueError(f"Shape mismatch: {clean.shape} vs {restored.shape}")
    restored = np.clip(restored, 0, 1).astype(np.float32)
    scores = {
        "psnr": peak_signal_noise_ratio(clean, restored, data_range=1.0),
        "ssim": structural_similarity(
            clean, restored, data_range=1.0, gaussian_weights=True,
            sigma=1.5, use_sample_covariance=False),
    }
    if use_lpips:
        scores["lpips"] = lpips_distance(clean, restored, device)
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/degraded/BSD68")
    p.add_argument("--condition", default="noise25")
    args = p.parse_args()

    root = Path(args.data)
    results = [evaluate(np.load(f), np.load(root / args.condition / f.name))
               for f in sorted((root / "clean").glob("*.npy"))]
    if not results:
        raise SystemExit("No data found. Run degrade.py first.")
    for key in results[0]:
        print(f"{key}: {np.mean([r[key] for r in results]):.4f}")


if __name__ == "__main__":
    main()