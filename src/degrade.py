"""Create fixed test inputs. Run from the project root: python src/degrade.py"""
import argparse
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

SIZE = 256
# name: (blur std in pixels, noise sigma on the 0-255 scale)
CONDITIONS = {
    "noise15": (0, 15),
    "noise25": (0, 25),
    "noise50": (0, 50),
    "blur1": (1, 2.55),
    "blur2": (2, 2.55),
    "blur3": (3, 2.55),
    "blur2_noise15": (2, 15),
    "blur2_noise25": (2, 25),
}


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read {path}")
    return img.astype(np.float32) / 255.0


def center_crop(img, size=SIZE):
    h, w = img.shape
    if h < size or w < size:
        raise ValueError(f"Image {w}x{h} is smaller than {size}x{size}")
    top, left = (h - size) // 2, (w - size) // 2
    return img[top:top + size, left:left + size]


def gaussian_kernel(std):
    """The 2D kernel that degrade() applies. Give this to the deblurring methods."""
    radius = int(4 * std + 0.5)
    x = np.arange(-radius, radius + 1)
    k = np.exp(-0.5 * (x / std) ** 2)
    k /= k.sum()
    return np.outer(k, k).astype(np.float32)


def degrade(img, blur_std, noise_sigma, seed):
    out = img.copy()
    if blur_std > 0:
        out = gaussian_filter(out, blur_std, mode="wrap", truncate=4.0)
    rng = np.random.default_rng(seed)
    out = out + rng.normal(0, noise_sigma / 255.0, out.shape)
    return out.astype(np.float32)  # deliberately not clipped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/clean/BSD68")
    p.add_argument("--output", default="data/degraded/BSD68")
    args = p.parse_args()

    paths = sorted(f for f in Path(args.input).iterdir()
                   if f.suffix.lower() in {".png", ".jpg", ".bmp", ".tif"})
    if not paths:
        raise SystemExit(f"No images found in {args.input}")

    out_root = Path(args.output)
    (out_root / "clean").mkdir(parents=True, exist_ok=True)
    for name in CONDITIONS:
        (out_root / name).mkdir(exist_ok=True)

    for path in paths:
        clean = center_crop(load_gray(path))
        np.save(out_root / "clean" / f"{path.stem}.npy", clean)
        for name, (blur_std, sigma) in CONDITIONS.items():
            seed = zlib.crc32(f"{path.stem}_{name}".encode())  # stable across runs
            np.save(out_root / name / f"{path.stem}.npy",
                    degrade(clean, blur_std, sigma, seed))
    print(f"Saved {len(paths)} images x {len(CONDITIONS)} conditions to {out_root}")


if __name__ == "__main__":
    main()