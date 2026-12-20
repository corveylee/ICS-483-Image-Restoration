import argparse
import csv
import zlib
from pathlib import Path

import deepinv as dinv
import numpy as np
import torch

from degrade import CONDITIONS, gaussian_kernel
from metrics import evaluate
from run import FIELDS, finished_rows, timed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STEPS = 100

def load_model():
    model = dinv.models.DiffUNet(large_model=True, pretrained="download")
    return model.eval().to(DEVICE)

@torch.no_grad()
def run(y, condition, steps=STEPS):
    """(H, W) float32 image in, (H, W) float32 image out."""
    blur_std, noise = CONDITIONS[condition]
    sigma = noise / 255.0
    x = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    x = x[None, None].repeat(1, 3, 1, 1).to(DEVICE)

    if blur_std == 0:
        physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma))
    else:
        kernel = torch.from_numpy(gaussian_kernel(blur_std))[None, None]
        physics = dinv.physics.BlurFFT(
            img_size=(3, *y.shape), filter=kernel.to(DEVICE), device=DEVICE)

    sampler = dinv.sampling.DiffPIR(
        model=load_model(), data_fidelity=dinv.optim.data_fidelity.L2(),
        sigma=sigma, max_steps=steps, device=DEVICE)
    out = sampler(x, physics)
    return out[0].mean(0).clamp(0, 1).cpu().numpy().astype(np.float32)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/degraded/BSD68")
    p.add_argument("--results", default="results")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--steps", type=int, default=STEPS)
    args = p.parse_args()

    data, results = Path(args.data), Path(args.results)
    files = sorted((data / "clean").glob("*.npy"))[:args.limit]
    if not files:
        raise SystemExit(f"No data in {data}. Run degrade.py first.")
    results.mkdir(parents=True, exist_ok=True)
    method = f"diffpir{args.steps}"
    csv_path = results / "diffusion.csv"
    done = finished_rows(csv_path)
    new_file = not csv_path.exists()
    load_model()  # keep the download and load out of the timings

    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for condition in CONDITIONS:
            out_dir = results / "outputs" / condition / method
            out_dir.mkdir(parents=True, exist_ok=True)
            todo = [x for x in files if (x.stem, condition, method) not in done]
            if todo:  # warm-up
                run(np.load(data / condition / todo[0].name), condition, args.steps)
            for path in todo:
                torch.manual_seed(zlib.crc32(f"{path.stem}_{condition}".encode()))
                y = np.load(data / condition / path.name)
                out, seconds = timed(lambda v: run(v, condition, args.steps), y)
                np.save(out_dir / path.name, out)
                scores = evaluate(np.load(path), out, device=DEVICE)
                writer.writerow({
                    "image": path.stem, "condition": condition,
                    "method": method, "seconds": f"{seconds:.5f}",
                    "device": DEVICE,
                    **{k: f"{v:.5f}" for k, v in scores.items()},
                })
                f.flush()
                print(condition, path.stem, f"{scores['psnr']:.2f} dB")

if __name__ == "__main__":
    main()