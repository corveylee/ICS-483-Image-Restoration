"""Run every method on every condition and log one CSV row per result.

Run from the project root: python src/run.py
Finished rows are skipped, so an interrupted run resumes where it stopped.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

import classical
import learned
from degrade import CONDITIONS
from metrics import evaluate

FIELDS = ["image", "condition", "method", "psnr", "ssim", "lpips",
          "seconds", "device"]


def jobs_for(condition):
    """List of (method name, function, device) for one condition."""
    jobs = [("input", lambda y: y, "none")]
    for m in classical.methods_for(condition):
        jobs.append((m, lambda y, m=m: classical.run(m, y, condition), "cpu"))
    for m in learned.methods_for(condition):
        jobs.append((m, lambda y, m=m: learned.run(m, y, condition),
                     learned.DEVICE))
    return jobs


def timed(fn, y):
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn(y)
    if cuda:
        torch.cuda.synchronize()
    return out, time.perf_counter() - start


def finished_rows(path):
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {(r["image"], r["condition"], r["method"])
                for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/degraded/BSD68")
    p.add_argument("--results", default="results")
    p.add_argument("--limit", type=int, help="only the first N images")
    p.add_argument("--no-lpips", action="store_true")
    args = p.parse_args()

    data, results = Path(args.data), Path(args.results)
    files = sorted((data / "clean").glob("*.npy"))[:args.limit]
    if not files:
        raise SystemExit(f"No data in {data}. Run degrade.py first.")

    results.mkdir(parents=True, exist_ok=True)
    csv_path = results / "results.csv"
    done = finished_rows(csv_path)
    new_file = not csv_path.exists()

    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        for condition in CONDITIONS:
            for method, fn, device in jobs_for(condition):
                todo = [x for x in files
                        if (x.stem, condition, method) not in done]
                if not todo:
                    continue
                print(f"{condition} / {method}: {len(todo)} images")
                # warm-up: loads weights so it is not counted in the runtime
                fn(np.load(data / condition / todo[0].name))

                out_dir = results / "outputs" / condition / method
                out_dir.mkdir(parents=True, exist_ok=True)
                for path in todo:
                    clean = np.load(path)
                    y = np.load(data / condition / path.name)
                    out, seconds = timed(fn, y)
                    np.save(out_dir / path.name, out)
                    scores = evaluate(clean, out,
                                      use_lpips=not args.no_lpips,
                                      device=learned.DEVICE)
                    writer.writerow({
                        "image": path.stem, "condition": condition,
                        "method": method, "seconds": f"{seconds:.5f}",
                        "device": device,
                        **{k: f"{v:.5f}" for k, v in scores.items()},
                    })
                    f.flush()
    print(f"Done. Results are in {csv_path}")


if __name__ == "__main__":
    main()
