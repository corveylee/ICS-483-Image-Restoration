import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from classical import PARAMS_PATH, methods_for, run
from degrade import CONDITIONS
from metrics import evaluate

GRIDS = {
    "gaussian": {"std": [0.3, 0.5, 0.7, 0.9, 1.2, 1.6, 2.0]},
    "bilateral": {"sigma_color": [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.9, 1.2],
                  "sigma_space": [0.5, 1, 2, 3]},
    "nlm": {"h": [0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2]},
    "wiener": {"K": [float(k) for k in np.logspace(-4, 0, 25)]},
}


def tune(root, out_path):
    """Pick the parameters with the best mean PSNR for each condition."""
    root = Path(root)
    files = sorted((root / "clean").glob("*.npy"))
    if not files:
        raise SystemExit(f"No data in {root}. Run degrade.py on BSD68 first.")
    clean = [np.load(f) for f in files]
    best = {}
    for condition in CONDITIONS:
        noisy = [np.load(root / condition / f.name) for f in files]
        best[condition] = {}
        for method in methods_for(condition):
            grid = GRIDS[method]
            scored = []
            for values in itertools.product(*grid.values()):
                params = dict(zip(grid.keys(), values))
                psnr = np.mean([
                    evaluate(c, run(method, y, condition, params),
                             use_lpips=False)["psnr"]
                    for c, y in zip(clean, noisy)])
                scored.append((psnr, params))
            psnr, params = max(scored, key=lambda s: s[0])
            best[condition][method] = params
            edge = [k for k, v in params.items() if v in (grid[k][0], grid[k][-1])]
            note = f"  (at grid edge: {', '.join(edge)})" if edge else ""
            print(f"{condition:15s} {method:16s} {psnr:6.2f} dB  {params}{note}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(best, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/degraded/BSD68")
    p.add_argument("--output", default=PARAMS_PATH)
    args = p.parse_args()
    tune(args.data, args.output)
