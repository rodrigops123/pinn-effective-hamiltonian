"""Direct least-squares fit of (g1, g2) to the data of the PINN sweeps.

For every experiment of the final sweep, its noisy version and the initial-state sweep,
fits (g1, g2) by solving the Schrödinger equation (``pinn_jc.direct_fit``), from the
starting couplings of every seed: g2 near 1 and g2 = 0.05, as in the PINN's protocol.
Per seed the start with the lower misfit is kept. For noisy data it adds the 95%
interval of g2 and the likelihood ratio against g2 = 0, and with ``--draws`` repeats
the |e,0⟩ fits over many noise draws.

Writes ``direct_fit.json``. Refuses a dirty tree unless ``--allow-dirty``.

Usage:
    uv run python scripts/direct_fit.py
    uv run python scripts/direct_fit.py --groups final_noise --draws 0
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pinn_jc import direct_fit  # noqa: E402
from pinn_jc.experiments import load_experiment  # noqa: E402
from pinn_jc.io.runs import environment_info, git_info  # noqa: E402

CONFIGS = Path("configs")
GROUPS = ("final", "final_noise", "initial_states")
G2_MAX = 3.0  # upper end of the search for the 95% interval
SECOND_START = 0.05


def experiments(group):
    """Return the first candidate of every experiment (g2 near 1, ODE weight 1)."""
    pattern = re.compile(r".*_(rabi|jc)_w\d+(_nseed\d+)?\.yaml")
    return [p for p in sorted((CONFIGS / group).iterdir()) if pattern.fullmatch(p.name)]


def fit_starts(model, data, starts):
    """Fit from every start; return the best fit and all of them."""
    fits = [direct_fit.fit(model, data, start) for start in starts]
    return min(fits, key=lambda fit: fit.chi2), fits


def seed_starts(config, seed):
    """Return the PINN's two starts of a seed: from its draw, and with g2 = 0.05."""
    g1, g2 = direct_fit.seed_start(config, seed)
    return (g1, g2), (g1, SECOND_START)


def interval_grid(best):
    """Return g2 values from 0 to G2_MAX, spaced geometrically away from ``best``."""
    steps = np.geomspace(1e-5, G2_MAX, 120)
    grid = np.concatenate([[0.0, G2_MAX], best - steps, best + steps])
    return np.sort(grid[(grid >= 0) & (grid <= G2_MAX)])


def run_experiment(path):
    """Fit one experiment from the starts of each of its seeds."""
    torch.set_num_threads(1)
    experiment = load_experiment(path)
    config = experiment.config
    std = config.data.noise_std
    times, clean = direct_fit.training_data(config)
    data = direct_fit.add_noise(clean, std, config.data.noise_seed)
    model = direct_fit.ExactModel(config.physics, times)
    seeds = {}
    began = time.perf_counter()
    for seed in experiment.seeds:
        best, fits = fit_starts(model, data, seed_starts(config, seed))
        seeds[seed] = {
            "couplings": (best.g1, best.g2),
            "mae": best.mae,
            "chi2": best.chi2,
            "starts": [
                {
                    "start": f.start,
                    "couplings": (f.g1, f.g2),
                    "chi2": f.chi2,
                    "evaluations": f.evaluations,
                }
                for f in fits
            ],
        }
    seconds = (time.perf_counter() - began) / (2 * len(seeds))
    params = config.physics.params
    result = {
        "omega": params["wc"],
        "true": (params["g1"], params["g2"]),
        "noise_std": std,
        "noise_seed": config.data.noise_seed,
        "seconds_per_fit": seconds,
        "mae_truth": float(np.abs(model(params["g1"], params["g2"]) - data).mean()),
        "seeds": seeds,
    }
    if std > 0:
        best, _ = fit_starts(model, data, [s["couplings"] for s in seeds.values()])
        _, chi2_jc = direct_fit.fit_g1(model, data, 0.0)
        result["g2_interval"] = direct_fit.g2_interval(
            model, data, best, std, interval_grid(best.g2)
        )
        result["chi2_ratio_jc"] = (chi2_jc - best.chi2) / std**2
    return Path(path).stem, result


def run_draws(path, draws):
    """Fit one noisy experiment over many noise draws, from its first seed's starts."""
    torch.set_num_threads(1)
    experiment = load_experiment(path)
    config = experiment.config
    std = config.data.noise_std
    times, clean = direct_fit.training_data(config)
    model = direct_fit.ExactModel(config.physics, times)
    starts = seed_starts(config, experiment.seeds[0])
    rows = []
    for draw in range(draws):
        data = direct_fit.add_noise(clean, std, draw)
        best, _ = fit_starts(model, data, starts)
        _, chi2_jc = direct_fit.fit_g1(model, data, 0.0)
        rows.append((best.g1, best.g2, (chi2_jc - best.chi2) / std**2))
    g1, g2, ratio = np.array(rows).T
    return Path(path).stem, {
        "g1": g1.tolist(),
        "g2": g2.tolist(),
        "chi2_ratio_jc": ratio.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument(
        "--draws", type=int, default=200, help="noise draws per setting"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("saved_artifacts/figures"))
    args = parser.parse_args()

    git = git_info()
    if git["dirty"] and not args.allow_dirty:
        raise SystemExit("uncommitted changes to tracked files; commit them first")
    paths = [path for group in args.groups for path in experiments(group)]
    noisy = [p for p in experiments("final_noise") if "_nseed" not in p.name]
    if "final_noise" not in args.groups or args.draws == 0:
        noisy = []
    with ProcessPoolExecutor(args.workers) as pool:
        fits = dict(pool.map(run_experiment, paths))
        draws = dict(pool.map(partial(run_draws, draws=args.draws), noisy))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "direct_fit.json"
    out.write_text(
        json.dumps(
            {
                "git": git,
                "environment": environment_info(),
                "fits": fits,
                "draws": draws,
            },
            indent=1,
        )
    )
    for name, result in fits.items():
        g2 = [seed["couplings"][1] for seed in result["seeds"].values()]
        extra = ""
        if "g2_interval" in result:
            low, high = result["g2_interval"]
            extra = f"  95% {low:.4f}-{high:.4f}  Δχ²(JC) {result['chi2_ratio_jc']:.1f}"
        print(f"{name}: g2 {min(g2):.4f}-{max(g2):.4f}{extra}")
    for name, result in draws.items():
        g2 = np.array(result["g2"])
        found = np.mean(np.array(result["chi2_ratio_jc"]) > direct_fit.CHI2_95)
        print(
            f"{name}, {len(g2)} draws: g2 {g2.mean():.3f} ± {g2.std():.3f}, "
            f"JC excluded in {found:.1%}"
        )
    print(out)


if __name__ == "__main__":
    main()
