"""Supervised test of the input scale (docs/studies/input_scale_protocol.md).

The PINN's network is fitted to exact trajectories, without physics or couplings, for
several values of ``model.input_scale`` (diagnostic B of ``g2_bias_diagnostics.py``). It
shows whether the network can represent the counter-rotating dynamics where the
initial-state sweep returned g2 = 0 from Rabi data. The JC trajectories test the
opposite risk, that a large scale spoils the fit of slow dynamics.

    uv run python scripts/input_scale_fit.py --workers 10
"""

import argparse
import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import torch

from g2_bias_diagnostics import supervised_fit
from pinn_jc.experiments import load_experiment

CONFIGS = Path("configs/initial_states")
SETTINGS = (
    ("e0", 10),
    ("e0", 15),
    ("ga05", 15),
    ("ga05", 20),
    ("ga1", 15),
    ("ga1", 20),
)


def fit(job):
    """Fit one network; the job is (state, omega, data model, input scale, seed, epochs)."""
    state, omega, data, scale, seed, epochs = job
    torch.set_num_threads(1)
    config = load_experiment(CONFIGS / f"states_{state}_{data}_w{omega}.yaml").config
    model = dataclasses.replace(config.model, input_scale=scale)
    config = dataclasses.replace(config, model=model)
    result = supervised_fit(config, seed, epochs, learning_rate=1e-3)
    keys = ("state", "omega", "data", "input_scale", "seed", "epochs")
    return dict(zip(keys, job, strict=True)) | result


def main():
    """Fit every setting, scale and seed, and write one record per fit."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scales", type=float, nargs="+", default=[3, 10, 20, 40, 80])
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", default="saved_artifacts/figures/input_scale_fit.json")
    args = parser.parse_args()

    jobs = [
        (state, omega, data, scale, seed, args.epochs)
        for (state, omega), data, scale, seed in product(
            SETTINGS, ("rabi", "jc"), args.scales, args.seeds
        )
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(fit, jobs))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"{len(results)} fits written to {out}")


if __name__ == "__main__":
    main()
