"""Results of the input-scale runs: the tables of ``docs/studies/input_scale.md``.

Reads the runs of ``configs/input_scale/`` (input scales 20 and 40), their counterparts
at 10 in ``configs/initial_states/`` and the longer runs of ``configs/input_scale_long/``
from ``saved_artifacts/runs``; keeps, per seed, the candidate with the lowest total loss;
applies the criteria fixed in ``docs/studies/input_scale_protocol.md``; prints one line
per setting and writes every number to ``saved_artifacts/figures/input_scale_runs.json``.

It refuses runs from a dirty tree, several finished outputs of one config, missing seeds,
non-finite results and an input scale that does not match the name.

Usage:
    uv run python scripts/input_scale_results.py --workers 8
"""

import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pinn_jc.data.simulate import simulate  # noqa: E402
from pinn_jc.io.runs import load_run  # noqa: E402
from pinn_jc.sweep import LOSSES, seed_run, select_starts  # noqa: E402

RUNS = Path("saved_artifacts/runs")
OUT = Path("saved_artifacts/figures/input_scale_runs.json")
SEEDS = list(range(110, 120))
CANDIDATES = ("", "_init005", "_ode5", "_init005_ode5")
SCALES = (10, 20, 40)
SETTINGS = (
    *(("scale", s, w) for s in ("ga05", "ga1") for w in (15, 20)),
    *(("scale", "e0", w) for w in (10, 15)),
    *(("long", s, 20) for s in ("ga05", "ga1")),
)


def experiment(group, scale, state, data, omega):
    """Return the name of a setting's first candidate config."""
    prefix = "states" if group == "scale" and scale == 10 else f"{group}{scale}"
    return f"{prefix}_{state}_{data}_w{omega}"


def output_dir(name):
    """Return the one finished output of an experiment, from a clean tree."""
    outputs = [p.parent for p in (RUNS / name).glob("*/summary.json")]
    if len(outputs) != 1:
        raise SystemExit(f"{name}: {len(outputs)} finished outputs, expected 1")
    git = json.loads((outputs[0] / "meta.json").read_text())["git"]
    if git["dirty"]:
        raise SystemExit(f"{outputs[0]} comes from a dirty tree")
    return outputs[0], git["commit"]


def exact(config, g2):
    """Simulate a config's system with another g2."""
    physics, data = config.physics, config.data
    return simulate(
        {**physics.params, "g2": g2},
        data.tfinal,
        data.n_time_steps,
        physics.init_state,
        physics.picture,
        physics.dims,
        init_state_options=physics.init_state_options,
        truncation=physics.truncation,
    )


def cell(key):
    """Read one setting: the selected run of every seed, and g2 of all candidates."""
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    group, scale, state, data, omega = key
    name = experiment(*key)
    starts, commits = {}, set()
    for candidate in CANDIDATES:
        output, commit = output_dir(name + candidate)
        commits.add(commit)
        starts[candidate] = [seed_run(output / f"seed_{s}", candidate) for s in SEEDS]
        for run in starts[candidate]:
            if run.config.model.input_scale != scale:
                raise SystemExit(f"{output}: wrong input scale")
            if not np.isfinite([*run.couplings, run.total]).all():
                raise SystemExit(f"{output}: non-finite result")
    selected = select_starts(starts)
    config = selected[SEEDS[0]].config
    truth = exact(config, config.physics.params["g2"])
    delta = np.abs(
        exact(config, 1.0).expectations.numpy()
        - exact(config, 0.0).expectations.numpy()
    ).mean()
    seeds = {}
    for seed, run in selected.items():
        saved = load_run(output_dir(name + run.start)[0] / f"seed_{seed}")
        with torch.no_grad():
            psi = saved.models["state"](truth.time)
        overlap = (psi.conj() * truth.states).sum(1).abs() ** 2
        g2 = np.array([float(g[1]) for g in saved.history["couplings"]])
        seeds[seed] = {
            "candidate": run.start,
            "couplings": run.couplings,
            "total": run.total,
            **{k: float(np.mean(saved.history[k][-1000:])) for k in LOSSES},
            "fidelity": float((overlap / (psi.abs() ** 2).sum(1)).mean()),
            # g2 gained over the last tenth of the training
            "drift": float(g2[-1] - g2[int(0.9 * len(g2)) - 1]),
        }
    return key, {
        "epochs": config.training.epochs,
        "commits": sorted(commits),
        "delta": float(delta),
        "seeds": seeds,
        "candidates": {
            c or "base": {r.seed: [r.couplings[1], r.total] for r in runs}
            for c, runs in starts.items()
        },
    }


def values(entry, name):
    """Return one quantity of the ten selected runs."""
    if name in ("g1", "g2"):
        index = int(name[1]) - 1
        return np.array([s["couplings"][index] for s in entry["seeds"].values()])
    return np.array([s[name] for s in entry["seeds"].values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    keys = [
        (group, scale, state, data, omega)
        for group, state, omega in SETTINGS
        for scale in SCALES
        for data in ("rabi", "jc")
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        cells = dict(pool.map(cell, keys))

    print(
        "| state, ω | epochs | s | full | JC | g2 (range) | loss_data | / control | / Δ "
        "| loss_ode | fidelity | g2 near 1 / w = 5 | control g2 max | control passes "
        "| verdict |"
    )
    print("|---|" + "---|" * 14)
    for group, state, omega in SETTINGS:
        for scale in SCALES:
            rabi = cells[group, scale, state, "rabi", omega]
            jc = cells[group, scale, state, "jc", omega]
            g2, control = values(rabi, "g2"), values(jc, "g2")
            loss, floor = (np.median(values(c, "loss_data")) for c in (rabi, jc))
            full, held = int((abs(g2 - 1) < 0.05).sum()), int((control < 0.05).sum())
            passes = full >= 8 and loss <= 1.5 * floor
            rabi["verdict"] = (
                "fail" if not passes else "pass" if held >= 9 else "control fails"
            )
            chosen = values(rabi, "candidate")
            near = sum("init005" not in c for c in chosen)
            heavy = sum("ode5" in c for c in chosen)
            print(
                f"| {state}, {omega} | {rabi['epochs'] // 1000}k | {scale} | {full} "
                f"| {int((g2 < 0.05).sum())} | {g2.min():.3f}–{g2.max():.3f} "
                f"| {loss:.1e} | {loss / floor:.2f} | {loss / rabi['delta']:.2f} "
                f"| {np.median(values(rabi, 'loss_ode')):.1e} "
                f"| {np.median(values(rabi, 'fidelity')):.4f} | {near} / {heavy} "
                f"| {control.max():.3f} | {held}/10 | {rabi['verdict']} |"
            )
    everything = [c for c in cells.values()]
    g1 = np.concatenate([values(c, "g1") for c in everything])
    print(f"\ng1 of the selected runs: {g1.min():.4f}–{g1.max():.4f}")
    OUT.write_text(
        json.dumps(
            {
                f"{group}{scale}_{state}_{data}_w{omega}": entry
                for (group, scale, state, data, omega), entry in cells.items()
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
