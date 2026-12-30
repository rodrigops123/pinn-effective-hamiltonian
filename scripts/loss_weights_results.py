"""Results of the loss-weight study, judged by its frozen protocol.

Reads the runs of ``configs/loss_weights/`` and their baselines (the w = 1 candidates of
``configs/initial_states/``, ``configs/input_scale/`` and ``configs/input_scale_long/``);
keeps, per seed, the start with the lowest unweighted total loss; applies the criteria of
``docs/studies/loss_weights_protocol.md``; prints one line per setting, the conclusion of
every arm and the arm to confirm; writes every number to a JSON file. Written and tested
on the baselines before any run of the study had finished.

It refuses runs from a dirty tree, several finished outputs of one config, several commits
within the study, missing seeds, non-finite results and settings that do not match the name.

Usage:
    uv run python scripts/loss_weights_results.py
    uv run python scripts/loss_weights_results.py --baseline-only
    uv run python scripts/loss_weights_results.py --confirm ode03 --settings ga1_w20 --runs DIR
"""

import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pinn_jc.data.simulate import simulate  # noqa: E402
from pinn_jc.io.runs import load_run  # noqa: E402
from pinn_jc.sweep import LOSSES  # noqa: E402

SEEDS = tuple(range(110, 120))
CONFIRM_SEEDS = tuple(range(120, 130))
STARTS = ("", "_init005")
EPOCHS = 150_000
BASE = "base"
# Arm -> (ODE weight, learning-rate schedule), from the smallest change to the largest.
ARMS = {"ode03": (0.3, "constant"), "ode01": (0.1, "constant"), "cos": (1.0, "cosine")}
INITIAL_STATES = {
    "ga05": ("coherent", {"alpha": 0.5, "atom": "g"}),
    "ga1": ("coherent", {"alpha": 1.0, "atom": "g"}),
    "e0": ("fock", {"n": 0, "atom": "e"}),
}
MAIN = (("ga05", 20), ("ga1", 20), ("e0", 15), ("e0", 10))
REFERENCE = (("ga05", 15), ("ga1", 15), ("ga05", 20), ("ga1", 20))
MAIN_CONCLUSIONS = ("not a remedy", "partial remedy", "candidate remedy")
REFERENCE_CONCLUSIONS = (
    "a smaller weight alone is not enough at s = 10",
    "the weight is a further cause, next to spectral bias",
    "the false JC models at s = 10 come from the loss weights",
)


# --- the frozen rules -----------------------------------------------------------------


def full_model(g1, g2):
    """Return which seeds find the full model."""
    return (np.abs(np.asarray(g2) - 1) < 0.05) & (np.abs(np.asarray(g1) - 1) < 0.05)


def control_holds(g1, g2):
    """Return which seeds of a JC control behave."""
    return (np.asarray(g2) < 0.05) & (np.abs(np.asarray(g1) - 1) < 0.05)


def verdict(rabi, control):
    """Judge one setting from its selected runs: "pass", "fail" or "control fails".

    Both arguments map "g1", "g2" and "loss_data" to the values of the ten seeds.
    """
    if control_holds(control["g1"], control["g2"]).sum() < 9:
        return "control fails"
    fits = np.median(rabi["loss_data"]) <= 1.5 * np.median(control["loss_data"])
    enough = full_model(rabi["g1"], rabi["g2"]).sum() >= 8
    return "pass" if fits and enough else "fail"


def conclusion(verdicts, conclusions):
    """Return the protocol's conclusion for the verdicts of an arm's four settings."""
    passes = sum(v == "pass" for v in verdicts)
    return conclusions[0 if passes == 0 else 1 if passes <= 2 else 2]


def arm_to_confirm(verdicts, full):
    """Return the arm for the confirmation runs, or None if no setting passes.

    ``verdicts`` and ``full`` map each arm to the verdicts and to the seeds with the full
    model of its settings. Most passes; then most such seeds; then the smaller change.
    """
    passes = {arm: sum(v == "pass" for v in verdicts[arm]) for arm in ARMS}
    best = max(ARMS, key=lambda arm: (passes[arm], sum(full[arm])))  # first of a tie
    return best if passes[best] else None


# --- reading the runs -----------------------------------------------------------------


def experiment(scale, arm, state, data, omega):
    """Return the name of a setting's config with g2 started near 1."""
    if arm != BASE:
        return f"s{scale}_{arm}_{state}_{data}_w{omega}"
    if omega == 20:
        prefix = f"long{scale}"
    else:
        prefix = "scale40" if scale == 40 else "states"
    return f"{prefix}_{state}_{data}_w{omega}"


def output_dir(runs, name):
    """Return the one finished output of an experiment, from a clean tree, and its commit."""
    outputs = [p.parent for p in (runs / name).glob("*/summary.json")]
    if len(outputs) != 1:
        raise SystemExit(f"{name}: {len(outputs)} finished outputs, expected 1")
    git = json.loads((outputs[0] / "meta.json").read_text())["git"]
    if git["dirty"]:
        raise SystemExit(f"{outputs[0]} comes from a dirty tree")
    return outputs[0], git["commit"]


def check_config(name, config, scale, arm, state, data, omega, seed):
    """Refuse a run whose settings are not those of its name."""
    weight, schedule = ARMS.get(arm, (1.0, "constant"))
    physics, training = config.physics, config.training
    found = {
        "seed": (training.seed, seed),
        "epochs": (training.epochs, EPOCHS),
        "input scale": (config.model.input_scale, scale),
        "ODE weight": (training.loss_weights.ode, weight),
        "schedule": (training.lr_schedule, schedule),
        "ω": (physics.params["wc"], omega),
        "g2 of the data": (physics.params["g2"], 1 if data == "rabi" else 0),
        "noise": (config.data.noise_std, 0),
        "initial state": (
            (physics.init_state, physics.init_state_options),
            INITIAL_STATES[state],
        ),
    }
    wrong = {key: pair for key, pair in found.items() if pair[0] != pair[1]}
    if wrong:
        raise SystemExit(f"{name}, seed {seed}: (found, expected) {wrong}")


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


def read_start(runs, key, start, seeds):
    """Return the outcome of every seed of one config, and the config's commit."""
    name = experiment(*key) + start
    output, commit = output_dir(runs, name)
    outcomes = {}
    for seed in seeds:
        run = load_run(output / f"seed_{seed}")
        check_config(name, run.config, *key, seed)
        losses = {k: float(np.mean(run.history[k][-1000:])) for k in LOSSES}
        g2 = np.asarray(run.history["couplings"])[:, 1]
        weight = run.config.training.loss_weights.ode
        g1_end, g2_end = (float(g) for g in run.history["couplings"][-1])
        outcomes[seed] = {
            "start": start,
            "dir": str(output / f"seed_{seed}"),
            "g1": g1_end,
            "g2": g2_end,
            **losses,
            "total": sum(losses.values()),
            "trained": sum(losses.values()) + (weight - 1) * losses["loss_ode"],
            # g2 gained over the last tenth of the training
            "drift": float(g2[-1] - g2[int(0.9 * len(g2)) - 1]),
        }
        numbers = [v for v in outcomes[seed].values() if isinstance(v, float)]
        if not np.isfinite(numbers).all():
            raise SystemExit(f"{name}, seed {seed}: non-finite result")
    return outcomes, commit


def cell(key, runs, seeds):
    """Read one setting: the selected run of every seed, and both starts."""
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    starts, commits = {}, set()
    for start in STARTS:
        starts[start], commit = read_start(runs, key, start, seeds)
        commits.add(commit)
    selected, differs = {}, 0
    for seed in seeds:
        pair = [starts[start][seed] for start in STARTS]
        selected[seed] = dict(min(pair, key=lambda run: run["total"]))
        differs += (
            min(pair, key=lambda run: run["trained"])["start"]
            != selected[seed]["start"]
        )
    config = load_run(selected[seeds[0]]["dir"]).config
    truth = exact(config, config.physics.params["g2"])
    for run in selected.values():
        with torch.no_grad():
            psi = load_run(run["dir"]).models["state"](truth.time)
        overlap = (psi.conj() * truth.states).sum(1).abs() ** 2
        run["fidelity"] = float((overlap / (psi.abs() ** 2).sum(1)).mean())
    delta = exact(config, 1.0).expectations - exact(config, 0.0).expectations
    return key, {
        "commits": sorted(commits),
        "delta": float(delta.abs().mean()),
        "seeds": selected,
        "trained_loss_selects_differently": differs,
        "starts": {start or "near 1": starts[start] for start in STARTS},
    }


def values(entry, name):
    """Return one quantity of the selected runs."""
    return np.array([run[name] for run in entry["seeds"].values()])


def quantities(entry):
    """Return what ``verdict`` needs."""
    return {name: values(entry, name) for name in ("g1", "g2", "loss_data")}


HEADER = (
    "| s | arm | state, ω | full | g2 > 0.5 | JC | g2 (range) | g1 (range) | loss_data "
    "| / control | / Δ | loss_ode | fidelity | near 1 | drift of g2 | other selection "
    "| control holds | control g2 max | verdict |"
)


def line(scale, arm, state, omega, rabi, control):
    """Return the table line of one setting."""
    r, c = quantities(rabi), quantities(control)
    loss, floor = np.median(r["loss_data"]), np.median(c["loss_data"])
    near = sum(start == "" for start in values(rabi, "start"))
    return (
        f"| {scale} | {arm} | {state}, {omega} | {full_model(r['g1'], r['g2']).sum()} "
        f"| {(r['g2'] > 0.5).sum()} | {(r['g2'] < 0.05).sum()} "
        f"| {r['g2'].min():.3f}–{r['g2'].max():.3f} | {r['g1'].min():.3f}–{r['g1'].max():.3f} "
        f"| {loss:.1e} | {loss / floor:.2f} | {loss / rabi['delta']:.2f} "
        f"| {np.median(values(rabi, 'loss_ode')):.1e} "
        f"| {np.median(values(rabi, 'fidelity')):.4f} | {near} "
        f"| {np.median(values(rabi, 'drift')):+.3f} "
        f"| {rabi['trained_loss_selects_differently']} "
        f"| {control_holds(c['g1'], c['g2']).sum()}/10 | {c['g2'].max():.3f} "
        f"| {rabi['verdict']} |"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("saved_artifacts/runs"))
    parser.add_argument("--out", type=Path, default=Path("saved_artifacts/figures"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="only the w = 1 runs of older studies",
    )
    parser.add_argument(
        "--confirm", choices=list(ARMS), help="judge the confirmation runs of this arm"
    )
    parser.add_argument(
        "--settings",
        nargs="+",
        default=[],
        help="settings to confirm, e.g. ga1_w20 e0_w10",
    )
    args = parser.parse_args()

    names = {f"{state}_w{omega}": (state, omega) for state, omega in MAIN}
    if bool(args.confirm) != bool(args.settings) or set(args.settings) - set(names):
        parser.error(f"--confirm needs --settings from {list(names)}, and vice versa")
    if args.confirm:
        seeds, out = CONFIRM_SEEDS, args.out / "loss_weights_confirm.json"
        settings = [(40, args.confirm, *names[name]) for name in args.settings]
    else:
        seeds, out = SEEDS, args.out / "loss_weights_results.json"
        settings = [(40, BASE, *s) for s in MAIN] + [(10, BASE, *s) for s in REFERENCE]
        if args.baseline_only:
            out = args.out / "loss_weights_baseline.json"
        else:
            settings += [(40, arm, *s) for arm in ARMS for s in MAIN]
            settings += [(10, "ode01", *s) for s in REFERENCE]

    keys = [
        (scale, arm, state, data, omega)
        for scale, arm, state, omega in settings
        for data in ("rabi", "jc")
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        cells = dict(pool.map(partial(cell, runs=args.runs, seeds=seeds), keys))
    commits = {c for key, e in cells.items() if key[1] != BASE for c in e["commits"]}
    if len(commits) > 1:
        raise SystemExit(f"the runs of the study come from several commits: {commits}")

    print(HEADER)
    print("|---" * HEADER.count(" | ") + "|---|")
    verdicts, full = {}, {}
    for scale, arm, state, omega in settings:
        rabi = cells[scale, arm, state, "rabi", omega]
        control = cells[scale, arm, state, "jc", omega]
        rabi["verdict"] = verdict(quantities(rabi), quantities(control))
        verdicts.setdefault((scale, arm), []).append(rabi["verdict"])
        found = int(full_model(values(rabi, "g1"), values(rabi, "g2")).sum())
        full.setdefault((scale, arm), []).append(found)
        print(line(scale, arm, state, omega, rabi, control))

    summary = {}
    if args.confirm:
        confirmed = [
            name
            for name, v in zip(args.settings, verdicts[40, args.confirm], strict=True)
            if v == "pass"
        ]
        summary = {"arm": args.confirm, "confirmed": confirmed}
    elif not args.baseline_only:
        for arm in ARMS:
            summary[f"s = 40, {arm}"] = conclusion(verdicts[40, arm], MAIN_CONCLUSIONS)
        summary["s = 10, ode01"] = conclusion(
            verdicts[10, "ode01"], REFERENCE_CONCLUSIONS
        )
        summary["arm to confirm on new seeds"] = arm_to_confirm(
            {arm: verdicts[40, arm] for arm in ARMS},
            {arm: full[40, arm] for arm in ARMS},
        )
    print()
    for key, value in summary.items():
        print(f"{key}: {value}")

    args.out.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "summary": summary,
                "settings": {
                    f"s{scale}_{arm}_{state}_{data}_w{omega}": entry
                    for (scale, arm, state, data, omega), entry in cells.items()
                },
            },
            indent=1,
        )
    )
    print(out)


if __name__ == "__main__":
    main()
