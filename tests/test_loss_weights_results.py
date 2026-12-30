"""The rules of ``docs/studies/loss_weights_protocol.md``, on made-up results."""

import importlib.util
from pathlib import Path

import pytest

from pinn_jc.experiments import load_experiment

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "loss_weights_results", ROOT / "scripts/loss_weights_results.py"
)
results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results)


def runs(g2, g1=1.0, loss=1e-3):
    g1 = [g1] * 10 if isinstance(g1, float) else g1
    return {"g1": g1, "g2": g2, "loss_data": [loss] * 10}


CONTROL = runs([0.0] * 10)


@pytest.mark.parametrize(
    ("rabi", "control", "expected"),
    [
        (runs([1.0] * 8 + [0.0] * 2), CONTROL, "pass"),
        (runs([1.0] * 7 + [0.0] * 3), CONTROL, "fail"),
        (runs([0.94] * 10), CONTROL, "fail"),
        (runs([1.0] * 10, loss=1.49e-3), CONTROL, "pass"),
        (runs([1.0] * 10, loss=1.51e-3), CONTROL, "fail"),
        (runs([1.0] * 10, g1=0.9), CONTROL, "fail"),  # g2 alone is not enough
        (runs([1.0] * 10), runs([0.0] * 9 + [0.2]), "pass"),
        (runs([1.0] * 10), runs([0.0] * 8 + [0.2] * 2), "control fails"),
        (runs([1.0] * 10), runs([0.0] * 10, g1=0.9), "control fails"),
        (runs([0.0] * 10), runs([0.2] * 10), "control fails"),
    ],
)
def test_verdict(rabi, control, expected):
    assert results.verdict(rabi, control) == expected


@pytest.mark.parametrize(("passes", "index"), [(0, 0), (1, 1), (2, 1), (3, 2), (4, 2)])
def test_conclusion(passes, index):
    others = ["fail", "control fails", "fail", "fail"]
    verdicts = ["pass"] * passes + others[passes:]
    assert (
        results.conclusion(verdicts, ("none", "some", "most"))
        == ("none", "some", "most")[index]
    )


@pytest.mark.parametrize(
    ("passes", "full", "expected"),
    [
        ((1, 2, 1), (40, 20, 40), "ode01"),  # passes come first
        ((2, 2, 1), (30, 31, 40), "ode01"),  # then seeds with the full model
        ((2, 2, 2), (30, 30, 30), "ode03"),  # then the smaller change
        ((0, 1, 1), (0, 30, 30), "ode01"),
        ((0, 0, 0), (39, 0, 0), None),
    ],
)
def test_arm_to_confirm(passes, full, expected):
    arms = list(results.ARMS)
    verdicts = {
        a: ["pass"] * n + ["fail"] * (4 - n) for a, n in zip(arms, passes, strict=True)
    }
    counts = {a: [n] for a, n in zip(arms, full, strict=True)}
    assert results.arm_to_confirm(verdicts, counts) == expected


def study_keys():
    main = [
        (40, arm, s, d, w)
        for arm in results.ARMS
        for s, w in results.MAIN
        for d in ("rabi", "jc")
    ]
    return main + [
        (10, "ode01", s, d, w) for s, w in results.REFERENCE for d in ("rabi", "jc")
    ]


def test_reads_exactly_the_configs_of_the_study():
    names = {
        results.experiment(*k) + start for k in study_keys() for start in results.STARTS
    }
    assert names == {p.stem for p in (ROOT / "configs/loss_weights").rglob("*.yaml")}


def test_config_check_accepts_the_study_and_rejects_a_wrong_name():
    paths = {p.stem: p for p in (ROOT / "configs/loss_weights").rglob("*.yaml")}
    for key in study_keys():
        name = results.experiment(*key)
        experiment = load_experiment(paths[name])
        config = with_seed(experiment.config, 110)
        results.check_config(name, config, *key, 110)
        scale, arm, state, data, omega = key
        other = "jc" if data == "rabi" else "rabi"
        with pytest.raises(SystemExit):
            results.check_config(name, config, scale, arm, state, other, omega, 110)


def with_seed(config, seed):
    data = config.to_dict()
    data["training"]["seed"] = seed
    return type(config).from_dict(data)
