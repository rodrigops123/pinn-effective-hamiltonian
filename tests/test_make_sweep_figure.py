import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "make_sweep_figure", ROOT / "scripts" / "make_sweep_figure.py"
)
make_sweep_figure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_sweep_figure)

NAMES = [
    "final_noise_rabi_w10",
    "final_noise_rabi_w10_init005",
    "final_noise_jc_w10",
    "final_noise_jc_w10_init005",
    "final_noise_rabi_w10_nseed1",
    "final_noise_rabi_w10_init005_nseed1",
    "final_noise_jc_w15_nseed1",  # JC, no partner: one start
    "final_noise_rabi_w15_nseed1",  # Rabi, no partner: skipped
    "final_rabi_w10",
    "final_rabi_w10_init005",
    "states_e0_rabi_w10",
    "states_e0_rabi_w10_init005",
    "states_e0_rabi_w10_ode5",
    "states_e0_rabi_w10_init005_ode5",
]


@pytest.fixture
def runs(tmp_path):
    for name in NAMES:
        (tmp_path / name).mkdir()
    return tmp_path


def _names(groups):
    return [
        (data, *(path.name for path in candidates.values()))
        for data, candidates in groups
    ]


def test_pairs_each_experiment_with_its_second_start(runs):
    assert _names(make_sweep_figure.sweep_experiments(runs, "final_noise")) == [
        ("jc", "final_noise_jc_w10", "final_noise_jc_w10_init005"),
        ("rabi", "final_noise_rabi_w10", "final_noise_rabi_w10_init005"),
    ]


def test_suffix_selects_a_variant(runs):
    pairs = make_sweep_figure.sweep_experiments(runs, "final_noise", "_nseed1")

    assert _names(pairs) == [
        ("jc", "final_noise_jc_w15_nseed1"),
        ("rabi", "final_noise_rabi_w10_nseed1", "final_noise_rabi_w10_init005_nseed1"),
    ]


def test_no_pair_is_an_error(runs):
    with pytest.raises(SystemExit, match="_nseed3"):
        make_sweep_figure.sweep_experiments(runs, "final_noise", "_nseed3")


def test_groups_the_ode_weight_candidates(runs):
    groups = make_sweep_figure.sweep_experiments(runs, "states_e0")

    assert list(groups[0][1]) == [label for label, _ in make_sweep_figure.CANDIDATES]
    assert _names(groups) == [
        (
            "rabi",
            "states_e0_rabi_w10",
            "states_e0_rabi_w10_init005",
            "states_e0_rabi_w10_ode5",
            "states_e0_rabi_w10_init005_ode5",
        )
    ]


def test_latest_output_ignores_unfinished_runs(tmp_path):
    for name, files in [
        ("20260101T000000Z_abcdef1", ("meta.json", "summary.json")),
        ("20260102T000000Z_abcdef1", ("experiment.yaml",)),
    ]:
        (tmp_path / name).mkdir()
        for file in files:
            (tmp_path / name / file).write_text("{}")

    assert make_sweep_figure.latest_output(tmp_path).name == "20260101T000000Z_abcdef1"
