from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pinn_jc import direct_fit
from pinn_jc.experiments import load_experiment, run_experiment

CONFIGS = Path(__file__).parents[1] / "configs"


def config(name):
    return load_experiment(CONFIGS / f"{name}.yaml").config


@pytest.mark.parametrize(
    "name",
    [
        "final/final_rabi_w100",
        "final/final_jc_w5",
        "initial_states/states_ea1_rabi_w10",
        "initial_states/states_g2_rabi_w1",
    ],
)
def test_exact_model_matches_the_training_data(name):
    experiment = config(name)
    times, data = direct_fit.training_data(experiment)
    params = experiment.physics.params
    model = direct_fit.ExactModel(experiment.physics, times)
    np.testing.assert_allclose(model(params["g1"], params["g2"]), data, atol=1e-6)


def test_populations_are_even_in_g2_for_fock_states_only():
    times = np.linspace(0, 6, 50)
    fock = direct_fit.ExactModel(config("final/final_rabi_w5").physics, times)
    np.testing.assert_allclose(fock(1.0, 0.3), fock(1.0, -0.3), atol=1e-12)
    physics = config("initial_states/states_ga1_rabi_w5").physics
    coherent = direct_fit.ExactModel(physics, times)
    assert np.abs(coherent(1.0, 0.3) - coherent(1.0, -0.3)).max() > 1e-3


@pytest.mark.parametrize("start", [(0.8, 1.2), (1.2, 0.05)])
def test_fit_recovers_the_couplings_from_noiseless_data(start):
    experiment = config("final/final_rabi_w10")
    times, data = direct_fit.training_data(experiment)
    model = direct_fit.ExactModel(experiment.physics, times)
    fit = direct_fit.fit(model, data, start)
    assert (fit.g1, fit.g2) == pytest.approx((1, 1), abs=1e-4)
    assert fit.mae < 1e-6


def test_interval_covers_the_truth_and_excludes_jc():
    experiment = config("final_noise/final_noise_rabi_w5")
    times, data = direct_fit.training_data(experiment)
    noisy = direct_fit.add_noise(data, 0.01, 0)
    model = direct_fit.ExactModel(experiment.physics, times)
    fit = direct_fit.fit(model, noisy, (0.9, 0.9))
    low, high = direct_fit.g2_interval(
        model, noisy, fit, 0.01, np.linspace(0, 1.5, 151)
    )
    assert 0.5 < low < 1 < high < 1.5


@pytest.mark.parametrize("name", ["final_rabi_w5", "final_rabi_w5_init005"])
def test_seed_start_is_the_start_of_the_pinn(name, tmp_path):
    experiment = load_experiment(CONFIGS / "final" / f"{name}.yaml")
    data = replace(experiment.config.data, n_time_steps=20, n_data_points=20)
    experiment = replace(experiment, config=replace(experiment.config, data=data))
    out = run_experiment(
        experiment.with_overrides(epochs=1, seeds=[103]),
        tmp_path,
        allow_dirty=True,
        progress_bar=False,
    )
    with np.load(out / "seed_103" / "history.npz") as history:
        trained = history["couplings"][0]
    start = direct_fit.seed_start(experiment.config, 103)
    # one Adam step moves a coupling by at most the learning rate
    np.testing.assert_allclose(start, trained, atol=1.1e-3)
