"""Stacked networks and batched training against the single-run reference."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from pinn_jc.evaluation import evaluate_run
from pinn_jc.experiments import load_experiment, run_experiment
from pinn_jc.io.runs import load_run
from pinn_jc.models import ComplexStateNet, InitialConditionStateNet
from pinn_jc.models.stacked import StackedStateNet, supports
from pinn_jc.physics import Hamiltonian
from pinn_jc.training.batched import batch_unsupported_reason, train_batch
from pinn_jc.training.config import ModelConfig
from pinn_jc.training.losses import state_and_time_derivative
from pinn_jc.training.trainer import build_models, train

CONFIGS = Path(__file__).parents[1] / "configs"
HISTORY = ("total_loss", "loss_ic", "loss_norm", "loss_data", "loss_ode", "couplings")


def _states(activation="sine", seeds=(1, 2, 3), dim=6):
    states = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = ModelConfig(hidden_units=(16, 16), activation=activation, input_scale=3)
        states.append(build_models(dim, 2, "abs", model)[0])
    return states


@pytest.mark.parametrize("activation", ["sine", "tanh"])
def test_stacked_network_matches_each_network_and_its_jvp(activation):
    states = _states(activation)
    time = torch.linspace(0, 1, 40)[:, None]

    psi, dpsi = StackedStateNet(states)(time)

    assert psi.shape == dpsi.shape == (3, 40, 6)
    for k, state in enumerate(states):
        reference, derivative = state_and_time_derivative(state, time)
        torch.testing.assert_close(psi[k], reference, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(dpsi[k], derivative, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("activation", ["sine", "tanh"])
def test_stacked_gradients_match_the_networks(activation):
    states = _states(activation)
    network = StackedStateNet(states)
    time = torch.linspace(0, 1, 40)[:, None]

    psi, dpsi = network(time)
    ((psi.abs() ** 2).sum() + dpsi.abs().sum()).backward()
    reference = 0
    for state in states:
        p, d = state_and_time_derivative(state, time)
        reference = reference + (p.abs() ** 2).sum() + d.abs().sum()
    reference.backward()

    n = len(states)
    for k, state in enumerate(states):
        layers = [*state.imag.hidden_layers, state.imag.output_layer]
        for layer, weight, bias in zip(
            layers, network.weights, network.biases, strict=True
        ):
            torch.testing.assert_close(
                weight.grad[n + k], layer.weight.grad.T, atol=1e-4, rtol=1e-4
            )
            torch.testing.assert_close(
                bias.grad[n + k, 0], layer.bias.grad, atol=1e-4, rtol=1e-4
            )


def test_copy_to_writes_the_weights_back():
    states = _states()
    network = StackedStateNet(states)
    with torch.no_grad():
        for weight in network.weights:
            weight.mul_(2)
    targets = _states(seeds=(7, 8, 9))
    time = torch.linspace(0, 1, 10)[:, None]

    network.copy_to(targets)

    for k, target in enumerate(targets):
        torch.testing.assert_close(target(time), network(time)[0][k])


def test_only_plain_state_networks_are_stacked():
    state = _states(seeds=(1,))[0]
    dropout = build_models(6, 2, "abs", ModelConfig(dropout=0.1))[0]
    hard = InitialConditionStateNet(state, torch.zeros(6))

    assert supports(state)
    assert not supports(dropout)
    assert not supports(hard)
    assert not supports(ComplexStateNet(nn.Linear(1, 6), nn.Linear(1, 6)))


def test_hamiltonian_action_on_a_batch_matches_each_trajectory():
    hamiltonian = Hamiltonian("rabi2_ip", {"atom": 2, "field": 4})
    params = {"wc": 2.0, "wa": 2.0, "g1": 1.0, "g2": 1.0}
    time = torch.linspace(0, 1, 9)[:, None]
    action = hamiltonian.action(params, time)
    torch.manual_seed(0)
    psi = torch.randn(3, 7, 8, dtype=torch.complex64)  # a leading window of 7 times
    couplings = torch.rand(3, 2)

    batched = action(psi, couplings)

    for k in range(3):
        torch.testing.assert_close(batched[k], action(psi[k], couplings[k]))
    with pytest.raises(ValueError, match="shape"):
        action(psi, couplings[:2])


def _configs(name, seeds=(3, 4), epochs=12, **training):
    experiment = load_experiment(CONFIGS / name)
    config = experiment.config
    data = replace(config.data, n_time_steps=80, n_data_points=80)
    return [
        replace(
            config,
            data=data,
            training=replace(
                config.training,
                seed=seed,
                epochs=epochs,
                progress_bar=False,
                **training,
            ),
        )
        for seed in seeds
    ]


@pytest.mark.parametrize(
    ("name", "training"),
    [
        ("final/final_rabi_w5_init005.yaml", {}),
        ("final/final_jc_w10.yaml", {"window_start": 0.2, "window_epochs": 8}),
        ("atom_coherent.yaml", {"loss_weights": {"ode": 5.0}}),
    ],
)
def test_batched_training_matches_train_run_by_run(name, training):
    configs = _configs(name, **training)

    batched = train_batch(configs)

    for config, result in zip(configs, batched, strict=True):
        reference = train(config)
        assert result.config == config
        for key in HISTORY:
            np.testing.assert_allclose(
                getattr(result.history, key),
                getattr(reference.history, key),
                rtol=2e-4,
                atol=1e-7,
                err_msg=key,
            )
        time = torch.linspace(0, 1, 5)[:, None]
        torch.testing.assert_close(
            result.state(time), reference.state(time), atol=1e-4, rtol=1e-3
        )
        torch.testing.assert_close(
            result.couplings(), reference.couplings(), atol=1e-5, rtol=1e-4
        )


def test_a_batch_of_one_is_the_same_run_as_in_a_larger_batch():
    configs = _configs("final/final_rabi_w5.yaml", seeds=(3, 4, 5))

    alone = train_batch(configs[1:2])[0]
    together = train_batch(configs)[1]

    np.testing.assert_array_equal(alone.history.total_loss, together.history.total_loss)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda c: replace(c, model=replace(c.model, dropout=0.1)), "dropout"),
        (
            lambda c: replace(c, data=replace(c.data, validation_fraction=0.2)),
            "validation",
        ),
        (
            lambda c: replace(c, physics=replace(c.physics, learn_couplings=False)),
            "not learned",
        ),
    ],
)
def test_unsupported_configs_are_reported(change, reason):
    configs = [change(c) for c in _configs("final/final_rabi_w5.yaml")]

    assert reason in batch_unsupported_reason(configs)
    with pytest.raises(ValueError, match="cannot train"):
        train_batch(configs)


def test_batches_need_configs_that_differ_only_in_the_seed():
    a, b = _configs("final/final_rabi_w5.yaml")
    longer = replace(b, training=replace(b.training, epochs=13))

    assert (
        batch_unsupported_reason([a, longer]) == "configs differ in more than the seed"
    )
    assert batch_unsupported_reason([a, a]) == "seeds repeat"
    assert batch_unsupported_reason([a, b]) is None


def test_run_experiment_batches_the_seeds_and_reloads_them(tmp_path):
    experiment = load_experiment(CONFIGS / "final" / "final_rabi_w5.yaml")
    data = replace(experiment.config.data, n_time_steps=60, n_data_points=60)
    experiment = replace(experiment, config=replace(experiment.config, data=data))
    experiment = experiment.with_overrides(epochs=5, seeds=[1, 2, 3])

    out = run_experiment(experiment, tmp_path, allow_dirty=True, progress_bar=False)

    meta = json.loads((out / "meta.json").read_text())
    assert meta["batched"] is True
    for seed in (1, 2, 3):
        metrics = json.loads((out / f"seed_{seed}" / "metrics.json").read_text())
        assert metrics["batch_size"] == 3
        run = load_run(out / f"seed_{seed}")
        assert len(run.history["total_loss"]) == 5
        evaluation = evaluate_run(run)
        assert 0 < float(np.mean(evaluation.fidelity)) <= 1

    unbatched = run_experiment(
        experiment, tmp_path / "b", allow_dirty=True, progress_bar=False, batched=False
    )
    assert json.loads((unbatched / "meta.json").read_text())["batched"] is False
    np.testing.assert_allclose(
        load_run(out / "seed_2").history["total_loss"],
        load_run(unbatched / "seed_2").history["total_loss"],
        rtol=1e-4,
    )


def test_workers_split_the_seeds_into_batches(tmp_path):
    experiment = load_experiment(CONFIGS / "final" / "final_rabi_w5.yaml")
    data = replace(experiment.config.data, n_time_steps=60, n_data_points=60)
    experiment = replace(experiment, config=replace(experiment.config, data=data))
    experiment = experiment.with_overrides(epochs=3, seeds=[1, 2, 3])

    out = run_experiment(
        experiment, tmp_path, allow_dirty=True, progress_bar=False, workers=2
    )

    sizes = [
        json.loads((out / f"seed_{s}" / "metrics.json").read_text())["batch_size"]
        for s in (1, 2)
    ]
    assert sizes == [2, 2]
    assert "batch_size" not in json.loads((out / "seed_3" / "metrics.json").read_text())
    log = (out / "train.log").read_text()
    assert log.index("seeds [1, 2]") < log.index("seeds [3]")
