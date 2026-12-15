"""Train several seeds of one experiment together, as one batched model.

``train_batch`` gives every config what ``train`` gives it: the same simulated data,
the same initialisation for the same seed, the same losses and the same Adam updates.
The runs share the simulation, time grid, Hamiltonian and window, and their networks
are stacked into a ``StackedStateNet``, so one pass per epoch trains them all. Each
run's loss terms are computed separately and summed only for the backward pass;
since the runs share no parameter and Adam acts on every element on its own, the
updates are those of separate trainings. Only rounding differs from ``train``
(summation order), and training amplifies rounding: individual runs drift apart
from ``train``'s after a few hundred epochs, as runs on different machines do.

With a ``Checkpoint`` the training saves its state as it goes and resumes from it
when called again (see ``pinn_jc.training.checkpoint``).
"""

import logging
import time
from contextlib import nullcontext
from dataclasses import replace

import torch
import torch.nn.functional as F
from tqdm import tqdm

from pinn_jc.data.simulate import simulate
from pinn_jc.models.stacked import StackedStateNet, supports
from pinn_jc.physics import Hamiltonian
from pinn_jc.reproducibility import set_seed
from pinn_jc.training import checkpoint as ckpt
from pinn_jc.training.config import ExperimentConfig
from pinn_jc.training.history import TrainingHistory, TrainingResult
from pinn_jc.training.losses import diagonal_observables
from pinn_jc.training.trainer import (
    _lr_scheduler,
    _window_size,
    build_models,
    data_indices,
    noisy_expectations,
)

logger = logging.getLogger(__name__)

LOSS_TERMS = ("loss_ic", "loss_norm", "loss_data", "loss_ode")


def batch_unsupported_reason(configs: list[ExperimentConfig]) -> str | None:
    """Why ``configs`` cannot be trained by ``train_batch``, or None if they can.

    They must differ in nothing but ``training.seed`` (set for each), learn their
    couplings, hold out no validation window, use sine or tanh networks without
    dropout or hard initial condition, and measure diagonal observables.
    """
    if not configs:
        return "no configs"
    if any(c.training.seed is None for c in configs):
        return "every config needs a seed"
    seeds = [c.training.seed for c in configs]
    if len(set(seeds)) != len(seeds):
        return "seeds repeat"
    reference = replace(configs[0], training=replace(configs[0].training, seed=None))
    for config in configs[1:]:
        if replace(config, training=replace(config.training, seed=None)) != reference:
            return "configs differ in more than the seed"
    config = configs[0]
    if config.physics.n_couplings == 0 or not config.physics.learn_couplings:
        return "couplings are not learned"
    if config.data.n_train != config.data.n_time_steps:
        return "a validation window is held out"
    model = config.model
    if model.dropout or model.hard_initial_condition:
        return "dropout and hard initial condition are not batched"
    if model.activation not in ("sine", "tanh"):
        return f"activation {model.activation!r} is not batched"
    return None


def train_batch(
    configs: list[ExperimentConfig], checkpoint: ckpt.Checkpoint | None = None
) -> list[TrainingResult]:
    """Train ``configs``, which differ only in their seed, as one batched model.

    Parameters
    ----------
    configs : list of ExperimentConfig
        See ``batch_unsupported_reason`` for the requirements.
    checkpoint : Checkpoint, optional
        Save the training state there every ``checkpoint.every_seconds``, at the
        last epoch and on a stop request; resume from it if it exists.

    Returns
    -------
    list of TrainingResult
        One per config, in order, as ``train`` returns them: the state is a
        ``ComplexStateNet`` and the history holds the unweighted loss terms.

    Raises
    ------
    ValueError
        If the configs cannot be batched.
    CheckpointMismatchError
        If the checkpoint belongs to other configs or another ``checkpoint.tag``.
    TrainingStopped
        After saving the checkpoint, when a stop was requested
        (``pinn_jc.training.checkpoint.request_stop``).
    """
    started = time.monotonic()
    reason = batch_unsupported_reason(configs)
    if reason is not None:
        raise ValueError(f"cannot train these configs as a batch: {reason}")
    config = configs[0]
    physics, data_config, training = config.physics, config.data, config.training

    # Same seed, same construction as `train`: the same initial networks.
    states, couplings = [], []
    for run in configs:
        set_seed(run.training.seed)
        state, run_couplings = build_models(
            physics.hilbert_dim,
            physics.n_couplings,
            physics.positivity,
            config.model,
            *physics.coupling_overrides(),
            physics.coupling_draw,
        )
        if not supports(state):
            raise ValueError("cannot train these configs as a batch: network type")
        states.append(state)
        couplings.append(run_couplings)
    network = StackedStateNet(states)
    raw = torch.nn.Parameter(torch.stack([c.raw.detach() for c in couplings]))
    fixed_mask, fixed_values = couplings[0].fixed_mask, couplings[0].fixed_values
    positivity = couplings[0].positivity

    def coupling_values():
        learned = F.softplus(raw) if positivity == "softplus" else raw.abs()
        return torch.where(fixed_mask, fixed_values, learned)  # (K, n)

    optimizer = torch.optim.Adam(
        [*network.parameters(), raw],
        lr=training.learning_rate,
        amsgrad=training.amsgrad,
    )
    scheduler = _lr_scheduler(optimizer, training)

    data = simulate(
        params=physics.params,
        tfinal=data_config.tfinal,
        n_time_steps=data_config.n_time_steps,
        init_state=physics.init_state,
        picture=physics.picture,
        dims=physics.dims,
        init_state_options=physics.init_state_options,
        truncation=physics.truncation,
    )
    n_train = data_config.n_train
    time_train = data.time
    sim_state0 = data.states[0]
    sim_expect = noisy_expectations(
        data.expectations, data_config.noise_std, data_config.noise_seed
    )
    indices = data_indices(n_train, data_config.n_data_points, data_config.data_seed)
    time_scale, network_time = 1.0, time_train
    if data_config.scale_time:
        tmax = time_train.max().detach()
        time_scale = float(tmax.item())
        network_time = time_train.detach() / tmax

    hamiltonian = Hamiltonian(
        physics.picture, physics.dims, truncation=physics.truncation
    )
    apply_hamiltonian = hamiltonian.action(physics.params, time_train)
    observables = diagonal_observables(data.observables)
    if observables.dim() != 2:
        raise ValueError("cannot train these configs as a batch: non-diagonal data")

    weights = training.loss_weights
    term_weights = torch.tensor([weights.ic, weights.norm, weights.data, weights.ode])
    n_runs, epochs = len(configs), training.epochs
    loss_log = torch.empty(epochs, len(LOSS_TERMS), n_runs)
    coupling_log = torch.empty(epochs, n_runs, physics.n_couplings)

    first_epoch, previous_seconds = 0, 0.0
    if checkpoint is not None:
        key = ckpt.fingerprint(configs, checkpoint.tag)
        saved = checkpoint.load()
        if saved is not None:
            if saved.get("format") != ckpt.FORMAT or saved["fingerprint"] != key:
                raise ckpt.CheckpointMismatchError(
                    f"{checkpoint.path} belongs to other configs or another code "
                    f"version (tag {saved.get('tag')!r}, now {checkpoint.tag!r})"
                )
            first_epoch, previous_seconds = saved["epoch"], saved["elapsed_seconds"]
            network.load_state_dict(saved["network"])
            with torch.no_grad():
                raw.copy_(saved["raw"])
            optimizer.load_state_dict(saved["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(saved["scheduler"])
            loss_log[:first_epoch] = saved["loss_log"]
            coupling_log[:first_epoch] = saved["coupling_log"]
            ckpt.set_rng_states(saved["rng"])
            logger.info(
                "seeds %s: resumed at epoch %d/%d from %s",
                [c.training.seed for c in configs],
                first_epoch,
                epochs,
                checkpoint.path,
            )
        last_save = time.monotonic()

        def save(epoch_done):
            checkpoint.save(
                {
                    "format": ckpt.FORMAT,
                    "fingerprint": key,
                    "tag": checkpoint.tag,
                    "epoch": epoch_done,
                    "elapsed_seconds": previous_seconds + time.monotonic() - started,
                    "network": network.state_dict(),
                    "raw": raw.detach().clone(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": None if scheduler is None else scheduler.state_dict(),
                    "loss_log": loss_log[:epoch_done].clone(),
                    "coupling_log": coupling_log[:epoch_done].clone(),
                    "rng": ckpt.rng_states(),
                }
            )

    with ckpt.active() if checkpoint is not None else nullcontext():
        for epoch in tqdm(
            range(first_epoch, epochs),
            initial=first_epoch,
            total=epochs,
            disable=not training.progress_bar,
        ):
            optimizer.zero_grad()
            n_active = _window_size(epoch, n_train, training)
            window_indices = indices
            if n_active < n_train and indices is not None:
                window_indices = indices[indices < n_active]

            psi, dpsi = network(network_time[:n_active])  # (K, n, D)
            values = coupling_values()

            loss_ic = (psi[:, 0] - sim_state0).abs().mean(dim=-1)
            probabilities = psi.real**2 + psi.imag**2
            loss_norm = (probabilities.sum(dim=-1) - 1).abs().mean(dim=-1)
            if window_indices is not None and len(window_indices) == 0:
                loss_data = psi.real.sum(dim=(1, 2)) * 0.0
            else:
                measured, expected = probabilities, sim_expect[:n_active]
                if window_indices is not None:
                    measured, expected = (
                        measured[:, window_indices],
                        expected[window_indices],
                    )
                loss_data = (measured @ observables.T - expected).abs().mean(dim=(1, 2))
            residual = dpsi + 1j * time_scale * apply_hamiltonian(psi, values)
            per_component = residual.abs().mean(dim=1)  # (K, D)
            if training.ode_reduction == "mean":
                loss_ode = per_component.mean(dim=-1)
            else:
                loss_ode = per_component.sum(dim=-1)

            terms = torch.stack([loss_ic, loss_norm, loss_data, loss_ode])  # (4, K)
            (term_weights[:, None] * terms).sum().backward()
            if epoch < training.freeze_couplings_epochs:
                raw.grad = None  # Adam skips parameters without a gradient
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            loss_log[epoch] = terms.detach()
            coupling_log[epoch] = values.detach()
            if (epoch + 1) % training.log_every == 0 or epoch + 1 == epochs:
                _log_epoch(epoch, epochs, configs, loss_log[epoch], coupling_log[epoch])
            if checkpoint is not None:
                stop = ckpt.stop_requested()
                due = time.monotonic() - last_save >= checkpoint.every_seconds
                if stop or due or epoch + 1 == epochs:
                    save(epoch + 1)
                    last_save = time.monotonic()
                if stop and epoch + 1 < epochs:
                    raise ckpt.TrainingStopped(
                        f"stopped at epoch {epoch + 1}/{epochs}, saved {checkpoint.path}"
                    )

    elapsed = previous_seconds + time.monotonic() - started
    network.copy_to(states)
    results = []
    totals = (term_weights[None, :, None] * loss_log).sum(dim=1)  # (epochs, K)
    for k, run in enumerate(configs):
        with torch.no_grad():
            couplings[k].raw.copy_(raw[k])
        history = TrainingHistory(
            total_loss=totals[:, k].tolist(),
            loss_ic=loss_log[:, 0, k].tolist(),
            loss_norm=loss_log[:, 1, k].tolist(),
            loss_data=loss_log[:, 2, k].tolist(),
            loss_ode=loss_log[:, 3, k].tolist(),
            couplings=coupling_log[:, k].tolist(),
        )
        results.append(TrainingResult(run, states[k], couplings[k], history, elapsed))
    return results


def _log_epoch(epoch, epochs, configs, terms, couplings):
    for k, run in enumerate(configs):
        ic, norm, data, ode = terms[:, k].tolist()
        logger.info(
            "seed %d, epoch %d/%d: ic %.3e, norm %.3e, data %.3e, ode %.3e, "
            "couplings %s",
            run.training.seed,
            epoch + 1,
            epochs,
            ic,
            norm,
            data,
            ode,
            [round(float(g), 6) for g in couplings[k]],
        )
