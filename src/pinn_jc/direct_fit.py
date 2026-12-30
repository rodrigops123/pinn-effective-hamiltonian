"""Direct least-squares fit of the couplings: the classical baseline of the PINN.

The state is not learned: for every trial (g1, g2) the Schrödinger equation is solved
exactly and the predicted ⟨a†a⟩, ⟨σ+σ-⟩ are compared with the data. With Gaussian noise
of equal variance this is the maximum-likelihood estimate. The fit sees what the PINN
sees (data, initial state, ansatz, non-negative couplings) and can start from the same
couplings (``seed_start``), so the two compare run by run.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import least_squares

from pinn_jc.data.simulate import simulate
from pinn_jc.physics.hamiltonians import Hamiltonian, get_picture
from pinn_jc.physics.operators import observables
from pinn_jc.physics.states import initial_state
from pinn_jc.reproducibility import set_seed
from pinn_jc.training.config import ExperimentConfig, PhysicsConfig
from pinn_jc.training.trainer import build_models, noisy_expectations

# Δχ² that bounds a 95% confidence interval of one parameter.
CHI2_95 = 3.841


class ExactModel:
    """⟨a†a⟩ and ⟨σ+σ-⟩ against time for any (g1, g2), by exact diagonalisation.

    ``rabi2_ip`` is solved in the lab frame (``rabi2``), where it does not depend on
    time; the populations are the same in both frames.
    """

    def __init__(self, physics: PhysicsConfig, times: np.ndarray):
        if physics.picture not in ("rabi2", "rabi2_ip"):
            raise ValueError(f"needs the Rabi model, got picture {physics.picture!r}")
        if physics.truncation != "field":
            raise ValueError("only the 'field' truncation is supported")
        self.times = np.asarray(times, dtype=float)
        hamiltonian = Hamiltonian("rabi2", physics.dims)

        def matrix(g1, g2):
            params = {**physics.params, "g1": g1, "g2": g2}
            return hamiltonian.to_qobj(params).full()

        self._free = matrix(0.0, 0.0)
        self._terms = (matrix(1.0, 0.0) - self._free, matrix(0.0, 1.0) - self._free)
        self._psi0 = (
            initial_state(
                physics.init_state, physics.dims, **physics.init_state_options
            )
            .full()
            .ravel()
        )
        measured = [op.full() for op in observables(physics.dims)]
        if any(np.abs(m - np.diag(np.diag(m))).max() > 0 for m in measured):
            raise ValueError("the observables must be diagonal")
        self._observables = np.array([np.diag(m).real for m in measured])

    def __call__(self, g1: float, g2: float) -> np.ndarray:
        """Return the expectation values, shape (T, n_observables)."""
        energies, vectors = np.linalg.eigh(
            self._free + g1 * self._terms[0] + g2 * self._terms[1]
        )
        coefficients = vectors.conj().T @ self._psi0
        phases = np.exp(-1j * np.outer(self.times, energies))
        psi = (phases * coefficients) @ vectors.T  # (T, D), row vectors
        return (np.abs(psi) ** 2) @ self._observables.T


@dataclass(frozen=True)
class Fit:
    """A least-squares fit: the couplings, their start and the misfit."""

    g1: float
    g2: float
    start: tuple[float, float]
    chi2: float  # sum of squared residuals (not divided by the noise variance)
    mae: float  # mean absolute residual: the PINN's data loss
    evaluations: int  # solutions of the Schrödinger equation


def training_data(config: ExperimentConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (times, noiseless expectation values (T, 2)) of a PINN experiment."""
    physics, data = config.physics, config.data
    if data.n_data_points < data.n_time_steps or data.validation_fraction:
        raise ValueError("needs data on every point of the time grid")
    expectations = simulate(
        physics.params,
        data.tfinal,
        data.n_time_steps,
        physics.init_state,
        physics.picture,
        physics.dims,
        init_state_options=physics.init_state_options,
        truncation=physics.truncation,
    ).expectations
    times = np.linspace(0, data.tfinal, data.n_time_steps)
    return times, expectations.numpy()


def add_noise(expectations: np.ndarray, std: float, seed: int) -> np.ndarray:
    """Add the noise draw the PINN's training data have for this seed."""
    return noisy_expectations(torch.from_numpy(expectations), std, seed).numpy()


def seed_start(config: ExperimentConfig, seed: int) -> tuple[float, float]:
    """Return the (g1, g2) from which the PINN of this seed starts training."""
    physics = config.physics
    set_seed(seed)
    _, couplings = build_models(
        physics.hilbert_dim,
        physics.n_couplings,
        physics.positivity,
        config.model,
        *physics.coupling_overrides(),
        physics.coupling_draw,
    )
    names = get_picture(physics.picture).couplings
    values = dict(zip(names, couplings().tolist(), strict=True))
    return values["g1"], values["g2"]


def fit(model: ExactModel, data: np.ndarray, start: Sequence[float]) -> Fit:
    """Fit (g1, g2) ≥ 0 to ``data``, shape (T, 2), from one start.

    A trust-region least-squares method with finite-difference derivatives.
    """
    evaluations = 0

    def residuals(g):
        nonlocal evaluations
        evaluations += 1
        return (model(*g) - data).ravel()

    result = least_squares(
        residuals, start, bounds=(0, np.inf), xtol=1e-10, ftol=1e-12, gtol=1e-14
    )
    return Fit(
        g1=float(result.x[0]),
        g2=float(result.x[1]),
        start=(float(start[0]), float(start[1])),
        chi2=float(2 * result.cost),
        mae=float(np.abs(result.fun).mean()),
        evaluations=evaluations,
    )


def fit_g1(
    model: ExactModel, data: np.ndarray, g2: float, start: float = 1.0
) -> tuple[float, float]:
    """Fit g1 with g2 held fixed; return (g1, sum of squared residuals)."""
    result = least_squares(
        lambda g: (model(g[0], g2) - data).ravel(), [start], bounds=(0, np.inf)
    )
    return float(result.x[0]), float(2 * result.cost)


def g2_interval(
    model: ExactModel,
    data: np.ndarray,
    best: Fit,
    std: float,
    grid: Sequence[float],
) -> tuple[float, float]:
    """95% profile-likelihood interval of g2, on ``grid``, for noise of known ``std``.

    g1 is refitted at every g2. An end at the edge of the grid means that the data do
    not bound g2 there. The interval is the hull of the accepted grid points and the
    best fit.
    """
    accepted = [best.g2]
    for g2 in grid:
        _, chi2 = fit_g1(model, data, g2, best.g1)
        if (chi2 - best.chi2) / std**2 < CHI2_95:
            accepted.append(float(g2))
    return min(accepted), max(accepted)
