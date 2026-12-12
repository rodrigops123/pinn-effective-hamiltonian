"""Initial states of the atom-cavity system, as named in experiment configurations."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import qutip


@dataclass(frozen=True)
class InitialState:
    """An initial state: description, minimal field dimension and builder."""

    description: str
    min_field_dim: int
    build: Callable[..., qutip.Qobj]


def _atom(dims, level):
    if level not in ("g", "e"):
        raise ValueError(f"atom must be 'g' or 'e', got {level!r}")
    return qutip.basis(dims["atom"], "ge".index(level))


def _fock(dims, n=0, atom="e"):
    if not 0 <= n < dims["field"]:
        raise ValueError(
            f"photon number n = {n} needs a field dimension > {n}, got {dims['field']}"
        )
    return qutip.tensor(_atom(dims, atom), qutip.basis(dims["field"], n))


def _fock_superposition(dims):
    field = (
        qutip.basis(dims["field"], 0)
        + qutip.basis(dims["field"], 1)
        + qutip.basis(dims["field"], 2)
    )
    return qutip.tensor(qutip.basis(dims["atom"], 0), field)


def _coherent(dims, alpha=1.0, atom="g"):
    return qutip.tensor(_atom(dims, atom), qutip.coherent(dims["field"], alpha))


def _squeeze(dims, r=1.0):
    field = qutip.squeeze(dims["field"], r) * qutip.basis(dims["field"], 0)
    return qutip.tensor(qutip.basis(dims["atom"], 0), field)


INITIAL_STATES = {
    "fock": InitialState("|e> ⊗ |0>; options n, atom ('g' or 'e')", 1, _fock),
    "fock_superposition": InitialState(
        "|g> ⊗ (|0> + |1> + |2>)/√3", 3, _fock_superposition
    ),
    "coherent": InitialState(
        "|g> ⊗ |α>, truncated to the field dimension; options alpha, atom", 1, _coherent
    ),
    "squeeze": InitialState(
        "|g> ⊗ S(r)|0>, truncated to the field dimension", 1, _squeeze
    ),
}


def initial_state(name: str, dims: Mapping[str, int], **options) -> qutip.Qobj:
    """Build a normalized initial state; ``options`` are e.g. ``alpha`` or ``n``."""
    if name not in INITIAL_STATES:
        raise ValueError(
            f"unknown initial state {name!r}; choose from {sorted(INITIAL_STATES)}"
        )
    spec = INITIAL_STATES[name]
    if dims["atom"] < 2:
        raise ValueError(
            f"initial states need at least two atomic levels, got {dims['atom']}"
        )
    if dims["field"] < spec.min_field_dim:
        raise ValueError(
            f"initial state {name!r} needs a field dimension >= {spec.min_field_dim}, "
            f"got {dims['field']}"
        )
    state = spec.build(dims, **options).unit()
    if not np.isclose(state.norm(), 1.0):
        raise ValueError(f"initial state {name!r} could not be normalized")
    return state
