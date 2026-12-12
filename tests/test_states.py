import numpy as np
import pytest

from pinn_jc.physics import INITIAL_STATES, initial_state


@pytest.mark.parametrize("name", sorted(INITIAL_STATES))
def test_initial_states_are_normalized_kets_of_the_right_size(name):
    dims = {"atom": 2, "field": 5}
    state = initial_state(name, dims)

    assert state.isket
    assert state.shape == (10, 1)
    assert np.isclose(state.norm(), 1.0)


def test_fock_state_is_excited_atom_and_empty_cavity():
    field = 4
    amplitudes = initial_state("fock", {"atom": 2, "field": field}).full().ravel()

    expected = np.zeros(2 * field)
    expected[field] = 1.0  # |e,0> comes right after the |g,n> block
    np.testing.assert_allclose(amplitudes, expected)


def test_fock_superposition_spreads_over_three_photon_numbers():
    amplitudes = (
        initial_state("fock_superposition", {"atom": 2, "field": 4}).full().ravel()
    )

    np.testing.assert_allclose(np.abs(amplitudes[:3]) ** 2, [1 / 3] * 3)
    np.testing.assert_allclose(amplitudes[3:], 0)


def test_state_options_are_forwarded():
    vacuum = (
        initial_state("coherent", {"atom": 2, "field": 3}, alpha=0.0).full().ravel()
    )

    np.testing.assert_allclose(vacuum, [1, 0, 0, 0, 0, 0])


def test_unknown_state_is_rejected():
    with pytest.raises(ValueError, match="unknown initial state 'thermal'"):
        initial_state("thermal", {"atom": 2, "field": 3})


def test_too_small_field_is_rejected():
    with pytest.raises(ValueError, match="needs a field dimension >= 3, got 2"):
        initial_state("fock_superposition", {"atom": 2, "field": 2})


def test_single_level_atom_is_rejected():
    with pytest.raises(ValueError, match="at least two atomic levels"):
        initial_state("fock", {"atom": 1, "field": 3})


def test_fock_options_choose_photon_number_and_atom():
    dims = {"atom": 2, "field": 4}

    for atom, offset in (("g", 0), ("e", 4)):
        amplitudes = initial_state("fock", dims, n=3, atom=atom).full().ravel()
        np.testing.assert_allclose(amplitudes, np.eye(8)[offset + 3])


def test_coherent_atom_option_only_moves_the_atom():
    dims = {"atom": 2, "field": 5}
    ground = initial_state("coherent", dims, alpha=0.5).full().ravel()
    excited = initial_state("coherent", dims, alpha=0.5, atom="e").full().ravel()

    np.testing.assert_allclose(excited[5:], ground[:5])
    np.testing.assert_allclose(excited[:5], 0)


def test_photon_number_outside_the_field_is_rejected():
    with pytest.raises(ValueError, match="needs a field dimension > 3, got 3"):
        initial_state("fock", {"atom": 2, "field": 3}, n=3)


def test_unknown_atom_level_is_rejected():
    with pytest.raises(ValueError, match="atom must be 'g' or 'e', got 'up'"):
        initial_state("coherent", {"atom": 2, "field": 3}, atom="up")
