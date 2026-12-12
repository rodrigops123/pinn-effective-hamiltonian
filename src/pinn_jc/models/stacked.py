"""Several state networks evaluated as one, with their time derivative.

``StackedStateNet`` holds the real and imaginary MLPs of K ``ComplexStateNet``s as
stacked weights and evaluates all 2K networks with one batched matrix product per
layer. It propagates the derivative with respect to the input time alongside the
values (forward mode, by hand), so one pass gives ψ and dψ/dτ of every network: what
``state_and_time_derivative`` gets from ``torch.func.jvp`` for a single network.
"""

from collections.abc import Sequence

import torch
import torch.nn as nn

from pinn_jc.models.activations import Sine
from pinn_jc.models.complex_state import ComplexStateNet
from pinn_jc.models.mlp import MLP


class _SinCos(torch.autograd.Function):
    """(sin z, cos z) with one saved pair; backward gs cos z - gc sin z."""

    @staticmethod
    def forward(ctx, z):
        sin, cos = torch.sin(z), torch.cos(z)
        ctx.save_for_backward(sin, cos)
        return sin, cos

    @staticmethod
    def backward(ctx, grad_sin, grad_cos):
        sin, cos = ctx.saved_tensors
        return grad_sin * cos - grad_cos * sin


def _sine(z):
    """Return sin z and its derivative cos z."""
    return _SinCos.apply(z)


def _tanh(z):
    """Return tanh z and its derivative 1 - tanh² z."""
    value = torch.tanh(z)
    return value, 1 - value * value


class StackedStateNet(nn.Module):
    """K complex state networks ψ_k(τ) = real_k(τ) + i imag_k(τ), evaluated together.

    Parameters are stacked over the 2K networks, the K real parts first: hidden
    layer l has weights (2K, in, out) and biases (2K, 1, out). Adam treats every
    element separately, so training the stack is training each network on its own.

    Parameters
    ----------
    states : sequence of ComplexStateNet
        Networks with ``MLP`` parts of identical shape, a sine or tanh activation
        and no dropout. Their weights are copied; ``copy_to`` writes them back.
    """

    def __init__(self, states: Sequence[ComplexStateNet]):
        super().__init__()
        mlps = [state.real for state in states] + [state.imag for state in states]
        for mlp in mlps:
            _check_supported(mlp)
        first = mlps[0]
        self.n_states = len(states)
        self.input_scale = first.input_scale
        self.activation = _sine if isinstance(first.activations[0], Sine) else _tanh
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        layers = [*first.hidden_layers, first.output_layer]
        for depth in range(len(layers)):
            per_net = [[*m.hidden_layers, m.output_layer][depth] for m in mlps]
            self.weights.append(
                nn.Parameter(torch.stack([lin.weight.detach().T for lin in per_net]))
            )
            self.biases.append(
                nn.Parameter(torch.stack([lin.bias.detach()[None] for lin in per_net]))
            )

    def forward(self, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ψ and dψ/dτ of every network.

        Parameters
        ----------
        time : torch.Tensor
            (N, 1) network input τ, shared by all networks.

        Returns
        -------
        tuple of torch.Tensor
            ψ and dψ/dτ, both (K, N, D) complex.
        """
        n = time.shape[0]
        x = self.input_scale * time  # (N, 1)
        z = x[None] * self.weights[0] + self.biases[0]  # (2K, N, H)
        dz = self.input_scale * self.weights[0]  # (2K, 1, H): dz/dτ
        h, dh_dz = self.activation(z)
        dh = dh_dz * dz
        for weight, bias in zip(self.weights[1:-1], self.biases[1:-1], strict=True):
            out = torch.bmm(torch.cat([h, dh], dim=1), weight)
            z, dz = out[:, :n] + bias, out[:, n:]
            h, dh_dz = self.activation(z)
            dh = dh_dz * dz
        out = torch.bmm(torch.cat([h, dh], dim=1), self.weights[-1])
        value, derivative = out[:, :n] + self.biases[-1], out[:, n:]
        k = self.n_states
        return (
            torch.complex(value[:k], value[k:]),
            torch.complex(derivative[:k], derivative[k:]),
        )

    def copy_to(self, states: Sequence[ComplexStateNet]) -> None:
        """Write the stacked weights back into ``states`` (as given to ``__init__``)."""
        mlps = [state.real for state in states] + [state.imag for state in states]
        with torch.no_grad():
            for g, mlp in enumerate(mlps):
                layers = [*mlp.hidden_layers, mlp.output_layer]
                for layer, weight, bias in zip(
                    layers, self.weights, self.biases, strict=True
                ):
                    layer.weight.copy_(weight[g].T)
                    layer.bias.copy_(bias[g, 0])


def supports(state: nn.Module) -> bool:
    """Whether ``state`` can be stacked: a ``ComplexStateNet`` of plain MLPs."""
    if type(state) is not ComplexStateNet:
        return False
    try:
        _check_supported(state.real)
        _check_supported(state.imag)
    except ValueError:
        return False
    return True


def _check_supported(mlp: nn.Module) -> None:
    if not isinstance(mlp, MLP):
        raise ValueError(f"expected an MLP, got {type(mlp).__name__}")
    if any(d.p != 0 for d in mlp.dropouts):
        raise ValueError("stacked networks do not support dropout")
    kinds = {type(a) for a in mlp.activations}
    if kinds not in ({Sine}, {nn.Tanh}):
        raise ValueError(f"stacked networks need one sine or tanh activation: {kinds}")
