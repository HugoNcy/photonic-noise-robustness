import math
from math import comb

import torch
import torch.nn as nn

import merlin


def fock_dimension(modes: int, photons: int) -> int:
    """Number of Fock states with `photons` photons over `modes` modes: C(n + m - 1, n)."""
    return comb(photons + modes - 1, photons)


def default_input_state(modes: int, photons: int) -> list[int]:
    """One photon every other mode when possible (|1,0,1,0,1,0> for 6 modes, 3 photons),
    otherwise photons packed in the first modes."""
    state = [0] * modes
    step = 2 if 2 * photons <= modes else 1
    for k in range(photons):
        state[k * step] = 1
    return state


class QuantumCircuit(nn.Module):
    """Photonic layer: trainable mesh -> angle encoding -> trainable mesh -> Fock probabilities.

    The input tensor has shape (batch, modes). Each of its entries is multiplied by `scale`
    and used as the phase (in radians) of one phase shifter, so with the default
    scale = pi an input in [-1, 1] (output of a tanh) covers a full 2*pi period.
    The output has shape (batch, fock_dimension(modes, photons)) and each row sums to 1.
    """

    def __init__(
        self,
        modes: int = 6,
        photons: int = 3,
        mesh: str = "mzi",
        input_state: list[int] | None = None,
        scale: float = math.pi,
    ):
        super().__init__()
        if mesh != "mzi":
            # Phase 2 of the project: the tritter mesh has to be built by hand, MerLin only
            # ships "mzi" (Clements) and "bell" templates.
            raise NotImplementedError(f"mesh={mesh!r} is not implemented yet, only 'mzi'")

        self.modes = modes
        self.photons = photons
        self.mesh = mesh
        self.input_state = default_input_state(modes, photons) if input_state is None else list(input_state)
        self.output_size = fock_dimension(modes, photons)
        if sum(self.input_state) != photons or len(self.input_state) != modes:
            raise ValueError(f"input_state {self.input_state} does not match {photons} photons on {modes} modes")

        builder = merlin.CircuitBuilder(n_modes=modes)
        # First trainable mesh: 15 MZIs for 6 modes = 30 phases (Clements decomposition).
        builder.add_entangling_layer(model=mesh, trainable=True)
        # One phase shifter per mode carrying the classical input (angle encoding).
        builder.add_angle_encoding(name="x", scale=scale)
        # Second trainable mesh, another 30 phases.
        builder.add_entangling_layer(model=mesh, trainable=True)

        self.quantum_layer = merlin.QuantumLayer(
            input_size=modes,
            builder=builder,
            input_state=self.input_state,
            measurement_strategy=merlin.MeasurementStrategy.probs(merlin.ComputationSpace.FOCK),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quantum_layer(x)


class Generator(nn.Module):
    """Hybrid generator of phase 1: latent noise -> encoder -> photonic layer -> linear adapter -> 2D point.

    The adapter is kept as small as possible (a single linear map from the Fock
    probabilities to the 2D point) so that the expressivity of the model comes from
    the photonic layer, which is what later phases compare.
    """

    def __init__(
        self,
        latent_dim: int = 6,
        modes: int = 6,
        photons: int = 3,
        mesh: str = "mzi",
        out_dim: int = 2,
    ):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(latent_dim, modes), nn.Tanh())
        self.quantum = QuantumCircuit(modes=modes, photons=photons, mesh=mesh)
        self.adapter = nn.Linear(self.quantum.output_size, out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.quantum(self.encoder(z)))


class ClassicalBaseline(nn.Module):
    """Same encoder and adapter as `Generator`, with the photonic layer replaced by a
    classical block producing a probability vector of the same size (linear + softmax).

    This block has more trainable parameters than the photonic layer it replaces
    (6 * 56 + 56 = 392 versus 60), so if the hybrid model matches it, it does so with
    fewer parameters. It answers the question "is the classical part doing all the work?".
    """

    def __init__(self, latent_dim: int = 6, modes: int = 6, photons: int = 3, out_dim: int = 2):
        super().__init__()
        hidden = fock_dimension(modes, photons)
        self.encoder = nn.Sequential(nn.Linear(latent_dim, modes), nn.Tanh())
        self.classical_block = nn.Sequential(nn.Linear(modes, hidden), nn.Softmax(dim=-1))
        self.adapter = nn.Linear(hidden, out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.classical_block(self.encoder(z)))


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Number of trainable parameters, split between the photonic layer(s) and the rest."""
    quantum_ids = {
        id(p)
        for module in model.modules()
        if isinstance(module, merlin.QuantumLayer)
        for p in module.parameters()
    }
    quantum = classical = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in quantum_ids:
            quantum += p.numel()
        else:
            classical += p.numel()
    return {"quantum": quantum, "classical": classical, "total": quantum + classical}
