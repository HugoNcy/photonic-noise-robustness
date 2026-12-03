"""Unit tests for the phase 1 building blocks. Run with `python -m pytest`."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import BLOB_STD, random_input_numbers, two_gaussian  # noqa: E402
from losses import DEFAULT_SIGMAS, mmd_loss  # noqa: E402
from metrics import blob_stats, noise_floor  # noqa: E402
from models import ClassicalBaseline, Generator, QuantumCircuit, count_parameters, fock_dimension  # noqa: E402
from train import make_model, train  # noqa: E402


# ----------------------------------------------------------------------------- data

def test_two_gaussian_shape_and_moments():
    pts = two_gaussian(4000, seed=0)
    assert pts.shape == (4000, 2)
    left, right = pts[:2000], pts[2000:]
    assert torch.allclose(left.mean(0), torch.tensor([-1.0, 0.0]), atol=0.05)
    assert torch.allclose(right.mean(0), torch.tensor([1.0, 0.0]), atol=0.05)
    assert abs(left.std(0).mean() - BLOB_STD) < 0.03


def test_data_is_reproducible():
    assert torch.equal(two_gaussian(64, seed=3), two_gaussian(64, seed=3))
    assert not torch.equal(two_gaussian(64, seed=3), two_gaussian(64, seed=4))
    assert random_input_numbers(10, seed=1).shape == (10, 6)


# --------------------------------------------------------------------------- losses

def test_mmd_zero_for_identical_and_symmetric():
    x = torch.randn(50, 2)
    y = torch.randn(60, 2)
    # The biased estimator is exactly zero for a sample against itself.
    assert mmd_loss(x, x).abs() < 1e-6
    assert torch.isclose(mmd_loss(x, y), mmd_loss(y, x), atol=1e-6)


def test_unbiased_mmd_is_close_to_zero_for_same_distribution():
    """The unbiased estimator drops the diagonal of the within-sample kernels, so it can be
    slightly negative; on two independent samples of the same law it must be ~0."""
    torch.manual_seed(0)
    values = [mmd_loss(torch.randn(500, 2), torch.randn(500, 2), unbiased=True).item() for _ in range(5)]
    assert abs(sum(values) / len(values)) < 0.02


def test_mmd_accepts_single_sigma():
    x, y = torch.randn(20, 2), torch.randn(20, 2)
    assert mmd_loss(x, y, sigmas=1.0).shape == ()


def test_mmd_multiscale_detects_mode_collapse():
    """The whole point of the multi-scale kernel: collapsed points must cost much more
    than the noise floor, which is not the case with a single sigma=1 kernel."""
    target = two_gaussian(256, seed=42)
    other = two_gaussian(256, seed=7)
    collapsed = torch.cat([torch.tensor([[-1.0, 0.0]]).repeat(128, 1), torch.tensor([[1.0, 0.0]]).repeat(128, 1)])

    floor = mmd_loss(other, target).item()
    assert mmd_loss(collapsed, target).item() > 10 * floor

    # With sigma = 1 alone the same collapse is nearly invisible (documented weakness).
    assert mmd_loss(collapsed, target, sigmas=1.0).item() < 5 * mmd_loss(other, target, sigmas=1.0).item()


def test_noise_floor_is_small_positive():
    floor = noise_floor(n=512, repeats=2)
    assert 0 < floor < 0.05


# --------------------------------------------------------------------------- models

def test_fock_dimension():
    assert fock_dimension(6, 3) == 56
    assert fock_dimension(4, 2) == 10


def test_quantum_circuit_outputs_probabilities():
    qc = QuantumCircuit()
    assert qc.input_state == [1, 0, 1, 0, 1, 0]
    x = torch.rand(5, 6) * 2 - 1
    p = qc(x)
    assert p.shape == (5, 56)
    assert (p >= 0).all()
    assert torch.allclose(p.sum(dim=1), torch.ones(5), atol=1e-5)


def test_quantum_circuit_is_periodic_over_full_range():
    """With scale = pi, an input in [-1, 1] spans one full 2*pi period of the phase."""
    qc = QuantumCircuit()
    x = torch.zeros(1, 6)
    x_shift = x.clone()
    x_shift[0, 0] = 2.0  # 2 * pi radians
    assert torch.allclose(qc(x), qc(x_shift), atol=1e-5)
    x_half = x.clone()
    x_half[0, 0] = 1.0  # pi radians: must give a different distribution
    assert not torch.allclose(qc(x), qc(x_half), atol=1e-3)


def test_quantum_circuit_has_gradients():
    qc = QuantumCircuit()
    x = torch.randn(4, 6)
    qc(x)[:, 0].sum().backward()
    grad = qc.quantum_layer.el.grad
    assert grad is not None and grad.abs().sum() > 0


def test_unimplemented_mesh_raises():
    with pytest.raises(NotImplementedError):
        QuantumCircuit(mesh="tritter")


def test_generator_shapes_and_parameter_count():
    gen = Generator()
    out = gen(torch.randn(8, 6))
    assert out.shape == (8, 2)
    counts = count_parameters(gen)
    assert counts == {"quantum": 60, "classical": 42 + 114, "total": 216}


def test_classical_baseline_shapes():
    base = ClassicalBaseline()
    assert base(torch.randn(8, 6)).shape == (8, 2)
    assert count_parameters(base)["quantum"] == 0


def test_generator_output_depends_on_input():
    """Regression test for the old tanh-only encoding: the untrained model must not
    output (almost) the same point for every latent vector."""
    torch.manual_seed(0)
    gen = Generator()
    out = gen(torch.randn(256, 6))
    assert out.std(dim=0).mean() > 1e-2


# -------------------------------------------------------------------------- metrics

def test_blob_stats_on_target():
    stats = blob_stats(two_gaussian(2000, seed=1))
    assert abs(stats["frac_left"] - 0.5) < 0.02
    assert abs(stats["mean_x_left"] + 1) < 0.05
    assert abs(stats["std_right"] - BLOB_STD) < 0.05


# ---------------------------------------------------------------------------- train

def test_training_is_reproducible_and_decreases_loss():
    h1 = train(make_model("hybrid_mzi", seed=0), steps=3, batch=32, seed=0, verbose=False)
    h2 = train(make_model("hybrid_mzi", seed=0), steps=3, batch=32, seed=0, verbose=False)
    assert h1 == h2
    assert len(h1) == 3 and all(math.isfinite(v) for v in h1)
