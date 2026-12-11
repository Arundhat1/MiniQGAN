"""Shapes, gradients, sampling validity and bit-ordering of the quantum generator."""
import numpy as np
import pennylane as qml
import pytest
import torch

from src.quantum_generator import QuantumGenerator
from src.train import generator_loss_exact
from src.discriminator import Discriminator


@pytest.fixture
def gen():
    torch.manual_seed(0)
    return QuantumGenerator(n_qubits=4, n_layers=3, seed=1)


@pytest.mark.parametrize("n_qubits", [2, 3, 4])
def test_probability_output_shape_and_normalisation(n_qubits):
    torch.manual_seed(0)
    g = QuantumGenerator(n_qubits=n_qubits, n_layers=2)
    p = g.probabilities()
    assert p.shape == (2 ** n_qubits,)
    assert torch.all(p >= -1e-12)
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-10)


def test_parameter_shape_and_count(gen):
    assert gen.theta.shape == (4, 4, 2)
    assert gen.n_parameters == 32 and gen.theta.requires_grad


def test_gradients_exist_finite_and_nonzero(gen):
    f = torch.linspace(0, 1, gen.n_bins, dtype=torch.float64)
    (gen.probabilities() * f).sum().backward()
    g = gen.theta.grad
    assert g is not None and g.shape == gen.theta.shape
    assert torch.isfinite(g).all() and g.abs().max() > 1e-6


def test_backprop_matches_parameter_shift_and_finite_difference(gen):
    f = torch.randn(gen.n_bins, dtype=torch.float64)
    (gen.probabilities() * f).sum().backward()
    g_bp = gen.theta.grad.clone()

    ps = qml.QNode(gen._probs_circuit, gen.dev, interface="torch", diff_method="parameter-shift")
    th = gen.theta.detach().clone().requires_grad_(True)
    (ps(th) * f).sum().backward()
    assert torch.allclose(g_bp, th.grad, atol=1e-9)

    eps = 1e-6
    for idx in [(0, 0, 0), (1, 2, 1), (3, 3, 0)]:
        tp, tm = gen.theta.detach().clone(), gen.theta.detach().clone()
        tp[idx] += eps; tm[idx] -= eps
        fd = ((gen.probabilities(tp) - gen.probabilities(tm)) * f).sum().item() / (2 * eps)
        assert fd == pytest.approx(g_bp[idx].item(), abs=1e-6)


def test_exact_generator_loss_backpropagates_to_theta(gen):
    disc = Discriminator(8)
    loss = generator_loss_exact(gen, disc, n_dequant=2)
    loss.backward()
    assert torch.isfinite(loss) and gen.theta.grad.abs().max() > 0


def test_samples_are_valid_bitstrings_and_indices(gen):
    bits = gen.sample_bitstrings(500)
    assert bits.shape == (500, 4) and set(bits.unique().tolist()) <= {0, 1}
    idx = gen.sample_indices(500)
    assert idx.shape == (500,) and idx.min() >= 0 and idx.max() < gen.n_bins
    x = gen.sample(500)
    assert x.shape == (500,) and x.min() >= gen.x_min and x.max() < gen.x_max
    assert not x.requires_grad


def test_single_shot_sampling_works(gen):
    assert gen.sample(1).shape == (1,)


def test_bitstring_to_index_uses_wire0_as_msb(gen, monkeypatch):
    fake = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]])
    monkeypatch.setattr(gen, "sample_bitstrings", lambda n: fake)
    assert gen.sample_indices(3).tolist() == [8, 1, 15]


def test_measured_frequencies_match_exact_probabilities(gen):
    n = 60000
    freq = torch.bincount(gen.sample_indices(n), minlength=gen.n_bins).double() / n
    tv = 0.5 * (freq - gen.probabilities().detach()).abs().sum().item()
    assert tv < 0.02


def test_dequantised_value_stays_inside_its_bin(gen):
    idx = torch.arange(gen.n_bins).repeat(20)
    x = gen.dequantize(idx)
    lo = gen.x_min + idx * gen.bin_width
    assert torch.all(x >= lo - 1e-6) and torch.all(x <= lo + gen.bin_width + 1e-6)


def test_sampling_is_reproducible_given_seeds():
    outs = []
    for _ in range(2):
        torch.manual_seed(5)
        outs.append(QuantumGenerator(seed=3).sample_indices(100))
    assert torch.equal(*outs)
