"""Entanglement-topology ablation: connectivity, normalisation, gradients, product structure."""
import itertools

import numpy as np
import pennylane as qml
import pytest
import torch

from src.data import TARGETS
from src.quantum_generator import TOPOLOGIES, QuantumGenerator, entanglement_pairs
from src.train import TrainConfig, train

N_BLOCKS = 3


def make(topology, seed=0, n=4):
    torch.manual_seed(seed)
    return QuantumGenerator(n_qubits=n, n_layers=N_BLOCKS, seed=seed, topology=topology)


def test_connectivity_patterns_n4():
    assert entanglement_pairs(4, "none") == []
    assert entanglement_pairs(4, "linear") == [(0, 1), (1, 2), (2, 3)]
    assert entanglement_pairs(4, "circular") == [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert entanglement_pairs(4, "full") == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_cnot_counts_follow_formulas(n):
    assert len(entanglement_pairs(n, "none")) == 0
    assert len(entanglement_pairs(n, "linear")) == n - 1
    assert len(entanglement_pairs(n, "circular")) == (n if n > 2 else 1)
    assert len(entanglement_pairs(n, "full")) == n * (n - 1) // 2


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_circular_is_linear_plus_ring_closure(n):
    assert entanglement_pairs(n, "circular") == entanglement_pairs(n, "linear") + [(n - 1, 0)]


@pytest.mark.parametrize("n", [3, 4, 5])
def test_full_touches_every_unordered_pair_exactly_once(n):
    pairs = entanglement_pairs(n, "full")
    assert all(c < t for c, t in pairs)
    assert sorted(frozenset(p) for p in pairs) == sorted(
        frozenset(p) for p in itertools.combinations(range(n), 2))


def test_unknown_topology_rejected():
    with pytest.raises(ValueError):
        entanglement_pairs(4, "star")


def test_default_topology_is_the_original_circular_ansatz():
    torch.manual_seed(0)
    g = QuantumGenerator(seed=0)
    assert g.topology == "circular"
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev, interface="torch")
    def original(th):
        for layer in range(4):
            for w in range(4):
                qml.RY(th[layer, w, 0], wires=w); qml.RX(th[layer, w, 1], wires=w)
            if layer < 3:
                for w in range(3):
                    qml.CNOT(wires=[w, w + 1])
                qml.CNOT(wires=[3, 0])
        return qml.probs(wires=range(4))

    assert torch.allclose(g.probabilities().detach(), original(g.theta.detach()), atol=1e-12)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_probabilities_normalised_and_shape_unchanged(topology):
    p = make(topology).probabilities()
    assert p.shape == (16,) and torch.all(p >= -1e-12)
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-10)


def test_parameter_count_and_init_identical_across_topologies():
    gens = {t: make(t, seed=7) for t in TOPOLOGIES}
    assert {g.n_parameters for g in gens.values()} == {32}
    ref = gens["none"].theta
    for g in gens.values():
        assert torch.equal(g.theta, ref)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_circuit_stats_match_definition(topology):
    s = make(topology).circuit_stats()
    assert s["cnot_count"] == N_BLOCKS * len(entanglement_pairs(4, topology))
    assert s["rotation_count"] == 32 and s["n_parameters"] == 32


def test_depth_ordering():
    d = {t: make(t).circuit_stats()["depth"] for t in TOPOLOGIES}
    assert d["none"] == 8 and d["none"] < d["linear"] < d["circular"] <= d["full"]


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_gradients_propagate_and_match_parameter_shift(topology):
    g = make(topology)
    f = torch.randn(16, dtype=torch.float64)
    (g.probabilities() * f).sum().backward()
    gb = g.theta.grad.clone()
    assert torch.isfinite(gb).all() and gb.abs().max() > 1e-6
    ps = qml.QNode(g._probs_circuit, g.dev, interface="torch", diff_method="parameter-shift")
    th = g.theta.detach().clone().requires_grad_(True)
    (ps(th) * f).sum().backward()
    assert torch.allclose(gb, th.grad, atol=1e-9)


def _product_of_marginals(p, n=4):
    k = np.arange(2 ** n); out = np.ones(2 ** n)
    for i in range(n):
        bit = (k >> (n - 1 - i)) & 1
        m1 = p[bit == 1].sum()
        out *= np.where(bit == 1, m1, 1 - m1)
    return out


def test_no_entanglement_gives_product_distributions_others_do_not():
    for seed in range(3):
        p0 = make("none", seed).probabilities().detach().numpy()
        assert np.abs(p0 - _product_of_marginals(p0)).max() < 1e-10
    for topology in ("linear", "circular", "full"):
        gaps = []
        for seed in range(3):
            p = make(topology, seed).probabilities().detach().numpy()
            gaps.append(0.5 * np.abs(p - _product_of_marginals(p)).sum())
        assert max(gaps) > 1e-2


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_sampling_reproducible_per_topology(topology):
    a, b = make(topology, 4).sample_indices(200), make(topology, 4).sample_indices(200)
    assert torch.equal(a, b)


def _tiny(topology, target="bimodal"):
    return TrainConfig(model="quantum", entanglement=topology, target=target, seed=0, steps=12,
                       eval_every=6, batch_size=64, n_eval=400, n_final=400)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_training_loop_runs_logs_grad_norm_and_is_reproducible(topology):
    a, b = train(_tiny(topology), verbose=False), train(_tiny(topology), verbose=False)
    assert a["g_grad_norm"].shape == (12,) and np.isfinite(a["g_grad_norm"]).all()
    assert (a["g_grad_norm"] > 0).all()
    assert np.allclose(a["g_loss"], b["g_loss"]) and np.allclose(a["g_grad_norm"], b["g_grad_norm"])
    assert a["n_gen_params"] == 32


def test_asymmetric_target_runs_and_registry_is_valid():
    for t in TARGETS.values():
        p = t.bin_probs(16)
        assert p.sum() == pytest.approx(1.0) and (p >= 0).all()
    assert np.isfinite(train(_tiny("linear", "asymmetric"), verbose=False)["g_loss"]).all()


def test_baseline_results_are_reproduced_by_refactored_code():
    import os
    path = "results/quantum_seed0.npz"
    if not os.path.exists(path):
        pytest.skip("baseline results not present")
    base = np.load(path)
    cfg = TrainConfig(model="quantum", seed=0, steps=50, eval_every=50, n_eval=5000, n_final=500,
                      lr_g=0.002, lr_d=1e-2)
    res = train(cfg, verbose=False)
    assert np.array_equal(res["g_loss"], base["g_loss"][:50])
    assert np.array_equal(res["d_loss"], base["d_loss"][:50])
