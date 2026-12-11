"""Quantum generator: a parameterised quantum circuit used as a Born machine.

Mathematical model
------------------
An n-qubit circuit U(theta) acts on |0...0> and produces |psi(theta)>.
Measuring all qubits in the computational basis returns a bitstring b; read as a
binary integer k (wire 0 = most significant bit) it occurs with probability

    p_theta(k) = |<k| U(theta) |0...0>|^2 ,      k = 0 .. 2^n - 1 .

Bin k is mapped to a real interval [x_min + k*dx, x_min + (k+1)*dx) with
dx = (x_max - x_min) / 2^n.  A *sample* is

    x = x_min + (k + u) * dx ,   k ~ p_theta ,   u ~ Uniform(0, 1)  (independent),

so the generator's density is piecewise constant:  q_theta(x) = p_theta(k(x)) / dx.
The uniform "dequantisation" noise u is fixed classical post-processing; it only
removes the trivial giveaway that generated values lie on a 16-point lattice.

Two kinds of output - deliberately kept apart
---------------------------------------------
* `probabilities()`  : the exact vector p_theta(k).  Each entry is the *expectation
  value* of the projector |k><k|.  It is deterministic, differentiable w.r.t. theta
  (backprop on the simulator, or the parameter-shift rule on hardware), and is
  NOT a set of random samples.
* `sample_bitstrings()` / `sample_indices()` / `sample()` : genuine finite-shot
  projective measurements.  Each shot is a random draw from p_theta.  The draw
  itself is NOT differentiable w.r.t. theta; no gradient is ever taken through it.
"""
from __future__ import annotations

import math

import pennylane as qml
import torch
from torch import nn

TOPOLOGIES = ("none", "linear", "circular", "full")


def entanglement_pairs(n_qubits: int, topology: str) -> list[tuple[int, int]]:
    """Ordered (control, target) CNOT pairs of ONE entangling block.

    none      : []                                        (product states only)
    linear    : (0,1), (1,2), ..., (n-2,n-1)              n-1 CNOTs
    circular  : linear + (n-1,0)  [only if n > 2]         n CNOTs (n=2 -> same as linear)
    full      : one CNOT per unordered pair {i,j}, control = min(i,j), target = max(i,j),
                applied in lexicographic order            n(n-1)/2 CNOTs

    Gate order matters (CNOTs do not commute in general) and is part of the definition.
    `circular` reproduces the original, pre-ablation ansatz exactly.
    """
    n = n_qubits
    if topology == "none":
        return []
    if topology == "linear":
        return [(w, w + 1) for w in range(n - 1)]
    if topology == "circular":
        return [(w, w + 1) for w in range(n - 1)] + ([(n - 1, 0)] if n > 2 else [])
    if topology == "full":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(f"unknown topology {topology!r}; choose from {TOPOLOGIES}")


class QuantumGenerator(nn.Module):
    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 3,
        x_min: float = -4.0,
        x_max: float = 4.0,
        init_scale: float = math.pi,
        seed: int = 0,
        topology: str = "circular",
    ):
        super().__init__()
        if not 2 <= n_qubits <= 10:
            raise ValueError("n_qubits must be between 2 and 10 for this small project")
        self.topology = topology
        self._pairs = entanglement_pairs(n_qubits, topology)  # validates `topology`
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.x_min, self.x_max = float(x_min), float(x_max)
        self.n_bins = 2 ** n_qubits
        self.bin_width = (self.x_max - self.x_min) / self.n_bins

        # theta[l, w, 0] = RY angle, theta[l, w, 1] = RX angle.  (n_layers + 1)
        # rotation layers, with an entangling block between consecutive layers.
        shape = (n_layers + 1, n_qubits, 2)
        init = (torch.rand(shape, dtype=torch.float64) * 2 - 1) * init_scale
        self.theta = nn.Parameter(init)

        # seed -> reproducible measurement outcomes on the simulator
        self.dev = qml.device("default.qubit", wires=n_qubits, seed=seed)
        self._probs_qnode = qml.QNode(
            self._probs_circuit, self.dev, interface="torch", diff_method="backprop"
        )
        self._sample_qnodes: dict[int, qml.QNode] = {}

    # ------------------------------------------------------------------ circuit
    def _ansatz(self, theta) -> None:
        n = self.n_qubits
        for layer in range(self.n_layers + 1):
            for w in range(n):
                qml.RY(theta[layer, w, 0], wires=w)
                qml.RX(theta[layer, w, 1], wires=w)
            if layer < self.n_layers:  # entangling block (see `entanglement_pairs`)
                for c, t in self._pairs:
                    qml.CNOT(wires=[c, t])

    def _probs_circuit(self, theta):
        self._ansatz(theta)
        return qml.probs(wires=range(self.n_qubits))  # expectation values of |k><k|

    def _samples_circuit(self, theta):
        self._ansatz(theta)
        return qml.sample(wires=range(self.n_qubits))  # single-shot measurement outcomes

    def draw(self) -> str:
        return qml.draw(self._probs_qnode, decimals=2)(self.theta.detach())

    def circuit_stats(self) -> dict:
        """Gate counts and depth of the probability circuit, read from PennyLane's resource
        estimator (depth counts every gate, rotations included, as one layer-step)."""
        sp = qml.specs(self._probs_qnode)(self.theta.detach())
        res = sp["resources"] if isinstance(sp, dict) else sp.resources
        gates = dict(res.gate_types)
        return dict(topology=self.topology, n_qubits=self.n_qubits, n_layers=self.n_layers,
                    n_parameters=self.n_parameters, cnot_count=int(gates.get("CNOT", 0)),
                    rotation_count=int(gates.get("RY", 0) + gates.get("RX", 0)),
                    depth=int(res.depth))

    @property
    def n_parameters(self) -> int:
        return self.theta.numel()

    # ----------------------------------------- (1) exact, differentiable outputs
    def probabilities(self, theta: torch.Tensor | None = None) -> torch.Tensor:
        """Exact Born probabilities p_theta(k), shape (2**n,), float64, sums to 1.

        These are expectation values, not samples.  Gradients flow to `theta`.
        """
        return self._probs_qnode(self.theta if theta is None else theta)

    # ------------------------------------------- (2) finite-shot measurements
    def _sampler(self, shots: int):
        if shots not in self._sample_qnodes:
            qn = qml.QNode(self._samples_circuit, self.dev, interface="torch", diff_method=None)
            self._sample_qnodes[shots] = qml.set_shots(qn, shots=shots)
        return self._sample_qnodes[shots]

    @torch.no_grad()
    def sample_bitstrings(self, n: int) -> torch.Tensor:
        """`n` projective measurements of all qubits -> int tensor (n, n_qubits) of 0/1."""
        bits = self._sampler(n)(self.theta.detach())
        return torch.as_tensor(bits).reshape(n, self.n_qubits).long()

    @torch.no_grad()
    def sample_indices(self, n: int) -> torch.Tensor:
        """Measured bitstrings as bin indices k in [0, 2**n_qubits). Wire 0 is the MSB."""
        bits = self.sample_bitstrings(n)
        powers = 2 ** torch.arange(self.n_qubits - 1, -1, -1)
        return (bits * powers).sum(dim=1)

    # ------------------------------------------------- bin index -> real value
    @property
    def bin_centers(self) -> torch.Tensor:
        k = torch.arange(self.n_bins, dtype=torch.float32)
        return self.x_min + (k + 0.5) * self.bin_width

    def dequantize(self, idx: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        """x = x_min + (k + u) * dx with u ~ U(0,1) (drawn here if not supplied)."""
        if u is None:
            u = torch.rand(idx.shape)
        return self.x_min + (idx.float() + u) * self.bin_width

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        """`n` continuous samples from q_theta: finite-shot measurement + dequantisation."""
        return self.dequantize(self.sample_indices(n))