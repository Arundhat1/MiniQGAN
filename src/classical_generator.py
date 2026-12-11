"""Classical baseline generator: a tiny MLP mapping latent noise to a sample.

x = G_w(z),  z ~ N(0, I).  Unlike the quantum generator, the randomness comes
from an explicit classical latent variable and the output is continuous.
"""
from __future__ import annotations

import torch
from torch import nn


class ClassicalGenerator(nn.Module):
    def __init__(self, latent_dim: int = 1, hidden: int = 4):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).reshape(-1)

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        return self(torch.randn(n, self.latent_dim))


class CategoricalGenerator(torch.nn.Module):
    """Control, NOT a quantum model: p(k) = softmax(logits) over the same 2^n output bins.

    It shares the quantum generator's output grid, dequantisation and exact-expectation loss, and
    differs only in how p(k) is produced (16 free logits vs. a 32-parameter circuit).  It exists to
    test whether the quantum generator's results come from the circuit or from that design.
    Same interface as `QuantumGenerator` (probabilities / sample / dequantize / bin_centers).
    """

    def __init__(self, n_qubits: int = 4, x_min: float = -4.0, x_max: float = 4.0):
        super().__init__()
        self.n_bins = 2 ** n_qubits
        self.x_min, self.x_max = float(x_min), float(x_max)
        self.bin_width = (self.x_max - self.x_min) / self.n_bins
        self.logits = nn.Parameter(0.5 * torch.randn(self.n_bins, dtype=torch.float64))

    def probabilities(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=0)

    def dequantize(self, idx: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        if u is None:
            u = torch.rand(idx.shape)
        return self.x_min + (idx.float() + u) * self.bin_width

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        return self.dequantize(torch.multinomial(self.probabilities().float(), n, replacement=True))