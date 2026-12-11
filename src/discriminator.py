"""Classical discriminator shared by the quantum and the classical GAN."""
from __future__ import annotations

import torch
from torch import nn


class Discriminator(nn.Module):
    """Small MLP: R -> logit.  Returns *logits* (no sigmoid) so that the losses
    can use numerically stable `softplus` / BCE-with-logits formulations.

    D(x) = sigmoid(logit(x)) is the estimated probability that x is real.
    """

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(-1, 1)).reshape(-1)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)