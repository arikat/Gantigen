"""Conditional generator for the CWGAN-GP."""

from __future__ import annotations

import torch
import torch.nn as nn

from gantigen.data.dataset import REPR_DIM


class Generator(nn.Module):
    """Maps noise z concatenated with an antigen condition to an antibody representation.

    Input:  (batch, noise_dim + condition_dim)
    Output: (batch, REPR_DIM)
    """

    def __init__(
        self,
        noise_dim: int = 128,
        condition_dim: int = REPR_DIM,
        output_dim: int = REPR_DIM,
        hidden_dim: int = 1024,
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.condition_dim = condition_dim

        self.net = nn.Sequential(
            nn.Linear(noise_dim + condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, condition], dim=-1)
        return self.net(x)

    def sample_noise(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.randn(batch_size, self.noise_dim, device=device)
