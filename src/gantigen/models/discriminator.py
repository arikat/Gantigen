"""Conditional critic (discriminator) for the CWGAN-GP."""

from __future__ import annotations

import torch
import torch.nn as nn

from gantigen.data.dataset import REPR_DIM


class Critic(nn.Module):
    """Scores an antibody representation conditioned on an antigen representation.

    Input:  antibody (batch, REPR_DIM) + antigen condition (batch, REPR_DIM)
    Output: scalar score (batch, 1)
    """

    def __init__(
        self,
        input_dim: int = REPR_DIM,
        condition_dim: int = REPR_DIM,
        hidden_dim: int = 1024,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(
        self, antibody: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([antibody, condition], dim=-1)
        return self.net(x)
