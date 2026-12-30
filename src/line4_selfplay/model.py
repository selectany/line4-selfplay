"""The neural network: a small residual CNN with a policy head and a value head."""

from __future__ import annotations

import torch
from torch import nn

from line4_selfplay.config import ModelSettings
from line4_selfplay.game import COLUMNS, ROWS

CELLS = ROWS * COLUMNS


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.relu(inputs + self.layers(inputs))


class Line4Net(nn.Module):
    """Maps a position to one score per column and an expected result in [-1, 1].

    Both outputs are from the point of view of the player to move.
    """

    def __init__(self, settings: ModelSettings) -> None:
        super().__init__()
        channels = settings.channels
        self.trunk = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            *[ResidualBlock(channels) for _ in range(settings.blocks)],
        )
        self.policy_planes = _squeeze(channels, 2)
        self.policy_head = nn.Sequential(
            nn.Linear(2 * CELLS + COLUMNS, settings.policy_hidden),
            nn.ReLU(),
            nn.Linear(settings.policy_hidden, COLUMNS),
        )
        self.value_planes = _squeeze(channels, 1)
        self.value_head = nn.Sequential(
            nn.Linear(CELLS, settings.value_hidden),
            nn.ReLU(),
            nn.Linear(settings.value_hidden, 1),
            nn.Tanh(),
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        discs, legal = features[:, : 2 * CELLS], features[:, 2 * CELLS :]
        encoded = self.trunk(discs.reshape(-1, 2, ROWS, COLUMNS))
        policy = self.policy_head(torch.cat([self.policy_planes(encoded), legal], dim=1))
        value = self.value_head(self.value_planes(encoded))
        return policy, value.squeeze(1)


def _squeeze(channels: int, planes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, planes, kernel_size=1, bias=False),
        nn.BatchNorm2d(planes),
        nn.ReLU(),
        nn.Flatten(),
    )
