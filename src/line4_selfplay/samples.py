"""Training samples: positions with the answers the network should learn."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from line4_selfplay.game import COLUMNS, FEATURES, ROWS


@dataclass(frozen=True)
class Samples:
    features: np.ndarray  # (N, 153) uint8
    policies: np.ndarray  # (N, 9) float32, probability per column
    values: np.ndarray  # (N,) float32, final result for the player to move
    games: np.ndarray  # (N,) int32, the game each position comes from

    def __len__(self) -> int:
        return len(self.values)

    @classmethod
    def join(cls, parts: list[Samples]) -> Samples:
        names = ("features", "policies", "values", "games")
        return cls(*(np.concatenate([getattr(part, name) for part in parts]) for name in names))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path: Path) -> Samples:
        with np.load(path) as data:
            return cls(**data)

    def with_mirrors(self) -> Samples:
        """Double the data: a position and its left-right mirror are equally valid."""
        discs = self.features[:, :-COLUMNS].reshape(-1, 2, ROWS, COLUMNS)[..., ::-1]
        legal = self.features[:, -COLUMNS:][:, ::-1]
        features = np.concatenate([discs.reshape(len(self), FEATURES - COLUMNS), legal], axis=1)
        return Samples.join([self, Samples(features, self.policies[:, ::-1], self.values, self.games)])

    def split_by_game(self, share: float, rng: np.random.Generator) -> tuple[Samples, Samples]:
        """Split into training and validation parts without sharing a game.

        Positions of one game are nearly identical, so a split by position would
        leak training data into the validation part and make its loss too optimistic.
        """
        games = rng.permutation(np.unique(self.games))
        held_out = np.isin(self.games, games[: max(1, round(len(games) * share))])
        return self._take(~held_out), self._take(held_out)

    def _take(self, mask: np.ndarray) -> Samples:
        return Samples(self.features[mask], self.policies[mask], self.values[mask], self.games[mask])
