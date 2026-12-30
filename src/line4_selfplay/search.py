"""Gumbel tree search: turns the network's first guess into a better move.

Follows "Policy improvement by planning with Gumbel" (Danihelka et al., ICLR 2022).
Classic AlphaZero needs hundreds of simulations per move before its search is a
reliable teacher. The Gumbel variant is designed to work with a few dozen, which is
what makes training on a single laptop realistic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from line4_selfplay.config import SearchSettings
from line4_selfplay.game import COLUMNS, Position

# Takes a batch of features, returns column scores (N, 9) and values (N,).
Network = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class SearchResult:
    move: int
    # Probability per column: what the network should have answered.
    policy: np.ndarray
    # Simulations spent on each column.
    visits: np.ndarray


class Node:
    __slots__ = ("children", "logits", "moves", "position", "priors", "value", "value_sums", "visits")

    def __init__(self, position: Position) -> None:
        self.position = position
        self.moves = [] if position.is_over else position.legal_moves()
        self.children: list[Node | None] = [None] * len(self.moves)
        self.visits = [0] * len(self.moves)
        self.value_sums = [0.0] * len(self.moves)
        self.logits: np.ndarray | None = None
        self.priors: list[float] = []
        self.value = 0.0

    def mean_value(self, index: int, default: float = 0.0) -> float:
        visits = self.visits[index]
        return self.value_sums[index] / visits if visits else default


class GumbelSearch:
    def __init__(self, network: Network, settings: SearchSettings, rng: np.random.Generator) -> None:
        self.network = network
        self.settings = settings
        self.rng = rng

    def run(self, position: Position) -> SearchResult:
        if position.is_over:
            raise ValueError("Cannot search a finished game.")
        root = Node(position)
        self._expand(root)

        # Adding Gumbel noise and taking the best k is the same as sampling
        # k different moves from the policy, without repeats.
        noisy_logits = root.logits + self._gumbel(len(root.moves))
        best = self._sequential_halving(root, noisy_logits)

        policy = np.zeros(COLUMNS, dtype=np.float32)
        policy[root.moves] = self._improved_policy(root)
        visits = np.zeros(COLUMNS, dtype=np.int32)
        visits[root.moves] = root.visits
        return SearchResult(root.moves[best], policy, visits)

    def _sequential_halving(self, root: Node, noisy_logits: np.ndarray) -> int:
        """Try several moves, drop the weaker half, spend the rest on the survivors."""
        count = min(self.settings.candidates, len(root.moves))
        candidates = np.argsort(-noisy_logits)[:count].tolist()
        phases = max(1, math.ceil(math.log2(count)))
        remaining = self.settings.simulations

        def score(index: int) -> float:
            return noisy_logits[index] + self._value_scale(root) * root.mean_value(index)

        for phase in range(phases):
            per_candidate = max(1, remaining // (phases - phase) // len(candidates))
            for index in candidates:
                for _ in range(min(per_candidate, remaining)):
                    self._simulate(root, index)
                    remaining -= 1
            if remaining == 0:
                break
            candidates = sorted(candidates, key=score, reverse=True)[: max(1, len(candidates) // 2)]

        best = max(candidates, key=score)
        for _ in range(remaining):
            self._simulate(root, best)
        return best

    def _improved_policy(self, root: Node) -> np.ndarray:
        # Moves without a simulation fall back to the network's own estimate.
        values = np.array([root.mean_value(i, default=root.value) for i in range(len(root.moves))])
        return _softmax(root.logits + self._value_scale(root) * values)

    def _value_scale(self, root: Node) -> float:
        """How strongly simulated results outweigh the network's first guess."""
        return (self.settings.c_visit + max(root.visits)) * self.settings.c_scale

    def _simulate(self, root: Node, first: int) -> None:
        node, index = root, first
        path: list[tuple[Node, int]] = []
        while True:
            path.append((node, index))
            child = node.children[index]
            if child is None:
                child = node.children[index] = Node(node.position.play(node.moves[index]))
            node = child
            if node.position.is_over:
                # The player to move has just lost, or the board is full.
                value = -1.0 if node.position.winner else 0.0
                break
            if node.logits is None:
                value = self._expand(node)
                break
            index = self._select(node)

        for parent, move_index in reversed(path):
            value = -value
            parent.visits[move_index] += 1
            parent.value_sums[move_index] += value

    def _select(self, node: Node) -> int:
        """PUCT rule: prefer good results, but give rarely tried moves a chance."""
        exploration = self.settings.c_puct * math.sqrt(max(sum(node.visits), 1))
        scores = [
            node.mean_value(i) + exploration * node.priors[i] / (1 + node.visits[i])
            for i in range(len(node.moves))
        ]
        return scores.index(max(scores))

    def _expand(self, node: Node) -> float:
        logits, values = self.network(node.position.features()[None])
        node.logits = logits[0][node.moves].astype(np.float64)
        node.priors = _softmax(node.logits).tolist()
        node.value = float(values[0])
        return node.value

    def _gumbel(self, count: int) -> np.ndarray:
        uniform = self.rng.uniform(1e-9, 1.0 - 1e-9, size=count)
        return -np.log(-np.log(uniform))


def _softmax(scores: np.ndarray) -> np.ndarray:
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()
