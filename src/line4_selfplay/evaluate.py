"""Measure strength: a fixed set of games against a classic alpha-beta program."""

from __future__ import annotations

import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from line4_selfplay.config import BenchmarkSettings
from line4_selfplay.export import OnnxNetwork
from line4_selfplay.game import FIRST, SECOND, SYMBOLS, Position, center_first
from line4_selfplay.search import Network

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Score:
    wins: int = 0
    draws: int = 0
    losses: int = 0

    @property
    def points(self) -> float:
        return self.wins + self.draws / 2

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    def add(self, result: int) -> None:
        if result > 0:
            self.wins += 1
        elif result < 0:
            self.losses += 1
        else:
            self.draws += 1

    def __str__(self) -> str:
        return f"{self.wins} wins, {self.draws} draws, {self.losses} losses"


class Opponent:
    """The C++ alpha-beta program, kept running and asked for one move at a time."""

    def __init__(self, depth: int) -> None:
        self._process = subprocess.Popen(
            [str(find_opponent()), str(depth)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def choose_move(self, position: Position) -> int:
        self._process.stdin.write(f"{''.join(position.to_rows())} {SYMBOLS[position.to_move]}\n")
        self._process.stdin.flush()
        answer = self._process.stdout.readline()
        if not answer:
            raise RuntimeError("The opponent program stopped unexpectedly.")
        return int(answer)

    def __enter__(self) -> Opponent:
        return self

    def __exit__(self, *_: object) -> None:
        self._process.stdin.close()
        self._process.wait(timeout=10)
        self._process.stdout.close()


def find_opponent() -> Path:
    if configured := os.environ.get("LINE4_OPPONENT"):
        return Path(configured)
    build = PROJECT_ROOT / "opponent" / "build"
    for folder in (build, build / "Release"):
        for name in ("line4_opponent", "line4_opponent.exe"):
            if (folder / name).is_file():
                return folder / name
    raise FileNotFoundError("Build the opponent first, see 'Quick start' in README.md.")


def run_benchmark(model_path: Path, settings: BenchmarkSettings) -> dict:
    """Play the same openings every time, so two networks can be compared fairly."""
    with ThreadPoolExecutor(len(settings.depths)) as threads:
        scores = list(threads.map(lambda depth: _play_depth(model_path, depth, settings), settings.depths))
    total = Score(*(sum(getattr(s, name) for s in scores) for name in ("wins", "draws", "losses")))
    return {
        **asdict(total),
        "games": total.games,
        "points": total.points,
        "by_depth": {depth: str(score) for depth, score in zip(settings.depths, scores, strict=True)},
    }


def _play_depth(model_path: Path, depth: int, settings: BenchmarkSettings) -> Score:
    network, score = OnnxNetwork(model_path), Score()
    with Opponent(depth) as opponent:
        for game in range(settings.games_per_depth):
            position = benchmark_opening(settings.seed, depth, game)
            network_player = FIRST if game % 2 == 0 else SECOND
            while not position.is_over:
                if position.to_move == network_player:
                    move = choose_move(network, position)
                else:
                    move = opponent.choose_move(position)
                position = position.play(move)
            score.add(position.winner * network_player)
    return score


def benchmark_opening(seed: int, depth: int, game: int) -> Position:
    """2 to 12 random moves, the first six near the centre; never a finished game."""
    rng = random.Random(f"{seed}/{depth}/{game}")
    while True:
        position = Position()
        for ply in range(rng.randint(2, 12)):
            moves = position.legal_moves()
            position = position.play(rng.choice(center_first(moves)[:5] if ply < 6 else moves))
            if position.is_over:
                break
        if not position.is_over:
            return position


def choose_move(network: Network, position: Position) -> int:
    """Look one move ahead: win, else block, else pick the best rated position."""
    for player in (position.to_move, -position.to_move):
        if winning := position.winning_moves(player):
            return center_first(winning)[0]

    moves = center_first(position.legal_moves())
    children = [position.play(move) for move in moves]
    batch = np.stack([position.features()] + [child.features() for child in children])
    policy, values = network(batch)
    prior = np.exp(policy[0][moves] - policy[0][moves].max())
    prior /= prior.sum()
    # A child is rated for the opponent, so its value is negated. A full board is a draw.
    rating = np.array([0.0 if child.is_over else -v for child, v in zip(children, values[1:], strict=True)])
    scores = rating + prior
    return next(m for m, s in zip(moves, scores, strict=True) if scores.max() - s <= 1e-4)
