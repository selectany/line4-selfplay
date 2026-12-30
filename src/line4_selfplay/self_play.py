"""The network plays against itself; every position becomes a training sample."""

from __future__ import annotations

import multiprocessing
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from tqdm import tqdm

from line4_selfplay.config import SearchSettings, SelfPlaySettings
from line4_selfplay.export import OnnxNetwork
from line4_selfplay.game import Position
from line4_selfplay.samples import Samples
from line4_selfplay.search import GumbelSearch, Network


def generate_games(
    model_path: Path, settings: SelfPlaySettings, search: SearchSettings, seed: int
) -> Samples:
    """Play all games in parallel. The result does not depend on the worker count."""
    context = (OnnxNetwork(model_path), settings, search, seed) if settings.workers == 1 else None
    if context:
        games: Iterator[Samples] = (play_game(*context, game) for game in range(settings.games))
        return Samples.join(list(tqdm(games, total=settings.games, desc="self-play")))

    # "spawn" behaves the same on Windows, Linux and macOS.
    with multiprocessing.get_context("spawn").Pool(
        settings.workers, _start_worker, (model_path, settings, search, seed)
    ) as pool:
        games = pool.imap(_play_in_worker, range(settings.games))
        return Samples.join(list(tqdm(games, total=settings.games, desc="self-play")))


def play_game(
    network: Network, settings: SelfPlaySettings, search: SearchSettings, seed: int, game: int
) -> Samples:
    # Every game has its own random stream, so any single game can be replayed.
    rng = np.random.default_rng([seed, game])
    gumbel_search = GumbelSearch(network, search, rng)
    position = random_opening(settings, rng)
    features, policies, players = [], [], []
    while not position.is_over:
        result = gumbel_search.run(position)
        features.append(position.features())
        policies.append(result.policy)
        players.append(position.to_move)
        position = position.play(result.move)

    return Samples(
        features=np.array(features, dtype=np.uint8),
        policies=np.array(policies, dtype=np.float32),
        values=np.array(players, dtype=np.float32) * position.winner,
        games=np.full(len(players), game, dtype=np.int32),
    )


def random_opening(settings: SelfPlaySettings, rng: np.random.Generator) -> Position:
    """Play a few random moves; try again if they happen to finish the game."""
    while True:
        position = Position()
        for _ in range(rng.integers(settings.random_moves_min, settings.random_moves_max + 1)):
            position = position.play(int(rng.choice(position.legal_moves())))
            if position.is_over:
                break
        if not position.is_over:
            return position


_worker_context: tuple[Network, SelfPlaySettings, SearchSettings, int]


def _start_worker(model_path: Path, settings: SelfPlaySettings, search: SearchSettings, seed: int) -> None:
    global _worker_context
    _worker_context = (OnnxNetwork(model_path), settings, search, seed)


def _play_in_worker(game: int) -> Samples:
    return play_game(*_worker_context, game)
