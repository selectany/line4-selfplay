import numpy as np
import pytest

from line4_selfplay.config import SearchSettings
from line4_selfplay.game import COLUMNS, FIRST, ROWS, Position
from line4_selfplay.search import GumbelSearch

EMPTY = "." * COLUMNS


def search(network, position: Position, seed: int = 0, **settings):
    settings = SearchSettings(**{"candidates": COLUMNS, "simulations": 64} | settings)
    return GumbelSearch(network, settings, np.random.default_rng(seed)).run(position)


@pytest.mark.parametrize("seed", range(5))
def test_finds_a_win_without_help_from_the_network(know_nothing, seed: int):
    position = Position.from_rows([EMPTY] * (ROWS - 1) + ["XXX.OO.O."], FIRST)
    result = search(know_nothing, position, seed)
    assert result.move == 3
    assert result.policy.argmax() == 3


def test_avoids_a_move_that_loses_at_once(know_nothing):
    # Column 3 gives the opponent the cell above it, which completes OOO.
    rows = [EMPTY] * (ROWS - 2) + ["OOO......", "XXO.XX..."]
    result = search(know_nothing, Position.from_rows(rows, FIRST), simulations=400)
    assert result.policy[3] < 1e-3


@pytest.mark.parametrize("simulations", [1, 7, 32, 50])
def test_spends_exactly_the_given_budget(know_nothing, simulations: int):
    result = search(know_nothing, Position(), simulations=simulations, candidates=8)
    assert result.visits.sum() == simulations


def test_policy_is_a_distribution_over_legal_moves(know_nothing):
    position = Position()
    for _ in range(ROWS):
        position = position.play(0)
    result = search(know_nothing, position)
    assert result.policy.sum() == pytest.approx(1.0)
    assert result.policy[0] == 0.0


def test_same_seed_gives_the_same_result(know_nothing):
    first, second = (search(know_nothing, Position(), seed=3) for _ in range(2))
    assert first.move == second.move
    assert np.array_equal(first.policy, second.policy)


def test_finished_game_is_rejected(know_nothing):
    finished = Position.from_rows([EMPTY] * (ROWS - 1) + ["XXXX.OOO."], FIRST)
    with pytest.raises(ValueError, match="finished"):
        search(know_nothing, finished)
