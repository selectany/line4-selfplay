import numpy as np
import pytest

from line4_selfplay.game import COLUMNS, FEATURES, FIRST, ROWS, SECOND, Position, center_first

EMPTY = "." * COLUMNS


def play(moves: list[int]) -> Position:
    position = Position()
    for move in moves:
        position = position.play(move)
    return position


def test_discs_stack_from_the_bottom():
    assert play([4, 4]).to_rows()[-2:] == ["....O....", "....X...."]


@pytest.mark.parametrize(
    "moves",
    [
        [0, 0, 1, 1, 2, 2, 3],
        [0, 1, 0, 1, 0, 1, 0],
        [0, 1, 1, 2, 2, 3, 2, 3, 3, 8, 3],
        [8, 7, 7, 6, 6, 5, 6, 5, 5, 0, 5],
    ],
    ids=["horizontal", "vertical", "rising diagonal", "falling diagonal"],
)
def test_four_in_a_row_wins(moves: list[int]):
    assert play(moves[:-1]).winner == 0
    assert play(moves).winner == FIRST
    assert play(moves).is_over


def test_a_line_does_not_wrap_around_the_edge():
    assert Position.from_rows([EMPTY] * (ROWS - 2) + ["XX.......", ".......XX"], FIRST).winner == 0


def test_full_column_cannot_be_played():
    position = play([0] * ROWS)
    assert 0 not in position.legal_moves()
    with pytest.raises(ValueError, match="full"):
        position.play(0)


def test_full_board_without_a_line_is_a_draw():
    rows = ["XXOOXXOOX", "OOXXOOXXO"] * (ROWS // 2)
    position = Position.from_rows(rows, FIRST)
    assert position.is_over
    assert position.winner == 0


def test_winning_moves_for_both_players():
    position = Position.from_rows([EMPTY] * (ROWS - 1) + ["XXX.OOO.."], FIRST)
    assert position.winning_moves(FIRST) == [3]
    assert position.winning_moves(SECOND) == [3, 7]


def test_features_describe_the_player_to_move():
    features = play([4]).features()
    bottom_centre = (ROWS - 1) * COLUMNS + 4
    assert features.shape == (FEATURES,)
    assert np.flatnonzero(features[:-COLUMNS]).tolist() == [ROWS * COLUMNS + bottom_centre]
    assert features[-COLUMNS:].all()


def test_center_first():
    assert center_first(list(range(COLUMNS))) == [4, 3, 5, 2, 6, 1, 7, 0, 8]
