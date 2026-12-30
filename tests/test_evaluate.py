import pytest

from line4_selfplay.config import load_settings
from line4_selfplay.evaluate import Opponent, benchmark_opening, choose_move
from line4_selfplay.game import COLUMNS, FIRST, ROWS, SECOND, Position
from line4_selfplay.pipeline import run_training

EMPTY = "." * COLUMNS
DEMO = "configs/demo.yaml"


def test_wins_before_it_blocks(know_nothing):
    position = Position.from_rows([EMPTY] * (ROWS - 1) + ["XXX.O.OOO"], FIRST)
    assert choose_move(know_nothing, position) == 3


def test_blocks_a_threat(know_nothing):
    position = Position.from_rows([EMPTY] * (ROWS - 1) + ["XX...OOO."], FIRST)
    assert choose_move(know_nothing, position) == 4


def test_benchmark_openings_are_repeatable_and_unfinished():
    assert not any(benchmark_opening(1, 4, game).is_over for game in range(96))
    assert benchmark_opening(1, 4, 7).to_rows() == benchmark_opening(1, 4, 7).to_rows()
    assert benchmark_opening(1, 4, 7).to_rows() != benchmark_opening(1, 4, 8).to_rows()


@pytest.mark.parametrize("player", [FIRST, SECOND])
def test_opponent_wins_and_sees_a_double_threat(player: int):
    own, other = ("X", "O") if player == FIRST else ("O", "X")
    with Opponent(depth=4) as opponent:
        win = Position.from_rows([EMPTY] * (ROWS - 1) + [f"{own * 3}.{other * 3}.."], player)
        assert opponent.choose_move(win) == 3
        # Two in the middle with free space around: extending makes two threats at once.
        double = Position.from_rows([EMPTY] * (ROWS - 1) + [f"...{own * 2}...{other}"], player)
        assert opponent.choose_move(double) in (2, 5)


def test_unknown_setting_is_reported(tmp_path):
    config = tmp_path / "typo.yaml"
    config.write_text("search: {simulation: 8}", encoding="utf-8")
    with pytest.raises(TypeError, match="simulation"):
        load_settings(config)


def test_whole_pipeline(tmp_path):
    results = run_training(load_settings(DEMO), tmp_path)
    assert [result["round"] for result in results] == [1, 2]
    assert results[-1]["benchmark"]["games"] == 20
    assert (tmp_path / "round_02" / "model.onnx").is_file()
    assert (tmp_path / "summary.json").is_file()

    # Training can continue from a saved network.
    assert run_training(load_settings(DEMO), tmp_path / "more", tmp_path / "round_02" / "model.pt")
