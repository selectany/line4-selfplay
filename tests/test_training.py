import numpy as np
import torch
from conftest import TINY_MODEL

from line4_selfplay.config import SearchSettings, SelfPlaySettings, TrainingSettings
from line4_selfplay.export import OnnxNetwork
from line4_selfplay.game import COLUMNS, ROWS
from line4_selfplay.model import Line4Net
from line4_selfplay.samples import Samples
from line4_selfplay.self_play import generate_games, play_game
from line4_selfplay.train import clear_tiny_weights, train

SEARCH = SearchSettings(simulations=4, candidates=4)


def test_values_follow_the_final_result(know_nothing):
    samples = play_game(know_nothing, SelfPlaySettings(), SEARCH, seed=1, game=0)
    assert set(samples.values) == {1.0, -1.0}
    # The last position belongs to the player who then won.
    assert samples.values[-1] == 1.0
    assert (samples.values[:-1] == -samples.values[1:]).all()


def test_worker_count_does_not_change_the_games(tiny_onnx):
    one, two = (
        generate_games(tiny_onnx, SelfPlaySettings(games=4, workers=workers), SEARCH, seed=1)
        for workers in (1, 2)
    )
    assert np.array_equal(one.features, two.features)
    assert np.array_equal(one.policies, two.policies)


def test_mirror_flips_board_and_policy(know_nothing):
    samples = play_game(know_nothing, SelfPlaySettings(), SEARCH, seed=1, game=0)
    both = samples.with_mirrors()
    original, mirrored = both.features[0], both.features[len(samples)]
    boards = [row[:-COLUMNS].reshape(2, ROWS, COLUMNS) for row in (original, mirrored)]
    assert np.array_equal(boards[0], boards[1][:, :, ::-1])
    assert np.array_equal(both.policies[0], both.policies[len(samples)][::-1])


def test_validation_never_shares_a_game_with_training(know_nothing):
    games = [play_game(know_nothing, SelfPlaySettings(), SEARCH, seed=1, game=game) for game in range(10)]
    training, validation = Samples.join(games).split_by_game(0.2, np.random.default_rng(0))
    assert len(set(validation.games)) == 2
    assert not set(training.games) & set(validation.games)


def test_training_reduces_the_loss(know_nothing):
    games = [play_game(know_nothing, SelfPlaySettings(), SEARCH, seed=1, game=game) for game in range(6)]
    samples = Samples.join(games)
    torch.manual_seed(0)
    settings = TrainingSettings(epochs=30, learning_rate=0.01, min_learning_rate=0.001, batch_size=32)
    history = train(Line4Net(TINY_MODEL), samples, samples, settings)
    assert history[-1]["train_loss"] < 0.9 * history[0]["train_loss"]


def test_onnx_gives_the_same_answers_as_pytorch(tiny_model, tiny_onnx, know_nothing):
    features = play_game(know_nothing, SelfPlaySettings(), SEARCH, seed=1, game=0).features
    inputs = features.astype(np.float32)
    with torch.no_grad():
        expected = tiny_model.eval()(torch.from_numpy(inputs))
    for actual, wanted in zip(OnnxNetwork(tiny_onnx)(inputs), expected, strict=True):
        np.testing.assert_allclose(actual, wanted.numpy(), atol=1e-5)


def test_tiny_weights_become_zero_and_others_stay():
    model = Line4Net(TINY_MODEL)
    weights = model.trunk[0].weight
    with torch.no_grad():
        weights[0] = 1e-39
        weights[1] = 0.5

    clear_tiny_weights(model)

    assert (weights[0] == 0).all()
    assert (weights[1] == 0.5).all()
