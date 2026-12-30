"""Record real examples from a finished training run for the interactive guide.

Usage: python docs/make_data.py runs/full
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from line4_selfplay.config import BenchmarkSettings, ModelSettings, SearchSettings, TrainingSettings
from line4_selfplay.evaluate import Opponent, benchmark_opening, choose_move, run_benchmark
from line4_selfplay.export import OnnxNetwork
from line4_selfplay.game import COLUMNS, FIRST, ROWS, SECOND, Position
from line4_selfplay.model import Line4Net
from line4_selfplay.samples import Samples
from line4_selfplay.search import GumbelSearch, Node
from line4_selfplay.train import train

OPPONENT_DEPTH = 4
MIN_GAME_LENGTH = 20
CELLS = ROWS * COLUMNS
SHOWN_DETECTORS = 8  # of the 80 in every layer
LEARNING_STAGES = (0, 8, 32, 128, 512, 2048)  # training batches seen
LEARNING_ROUNDS = 3
HELD_OUT_GAMES = 200


class RecordingSearch(GumbelSearch):
    """Remembers every simulation: the imagined moves and the statistics after it."""

    def __init__(self, *arguments) -> None:
        super().__init__(*arguments)
        self.steps: list[dict] = []

    def _simulate(self, root: Node, first: int) -> None:
        before = _count_visits(root)
        super()._simulate(root, first)
        line, node = [], root
        while node is not None:
            old = before.get(id(node), [0] * len(node.moves))
            changed = [i for i, visits in enumerate(node.visits) if visits > old[i]]
            if not changed:
                break
            line.append(node.moves[changed[0]])
            node = node.children[changed[0]]
        self.steps.append(
            {
                "line": line,
                "visits": list(root.visits),
                "values": [round(root.mean_value(i), 3) for i in range(len(root.moves))],
            }
        )


def _count_visits(node: Node | None) -> dict[int, list[int]]:
    if node is None:
        return {}
    counts = {id(node): list(node.visits)}
    for child in node.children:
        counts |= _count_visits(child)
    return counts


def record_search(network: OnnxNetwork) -> dict:
    """Find a position where the search corrects the network and a deep opponent agrees."""
    with Opponent(depth=9) as judge:
        for game in range(1000):
            position = benchmark_opening(seed=7, depth=0, game=game)
            discs = sum(cell != "." for row in position.to_rows() for cell in row)
            if discs < 6 or position.winning_moves(FIRST) or position.winning_moves(SECOND):
                continue
            moves = position.legal_moves()
            logits = network(position.features()[None])[0][0][moves]
            guess = np.exp(logits - logits.max())
            guess /= guess.sum()
            search = RecordingSearch(network, SearchSettings(), np.random.default_rng(game))
            result = search.run(position)
            first_guess = moves[int(guess.argmax())]
            if result.move != first_guess and result.move == judge.choose_move(position):
                return {
                    "rows": position.to_rows(),
                    "toMove": position.to_move,
                    "moves": moves,
                    "guess": [round(float(p), 4) for p in guess],
                    "improved": [round(float(result.policy[move]), 4) for move in moves],
                    "steps": search.steps,
                    "chosen": result.move,
                }
    raise RuntimeError("No suitable position found.")


def play_opponent(network: OnnxNetwork, opening: Position) -> dict:
    """The network moves first after the opening."""
    position, moves, network_player = opening, [], opening.to_move
    with Opponent(OPPONENT_DEPTH) as opponent:
        while not position.is_over:
            ours = position.to_move == network_player
            move = choose_move(network, position) if ours else opponent.choose_move(position)
            position = position.play(move)
            moves.append(move)
    return {"moves": moves, "result": position.winner * network_player}


def record_games(networks: list[tuple[int, OnnxNetwork]]) -> dict:
    """One opening that the untrained network loses and the final one wins."""
    for game in range(1000):
        opening = benchmark_opening(seed=11, depth=0, game=game)
        first, last = (play_opponent(networks[i][1], opening) for i in (0, -1))
        if first["result"] < 0 < last["result"] and len(last["moves"]) >= MIN_GAME_LENGTH:
            middle = [(number, play_opponent(network, opening)) for number, network in networks[1:-1]]
            games = [(networks[0][0], first), *middle, (networks[-1][0], last)]
            return {
                "rows": opening.to_rows(),
                "toMove": opening.to_move,
                "games": [{"round": number, **record} for number, record in games],
            }
    raise RuntimeError("No suitable opening found.")


def find_blocks(samples: Samples) -> list[int]:
    """Positions where the player to move has one good move: stop the opponent from winning."""
    found = []
    for index in np.flatnonzero(samples.games < HELD_OUT_GAMES):
        position = _to_position(samples.features[index])
        blocks = position.winning_moves(SECOND)
        if (
            len(blocks) == 1
            and not position.winning_moves(FIRST)
            and samples.policies[index][blocks[0]] > 0.9
        ):
            found.append(int(index))
    return found


def record_learning(training: Samples, samples: Samples) -> dict:
    """Train a fresh network and test it on blocks from games kept out of its training."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = replace(TrainingSettings(), epochs=1, learning_rate=0.001)
    torch.manual_seed(1)
    model = Line4Net(ModelSettings()).to(device)
    pool = training.with_mirrors()
    order = np.random.default_rng(1).permutation(len(pool))
    blocks = find_blocks(samples)
    tests = torch.from_numpy(samples.features[blocks].astype(np.float32)).to(device)
    answers = samples.policies[blocks].argmax(axis=1)

    snapshots, shares, seen = [], [], 0
    for batches in LEARNING_STAGES:
        chosen = order[seen * settings.batch_size : batches * settings.batch_size]
        if len(chosen):
            part = Samples(*(array[chosen] for array in vars(pool).values()))
            train(model, part, part, settings)
        seen = batches
        snapshots.append(copy.deepcopy(model).eval())
        with torch.no_grad():
            shares.append(snapshots[-1](tests)[0].softmax(dim=1).cpu().numpy())

    lesson = _clearest_lesson(samples, blocks, shares[-1][np.arange(len(blocks)), answers])
    features = samples.features[lesson.pop("index")]
    stages = [
        {
            "examples": min(batches * settings.batch_size, len(pool)),
            "blocksFound": round(float((share.argmax(axis=1) == answers).mean()), 3),
            **_look_inside(snapshot, features, device),
        }
        for batches, share, snapshot in zip(LEARNING_STAGES, shares, snapshots, strict=True)
    ]
    return {"lesson": lesson, "learning": stages, "blocks": len(blocks)}


def _clearest_lesson(samples: Samples, blocks: list[int], confidence: np.ndarray) -> dict:
    """The block the trained network is most sure about, in a won game of moderate length."""
    for index in np.array(blocks)[np.argsort(-confidence)]:
        game = np.flatnonzero(samples.games == samples.games[index])
        turn = int(index - game[0])
        if samples.values[index] != 1 or not 16 <= len(game) <= 34 or turn < 6:
            continue
        # The player of the chosen position is FIRST; earlier positions alternate.
        first_mover = FIRST if turn % 2 == 0 else SECOND
        boards = [
            _to_position(samples.features[i]).cells * first_mover * (-1) ** n for n, i in enumerate(game)
        ]
        moves = [int(np.argwhere(after != before)[0][1]) for before, after in pairwise(boards)]
        return {
            "index": index,
            "rows": Position(boards[0]).to_rows(),
            "toMove": first_mover,
            "moves": [*moves, int(samples.policies[game[-1]].argmax())],
            "turn": turn,
            "policy": [round(float(p), 4) for p in samples.policies[index]],
            "value": 1,
        }
    raise RuntimeError("No suitable self-play game found.")


def _to_position(features: np.ndarray) -> Position:
    own, other = features[: 2 * CELLS].reshape(2, ROWS, COLUMNS).astype(np.int8)
    return Position(own - other)


@torch.no_grad()
def _look_inside(model: Line4Net, features: np.ndarray, device: torch.device) -> dict:
    """The answers, and how active an evenly spaced sample of every layer is."""
    model.eval()
    watched = [*list(model.trunk)[2:], model.policy_head[1], model.value_head[1]]
    activity: list[np.ndarray] = []
    hooks = [
        layer.register_forward_hook(
            lambda _module, _inputs, output: (
                activity.append(output[0].flatten(1).mean(dim=1).cpu().numpy())
                if output.dim() == 4
                else activity.append(output[0].cpu().numpy())
            )
        )
        for layer in watched
    ]
    policy, value = model(torch.from_numpy(features[None].astype(np.float32)).to(device))
    for hook in hooks:
        hook.remove()
    legal = torch.from_numpy(features[-COLUMNS:].astype(bool)).to(device)
    shares = policy[0].masked_fill(~legal, -torch.inf).softmax(dim=0)
    return {
        "layers": [_sample(layer, SHOWN_DETECTORS) for layer in activity[:-2]],
        "policyHead": _sample(activity[-2], 6),
        "valueHead": _sample(activity[-1], 3),
        "policy": [round(p, 4) for p in shares.tolist()],
        "value": round(value.item(), 3),
    }


def _sample(activity: np.ndarray, count: int) -> list[float]:
    chosen = activity[:: len(activity) // count][:count]
    return [round(float(level), 2) for level in chosen / max(chosen.max(), 1e-9)]


def main(run: Path) -> None:
    rounds = json.loads((run / "summary.json").read_text(encoding="utf-8"))["rounds"]
    untrained = run_benchmark(run / "start.onnx", BenchmarkSettings())
    scores = [untrained] + [entry["benchmark"] for entry in rounds]
    best = max(range(1, len(scores)), key=lambda number: scores[number]["points"])
    middle = (best + 1) // 2
    paths = {0: run / "start.onnx"} | {n: run / f"round_{n:02d}" / "model.onnx" for n in (middle, best)}
    networks = [(number, OnnxNetwork(path)) for number, path in paths.items()]
    recent = [
        Samples.load(run / f"round_{number:02d}" / "samples.npz")
        for number in range(max(1, best - LEARNING_ROUNDS + 1), best + 1)
    ]
    samples = recent.pop()
    keep = samples.games >= HELD_OUT_GAMES
    training = Samples.join([*recent, Samples(*(array[keep] for array in vars(samples).values()))])
    data = {
        **record_learning(training, samples),
        "progress": [
            {"round": n, "wins": s["wins"], "draws": s["draws"], "losses": s["losses"], "points": s["points"]}
            for n, s in enumerate(scores)
        ],
        "search": record_search(networks[-1][1]),
        "match": record_games(networks),
    }
    target = Path(__file__).with_name("data.js")
    target.write_text(f"window.LINE4_DATA = {json.dumps(data)};\n", encoding="utf-8")
    print(f"Wrote {target}, best round: {best}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
