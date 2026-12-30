"""Command line entry point: self-play, training, export and benchmark in a loop."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from line4_selfplay.config import BenchmarkSettings, Settings, load_settings
from line4_selfplay.evaluate import find_opponent, run_benchmark
from line4_selfplay.export import export_onnx
from line4_selfplay.model import Line4Net
from line4_selfplay.samples import Samples
from line4_selfplay.self_play import generate_games
from line4_selfplay.train import train


def run_training(settings: Settings, output: Path, start_from: Path | None = None) -> list[dict]:
    find_opponent()  # Fail now rather than after hours of self-play.
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(settings.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Line4Net(settings.model).to(device)
    if start_from:
        model.load_state_dict(torch.load(start_from, map_location=device, weights_only=True))
    print(f"Training on {device}, {sum(p.numel() for p in model.parameters()):,} parameters")
    export_onnx(model, output / "start.onnx")

    results: list[dict] = []
    splits: list[tuple[Samples, Samples]] = []
    current = output / "start.onnx"
    for number in range(1, settings.rounds + 1):
        print(f"\nRound {number} of {settings.rounds}")
        folder = output / f"round_{number:02d}"
        folder.mkdir(exist_ok=True)

        seed = settings.seed + 1000 * number
        samples = generate_games(current, settings.self_play, settings.search, seed)
        samples.save(folder / "samples.npz")

        rng = np.random.default_rng(seed)
        splits.append(samples.split_by_game(settings.training.validation_share, rng))
        splits = splits[-settings.training.window :]
        training, validation = (Samples.join(list(parts)) for parts in zip(*splits, strict=True))
        history = train(model, training.with_mirrors(), validation, settings.training)

        current = folder / "model.onnx"
        torch.save(model.state_dict(), folder / "model.pt")
        export_onnx(model, current)
        benchmark = run_benchmark(current, settings.benchmark)
        print(f"Benchmark: {benchmark['points']} points from {benchmark['games']} games")

        results.append(
            {"round": number, "positions": len(samples), "training": history, "benchmark": benchmark}
        )
        summary = {"settings": asdict(settings), "rounds": results}
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    best = max(results, key=lambda result: result["benchmark"]["points"])
    print(f"\nBest network: {output / f'round_{best["round"]:02d}' / 'model.onnx'}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(prog="line4-selfplay", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_command = commands.add_parser("train", help="train a network by self-play")
    train_command.add_argument("config", type=Path)
    train_command.add_argument("--output", type=Path, help="default: runs/<config name>")
    train_command.add_argument("--start-from", type=Path, help="continue from a model.pt file")

    benchmark_command = commands.add_parser("benchmark", help="measure an exported network")
    benchmark_command.add_argument("model", type=Path)

    arguments = parser.parse_args()
    if arguments.command == "train":
        output = arguments.output or Path("runs") / arguments.config.stem
        run_training(load_settings(arguments.config), output, arguments.start_from)
    else:
        print(json.dumps(run_benchmark(arguments.model, BenchmarkSettings()), indent=2))


if __name__ == "__main__":
    main()
