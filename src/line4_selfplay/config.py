"""Typed settings, loaded from a YAML file. Unknown keys are rejected."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelSettings:
    channels: int = 80
    blocks: int = 8
    policy_hidden: int = 192
    value_hidden: int = 160


@dataclass(frozen=True)
class SearchSettings:
    simulations: int = 32
    candidates: int = 8
    c_puct: float = 1.25
    c_visit: float = 50.0
    c_scale: float = 1.0


@dataclass(frozen=True)
class SelfPlaySettings:
    games: int = 5000
    workers: int = 8
    # Each game starts after this many random moves, for variety.
    random_moves_min: int = 2
    random_moves_max: int = 12


@dataclass(frozen=True)
class TrainingSettings:
    # Learn from the games of this many latest rounds, so old lessons are not forgotten.
    window: int = 1
    epochs: int = 3
    batch_size: int = 256
    learning_rate: float = 1e-4
    min_learning_rate: float = 5e-5
    weight_decay: float = 2.2e-4
    label_smoothing: float = 0.005
    value_loss_weight: float = 0.2
    gradient_clip: float = 1.0
    validation_share: float = 0.1


@dataclass(frozen=True)
class BenchmarkSettings:
    depths: tuple[int, ...] = (4, 5, 6)
    games_per_depth: int = 96
    seed: int = 1


@dataclass(frozen=True)
class Settings:
    rounds: int = 1
    seed: int = 42
    model: ModelSettings = field(default_factory=ModelSettings)
    search: SearchSettings = field(default_factory=SearchSettings)
    self_play: SelfPlaySettings = field(default_factory=SelfPlaySettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    benchmark: BenchmarkSettings = field(default_factory=BenchmarkSettings)


_SECTIONS = {
    "model": ModelSettings,
    "search": SearchSettings,
    "self_play": SelfPlaySettings,
    "training": TrainingSettings,
    "benchmark": BenchmarkSettings,
}


def load_settings(path: str | Path) -> Settings:
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for name, section in _SECTIONS.items():
        if name in values:
            values[name] = section(**values[name])
    return Settings(**values)
