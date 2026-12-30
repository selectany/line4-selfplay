from pathlib import Path

import numpy as np
import pytest
import torch

from line4_selfplay.config import ModelSettings
from line4_selfplay.export import export_onnx
from line4_selfplay.game import COLUMNS
from line4_selfplay.model import Line4Net

TINY_MODEL = ModelSettings(channels=4, blocks=1, policy_hidden=8, value_hidden=8)


@pytest.fixture(scope="session")
def tiny_model() -> Line4Net:
    torch.manual_seed(0)
    return Line4Net(TINY_MODEL)


@pytest.fixture(scope="session")
def tiny_onnx(tiny_model: Line4Net, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("model") / "model.onnx"
    export_onnx(tiny_model, path)
    return path


@pytest.fixture
def know_nothing():
    """A network without any opinion: equal scores and a neutral value."""
    return lambda features: (np.zeros((len(features), COLUMNS)), np.zeros(len(features)))
