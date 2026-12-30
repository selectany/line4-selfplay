"""Save the network as ONNX and run it on the CPU, without PyTorch."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from line4_selfplay.game import FEATURES
from line4_selfplay.model import Line4Net

# The exporter warns about optional packages this project does not use.
logging.getLogger("torch.onnx").setLevel(logging.ERROR)


def export_onnx(model: Line4Net, path: Path) -> None:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    torch.onnx.export(
        model,
        (torch.zeros(2, FEATURES, device=device),),
        path,
        input_names=["features"],
        output_names=["policy", "value"],
        dynamic_shapes={"features": {0: torch.export.Dim("batch")}},
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    model.train(was_training)


class OnnxNetwork:
    """Single-threaded, because self-play already runs one process per core."""

    def __init__(self, path: Path) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def __call__(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        policy, value = self._session.run(None, {self._input: features})
        return policy, value.reshape(-1)
