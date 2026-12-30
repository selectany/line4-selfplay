"""Supervised step: teach the network the answers found by the search."""

from __future__ import annotations

import copy

import torch
from torch.nn import functional

from line4_selfplay.config import TrainingSettings
from line4_selfplay.game import COLUMNS
from line4_selfplay.model import Line4Net
from line4_selfplay.samples import Samples

TINY = 1e-20

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def train(
    model: Line4Net, training: Samples, validation: Samples, settings: TrainingSettings
) -> list[dict[str, float]]:
    """Train in place and keep the weights of the epoch with the best validation loss."""
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    train_data, validation_data = _to_tensors(training, device), _to_tensors(validation, device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings.epochs, eta_min=settings.min_learning_rate
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history: list[dict[str, float]] = []
    best_loss, best_weights = float("inf"), None
    for epoch in range(1, settings.epochs + 1):
        model.train()
        order = torch.randperm(len(training), device=device)
        total = torch.zeros((), device=device)
        for indices in order.split(settings.batch_size):
            if len(indices) < 2:
                continue  # Batch normalization needs at least two samples.
            batch = tuple(tensor[indices] for tensor in train_data)
            with torch.autocast(device.type, enabled=use_amp):
                policy, value = model(batch[0].float())
            loss = sum_losses(policy, value, batch, settings)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach() * len(indices)
        scheduler.step()

        validation_loss = _validate(model, validation_data, settings)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total.item() / len(training), 4),
                "validation_loss": round(validation_loss, 4),
            }
        )
        print(f"epoch {epoch}: train {history[-1]['train_loss']}, validation {validation_loss:.4f}")
        if validation_loss < best_loss:
            best_loss, best_weights = validation_loss, copy.deepcopy(model.state_dict())

    if best_weights is None:
        raise RuntimeError("Training diverged: the validation loss is not a number.")
    model.load_state_dict(best_weights)
    clear_tiny_weights(model)
    return history


@torch.no_grad()
def clear_tiny_weights(model: Line4Net) -> None:
    """Set weights that no longer matter to exactly zero.

    Weight decay shrinks unused weights forever. Once they are too small for normal
    floating point numbers, the network runs about ten times slower on a CPU.
    """
    for tensor in model.state_dict().values():
        if tensor.is_floating_point():
            tensor[tensor.abs() < TINY] = 0


def sum_losses(
    policy: torch.Tensor, value: torch.Tensor, batch: Batch, settings: TrainingSettings
) -> torch.Tensor:
    """Cross-entropy against the search policy plus squared error against the result."""
    features, target_policy, target_value = batch
    legal = features[:, -COLUMNS:].bool()
    log_policy = functional.log_softmax(policy.float().masked_fill(~legal, -1e9), dim=1)
    uniform = legal / legal.sum(dim=1, keepdim=True)
    target = torch.lerp(target_policy, uniform, settings.label_smoothing)
    policy_loss = -(target * log_policy).sum(dim=1).mean()
    return policy_loss + settings.value_loss_weight * functional.mse_loss(value.float(), target_value)


@torch.no_grad()
def _validate(model: Line4Net, data: Batch, settings: TrainingSettings) -> float:
    model.eval()
    total = 0.0
    for batch in zip(*(tensor.split(4096) for tensor in data), strict=True):
        policy, value = model(batch[0].float())
        total += sum_losses(policy, value, batch, settings).item() * len(batch[2])
    return total / len(data[2])


def _to_tensors(samples: Samples, device: torch.device) -> Batch:
    arrays = (samples.features, samples.policies, samples.values)
    return tuple(torch.from_numpy(array.copy()).to(device) for array in arrays)
