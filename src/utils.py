

from __future__ import annotations

import csv
import logging
import random
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)

PathLike = str | Path
History = Mapping[str, Sequence[float]] | Sequence[Mapping[str, float]]

HISTORY_COLUMNS = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc")
HISTORY_METRIC_COLUMNS = HISTORY_COLUMNS[1:]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch and enable deterministic cuDNN behavior."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("Set random seed to %d", seed)


def load_config(path: PathLike) -> dict:
    """Load a YAML configuration file and return it as a dictionary."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise TypeError(f"Expected a mapping at the top level of {config_path}")
    return config


def get_device() -> torch.device:
    """Return the CUDA device when available, otherwise the CPU device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    return device


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters in ``model``."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def get_l2_params(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Return the embedding and BiLSTM weights that receive L2 regularization.

    The selected tensors are ``embedding.weight`` (when trainable) and every
    two-dimensional parameter under ``model.lstm``. Biases and the output layer
    are intentionally excluded.
    """
    selected: list[tuple[str, nn.Parameter]] = []

    embedding = getattr(model, "embedding", None)
    if embedding is None or not hasattr(embedding, "weight"):
        raise AttributeError("Model must expose an embedding layer with a weight parameter")
    if embedding.weight.requires_grad:
        selected.append(("embedding.weight", embedding.weight))

    lstm = getattr(model, "lstm", None)
    if lstm is None:
        raise AttributeError("Model must expose an lstm attribute")
    for name, parameter in lstm.named_parameters():
        if parameter.requires_grad and parameter.ndim == 2:
            selected.append((f"lstm.{name}", parameter))

    for name, parameter in selected:
        logger.info("L2 parameter selected: %s shape=%s", name, tuple(parameter.shape))
    logger.info("Selected %d L2 tensors (%d scalars)", len(selected), sum(p.numel() for _, p in selected))
    return selected


def _ensure_parent(path: Path) -> None:
    """Create the parent directory of ``path`` if it does not already exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def save_predictions_npz(path: PathLike, y_true: ArrayLike, y_prob: ArrayLike) -> None:
    """Save binary labels and positive-class probabilities in the contract format."""
    output_path = Path(path)
    true_array = np.asarray(y_true, dtype=np.float64)
    prob_array = np.asarray(y_prob, dtype=np.float64)

    if true_array.ndim != 1 or prob_array.ndim != 1:
        raise ValueError("y_true and y_prob must be one-dimensional arrays")
    if true_array.shape != prob_array.shape:
        raise ValueError(
            f"y_true and y_prob length mismatch: {true_array.shape[0]} != {prob_array.shape[0]}"
        )
    if not np.all((prob_array >= 0.0) & (prob_array <= 1.0)):
        raise ValueError("y_prob must contain sigmoid probabilities in [0, 1], not logits")

    _ensure_parent(output_path)
    np.savez(output_path, y_true=true_array, y_prob=prob_array)
    logger.info("Saved predictions: %s (%d rows)", output_path, true_array.size)


def _normalise_history(history: History) -> list[dict[str, float | int]]:
    """Convert mapping-style or row-style history into rows with a 1-based epoch."""
    rows: list[dict[str, float | int]] = []

    if isinstance(history, Mapping):
        missing = [key for key in HISTORY_METRIC_COLUMNS if key not in history]
        if missing:
            raise KeyError(f"History is missing required columns: {missing}")
        lengths = {len(history[key]) for key in HISTORY_METRIC_COLUMNS}
        if len(lengths) > 1:
            raise ValueError("History columns have different lengths")
        row_count = lengths.pop() if lengths else 0
        for index in range(row_count):
            row: dict[str, float | int] = {"epoch": index + 1}
            for key in HISTORY_METRIC_COLUMNS:
                row[key] = history[key][index]
            rows.append(row)
        return rows

    if not isinstance(history, Sequence) or isinstance(history, (str, bytes)):
        raise TypeError("history must be a mapping of columns or a sequence of row mappings")

    for index, source_row in enumerate(history, start=1):
        if not isinstance(source_row, Mapping):
            raise TypeError("Each history row must be a mapping")
        missing = [key for key in HISTORY_METRIC_COLUMNS if key not in source_row]
        if missing:
            raise KeyError(f"History row {index} is missing required columns: {missing}")
        row = {"epoch": index}
        for key in HISTORY_METRIC_COLUMNS:
            row[key] = source_row[key]
        rows.append(row)
    return rows


def save_history_csv(path: PathLike, history: History) -> None:
    """Write training history with the exact contract columns and 1-based epochs."""
    output_path = Path(path)
    rows = _normalise_history(history)

    _ensure_parent(output_path)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved history: %s (%d epochs)", output_path, len(rows))


def save_checkpoint(model: nn.Module, path: PathLike) -> None:
    """Save a bare, complete model state dict compatible with ``load_state_dict``."""
    output_path = Path(path)
    _ensure_parent(output_path)
    torch.save(model.state_dict(), output_path)
    logger.info("Saved checkpoint: %s (%d tensors)", output_path, len(model.state_dict()))


def _self_test() -> None:
    """Exercise every utility with a tiny model and temporary output files."""

    class TinyLSTMCell(nn.Module):
        def __init__(self, input_size: int, hidden_size: int) -> None:
            super().__init__()
            self.weight_ih = nn.Parameter(torch.randn(4 * hidden_size, input_size))
            self.weight_hh = nn.Parameter(torch.randn(4 * hidden_size, hidden_size))
            self.bias = nn.Parameter(torch.randn(4 * hidden_size))

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            hidden_size = self.weight_hh.shape[1]
            recurrent_inputs = inputs[..., :hidden_size]
            gates = (
                nn.functional.linear(inputs, self.weight_ih, self.bias)
                + nn.functional.linear(recurrent_inputs, self.weight_hh)
            )
            _, _, cell_candidate, output_gate = gates.chunk(4, dim=-1)
            return torch.sigmoid(output_gate) * torch.tanh(cell_candidate)

    class TinyBiLSTM(nn.Module):
        def __init__(self, input_size: int, hidden_size: int) -> None:
            super().__init__()
            self.fwd_cell = TinyLSTMCell(input_size, hidden_size)
            self.bwd_cell = TinyLSTMCell(input_size, hidden_size)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            forward_states = self.fwd_cell(inputs)
            backward_states = self.bwd_cell(inputs.flip(1)).flip(1)
            return torch.cat([forward_states, backward_states], dim=-1)

    class TinyModel(nn.Module):
        def __init__(self, vocab_size: int, embedding_dim: int, hidden_size: int) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
            self.lstm = TinyBiLSTM(embedding_dim, hidden_size)
            self.fc = nn.Linear(2 * hidden_size, 1)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            sequence = self.lstm(self.embedding(inputs))
            return self.fc(sequence.mean(dim=1)).squeeze(-1)

    with tempfile.TemporaryDirectory(prefix="bilstm_utils_self_test_") as temporary_directory:
        output_root = Path(temporary_directory)
        set_seed(7)
        device = get_device()
        config_path = output_root / "config.yaml"
        config_path.write_text("dataset: yelp\nseeds: [42]\n", encoding="utf-8")
        loaded_config = load_config(config_path)
        if loaded_config.get("dataset") != "yelp":
            raise AssertionError("load_config did not return the expected mapping")
        logger.info("Verified config keys: %s", sorted(loaded_config))
        model = TinyModel(vocab_size=13, embedding_dim=6, hidden_size=3).to(device)

        random_inputs = torch.randint(0, 13, (5, 8), device=device)
        logits = model(random_inputs)
        logger.info("Tiny model logits shape: %s", tuple(logits.shape))
        logger.info("Trainable parameters: %d", count_parameters(model))
        l2_parameters = get_l2_params(model)
        if len(l2_parameters) != 5:
            raise AssertionError(f"Expected 5 L2 tensors, found {len(l2_parameters)}")

        y_true = np.random.default_rng(7).integers(0, 2, size=12)
        y_prob = torch.sigmoid(torch.randn(12)).cpu().numpy()
        predictions_path = output_root / "predictions" / "preds.npz"
        save_predictions_npz(predictions_path, y_true, y_prob)
        with np.load(predictions_path) as saved_predictions:
            if set(saved_predictions.files) != {"y_true", "y_prob"}:
                raise AssertionError(f"Unexpected npz keys: {saved_predictions.files}")
            logger.info(
                "Verified npz: keys=%s y_true=%s y_prob=%s",
                saved_predictions.files,
                saved_predictions["y_true"].shape,
                saved_predictions["y_prob"].shape,
            )

        history = {
            "epoch": [10, 11, 12],
            "train_loss": [0.91, 0.72, 0.51],
            "train_acc": [0.61, 0.72, 0.81],
            "val_loss": [0.89, 0.70, 0.55],
            "val_acc": [0.62, 0.71, 0.79],
        }
        history_path = output_root / "history" / "history.csv"
        save_history_csv(history_path, history)
        with history_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            saved_rows = list(reader)
        if reader.fieldnames != list(HISTORY_COLUMNS):
            raise AssertionError(f"Unexpected history columns: {reader.fieldnames}")
        if [int(row["epoch"]) for row in saved_rows] != [1, 2, 3]:
            raise AssertionError("History epochs were not regenerated from 1")
        logger.info("Verified history: columns=%s epochs=%s", reader.fieldnames, [row["epoch"] for row in saved_rows])

        checkpoint_path = output_root / "checkpoints" / "tiny.pt"
        save_checkpoint(model, checkpoint_path)
        loaded_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if tuple(loaded_state) != tuple(model.state_dict()):
            raise AssertionError("Checkpoint keys do not match the model state dict")
        logger.info("Verified checkpoint: %d state-dict tensors", len(loaded_state))
        logger.info("Self-test passed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    _self_test()