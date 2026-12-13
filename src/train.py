"""Train the Yelp BiLSTM or improved model with resumable PyTorch epochs."""

from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bilstm_model import build_model as build_bilstm_model
from src.dataset_loader import get_dataloaders
from src.utils import (
    count_parameters,
    get_device,
    get_l2_params,
    load_config,
    save_checkpoint,
    save_history_csv,
    save_predictions_npz,
    set_seed,
)

logger = logging.getLogger(__name__)

DATASET_NAME = "yelp"
DEFAULT_SEEDS = (42, 123, 2024)
DEFAULT_LR = 1e-4
DEFAULT_EPOCHS = 30
DEFAULT_L2 = 0.001
THRESHOLD = 0.5

ModelBuilder = Callable[[dict[str, Any], np.ndarray], nn.Module]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class SimulatedInterruption(RuntimeError):
    """Raised only by the self-test to emulate an interrupted training session."""


@dataclass(frozen=True)
class OutputPaths:
    """Files written for one model/dataset/seed run."""

    predictions: Path
    history: Path
    checkpoint: Path
    resume: Path


def _get_model_builder(model_name: str) -> ModelBuilder:
    """Return the model builder for a CLI model name."""
    if model_name == "bilstm":
        return build_bilstm_model
    if model_name == "improved":
        try:
            from src.improved_model import build_model as build_improved_model
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                "--model improved requires src/improved_model.py to expose "
                "build_model(cfg, emb_matrix)."
            ) from error
        if not callable(build_improved_model):
            raise RuntimeError(
                "src/improved_model.py exists but build_model is not callable."
            )
        return build_improved_model
    raise ValueError(f"Unknown model name: {model_name}")


def _output_paths(cfg: dict[str, Any], model_name: str, seed: int, suffix: str) -> OutputPaths:
    """Resolve all output paths from the config, with contract defaults."""
    paths_cfg = cfg.get("paths", {})
    models_dir = Path(paths_cfg.get("models_dir", "models"))
    checkpoint_dir = Path(paths_cfg.get("checkpoint_dir", models_dir))
    metrics_dir = Path(paths_cfg.get("metrics_dir", "results/metrics"))
    dataset_name = cfg.get("dataset", DATASET_NAME)
    stem = f"{model_name}_{dataset_name}_seed{seed}{suffix}"
    return OutputPaths(
        predictions=metrics_dir / f"{stem}.npz",
        history=metrics_dir / f"{stem}_history.csv",
        checkpoint=checkpoint_dir / f"{stem}.pt",
        resume=checkpoint_dir / "resume" / f"{stem}_resume.pt",
    )


def _resolve_l2_coefficient(cfg: dict[str, Any]) -> float:
    """Find the explicit L2 coefficient without using optimizer weight_decay."""
    training_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    for section, key in (
        (training_cfg, "l2"),
        (training_cfg, "l2_reg"),
        (model_cfg, "l2_reg"),
    ):
        if key in section:
            return float(section[key])
    return DEFAULT_L2


def _capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, torch CPU, and CUDA RNG state."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore RNG state saved in a resume checkpoint."""
    if not state:
        logger.warning("Resume checkpoint has no RNG state; continuing without it")
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    cuda_state = state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def _save_resume(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: list[dict[str, float | int]],
    path: Path,
    model_name: str,
    seed: int,
) -> None:
    """Save everything required to continue from the next epoch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "seed": seed,
            "epoch": epoch,
            "history": history,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": _capture_rng_state(),
        },
        path,
    )
    logger.info("Saved resume checkpoint: %s", path)


def _load_resume(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    model_name: str,
    seed: int,
    device: torch.device,
) -> tuple[int, list[dict[str, float | int]]]:
    """Restore a resume checkpoint and return the next epoch and history."""
    resume = torch.load(path, map_location=device, weights_only=False)
    if resume.get("model_name") not in (None, model_name):
        raise ValueError(
            f"Resume model mismatch: {resume.get('model_name')} != {model_name}"
        )
    if resume.get("seed") not in (None, seed):
        raise ValueError(f"Resume seed mismatch: {resume.get('seed')} != {seed}")

    model.load_state_dict(resume["model_state_dict"])
    optimizer.load_state_dict(resume["optimizer_state_dict"])
    history = list(resume.get("history", []))
    _restore_rng_state(resume.get("rng_state"))
    next_epoch = int(resume["epoch"]) + 1
    logger.info(
        "Resumed from %s at epoch %d; continuing at epoch %d",
        path,
        int(resume["epoch"]),
        next_epoch,
    )
    return next_epoch, history


def _steps(loader: DataLoader, max_batches: int | None) -> int:
    """Return the number of batches that will be processed."""
    return len(loader) if max_batches is None else min(len(loader), max_batches)


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    l2_params: Sequence[tuple[str, nn.Parameter]],
    l2_coefficient: float,
    max_batches: int | None,
    grad_clip: float | None,
    epoch: int,
    disable_tqdm: bool,
) -> tuple[float, float]:
    """Run one training epoch and return mean BCE loss and accuracy."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    progress = tqdm(
        loader,
        total=_steps(loader, max_batches),
        desc=f"train {epoch}",
        leave=False,
        disable=disable_tqdm,
    )

    for batch_index, (x, mask, y) in enumerate(progress):
        if max_batches is not None and batch_index >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x, mask).reshape(-1)
        bce_loss = criterion(logits, y)
        l2_penalty = l2_coefficient * sum(
            parameter.pow(2).sum() for _, parameter in l2_params
        )
        (bce_loss + l2_penalty).backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = y.size(0)
        total_loss += bce_loss.detach().item() * batch_size
        predictions = (torch.sigmoid(logits.detach()) >= THRESHOLD).float()
        total_correct += (predictions == y).sum().item()
        total_examples += batch_size
        progress.set_postfix(
            loss=f"{total_loss / total_examples:.4f}",
            acc=f"{total_correct / total_examples:.4f}",
        )

    if total_examples == 0:
        raise RuntimeError("Training loader produced no batches")
    return total_loss / total_examples, total_correct / total_examples


def _evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None,
    split: str,
    disable_tqdm: bool,
) -> tuple[float, float]:
    """Evaluate one split in eval mode and return mean loss and accuracy."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    progress = tqdm(
        loader,
        total=_steps(loader, max_batches),
        desc=split,
        leave=False,
        disable=disable_tqdm,
    )

    with torch.no_grad():
        for batch_index, (x, mask, y) in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x, mask).reshape(-1)
            loss = criterion(logits, y)
            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            predictions = (torch.sigmoid(logits) >= THRESHOLD).float()
            total_correct += (predictions == y).sum().item()
            total_examples += batch_size
            progress.set_postfix(
                loss=f"{total_loss / total_examples:.4f}",
                acc=f"{total_correct / total_examples:.4f}",
            )

    if total_examples == 0:
        raise RuntimeError(f"{split} loader produced no batches")
    return total_loss / total_examples, total_correct / total_examples


def _predict_test(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
    disable_tqdm: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return test labels and sigmoid probabilities for the final model."""
    model.eval()
    all_true: list[np.ndarray] = []
    all_prob: list[np.ndarray] = []
    progress = tqdm(
        loader,
        total=_steps(loader, max_batches),
        desc="test",
        leave=False,
        disable=disable_tqdm,
    )

    with torch.no_grad():
        for batch_index, (x, mask, y) in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            logits = model(
                x.to(device, non_blocking=True),
                mask.to(device, non_blocking=True),
            ).reshape(-1)
            all_true.append(y.numpy())
            all_prob.append(torch.sigmoid(logits).cpu().numpy())

    if not all_true:
        raise RuntimeError("Test loader produced no batches")
    return np.concatenate(all_true), np.concatenate(all_prob)


def _accuracy_from_probabilities(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute accuracy only; full metrics live in src/evaluate.py."""
    return float(((y_prob >= THRESHOLD).astype(int) == y_true.astype(int)).mean())


def _accuracy_from_predictions(path: Path) -> float:
    """Read a contract npz file and return its accuracy."""
    with np.load(path) as data:
        return _accuracy_from_probabilities(data["y_true"], data["y_prob"])


def _train_and_evaluate(
    cfg: dict[str, Any],
    seed: int,
    args: argparse.Namespace,
    model_name: str,
    device: torch.device,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    paths: OutputPaths,
    disable_tqdm: bool = False,
    interrupt_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Train all epochs, save contract artifacts, and test once."""
    training_cfg = cfg.get("training", {})
    epochs = (
        int(args.epochs)
        if args.epochs is not None
        else int(training_cfg.get("epochs", DEFAULT_EPOCHS))
    )
    if epochs < 1:
        raise ValueError("epochs must be at least 1")

    lr = float(training_cfg.get("lr", DEFAULT_LR))
    optimizer_cfg = training_cfg.get("optimizer_params", {})
    alpha = float(optimizer_cfg.get("alpha", 0.9))
    eps = float(optimizer_cfg.get("eps", 1e-7))
    l2_coefficient = _resolve_l2_coefficient(cfg)
    grad_clip_value = (
        training_cfg.get("grad_clip")
        or training_cfg.get("clip_grad_norm")
        or training_cfg.get("max_grad_norm")
    )
    grad_clip = float(grad_clip_value) if grad_clip_value is not None else None

    parameter_count = count_parameters(model)
    logger.info(
        "Seed %d | model=%s | device=%s | trainable parameters=%d",
        seed,
        model_name,
        device,
        parameter_count,
    )
    logger.info(
        "Training setup | epochs=%d lr=%g alpha=%g eps=%g batch_size=%s l2=%g",
        epochs,
        lr,
        alpha,
        eps,
        training_cfg.get("batch_size", 64),
        l2_coefficient,
    )
    if "weight_decay" in training_cfg:
        logger.info(
            "Ignoring training.weight_decay=%s; using explicit L2 coefficient %g",
            training_cfg["weight_decay"],
            l2_coefficient,
        )
    if grad_clip is not None:
        logger.info("Gradient clipping enabled at %g", grad_clip)

    l2_params = get_l2_params(model)
    logger.info(
        "L2 penalty uses %d tensors at coefficient %g",
        len(l2_params),
        l2_coefficient,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.RMSprop(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
        alpha=alpha,
        eps=eps,
        weight_decay=0.0,
    )

    history: list[dict[str, float | int]] = []
    start_epoch = 1
    if args.resume:
        if paths.resume.exists():
            start_epoch, history = _load_resume(
                paths.resume,
                model,
                optimizer,
                model_name,
                seed,
                device,
            )
        else:
            logger.info("No resume file at %s; starting fresh", paths.resume)
    else:
        logger.info("Starting fresh; resume checkpoints will be written to %s", paths.resume)

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            l2_params,
            l2_coefficient,
            args.max_batches,
            grad_clip,
            epoch,
            disable_tqdm,
        )
        val_loss, val_acc = _evaluate_epoch(
            model,
            val_loader,
            criterion,
            device,
            args.max_batches,
            "val",
            disable_tqdm,
        )
        elapsed = time.perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        logger.info(
            "Epoch %d/%d | train_loss=%.4f train_acc=%.4f | "
            "val_loss=%.4f val_acc=%.4f | %.1fs",
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            elapsed,
        )
        _save_resume(
            model,
            optimizer,
            epoch,
            history,
            paths.resume,
            model_name,
            seed,
        )
        if interrupt_after_epoch is not None and epoch >= interrupt_after_epoch:
            raise SimulatedInterruption(f"Simulated interruption after epoch {epoch}")

    if start_epoch > epochs:
        logger.info(
            "Resume already reached epoch %d; proceeding directly to the final test",
            epochs,
        )

    save_checkpoint(model, paths.checkpoint)
    save_history_csv(paths.history, history)
    y_true, y_prob = _predict_test(
        model,
        test_loader,
        device,
        args.max_batches,
        disable_tqdm,
    )
    test_accuracy = _accuracy_from_probabilities(y_true, y_prob)
    save_predictions_npz(paths.predictions, y_true, y_prob)

    if paths.resume.exists():
        paths.resume.unlink()
        logger.info("Deleted resume checkpoint after successful completion: %s", paths.resume)

    logger.info(
        "Finished seed %d | test accuracy=%.4f | checkpoint=%s",
        seed,
        test_accuracy,
        paths.checkpoint,
    )
    return {
        "seed": seed,
        "accuracy": test_accuracy,
        "parameters": parameter_count,
        "history": history,
        "paths": paths,
    }


def _run_real_seed(
    cfg: dict[str, Any],
    seed: int,
    args: argparse.Namespace,
    model_name: str,
    device: torch.device,
) -> dict[str, Any]:
    """Build real loaders/model and run or skip one seed."""
    paths = _output_paths(cfg, model_name, seed, args.out_suffix)
    if args.resume and paths.predictions.exists():
        accuracy = _accuracy_from_predictions(paths.predictions)
        if paths.resume.exists():
            paths.resume.unlink()
            logger.info("Removed stale resume checkpoint: %s", paths.resume)
        logger.info(
            "Seed %d is already complete at %s; skipping (test accuracy=%.4f)",
            seed,
            paths.predictions,
            accuracy,
        )
        return {
            "seed": seed,
            "accuracy": accuracy,
            "parameters": None,
            "history": [],
            "paths": paths,
            "skipped": True,
        }

    builder = _get_model_builder(model_name)
    set_seed(seed)
    logger.info("Starting seed %d with model=%s", seed, model_name)
    train_loader, val_loader, test_loader, emb_matrix, _ = get_dataloaders(cfg, seed)
    logger.info(
        "Batches | train=%d val=%d test=%d",
        len(train_loader),
        len(val_loader),
        len(test_loader),
    )
    model = builder(cfg, emb_matrix).to(device)
    return _train_and_evaluate(
        cfg,
        seed,
        args,
        model_name,
        device,
        model,
        train_loader,
        val_loader,
        test_loader,
        paths,
    )


def _log_all_seeds_summary(results: Sequence[dict[str, Any]]) -> None:
    """Log mean and sample standard deviation of test accuracy."""
    accuracies = [float(result["accuracy"]) for result in results]
    mean_accuracy = float(np.mean(accuracies))
    std_accuracy = float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0
    parameter_counts = [
        int(result["parameters"])
        for result in results
        if result.get("parameters") is not None
    ]
    if parameter_counts:
        parameter_text = str(parameter_counts[0])
    else:
        parameter_text = "unavailable (all seeds skipped)"
    logger.info(
        "All-seeds summary | n=%d | test accuracy = %.4f +/- %.4f "
        "(%.2f%% +/- %.2f%%) | trainable parameters = %s",
        len(results),
        mean_accuracy,
        std_accuracy,
        mean_accuracy * 100.0,
        std_accuracy * 100.0,
        parameter_text,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/new_dataset.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--model", choices=("bilstm", "improved"), default="bilstm")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-suffix", default="")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be at least 1")
    return args


def _make_fake_loader(
    size: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
    vocab_size: int = 32,
    max_len: int = 6,
) -> DataLoader:
    """Create a tiny synthetic loader for the train.py self-test."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab_size, (size, max_len))
    mask = (x != 0).float()
    y = torch.randint(0, 2, (size,)).float()
    return DataLoader(
        TensorDataset(x, mask, y),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def _self_test() -> None:
    """Run the full training loop against synthetic data in a temp directory."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="train_self_test_") as temporary_directory:
        root = Path(temporary_directory)
        set_seed(7)
        device = torch.device("cpu")
        cfg: dict[str, Any] = {
            "model": {
                "hidden_size": 4,
                "emb_dropout": 0.0,
                "dropout": 0.0,
                "recurrent_dropout": 0.0,
            },
            "embedding": {"freeze": False},
            "training": {
                "lr": 0.001,
                "epochs": 2,
                "batch_size": 8,
                "optimizer_params": {"alpha": 0.9, "eps": 1e-7},
                "l2": 0.001,
            },
            "paths": {
                "metrics_dir": str(root / "results" / "metrics"),
                "models_dir": str(root / "models"),
            },
        }
        builder = _get_model_builder("bilstm")
        footprint = np.random.default_rng(0).normal(size=(32, 8)).astype(np.float32)
        paths = _output_paths(cfg, "bilstm", 7, "_selftest")
        first_args = argparse.Namespace(
            model="bilstm",
            seed=7,
            epochs=2,
            max_batches=None,
            resume=False,
            out_suffix="_selftest",
        )

        model = builder(cfg, footprint).to(device)
        try:
            _train_and_evaluate(
                cfg,
                7,
                first_args,
                "bilstm",
                device,
                model,
                _make_fake_loader(32, 8, True, 7),
                _make_fake_loader(8, 8, False, 8),
                _make_fake_loader(8, 8, False, 9),
                paths,
                disable_tqdm=True,
                interrupt_after_epoch=2,
            )
        except SimulatedInterruption:
            logger.info("Self-test interruption raised as expected")
        else:
            raise AssertionError("Self-test did not simulate an interruption")

        if not paths.resume.exists():
            raise AssertionError("Resume checkpoint was not written after epoch 2")
        resume = torch.load(paths.resume, map_location="cpu", weights_only=False)
        if int(resume["epoch"]) != 2 or len(resume["history"]) != 2:
            raise AssertionError("Resume checkpoint does not contain two completed epochs")
        for key in (
            "model_state_dict",
            "optimizer_state_dict",
            "epoch",
            "history",
            "rng_state",
        ):
            if key not in resume:
                raise AssertionError(f"Resume checkpoint missing key: {key}")
        logger.info("Verified resume checkpoint after epoch 2")

        set_seed(7)
        second_args = argparse.Namespace(
            model="bilstm",
            seed=7,
            epochs=3,
            max_batches=None,
            resume=True,
            out_suffix="_selftest",
        )
        resumed_model = builder(cfg, footprint).to(device)
        result = _train_and_evaluate(
            cfg,
            7,
            second_args,
            "bilstm",
            device,
            resumed_model,
            _make_fake_loader(32, 8, True, 7),
            _make_fake_loader(8, 8, False, 8),
            _make_fake_loader(8, 8, False, 9),
            paths,
            disable_tqdm=True,
        )

        with np.load(paths.predictions) as predictions:
            if set(predictions.files) != {"y_true", "y_prob"}:
                raise AssertionError(f"Unexpected npz keys: {predictions.files}")
            if predictions["y_true"].shape != predictions["y_prob"].shape:
                raise AssertionError("Prediction arrays have different shapes")
        logger.info("Verified npz keys: y_true, y_prob")

        with paths.history.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        expected_columns = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
        if reader.fieldnames != expected_columns:
            raise AssertionError(f"Unexpected history columns: {reader.fieldnames}")
        if [int(row["epoch"]) for row in rows] != [1, 2, 3]:
            raise AssertionError(f"History did not continue to epoch 3: {rows}")
        logger.info("Verified history columns and epochs 1,2,3")

        loaded_state = torch.load(
            paths.checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        if tuple(loaded_state) != tuple(resumed_model.state_dict()):
            raise AssertionError("Final checkpoint keys do not match the model")
        if paths.resume.exists():
            raise AssertionError("Resume checkpoint was not deleted after success")
        logger.info("Verified final state_dict checkpoint and resume cleanup")

        skipped = _run_real_seed(cfg, 7, second_args, "bilstm", device)
        if not skipped.get("skipped"):
            raise AssertionError("Completed seed was not skipped with --resume")
        if abs(float(skipped["accuracy"]) - float(result["accuracy"])) > 1e-12:
            raise AssertionError("Skipped-seed accuracy does not match saved predictions")
        logger.info("Verified completed-seed skip behavior with --resume")
        logger.info("Self-test passed | test_accuracy=%.4f", float(result["accuracy"]))


def main() -> None:
    """Run the CLI."""
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.selftest:
        _self_test()
        return

    cfg = load_config(args.config)
    device = get_device()
    seeds = (
        [int(seed) for seed in cfg.get("seeds", DEFAULT_SEEDS)]
        if args.all_seeds
        else [args.seed]
    )
    results = [
        _run_real_seed(cfg, seed, args, args.model, device)
        for seed in seeds
    ]
    if args.all_seeds:
        _log_all_seeds_summary(results)


if __name__ == "__main__":
    main()