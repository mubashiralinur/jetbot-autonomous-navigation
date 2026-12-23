"""Measure a checkpoint: accuracy, per-class metrics and a confusion matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import SPLIT_NAMES, load_folder, load_split, make_loader
from .model import load_checkpoint
from .policy import CLASS_NAMES


def count_errors(predictions: torch.Tensor, labels: torch.Tensor) -> int:
    """Count wrong predictions.

    The 2022 code summed `abs(labels - predictions)`, which counts a mix-up of
    class 0 and class 2 as two errors.
    """
    return int((predictions != labels).sum())


def predict_loader(model: nn.Module, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    """Return predicted and true classes, with dropout and gradients off."""
    device = next(model.parameters()).device
    model.eval()
    predictions, labels = [], []
    with torch.no_grad():
        for images, batch_labels in loader:
            predictions.append(model(images.to(device)).argmax(dim=1).cpu())
            labels.append(batch_labels)
    return torch.cat(predictions), torch.cat(labels)


def compute_metrics(predictions: torch.Tensor, labels: torch.Tensor) -> dict:
    """Rows of the confusion matrix are true classes, columns are predictions."""
    n = len(CLASS_NAMES)
    matrix = torch.bincount(labels * n + predictions, minlength=n * n).reshape(n, n)
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        correct, actual, predicted = (
            int(matrix[i, i]),
            int(matrix[i].sum()),
            int(matrix[:, i].sum()),
        )
        per_class[name] = {
            "images": actual,
            "precision": round(correct / predicted, 4) if predicted else None,
            "recall": round(correct / actual, 4) if actual else None,
        }
    f1 = [
        2 * int(matrix[i, i]) / max(1, int(matrix[i].sum() + matrix[:, i].sum())) for i in range(n)
    ]
    errors = count_errors(predictions, labels)
    return {
        "images": len(labels),
        "errors": errors,
        "accuracy": round(1 - errors / len(labels), 4),
        "macro_f1": round(sum(f1) / n, 4),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def format_metrics(metrics: dict) -> str:
    lines = [
        f"accuracy: {metrics['accuracy']:.4f} "
        f"({metrics['images'] - metrics['errors']} of {metrics['images']} images)",
        f"macro F1: {metrics['macro_f1']:.4f}",
        "",
        "class      precision  recall  images",
    ]
    for name, row in metrics["per_class"].items():
        precision = "n/a" if row["precision"] is None else f"{row['precision']:.3f}"
        recall = "n/a" if row["recall"] is None else f"{row['recall']:.3f}"
        lines.append(f"{name:<10} {precision:>9}  {recall:>6}  {row['images']:>6}")
    lines += ["", "confusion matrix (rows: true class, columns: predicted class)"]
    lines.append(" " * 10 + "".join(f"{name:>9}" for name in CLASS_NAMES))
    for name, row in zip(CLASS_NAMES, metrics["confusion_matrix"]):
        lines.append(f"{name:<10}" + "".join(f"{value:>9}" for value in row))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="folder with blocked, free and stop folders")
    parser.add_argument("--checkpoint", required=True, help="best_model.pth from the train command")
    parser.add_argument(
        "--split",
        default="test",
        choices=[*SPLIT_NAMES, "all"],
        help="'all' uses every image, for a folder the model was not trained on",
    )
    parser.add_argument("--output", help="also write the metrics to this JSON file")
    args = parser.parse_args(argv)

    folder = load_folder(args.data)
    if args.split == "all":
        indices = list(range(len(folder)))
    else:
        indices = load_split(Path(args.checkpoint).with_name("split.json"), folder, args.split)
    model, _ = load_checkpoint(args.checkpoint)
    metrics = compute_metrics(*predict_loader(model, make_loader(folder, indices, training=False)))
    print(f"split: {args.split}")
    print(format_metrics(metrics))
    if args.output:
        Path(args.output).write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
