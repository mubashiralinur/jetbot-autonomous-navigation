"""Train a network on a folder of blocked, free and stop images."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .data import load_folder, make_loader, save_split, split_folder
from .evaluate import compute_metrics, format_metrics, predict_loader
from .model import ARCHITECTURES, build_model, load_checkpoint, save_checkpoint
from .policy import CLASS_NAMES


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(data: str, output: str, config: dict, device: str = "cpu") -> dict:
    """Train, keep the best validation checkpoint and score it once on the test split."""
    settings, split_settings = config["train"], config["data"]
    # The split seed stays fixed when `train.seed` changes, so all runs share the same images.
    seed_everything(settings.get("seed", split_settings["seed"]))
    folder = load_folder(data)
    split = split_folder(folder, **split_settings)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    save_split(out / "split.json", folder, split)
    print("images: " + ", ".join(f"{name} {len(split[name])}" for name in split))

    loaders = {
        name: make_loader(
            folder, split[name], name == "train", settings["batch_size"], settings["num_workers"]
        )
        for name in split
    }
    arch = settings.get("arch", "alexnet")
    model = build_model(len(CLASS_NAMES), settings["pretrained"], arch).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        trainable, lr=settings["learning_rate"], momentum=settings["momentum"]
    )

    checkpoint = out / "best_model.pth"
    best_accuracy, best_epoch, history = -1.0, 0, []
    for epoch in range(1, settings["epochs"] + 1):
        start, total_loss = time.time(), 0.0
        model.train()
        for images, labels in loaders["train"]:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        train_loss = total_loss / len(split["train"])
        accuracy = compute_metrics(*predict_loader(model, loaders["val"]))["accuracy"]
        history.append(
            {"epoch": epoch, "train_loss": round(train_loss, 4), "val_accuracy": accuracy}
        )
        print(
            f"epoch {epoch:>3}  train loss {train_loss:.4f}  val accuracy {accuracy:.4f}  "
            f"{time.time() - start:.1f} s",
            flush=True,
        )
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            save_checkpoint(str(checkpoint), model, info={"epoch": epoch, "val_accuracy": accuracy})

    best_model, info = load_checkpoint(str(checkpoint), device)
    if arch == "alexnet":  # old torchvision versions on the robot have no other model used here
        save_checkpoint(str(out / "best_model_jetson.pth"), best_model, info=info, for_jetson=True)
    test = compute_metrics(*predict_loader(best_model, loaders["test"]))
    metrics = {
        "arch": arch,
        "best_epoch": best_epoch,
        "val_accuracy": best_accuracy,
        "split_sizes": {name: len(indices) for name, indices in split.items()},
        "test": test,
        "history": history,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nbest epoch: {best_epoch} (chosen on the validation split)\ntest split:")
    print(format_metrics(test))
    print(f"\nsaved {checkpoint}")
    if arch == "alexnet":
        print("saved best_model_jetson.pth (old file format, for the robot)")
    return metrics


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="folder with blocked, free and stop folders")
    parser.add_argument("--output", required=True, help="folder for the checkpoint and metrics")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, help="override the number of epochs in the config")
    parser.add_argument("--arch", choices=ARCHITECTURES, help="override the network in the config")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--no-pretrained", action="store_true", help="skip the download of pretrained weights"
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.no_pretrained:
        config["train"]["pretrained"] = False
    if args.arch:
        config["train"]["arch"] = args.arch
    train(args.data, args.output, config, args.device)


if __name__ == "__main__":
    main()
