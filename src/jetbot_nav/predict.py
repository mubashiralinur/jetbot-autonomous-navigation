"""Classify one image or every image in a folder and show the robot's action."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .model import IMAGE_SIZE, image_to_tensor, load_checkpoint, predict_probabilities
from .policy import CLASS_NAMES, choose_action

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    images = sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f"no .jpg or .png images found in {path}")
    return images


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        # Same resize as torchvision's Resize, which data.py uses for training images.
        return np.array(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="an image or a folder of images")
    parser.add_argument("--checkpoint", required=True, help="best_model.pth from the train command")
    parser.add_argument(
        "--confidence-threshold", type=float, help="stop when the best probability is below this"
    )
    args = parser.parse_args(argv)

    model, _ = load_checkpoint(args.checkpoint)
    for path in find_images(args.path):
        probabilities = predict_probabilities(model, image_to_tensor(load_image(path)))[0]
        action = choose_action(probabilities, args.confidence_threshold)
        scores = "  ".join(f"{n} {p:.3f}" for n, p in zip(CLASS_NAMES, probabilities))
        print(f"{path}: {scores}  ->  {action.value}")


if __name__ == "__main__":
    main()
