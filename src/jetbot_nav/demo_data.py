"""Generate a small SYNTHETIC dataset of simple shapes, to check that the pipeline runs.

These drawings are not the 2022 dataset and not the simulator's images. Scores on
them say nothing about the robot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .model import IMAGE_SIZE
from .policy import CLASS_NAMES


def draw_example(label: str, rng: np.random.Generator) -> Image.Image:
    """free: empty light floor. blocked: a dark box. stop: a red circle."""
    floor = tuple(int(v) for v in rng.integers(180, 240, size=3))
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), floor)
    draw = ImageDraw.Draw(image)
    size = int(rng.integers(70, 120))
    x, y = (int(v) for v in rng.integers(10, IMAGE_SIZE - size - 10, size=2))
    shape = (x, y, x + size, y + size)
    if label == "blocked":
        draw.rectangle(shape, fill=tuple(int(v) for v in rng.integers(10, 60, size=3)))
    elif label == "stop":
        draw.ellipse(shape, fill=(int(rng.integers(170, 230)), 25, 35))
    noisy = np.asarray(image, dtype=np.float32) + rng.normal(0, 6, (IMAGE_SIZE, IMAGE_SIZE, 3))
    return Image.fromarray(noisy.clip(0, 255).astype(np.uint8))


def generate(output: str | Path, per_class: int = 40, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for label in CLASS_NAMES:
        folder = Path(output) / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            draw_example(label, rng).save(folder / f"synthetic_{label}_{i:03d}.jpg", quality=92)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/demo")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    generate(args.output, args.per_class, args.seed)
    print(f"SYNTHETIC data: wrote {args.per_class} drawings per class to {args.output}")
    print("Use it only to check that the pipeline runs. Scores on it are not results.")


if __name__ == "__main__":
    main()
