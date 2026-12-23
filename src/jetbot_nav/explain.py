"""Grad-CAM: show which parts of an image pushed the network towards a class."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from .model import IMAGE_SIZE, image_to_tensor, load_checkpoint
from .policy import CLASS_NAMES
from .predict import load_image

CONVOLUTIONAL = ("alexnet", "mobilenet_v3_small")


def last_convolution(model: nn.Module) -> nn.Module:
    """The layer whose output Grad-CAM looks at."""
    if getattr(model, "arch", None) not in CONVOLUTIONAL:
        raise ValueError(f"Grad-CAM here needs a convolutional network: {CONVOLUTIONAL}")
    return [m for m in model.features.modules() if isinstance(m, nn.Conv2d)][-1]


def grad_cam(
    model: nn.Module, image: np.ndarray, target: int | None = None
) -> tuple[np.ndarray, list[float]]:
    """Return a heatmap from 0 to 1 with the size of the image, and the class probabilities.

    `target` is the class to explain. By default it is the predicted class.
    """
    model.eval()
    kept: list[torch.Tensor] = []
    hook = last_convolution(model).register_forward_hook(lambda m, i, out: kept.append(out))
    try:
        scores = model(image_to_tensor(image).to(next(model.parameters()).device))
    finally:
        hook.remove()
    target = int(scores.argmax()) if target is None else target
    gradients = torch.autograd.grad(scores[0, target], kept[0])[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heat = F.relu((weights * kept[0].detach()).sum(dim=1, keepdim=True))
    heat = F.interpolate(heat, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    heat = heat[0, 0] / heat.max().clamp(min=1e-8)
    return heat.cpu().numpy(), torch.softmax(scores[0].detach(), dim=0).cpu().tolist()


def overlay(image: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """Gray image with the important areas in yellow."""
    gray = image.mean(axis=2, keepdims=True).repeat(3, axis=2)
    color = np.array([255, 200, 0], dtype=np.float32)
    strength = 0.75 * heat[..., None]
    return (gray * (1 - strength) + color * strength).clip(0, 255).astype(np.uint8)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="heatmap.png")
    parser.add_argument("--target", choices=CLASS_NAMES, help="class to explain")
    args = parser.parse_args(argv)

    model, _ = load_checkpoint(args.checkpoint)
    image = load_image(args.image)
    target = CLASS_NAMES.index(args.target) if args.target else None
    heat, probabilities = grad_cam(model, image, target)
    Image.fromarray(np.hstack([image, overlay(image, heat)])).save(args.output)
    print("  ".join(f"{n} {p:.3f}" for n, p in zip(CLASS_NAMES, probabilities)))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
