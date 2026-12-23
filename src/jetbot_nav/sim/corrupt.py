"""Image changes for the robustness test. The model never sees them during training."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter


def darker(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Half of the original brightness."""
    return (image * 0.5).astype(np.uint8)


def blur(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Out of focus: a Gaussian blur of 2.5 pixels."""
    return np.array(Image.fromarray(image).filter(ImageFilter.GaussianBlur(2.5)))


def noise(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Strong sensor noise: standard deviation 0.1. Training images have 0.03 at most."""
    noisy = image / 255 + 0.1 * rng.standard_normal(image.shape)
    return (noisy.clip(0, 1) * 255).astype(np.uint8)


CORRUPTIONS: dict[str, Callable] = {"darker": darker, "blur": blur, "noise": noise}
