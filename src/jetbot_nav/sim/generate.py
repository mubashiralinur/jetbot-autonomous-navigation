"""Generate a labeled dataset of COMPUTER-GENERATED camera images.

Every scene gives one image per class, named scene0000__blocked.jpg and so on. The
part before '__' keeps all images of a scene in the same split (see data.group_key).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from ..policy import CLASS_NAMES
from .render import render
from .scene import Pose, Scene, SimConfig, label_pose, random_pose, random_scene

# Random streams, so that dataset scenes and trial layouts never share a seed. The first two
# were used for the first simulation run. The final comparison uses the last two, because
# results on the first two had already been seen.
DATASET_STREAM, TRIAL_STREAM = 0, 1
FINAL_TEST_STREAM, FINAL_TRIAL_STREAM = 2, 3
PAINT_STREAM = 4
MAX_TRIES = 20000


def pose_with_label(
    scene: Scene, label: str, cfg: SimConfig, rng: np.random.Generator
) -> Pose | None:
    """Try uniformly random poses until the geometric rule gives the wanted label."""
    for _ in range(MAX_TRIES):
        pose = random_pose(scene, cfg, rng)
        if label_pose(scene, pose, cfg) == label:
            return pose
    return None


def paint_bright(rng: np.random.Generator) -> tuple[float, float, float]:
    """Blue, green, yellow or orange. Obstacles in the training images are always dark gray."""
    base = ((0.10, 0.25, 0.75), (0.10, 0.55, 0.20), (0.85, 0.75, 0.10), (0.90, 0.45, 0.05))
    return tuple(float(np.clip(c + rng.uniform(-0.05, 0.05), 0, 1)) for c in base[rng.integers(4)])


def paint_red(rng: np.random.Generator) -> tuple[float, float, float]:
    """The same range of reds as the destination."""
    return tuple(float(rng.uniform(*r)) for r in ((0.65, 0.90), (0.03, 0.18), (0.05, 0.20)))


PAINTS: dict[str, Callable] = {"bright": paint_bright, "red": paint_red}


def scene_images(
    cfg: SimConfig, index: int, stream: int = DATASET_STREAM, paint: str | None = None
) -> dict[str, np.ndarray]:
    """One image per class from scene number `index`. The same index gives the same images.

    `paint` changes only the colors of the obstacles. Everything else stays the same.
    """
    rng = np.random.default_rng([cfg.seed, stream, index])
    while True:
        scene = random_scene(cfg, rng)
        poses = {label: pose_with_label(scene, label, cfg, rng) for label in CLASS_NAMES}
        if all(poses.values()):
            if paint:
                colors = np.random.default_rng([cfg.seed, PAINT_STREAM, index])
                items = tuple(replace(o, color=PAINTS[paint](colors)) for o in scene.obstacles)
                scene = replace(scene, obstacles=items)
            return {label: render(scene, pose, cfg, rng) for label, pose in poses.items()}


def generate(
    output: str | Path,
    cfg: SimConfig,
    scenes: int,
    stream: int = DATASET_STREAM,
    paint: str | None = None,
) -> None:
    for label in CLASS_NAMES:
        (Path(output) / label).mkdir(parents=True, exist_ok=True)
    for index in range(scenes):
        for label, image in scene_images(cfg, index, stream, paint).items():
            path = Path(output) / label / f"scene{index:04d}__{label}.jpg"
            Image.fromarray(image).save(path, quality=92)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/sim")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--scenes", type=int, help="override the number of scenes in the config")
    args = parser.parse_args(argv)

    cfg = SimConfig.load(args.config)
    scenes = args.scenes or cfg.scenes
    generate(args.output, cfg, scenes)
    print(f"COMPUTER-GENERATED data: wrote {scenes} images per class to {args.output}")


if __name__ == "__main__":
    main()
