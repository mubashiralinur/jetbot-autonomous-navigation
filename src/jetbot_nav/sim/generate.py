"""Generate a labeled dataset of COMPUTER-GENERATED camera images.

Every scene gives one image per class, named scene0000__blocked.jpg and so on. The
part before '__' keeps all images of a scene in the same split (see data.group_key).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ..policy import CLASS_NAMES
from .render import render
from .scene import Pose, Scene, SimConfig, label_pose, random_pose, random_scene

# Random streams, so that dataset scenes and trial layouts never share a seed.
DATASET_STREAM, TRIAL_STREAM = 0, 1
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


def scene_images(cfg: SimConfig, index: int) -> dict[str, np.ndarray]:
    """One image per class from scene number `index`. The same index gives the same images."""
    rng = np.random.default_rng([cfg.seed, DATASET_STREAM, index])
    while True:
        scene = random_scene(cfg, rng)
        poses = {label: pose_with_label(scene, label, cfg, rng) for label in CLASS_NAMES}
        if all(poses.values()):
            return {label: render(scene, pose, cfg, rng) for label, pose in poses.items()}


def generate(output: str | Path, cfg: SimConfig, scenes: int) -> None:
    for label in CLASS_NAMES:
        (Path(output) / label).mkdir(parents=True, exist_ok=True)
    for index in range(scenes):
        for label, image in scene_images(cfg, index).items():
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
