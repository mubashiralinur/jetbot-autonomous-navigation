"""Let a trained model drive a simulated robot through random arenas it has never seen.

Each step renders the camera image, runs the model, applies the real `policy.py` and
moves the robot. A trial ends in one of four ways:

    reached:            the robot stood still for `hold_time` close to the destination
    collision:          the robot touched an obstacle, the destination or the arena border
    stopped_elsewhere:  the robot stood still for `hold_time` anywhere else
    timeout:            none of these happened within `time_limit`
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..model import image_to_tensor, load_checkpoint, predict_probabilities
from ..policy import CLASS_NAMES, Action, apply_action, choose_action
from .generate import TRIAL_STREAM
from .render import render
from .scene import (
    Box,
    Pose,
    Scene,
    SimConfig,
    destination_view,
    label_pose,
    random_pose,
    random_scene,
)

OUTCOMES = ("reached", "collision", "stopped_elsewhere", "timeout")
# Takes the scene, the robot's pose and a random generator for camera noise. Returns the
# class probabilities and the camera image, or None if no image was needed.
Decide = Callable[[Scene, Pose, np.random.Generator], tuple[list[float], np.ndarray | None]]


class SimRobot:
    """Has the same `left`, `forward` and `stop` methods as the JetBot library."""

    def __init__(self, pose: Pose, cfg: SimConfig, rng: np.random.Generator) -> None:
        self.pose, self.cfg, self.rng = pose, cfg, rng
        self.linear = self.turning = 0.0  # m/s and rad/s

    def left(self, speed: float) -> None:
        self.linear, self.turning = 0.0, 2 * speed * self.cfg.full_speed / self.cfg.wheel_track

    def forward(self, speed: float) -> None:
        self.linear, self.turning = speed * self.cfg.full_speed, 0.0

    def stop(self) -> None:
        self.linear = self.turning = 0.0

    def advance(self, seconds: float) -> None:
        """Move with a small random error, as a real robot would."""
        scale = self.rng.normal(1, self.cfg.motion_noise)
        drift = self.rng.normal(0, math.radians(self.cfg.heading_noise)) if self.linear else 0.0
        x, y = self.pose.ahead(self.linear * seconds * scale)
        self.pose = Pose(x, y, self.pose.heading + self.turning * seconds * scale + drift)


def start_trial(cfg: SimConfig, index: int) -> tuple[Scene, Pose, np.random.Generator]:
    """Layout number `index`: a new scene and a free start pose away from the destination."""
    rng = np.random.default_rng([cfg.seed, TRIAL_STREAM, index])
    while True:
        scene = random_scene(cfg, rng)
        for _ in range(1000):
            pose = random_pose(scene, cfg, rng)
            far = destination_view(scene, pose, cfg)[0] >= cfg.start_distance
            if far and label_pose(scene, pose, cfg) == "free":
                return scene, pose, rng


def run_trial(cfg: SimConfig, index: int, decide: Decide, frames: list | None = None) -> dict:
    """Run one layout. If `frames` is a list, pictures of every step are added to it."""
    scene, pose, rng = start_trial(cfg, index)
    robot = SimRobot(pose, cfg, rng)
    dt = 1 / cfg.decision_rate
    path, still = [pose], 0
    outcome, steps = "timeout", int(cfg.time_limit * cfg.decision_rate)
    for step in range(1, steps + 1):  # noqa: B007 (the last step is reported)
        probabilities, image = decide(scene, robot.pose, rng)
        action = choose_action(probabilities)
        apply_action(robot, action)
        robot.advance(dt)
        path.append(robot.pose)
        if frames is not None and image is not None:
            frames.append(draw_frame(scene, cfg, path, image, action))

        still = still + 1 if action is Action.STOP else 0
        if scene.clearance(robot.pose.x, robot.pose.y) < cfg.robot_radius:
            outcome = "collision"
            break
        if still * dt >= cfg.hold_time:
            distance, _ = destination_view(scene, robot.pose, cfg)
            outcome = "reached" if distance <= cfg.reached_distance else "stopped_elsewhere"
            break
    return {"layout": index, "outcome": outcome, "seconds": round(step * dt, 1)}


def model_decider(cfg: SimConfig, checkpoint: str) -> Decide:
    """Renders the camera image and classifies it."""
    model, _ = load_checkpoint(checkpoint)

    def decide(scene: Scene, pose: Pose, rng: np.random.Generator):
        image = render(scene, pose, cfg, rng)
        return predict_probabilities(model, image_to_tensor(image))[0], image

    return decide


def perfect_decider(cfg: SimConfig, mistakes: float = 0.0) -> Decide:
    """Uses the true geometric label instead of a model, to test the driving rule alone.

    `mistakes` is the share of decisions in which `blocked` and `free` are swapped.
    """
    swap = {"blocked": "free", "free": "blocked", "stop": "stop"}

    def decide(scene: Scene, pose: Pose, rng: np.random.Generator):
        label = label_pose(scene, pose, cfg)
        if mistakes and rng.random() < mistakes:
            label = swap[label]
        return [float(name == label) for name in CLASS_NAMES], None

    return decide


_worker: dict = {}


def _start_worker(cfg: SimConfig, checkpoint: str | None, mistakes: float) -> None:
    torch.set_num_threads(1)
    _worker["cfg"] = cfg
    _worker["decide"] = (
        model_decider(cfg, checkpoint) if checkpoint else perfect_decider(cfg, mistakes)
    )


def _run_in_worker(index: int) -> dict:
    return run_trial(_worker["cfg"], index, _worker["decide"])


def run_trials(
    cfg: SimConfig, checkpoint: str | None, trials: int, workers: int, mistakes: float = 0.0
) -> dict:
    """Run layouts 0 to trials-1. `checkpoint=None` uses the true labels."""
    setup = (cfg, checkpoint, mistakes)
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=setup) as pool:
        results = []
        for result in pool.map(_run_in_worker, range(trials)):
            results.append(result)
            if len(results) % 20 == 0:
                print(f"{len(results)} of {trials} layouts done", flush=True)
    counts = Counter(r["outcome"] for r in results)
    reached = [r["seconds"] for r in results if r["outcome"] == "reached"]
    return {
        "decisions": "trained model" if checkpoint else f"true labels, {mistakes:.0%} mistakes",
        "trials": trials,
        "counts": {name: counts[name] for name in OUTCOMES},
        "rates": {name: round(counts[name] / trials, 4) for name in OUTCOMES},
        "median_seconds_when_reached": round(float(np.median(reached)), 1) if reached else None,
        "layouts": results,
    }


def draw_frame(
    scene: Scene, cfg: SimConfig, path: list[Pose], camera: np.ndarray, action: Action
) -> Image.Image:
    """The camera image next to a map of the arena seen from above."""
    scale, pad, top = 120, 14, 18
    height = max(224, int(cfg.arena_depth[1] * scale) + 2 * pad)
    canvas = Image.new(
        "RGB", (224 + int(cfg.arena_width[1] * scale) + 2 * pad, height + top), "white"
    )
    canvas.paste(Image.fromarray(camera), (0, top))
    draw = ImageDraw.Draw(canvas)
    left = 224 + pad

    def point(x: float, y: float) -> tuple[float, float]:
        return left + x * scale, top + height - pad - y * scale

    def disc(x: float, y: float, r: float, color: str) -> None:
        px, py = point(x, y)
        draw.ellipse((px - r * scale, py - r * scale, px + r * scale, py + r * scale), fill=color)

    draw.rectangle(
        (*point(0, scene.depth), *point(scene.width, 0)), fill="#eceaf2", outline="black", width=3
    )
    for item in scene.obstacles:
        if isinstance(item, Box):
            corners = [item.angle + math.pi / 4 + k * math.pi / 2 for k in range(4)]
            reach = item.radius * math.sqrt(2)
            draw.polygon(
                [
                    point(item.x + reach * math.cos(a), item.y + reach * math.sin(a))
                    for a in corners
                ],
                fill="#333333",
            )
        else:
            disc(item.x, item.y, item.radius, "#333333")
    disc(scene.destination.x, scene.destination.y, scene.destination.radius, "#cc2020")
    if len(path) > 1:
        draw.line([point(p.x, p.y) for p in path], fill="#7aa67a", width=2)
    robot = path[-1]
    disc(robot.x, robot.y, cfg.robot_radius, "#2e8b57")
    draw.line(
        [point(robot.x, robot.y), point(*robot.ahead(cfg.robot_radius))], fill="white", width=3
    )
    draw.text((4, 3), "simulated camera", fill="black")
    draw.text((left, 3), f"action: {action.value}", fill="black")
    return canvas


def save_gif(
    cfg: SimConfig, checkpoint: str, results: list[dict], path: str, frames: int = 70
) -> dict:
    """Replay the first layout that reached the destination (or layout 0) as a GIF."""
    chosen = next((r for r in results if r["outcome"] == "reached"), results[0])
    torch.set_num_threads(1)
    pictures: list[Image.Image] = []
    replay = run_trial(cfg, chosen["layout"], model_decider(cfg, checkpoint), pictures)
    keep = pictures[:: math.ceil(len(pictures) / frames)] + pictures[-1:]
    small = [p.quantize(96, Image.Quantize.MAXCOVERAGE) for p in keep]  # keeps the small red dot
    small[0].save(path, save_all=True, append_images=small[1:], duration=120, loop=0)
    return replay


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", help="best_model.pth trained on simulated images")
    group.add_argument(
        "--true-labels", action="store_true", help="replace the model with the geometric labels"
    )
    parser.add_argument(
        "--mistakes",
        type=float,
        default=0.0,
        help="with --true-labels: share of decisions that swap blocked and free",
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--trials", type=int, help="override the number of trials in the config")
    parser.add_argument("--workers", type=int, default=4, help="parallel processes")
    parser.add_argument("--output", help="write all results to this JSON file")
    parser.add_argument("--gif", help="save one example trial to this GIF file")
    args = parser.parse_args(argv)

    cfg = SimConfig.load(args.config)
    trials = args.trials or cfg.trials
    results = run_trials(cfg, args.checkpoint, trials, args.workers, args.mistakes)
    print(f"SIMULATION, decisions from: {results['decisions']}, {results['trials']} new layouts")
    for name in OUTCOMES:
        print(f"{name:<18} {results['counts'][name]:>4}  {results['rates'][name]:.1%}")
    print(f"median time when reached: {results['median_seconds_when_reached']} s")
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=1) + "\n")
    if args.gif and args.checkpoint:
        replay = save_gif(cfg, args.checkpoint, results["layouts"], args.gif)
        print(f"GIF: layout {replay['layout']}, {replay['outcome']}, {replay['seconds']} s")


if __name__ == "__main__":
    main()
