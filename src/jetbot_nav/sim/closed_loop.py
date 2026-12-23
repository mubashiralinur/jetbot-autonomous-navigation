"""Let a trained model drive a simulated robot through random arenas it has never seen.

Each step renders the camera image, runs the model, applies the real `policy.py` and
moves the robot. A trial ends in one of four ways:

    reached:            the robot stood still for `hold_time` close to the destination
    collision:          the robot touched an obstacle, the destination or the arena border
    stopped_elsewhere:  the robot stood still for `hold_time` anywhere else
    timeout:            none of these happened within `time_limit`

A stop is late if the robot drives more than `late_stop_distance` after the first moment
when it should have stopped, or touches the destination. This includes robots that drive
past the destination.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from ..model import IMAGENET_MEAN, IMAGENET_STD, load_checkpoint, predict_probabilities
from ..policy import CLASS_NAMES, Action, SafePolicy, apply_action, choose_action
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


def start_trial(
    cfg: SimConfig, index: int, stream: int = TRIAL_STREAM
) -> tuple[Scene, Pose, np.random.Generator]:
    """Layout number `index`: a new scene and a free start pose away from the destination."""
    rng = np.random.default_rng([cfg.seed, stream, index])
    while True:
        scene = random_scene(cfg, rng)
        for _ in range(1000):
            pose = random_pose(scene, cfg, rng)
            far = destination_view(scene, pose, cfg)[0] >= cfg.start_distance
            if far and label_pose(scene, pose, cfg) == "free":
                return scene, pose, rng


class Trial:
    """One layout, moved forward one decision at a time."""

    def __init__(
        self,
        cfg: SimConfig,
        index: int,
        policy: Callable[[Sequence[float]], Action] = choose_action,
        stream: int = TRIAL_STREAM,
        delay: float = 0.0,
    ) -> None:
        self.cfg, self.index, self.policy = cfg, index, policy
        self.delay_steps = round(delay * cfg.decision_rate)
        self.waiting: deque[Action] = deque()  # decided, but not yet sent to the motors
        self.scene, pose, self.rng = start_trial(cfg, index, stream)
        self.robot = SimRobot(pose, cfg, self.rng)
        self.path = [pose]
        self.still = 0
        self.outcome: str | None = None
        self.hit: str | None = None
        self.past_due: float | None = None  # meters driven since the robot should have stopped

    def step(self, probabilities: Sequence[float]) -> Action | None:
        """Make one decision, apply the one that is due now, and move the robot.

        With a delay, the motors follow a decision that was made on an older image. Until the
        first decision arrives, the robot stands still and the applied action is None.
        """
        cfg, scene, dt = self.cfg, self.scene, 1 / self.cfg.decision_rate
        before = self.robot.pose
        if self.past_due is None and label_pose(scene, before, cfg) == "stop":
            self.past_due = 0.0
        self.waiting.append(self.policy(probabilities))
        action = self.waiting.popleft() if len(self.waiting) > self.delay_steps else None
        if action is not None:
            apply_action(self.robot, action)
        self.robot.advance(dt)
        pose = self.robot.pose
        self.path.append(pose)
        if self.past_due is not None:
            self.past_due += math.hypot(pose.x - before.x, pose.y - before.y)

        self.still = self.still + 1 if action is Action.STOP else 0
        if scene.clearance(pose.x, pose.y) < cfg.robot_radius:
            self.outcome, self.hit = "collision", self._touched(pose)
        elif self.still * dt >= cfg.hold_time:
            close = destination_view(scene, pose, cfg)[0] <= cfg.reached_distance
            self.outcome = "reached" if close else "stopped_elsewhere"
        elif len(self.path) > int(cfg.time_limit * cfg.decision_rate):
            self.outcome = "timeout"
        return action

    def _touched(self, pose: Pose) -> str:
        if self.scene.destination.distance(pose.x, pose.y) < self.cfg.robot_radius:
            return "destination"
        if any(o.distance(pose.x, pose.y) < self.cfg.robot_radius for o in self.scene.obstacles):
            return "obstacle"
        return "edge"

    def result(self) -> dict:
        late = None  # the robot was never in a place where it should have stopped
        if self.past_due is not None:
            late = self.past_due > self.cfg.late_stop_distance or self.hit == "destination"
        gap = destination_view(self.scene, self.robot.pose, self.cfg)[0]
        return {
            "layout": self.index,
            "outcome": self.outcome,
            "seconds": round((len(self.path) - 1) / self.cfg.decision_rate, 1),
            "hit": self.hit,
            "late_stop": late,
            "gap_cm": round(gap * 100, 1),
        }


# Takes the running trials. Returns the class probabilities and the camera image for each of
# them, or None instead of an image if none was needed.
Decide = Callable[[list[Trial]], tuple[list[list[float]], list[np.ndarray | None]]]


def run_side_by_side(trials: list[Trial], decide: Decide, frames: list | None = None) -> list[dict]:
    """Run trials until all have ended. If `frames` is a list, pictures of trial 1 are added."""
    running = list(trials)
    while running:
        for trial, probabilities, image in zip(running, *decide(running)):
            action = trial.step(probabilities)
            if frames is None or image is None or action is None:
                continue
            if trial is trials[0]:
                frames.append(draw_frame(trial.scene, trial.cfg, trial.path, image, action))
        running = [t for t in running if t.outcome is None]
    return [t.result() for t in trials]


def draw_images(trials: list[Trial]) -> list[np.ndarray]:
    return [render(t.scene, t.robot.pose, t.cfg, t.rng) for t in trials]


def classify(model: nn.Module, images: Sequence[np.ndarray], dropout: bool) -> list[list[float]]:
    """Like `image_to_tensor` and `predict_probabilities`, but for many images at once."""
    device = next(model.parameters()).device
    batch = torch.from_numpy(np.asarray(images)).to(device).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    return predict_probabilities(model, (batch - mean) / std, dropout)


def model_decider(checkpoint: str, device: str = "cpu", dropout: bool = False) -> Decide:
    """Renders the camera images and classifies them."""
    model, _ = load_checkpoint(checkpoint, device)

    def decide(trials: list[Trial]):
        images = draw_images(trials)
        return classify(model, images, dropout), images

    return decide


def perfect_decider(mistakes: float = 0.0) -> Decide:
    """Uses the true geometric label instead of a model, to test the driving rule alone.

    `mistakes` is the share of decisions in which `blocked` and `free` are swapped.
    """
    swap = {"blocked": "free", "free": "blocked", "stop": "stop"}

    def label(trial: Trial) -> list[float]:
        name = label_pose(trial.scene, trial.robot.pose, trial.cfg)
        if mistakes and trial.rng.random() < mistakes:
            name = swap[name]
        return [float(c == name) for c in CLASS_NAMES]

    return lambda trials: ([label(t) for t in trials], [None] * len(trials))


@dataclass(frozen=True)
class Driver:
    """What decides during a run. Without a checkpoint, the true labels are used."""

    checkpoint: str | None = None
    dropout: bool = False  # leave dropout on while driving, as in 2022
    mistakes: float = 0.0
    device: str = "cpu"
    delay: float = 0.0  # seconds between taking an image and moving the motors
    safe_rule: dict = field(default_factory=dict)  # settings of SafePolicy; empty: original rule

    def policy(self) -> Callable[[Sequence[float]], Action]:
        return SafePolicy(**self.safe_rule) if self.safe_rule else choose_action


def _simulate(connection, cfg: SimConfig, driver: Driver, layouts: list[int], stream: int) -> None:
    """Worker process: draw images and move robots. The main process runs the network."""

    def ask_main_process(trials: list[Trial]):
        images = draw_images(trials)
        connection.send(("images", np.stack(images)))
        return connection.recv(), images

    connection.send(("ready", None))
    decide = ask_main_process if driver.checkpoint else perfect_decider(driver.mistakes)
    trials = [Trial(cfg, index, driver.policy(), stream, driver.delay) for index in layouts]
    connection.send(("results", run_side_by_side(trials, decide)))


def _start_workers(jobs: list[tuple], attempts: int = 3) -> list:
    """Start one process per job and return the connections to them.

    macOS can fail to start a process while the graphics chip is in use. The process then ends
    before it runs any code, so it is safe to start it again.
    """
    context = multiprocessing.get_context("spawn")

    def start(job: tuple):
        ours, theirs = context.Pipe()
        context.Process(target=_simulate, args=(theirs, *job), daemon=True).start()
        theirs.close()  # so that a crashed worker raises an error here instead of hanging
        return ours

    connections = [start(job) for job in jobs]
    for k, job in enumerate(jobs):
        for attempt in range(1, attempts + 1):
            try:
                connections[k].recv()  # "ready"
                break
            except EOFError:
                if attempt == attempts:
                    raise RuntimeError("a worker process could not be started") from None
                connections[k] = start(job)
    return connections


def run_trials(
    cfg: SimConfig,
    driver: Driver,
    layouts: Sequence[int],
    workers: int = 4,
    stream: int = TRIAL_STREAM,
    seed: int = 0,
) -> list[dict]:
    """Run the given layout numbers and return one result per layout, in the same order.

    All layouts advance side by side, so that their images are classified in one batch.
    `seed` only matters when dropout is left on. `workers=0` runs everything in this process,
    which is slower but starts at once.
    """
    torch.manual_seed(seed)
    if workers < 1:
        decide = perfect_decider(driver.mistakes)
        if driver.checkpoint:
            decide = model_decider(driver.checkpoint, driver.device, driver.dropout)
        trials = [Trial(cfg, index, driver.policy(), stream, driver.delay) for index in layouts]
        return run_side_by_side(trials, decide)
    model = load_checkpoint(driver.checkpoint, driver.device)[0] if driver.checkpoint else None
    count = min(workers, len(layouts))
    active = _start_workers(
        [(cfg, driver, list(layouts[k::workers]), stream) for k in range(count)]
    )
    results: dict[int, dict] = {}
    while active:
        waiting, batches = [], []
        for connection in active:
            kind, content = connection.recv()
            if kind == "results":
                results.update({r["layout"]: r for r in content})
            else:
                waiting.append(connection)
                batches.append(content)
        if waiting:
            answers = classify(model, np.concatenate(batches), driver.dropout)
            for connection, batch in zip(waiting, batches):
                connection.send(answers[: len(batch)])
                answers = answers[len(batch) :]
        active = waiting
    return [results[index] for index in layouts]


def clean_stop(result: dict) -> bool:
    """Reached the destination without a collision and without stopping late."""
    return result["outcome"] == "reached" and not result["late_stop"]


def summarize(results: list[dict]) -> dict:
    """Counts and rates. The late-stop rate covers trials in which a stop was due."""
    trials = len(results)
    counts = Counter(r["outcome"] for r in results)
    reached = [r for r in results if r["outcome"] == "reached"]
    due = [r for r in results if r["late_stop"] is not None]
    late = sum(r["late_stop"] for r in due)
    return {
        "trials": trials,
        "counts": {name: counts[name] for name in OUTCOMES},
        "rates": {name: round(counts[name] / trials, 4) for name in OUTCOMES},
        "collisions_with": dict(Counter(r["hit"] for r in results if r["hit"])),
        "clean_stop_rate": round(sum(clean_stop(r) for r in results) / trials, 4),
        "stop_due": len(due),
        "late_stops": late,
        "late_stop_rate": round(late / len(due), 4) if due else None,
        "median_seconds_when_reached": round(float(np.median([r["seconds"] for r in reached])), 1)
        if reached
        else None,
        "median_gap_cm_when_reached": round(float(np.median([r["gap_cm"] for r in reached])), 1)
        if reached
        else None,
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


def save_gif(cfg: SimConfig, trial: Trial, decide: Decide, path: str, frames: int = 70) -> dict:
    """Run one trial and save it as a GIF."""
    pictures: list[Image.Image] = []
    result = run_side_by_side([trial], decide, pictures)[0]
    keep = pictures[:: math.ceil(len(pictures) / frames)] + pictures[-1:]
    small = [p.quantize(96, Image.Quantize.MAXCOVERAGE) for p in keep]  # keeps the small red dot
    small[0].save(path, save_all=True, append_images=small[1:], duration=120, loop=0)
    return result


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
    parser.add_argument("--dropout", action="store_true", help="leave dropout on, as in 2022")
    parser.add_argument(
        "--delay", type=float, default=0.0, help="seconds between an image and the motors"
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--trials", type=int, help="override the number of trials in the config")
    parser.add_argument("--workers", type=int, default=4, help="parallel processes")
    parser.add_argument("--output", help="write all results to this JSON file")
    parser.add_argument("--gif", help="save the first trial that reached the destination")
    args = parser.parse_args(argv)

    cfg = SimConfig.load(args.config)
    driver = Driver(args.checkpoint, args.dropout, args.mistakes, args.device, args.delay)
    layouts = range(args.trials or cfg.trials)
    results = run_trials(cfg, driver, layouts, args.workers)
    summary = summarize(results)
    decisions = "trained model" if args.checkpoint else f"true labels, {args.mistakes:.0%} mistakes"
    print(f"SIMULATION, decisions from: {decisions}, {len(results)} new layouts")
    for name in OUTCOMES:
        print(f"{name:<18} {summary['counts'][name]:>4}  {summary['rates'][name]:.1%}")
    print(f"late stops: {summary['late_stops']} of {summary['stop_due']} trials with a stop due")
    print(f"median time when reached: {summary['median_seconds_when_reached']} s")
    if args.output:
        text = json.dumps({"decisions": decisions, **summary, "layouts": results}, indent=1)
        Path(args.output).write_text(text + "\n")
    if args.gif and args.checkpoint:
        reached = [r["layout"] for r in results if r["outcome"] == "reached"]
        trial = Trial(cfg, reached[0] if reached else 0, driver.policy(), delay=driver.delay)
        decide = model_decider(args.checkpoint, args.device, args.dropout)
        replay = save_gif(cfg, trial, decide, args.gif)
        print(f"GIF: layout {replay['layout']}, {replay['outcome']}, {replay['seconds']} s")


if __name__ == "__main__":
    main()
