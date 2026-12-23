"""Random arenas, robot poses and the geometric rules that label them."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

Color = tuple[float, float, float]
Range = tuple[float, float]


@dataclass(frozen=True)
class SimConfig:
    """The `sim` section of configs/default.yaml. There are no defaults here on purpose."""

    seed: int
    scenes: int
    arena_width: Range
    arena_depth: Range
    border_band: float
    obstacle_count: tuple[int, int]
    obstacle_radius: Range
    obstacle_height: Range
    destination_radius: float
    destination_height: Range
    min_gap: float
    robot_radius: float
    camera_forward: float
    camera_height: Range
    camera_pitch: Range
    field_of_view: float
    stop_distance: float
    stop_angle: float
    block_distance: float
    block_margin: float
    trials: int
    time_limit: float
    decision_rate: float
    full_speed: float
    wheel_track: float
    motion_noise: float
    heading_noise: float
    start_distance: float
    hold_time: float
    reached_distance: float
    late_stop_distance: float

    @classmethod
    def load(cls, path: str | Path) -> SimConfig:
        return cls(**yaml.safe_load(Path(path).read_text())["sim"])


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    heading: float  # radians, counter-clockwise

    def ahead(self, distance: float) -> tuple[float, float]:
        """The point this far straight ahead of the robot's center."""
        return (
            self.x + distance * math.cos(self.heading),
            self.y + distance * math.sin(self.heading),
        )


@dataclass(frozen=True)
class Cylinder:
    x: float
    y: float
    radius: float
    height: float
    color: Color

    def distance(self, px: float, py: float) -> float:
        return math.hypot(px - self.x, py - self.y) - self.radius


@dataclass(frozen=True)
class Box:
    """A box with a square base. `radius` is half its side."""

    x: float
    y: float
    radius: float
    height: float
    color: Color
    angle: float

    def distance(self, px: float, py: float) -> float:
        c, s = math.cos(self.angle), math.sin(self.angle)
        dx, dy = px - self.x, py - self.y
        qx = abs(c * dx + s * dy) - self.radius
        qy = abs(-s * dx + c * dy) - self.radius
        return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0)


@dataclass(frozen=True)
class Look:
    """Colors, lighting and camera mounting, fixed within one scene."""

    floor: Color
    band: Color
    outside: Color
    wall: Color
    brightness: float
    tint: Color
    light_angle: float
    noise: float
    camera_height: float
    camera_pitch: float


@dataclass(frozen=True)
class Scene:
    width: float
    depth: float
    obstacles: tuple[Box | Cylinder, ...]
    destination: Cylinder
    look: Look

    def clearance(self, x: float, y: float) -> float:
        """Distance to the nearest obstacle, destination or arena edge."""
        edge = min(x, self.width - x, y, self.depth - y)
        return min([edge] + [o.distance(x, y) for o in (self.destination, *self.obstacles)])


def _gray(rng: np.random.Generator, low: float, high: float, spread: float) -> Color:
    base = rng.uniform(low, high)
    return tuple(float(np.clip(base + rng.uniform(-spread, spread), 0, 1)) for _ in range(3))


def random_look(cfg: SimConfig, rng: np.random.Generator) -> Look:
    return Look(
        floor=_gray(rng, 0.70, 0.92, 0.04),
        band=_gray(rng, 0.08, 0.25, 0.03),
        outside=_gray(rng, 0.35, 0.65, 0.05),
        wall=_gray(rng, 0.40, 0.85, 0.06),
        brightness=float(rng.uniform(0.70, 1.15)),
        tint=tuple(float(v) for v in rng.uniform(0.94, 1.06, 3)),
        light_angle=float(rng.uniform(0, 2 * math.pi)),
        noise=float(rng.uniform(0.005, 0.03)),
        camera_height=float(rng.uniform(*cfg.camera_height)),
        camera_pitch=math.radians(rng.uniform(*cfg.camera_pitch)),
    )


def random_scene(cfg: SimConfig, rng: np.random.Generator) -> Scene:
    """Place the destination and obstacles with at least `min_gap` between them."""
    width, depth = float(rng.uniform(*cfg.arena_width)), float(rng.uniform(*cfg.arena_depth))
    placed: list[tuple[float, float, float]] = []  # x, y, bounding radius

    def place(bound: float) -> tuple[float, float]:
        for _ in range(1000):
            x = float(rng.uniform(bound, width - bound))
            y = float(rng.uniform(bound, depth - bound))
            if all(math.hypot(x - a, y - b) - bound - r >= cfg.min_gap for a, b, r in placed):
                placed.append((x, y, bound))
                return x, y
        raise RuntimeError("could not place all objects; the arena is too small")

    x, y = place(cfg.destination_radius)
    red = (rng.uniform(0.65, 0.90), rng.uniform(0.03, 0.18), rng.uniform(0.05, 0.20))
    destination = Cylinder(
        x,
        y,
        cfg.destination_radius,
        float(rng.uniform(*cfg.destination_height)),
        tuple(float(v) for v in red),
    )

    obstacles: list[Box | Cylinder] = []
    for _ in range(int(rng.integers(cfg.obstacle_count[0], cfg.obstacle_count[1] + 1))):
        radius = float(rng.uniform(*cfg.obstacle_radius))
        height = float(rng.uniform(*cfg.obstacle_height))
        color = _gray(rng, 0.05, 0.25, 0.04)
        if rng.random() < 0.5:
            obstacles.append(Cylinder(*place(radius), radius, height, color))
        else:
            angle = float(rng.uniform(0, math.pi / 2))
            obstacles.append(Box(*place(radius * math.sqrt(2)), radius, height, color, angle))
    return Scene(width, depth, tuple(obstacles), destination, random_look(cfg, rng))


def random_pose(scene: Scene, cfg: SimConfig, rng: np.random.Generator) -> Pose:
    """A uniformly random pose where the robot touches nothing."""
    while True:
        pose = Pose(
            float(rng.uniform(0, scene.width)),
            float(rng.uniform(0, scene.depth)),
            float(rng.uniform(-math.pi, math.pi)),
        )
        if scene.clearance(pose.x, pose.y) > cfg.robot_radius:
            return pose


def destination_view(scene: Scene, pose: Pose, cfg: SimConfig) -> tuple[float, float]:
    """Distance (m) and absolute angle (degrees) from the camera to the destination."""
    cx, cy = pose.ahead(cfg.camera_forward)
    goal = scene.destination
    bearing = math.atan2(goal.y - cy, goal.x - cx) - pose.heading
    bearing = math.atan2(math.sin(bearing), math.cos(bearing))
    return goal.distance(cx, cy), abs(math.degrees(bearing))


def label_pose(scene: Scene, pose: Pose, cfg: SimConfig) -> str:
    """Label a pose from geometry alone.

    stop:    the destination is within `stop_distance` and `stop_angle` of the camera
    blocked: driving `block_distance` straight ahead would bring the robot closer than
             it is now to an obstacle, the destination or the arena edge, and within
             `block_margin` of touching it
    free:    everything else
    """
    distance, angle = destination_view(scene, pose, cfg)
    if distance <= cfg.stop_distance and angle <= cfg.stop_angle:
        return "stop"
    # "Closer than now" lets a robot that is already beside a wall turn away and drive off.
    limit = min(cfg.robot_radius + cfg.block_margin, scene.clearance(pose.x, pose.y) - 1e-6)
    path = np.linspace(0, cfg.block_distance, 11)[1:]
    if any(scene.clearance(*pose.ahead(d)) < limit for d in path):
        return "blocked"
    return "free"
