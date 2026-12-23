"""Draw the view of a low, wide-angle front camera by casting one ray per pixel."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..model import IMAGE_SIZE
from .scene import Box, Cylinder, Pose, Scene, SimConfig

WALL_DISTANCE = 6.0  # the floor beyond this distance is drawn as a plain wall
# The vase as stacked cylinders: relative radius, bottom and top as a share of its height.
VASE = ((1.0, 0.0, 0.55), (0.5, 0.55, 0.85), (0.8, 0.85, 1.0))


@lru_cache(maxsize=4)
def _camera_rays(field_of_view: float) -> np.ndarray:
    """Unit ray directions (forward, left, up) of an equidistant fisheye lens."""
    axis = (np.arange(IMAGE_SIZE) + 0.5) / IMAGE_SIZE * 2 - 1
    right, down = np.meshgrid(axis, axis)
    radius = np.hypot(right, down)
    angle = radius / math.sqrt(2) * math.radians(field_of_view / 2)
    side = np.sin(angle) / radius
    rays = np.stack([np.cos(angle), -right * side, -down * side], axis=-1)
    return rays.reshape(-1, 3).astype(np.float32)


def _hit_cylinder(origin, rays, cyl: Cylinder, bottom: float, top: float):
    """Return ray distances (inf for a miss) and the horizontal surface normals."""
    ox, oy, oz = origin[0] - cyl.x, origin[1] - cyl.y, origin[2]
    dx, dy, dz = rays[:, 0], rays[:, 1], rays[:, 2]
    a = dx * dx + dy * dy + 1e-12
    b = ox * dx + oy * dy
    disc = b * b - a * (ox * ox + oy * oy - cyl.radius**2)
    t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
    z = oz + np.where(np.isfinite(t), t, 0) * dz
    t = np.where((t > 0) & (z >= bottom) & (z <= top), t, np.inf)
    reach = np.where(np.isfinite(t), t, 0)
    nx, ny = (ox + reach * dx) / cyl.radius, (oy + reach * dy) / cyl.radius
    level = top if oz > top else bottom if oz < bottom else None
    if level is not None:  # the flat top seen from above, or the underside from below
        safe_dz = np.where(np.abs(dz) < 1e-9, 1e-9, dz)
        t_flat = (level - oz) / safe_dz
        inside = (ox + t_flat * dx) ** 2 + (oy + t_flat * dy) ** 2 <= cyl.radius**2
        flat = (t_flat > 0) & inside & (t_flat < t)
        t, nx, ny = np.where(flat, t_flat, t), np.where(flat, 0, nx), np.where(flat, 0, ny)
    return t, nx, ny


def _hit_box(origin, rays, box: Box):
    c, s = math.cos(box.angle), math.sin(box.angle)
    ox, oy = origin[0] - box.x, origin[1] - box.y
    half = box.height / 2
    start = np.array([c * ox + s * oy, -s * ox + c * oy, origin[2] - half], dtype=np.float32)
    dirs = np.stack(
        [c * rays[:, 0] + s * rays[:, 1], -s * rays[:, 0] + c * rays[:, 1], rays[:, 2]], axis=1
    )
    dirs = np.where(np.abs(dirs) < 1e-9, 1e-9, dirs)
    size = np.array([box.radius, box.radius, half], dtype=np.float32)
    t1, t2 = (-size - start) / dirs, (size - start) / dirs
    near, far = np.minimum(t1, t2), np.maximum(t1, t2)
    t = near.max(axis=1)
    face = near.argmax(axis=1)
    t = np.where((t > 0) & (t <= far.min(axis=1)), t, np.inf)
    sign = -np.sign(np.take_along_axis(dirs, face[:, None], axis=1)[:, 0])
    local_x, local_y = np.where(face == 0, sign, 0), np.where(face == 1, sign, 0)
    return t, c * local_x - s * local_y, s * local_x + c * local_y


def _pixels_near(rays, cx: float, cy: float, x: float, y: float, reach: float) -> np.ndarray:
    """Pixels whose ray could pass within `reach` of (x, y) on the floor plan.

    Skipping all other pixels makes drawing several times faster without changing the image.
    """
    dx, dy = x - cx, y - cy
    reach = reach * 1.01 + 1e-4  # a little too many pixels is fine
    if math.hypot(dx, dy) <= reach:
        return np.arange(len(rays))
    ahead = rays[:, 0] * dx + rays[:, 1] * dy
    aside = rays[:, 0] * dy - rays[:, 1] * dx
    flat = rays[:, 0] ** 2 + rays[:, 1] ** 2
    return np.flatnonzero((ahead > 0) & (aside * aside <= reach * reach * flat))


def render(scene: Scene, pose: Pose, cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Return a 224x224 RGB uint8 image. `rng` only adds the pixel noise."""
    look = scene.look
    rays = _camera_rays(cfg.field_of_view)
    cp, sp = math.cos(look.camera_pitch), math.sin(look.camera_pitch)
    forward, up = cp * rays[:, 0] + sp * rays[:, 2], cp * rays[:, 2] - sp * rays[:, 0]
    ch, sh = math.cos(pose.heading), math.sin(pose.heading)
    rays = np.stack([ch * forward - sh * rays[:, 1], sh * forward + ch * rays[:, 1], up], axis=1)
    cx, cy = pose.ahead(cfg.camera_forward)
    origin = (cx, cy, look.camera_height)

    # Floor, dark border band, surroundings and wall
    depth = np.where(rays[:, 2] < -1e-4, look.camera_height / np.maximum(-rays[:, 2], 1e-4), np.inf)
    far = depth > WALL_DISTANCE
    reach = np.where(far, 0, depth)
    fx, fy = cx + reach * rays[:, 0], cy + reach * rays[:, 1]
    outside = np.maximum(np.maximum(-fx, fx - scene.width), np.maximum(-fy, fy - scene.depth))
    zone = np.where(outside <= 0, 0, np.where(outside <= cfg.border_band, 1, 2))
    zone = np.where(far, 3, zone)
    image = np.array([look.floor, look.band, look.outside, look.wall], dtype=np.float32)[zone]
    depth = np.where(far, WALL_DISTANCE, depth)

    parts = []
    for item in scene.obstacles:
        ahead = ch * (item.x - cx) + sh * (item.y - cy)
        if ahead < -2 * item.radius:  # fully behind the camera
            continue
        if isinstance(item, Box):
            near = _pixels_near(rays, cx, cy, item.x, item.y, item.radius * math.sqrt(2))
            parts.append((near, _hit_box(origin, rays[near], item), item.color))
        else:
            near = _pixels_near(rays, cx, cy, item.x, item.y, item.radius)
            hit = _hit_cylinder(origin, rays[near], item, 0.0, item.height)
            parts.append((near, hit, item.color))
    goal = scene.destination
    near = _pixels_near(rays, cx, cy, goal.x, goal.y, goal.radius)
    for scale, bottom, top in VASE:
        ring = Cylinder(goal.x, goal.y, goal.radius * scale, goal.height, goal.color)
        hit = _hit_cylinder(origin, rays[near], ring, bottom * goal.height, top * goal.height)
        parts.append((near, hit, goal.color))

    lx, ly = math.cos(look.light_angle), math.sin(look.light_angle)
    for near, (t, nx, ny), color in parts:
        closer = t < depth[near]
        shade = 0.85 + 0.35 * (nx[closer] * lx + ny[closer] * ly)
        image[near[closer]] = shade[:, None] * np.array(color, dtype=np.float32)
        depth[near[closer]] = t[closer]

    image = image * look.brightness * np.array(look.tint, dtype=np.float32)
    image = image + look.noise * rng.standard_normal(image.shape, dtype=np.float32)
    return (image.clip(0, 1) * 255).astype(np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
