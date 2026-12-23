import math
from pathlib import Path

import numpy as np
import pytest

from jetbot_nav.policy import Action
from jetbot_nav.sim.closed_loop import SimRobot, perfect_decider, run_trial, start_trial
from jetbot_nav.sim.generate import generate, scene_images
from jetbot_nav.sim.render import render
from jetbot_nav.sim.scene import (
    Box,
    Cylinder,
    Pose,
    Scene,
    SimConfig,
    label_pose,
    random_look,
    random_scene,
)

CFG = SimConfig.load(Path(__file__).parents[1] / "configs" / "default.yaml")
BLACK = (0.1, 0.1, 0.1)


@pytest.fixture
def scene():
    """A 2 x 2 m arena: destination on the right, one dark cylinder at the top."""
    look = random_look(CFG, np.random.default_rng(0))
    red = Cylinder(1.6, 1.0, 0.05, 0.25, (0.8, 0.05, 0.1))
    return Scene(2.0, 2.0, (Cylinder(1.0, 1.6, 0.06, 0.2, BLACK),), red, look)


@pytest.mark.parametrize(
    "pose, label",
    [
        (Pose(1.0, 1.0, 0.0), "free"),  # facing the destination from 0.47 m away
        (Pose(1.25, 1.0, 0.0), "stop"),  # facing it from 0.22 m away
        (Pose(1.25, 1.0, math.pi), "free"),  # close to it but facing away
        (Pose(1.0, 1.25, math.pi / 2), "blocked"),  # facing the cylinder
        (Pose(0.3, 1.0, math.pi), "blocked"),  # facing the arena edge
        (Pose(0.11, 1.0, 0.0), "free"),  # edge right behind the robot
        (Pose(0.11, 1.0, math.pi / 2), "free"),  # driving along the edge
    ],
)
def test_labels_follow_the_geometry(scene, pose, label):
    assert label_pose(scene, pose, CFG) == label


def test_box_distance():
    box = Box(0, 0, 0.1, 0.2, BLACK, math.pi / 4)
    assert box.distance(0.1 * math.sqrt(2) + 0.05, 0) == pytest.approx(0.05)
    assert box.distance(0, 0) == pytest.approx(-0.1)


def test_random_scenes_keep_the_minimum_gap():
    for seed in range(20):
        scene = random_scene(CFG, np.random.default_rng(seed))
        for item in scene.obstacles:
            assert item.distance(scene.destination.x, scene.destination.y) >= (
                CFG.min_gap + CFG.destination_radius - 1e-9
            )


def test_destination_is_drawn_red_in_the_centre(scene):
    image = render(scene, Pose(1.2, 1.0, 0.0), CFG, np.random.default_rng(0)).astype(int)
    red, green, blue = image[100:124, 107:117].reshape(-1, 3).mean(axis=0)
    assert image.shape == (224, 224, 3)
    assert red > 2 * green and red > 2 * blue


def test_left_and_right_are_not_mirrored(scene):
    """An object to the robot's left must appear on the left of the image."""
    image = render(scene, Pose(1.0, 1.0, math.radians(20)), CFG, np.random.default_rng(0))
    columns = np.where((image[..., 0] > 2.0 * image[..., 1].astype(int)).any(axis=0))[0]
    assert columns.mean() > 112  # heading 20 degrees left of the destination: it is on the right


def test_same_seed_gives_the_same_images():
    first, second = scene_images(CFG, 3), scene_images(CFG, 3)
    assert all(np.array_equal(first[name], second[name]) for name in first)
    assert not np.array_equal(first["free"], scene_images(CFG, 4)["free"])


def test_generated_files_carry_the_scene_name(tmp_path):
    generate(tmp_path, CFG, scenes=2)
    names = sorted(p.name for p in tmp_path.rglob("*.jpg"))
    assert len(names) == 6
    assert names[0] == "scene0000__blocked.jpg"


def test_simulated_robot_turns_left_and_drives_forward():
    robot = SimRobot(Pose(1, 1, 0), CFG, np.random.default_rng(0))
    robot.forward(0.12)
    robot.advance(1.0)
    assert robot.pose.x == pytest.approx(1 + 0.12 * CFG.full_speed, abs=0.03)
    heading = robot.pose.heading
    robot.left(0.1)
    robot.advance(0.2)
    assert robot.pose.heading > heading
    robot.stop()
    before = robot.pose
    robot.advance(1.0)
    assert robot.pose == before


def always(action):
    probabilities = [float(a is action) for a in (Action.LEFT, Action.FORWARD, Action.STOP)]
    return lambda scene, pose, rng: (probabilities, None)


def test_trial_outcomes():
    assert run_trial(CFG, 0, always(Action.FORWARD))["outcome"] == "collision"
    assert run_trial(CFG, 0, always(Action.LEFT))["outcome"] == "timeout"
    assert run_trial(CFG, 0, always(Action.STOP))["outcome"] == "stopped_elsewhere"


def test_true_labels_reach_some_destinations_without_collisions():
    outcomes = [run_trial(CFG, i, perfect_decider(CFG))["outcome"] for i in range(6)]
    assert "collision" not in outcomes
    assert "reached" in outcomes


def test_trials_are_repeatable_and_start_free():
    scene, pose, _ = start_trial(CFG, 5)
    assert label_pose(scene, pose, CFG) == "free"
    assert run_trial(CFG, 5, perfect_decider(CFG)) == run_trial(CFG, 5, perfect_decider(CFG))
