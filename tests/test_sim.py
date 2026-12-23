import math
from pathlib import Path

import numpy as np
import pytest
from broken_worker import fails_to_start_twice

from jetbot_nav.policy import Action
from jetbot_nav.sim import closed_loop
from jetbot_nav.sim import render as render_module
from jetbot_nav.sim.closed_loop import (
    Driver,
    SimRobot,
    Trial,
    clean_stop,
    perfect_decider,
    run_side_by_side,
    run_trials,
    start_trial,
    summarize,
)
from jetbot_nav.sim.corrupt import CORRUPTIONS
from jetbot_nav.sim.generate import FINAL_TEST_STREAM, PAINTS, generate, scene_images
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


def test_destination_is_drawn_red_in_the_center(scene):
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
    return lambda trials: ([probabilities] * len(trials), [None] * len(trials))


def run_one(index, decide):
    return run_side_by_side([Trial(CFG, index)], decide)[0]


def test_trial_outcomes():
    assert run_one(0, always(Action.FORWARD))["outcome"] == "collision"
    assert run_one(0, always(Action.LEFT))["outcome"] == "timeout"
    assert run_one(0, always(Action.STOP))["outcome"] == "stopped_elsewhere"


def test_true_labels_reach_some_destinations_without_collisions():
    results = run_trials(CFG, Driver(), range(6), workers=0)
    outcomes = [r["outcome"] for r in results]
    assert "collision" not in outcomes
    assert "reached" in outcomes
    assert not any(r["late_stop"] for r in results)


def test_trials_are_repeatable_and_start_free():
    scene, pose, _ = start_trial(CFG, 5)
    assert label_pose(scene, pose, CFG) == "free"
    assert run_one(5, perfect_decider()) == run_one(5, perfect_decider())


def test_running_side_by_side_changes_nothing():
    together = run_trials(CFG, Driver(mistakes=0.05), range(5), workers=0)
    assert together == [run_one(i, perfect_decider(0.05)) for i in range(5)]
    assert run_trials(CFG, Driver(mistakes=0.05), range(5), workers=2) == together


def approaching(scene, distance):
    """A trial with the robot this far in front of the destination, facing it."""
    trial = Trial(CFG, 0)
    trial.scene = scene
    trial.robot.pose = Pose(1.6 - 0.05 - CFG.camera_forward - distance, 1.0, 0.0)
    trial.path = [trial.robot.pose]
    return trial


STOP, FORWARD = [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]


def drive(trial, steps_forward):
    """Drive until the stop is due, then this many more steps, then stop."""
    while label_pose(trial.scene, trial.robot.pose, CFG) != "stop":
        trial.step(FORWARD)
    for _ in range(steps_forward):
        trial.step(FORWARD)
    while trial.outcome is None:
        trial.step(STOP)
    return trial.result()


def test_a_prompt_stop_is_not_late(scene):
    result = drive(approaching(scene, 0.40), steps_forward=0)
    assert (result["outcome"], result["late_stop"]) == ("reached", False)
    assert clean_stop(result)
    assert result["gap_cm"] == pytest.approx(29, abs=2)


def test_stopping_after_more_than_five_centimeters_is_late(scene):
    result = drive(approaching(scene, 0.40), steps_forward=4)  # about 2 cm per step
    assert (result["outcome"], result["late_stop"]) == ("reached", True)
    assert not clean_stop(result)


def test_touching_the_destination_is_a_collision_and_a_late_stop(scene):
    trial = approaching(scene, 0.40)
    while trial.outcome is None:
        trial.step(FORWARD)
    result = trial.result()
    assert result["outcome"] == "collision"
    assert result["hit"] == "destination"
    assert result["late_stop"] is True


def test_delay_makes_the_motors_follow_older_decisions():
    decisions = [Action.FORWARD, Action.FORWARD, Action.STOP, Action.STOP, Action.STOP]
    scores = {Action.FORWARD: [0, 1, 0], Action.STOP: [0, 0, 1]}
    trial = Trial(CFG, 0, delay=0.4)
    assert [trial.step(scores[d]) for d in decisions] == [None, None, *decisions[:3]]
    moved = [a != b for a, b in zip(trial.path, trial.path[1:])]
    assert moved == [False, False, True, True, False]


def test_delay_causes_late_stops_even_with_perfect_labels():
    on_time = summarize(run_trials(CFG, Driver(), range(8), workers=0))
    delayed = summarize(run_trials(CFG, Driver(delay=0.8), range(8), workers=0))
    assert on_time["stop_due"] > 0 and on_time["late_stops"] == 0
    assert delayed["late_stops"] > 0


def test_late_stop_rate_only_counts_trials_with_a_stop_due():
    row = {"outcome": "timeout", "hit": None, "seconds": 300.0, "gap_cm": 80.0}
    late = {"outcome": "reached", "hit": None, "seconds": 10.0, "gap_cm": 20.0, "late_stop": True}
    summary = summarize([{**row, "late_stop": None}, late, {**late, "late_stop": False}])
    assert (summary["stop_due"], summary["late_stops"]) == (2, 1)
    assert summary["late_stop_rate"] == 0.5
    assert summary["clean_stop_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_skipping_pixels_does_not_change_the_image(monkeypatch):
    poses = [start_trial(CFG, i)[:2] for i in range(4)]
    fast = [render(s, p, CFG, np.random.default_rng(0)) for s, p in poses]
    monkeypatch.setattr(render_module, "_pixels_near", lambda rays, *rest: np.arange(len(rays)))
    slow = [render(s, p, CFG, np.random.default_rng(0)) for s, p in poses]
    assert all(np.array_equal(a, b) for a, b in zip(fast, slow))


def test_final_test_scenes_are_new():
    old, new = scene_images(CFG, 0), scene_images(CFG, 0, FINAL_TEST_STREAM)
    assert not np.array_equal(old["free"], new["free"])


@pytest.mark.parametrize("paint", PAINTS)
def test_paint_changes_only_the_obstacles(paint):
    plain, painted = scene_images(CFG, 1), scene_images(CFG, 1, paint=paint)
    changed = np.mean([(plain[c] != painted[c]).any(axis=2).mean() for c in plain])
    assert 0 < changed < 0.5


def test_corruptions_keep_the_format_and_change_the_image():
    image = scene_images(CFG, 2)["free"]
    for change in CORRUPTIONS.values():
        changed = change(image, np.random.default_rng(0))
        assert changed.shape == image.shape and changed.dtype == np.uint8
        assert not np.array_equal(changed, image)


def test_worker_that_fails_to_start_is_started_again(tmp_path, monkeypatch):
    marker = tmp_path / "tries"
    marker.write_text("0")
    monkeypatch.setattr(closed_loop, "_simulate", fails_to_start_twice)
    assert len(closed_loop._start_workers([(str(marker),)])) == 1
    assert marker.read_text() == "3"
    marker.write_text("-5")
    with pytest.raises(RuntimeError, match="could not be started"):
        closed_loop._start_workers([(str(marker),)])
