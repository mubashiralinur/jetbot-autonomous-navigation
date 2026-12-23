"""Robot code, tested with fake hardware. Nothing here proves it works on a real robot."""

import sys

import numpy as np
import pytest

from jetbot_nav.robot import collect_data, import_jetbot, live_demo, teleop

FREE, BLOCKED = [0.1, 0.8, 0.1], [0.8, 0.1, 0.1]


class FakeRobot:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name not in ("left", "right", "forward", "backward", "stop"):
            raise AttributeError(name)
        return lambda *args: self.calls.append((name, *args))

    @property
    def moving(self):
        return self.calls[-1][0] != "stop"


class FakeCamera:
    """Returns a new frame every time `value` is read, like a live camera."""

    @property
    def value(self):
        return np.zeros((224, 224, 3), dtype=np.uint8)


def predictions_then(error, *probabilities):
    """A model that gives these answers and then raises an error."""
    answers = iter(probabilities)

    def predict(frame):
        for answer in answers:
            return answer
        raise error

    return predict


@pytest.mark.parametrize("error", [RuntimeError("model failed"), KeyboardInterrupt(), SystemExit()])
def test_motors_stop_after_any_error(error):
    robot = FakeRobot()
    with pytest.raises(type(error)):
        live_demo.drive(FakeCamera(), robot, predictions_then(error, FREE, BLOCKED))
    assert robot.calls == [("forward", 0.12), ("left", 0.1), ("stop",)]


def test_motors_stop_on_invalid_probabilities():
    robot = FakeRobot()
    with pytest.raises(ValueError):
        live_demo.drive(FakeCamera(), robot, predictions_then(None, FREE, [float("nan")] * 3))
    assert not robot.moving


def test_motors_stop_when_the_camera_freezes():
    class FrozenCamera:
        value = np.zeros((224, 224, 3), dtype=np.uint8)

    robot = FakeRobot()
    with pytest.raises(RuntimeError, match="no new camera frame"):
        live_demo.drive(FrozenCamera(), robot, lambda frame: FREE, camera_timeout=0.05)
    assert robot.calls == [("forward", 0.12), ("stop",)]


def test_confidence_threshold_reaches_the_policy():
    robot = FakeRobot()
    predict = predictions_then(KeyboardInterrupt(), [0.3, 0.4, 0.3])
    with pytest.raises(KeyboardInterrupt):
        live_demo.drive(FakeCamera(), robot, predict, confidence_threshold=0.9)
    assert robot.calls == [("stop",), ("stop",)]


def test_camera_frames_are_converted_from_bgr_to_rgb(tmp_path):
    from jetbot_nav.model import (
        build_model,
        image_to_tensor,
        load_checkpoint,
        predict_probabilities,
        save_checkpoint,
    )

    path = str(tmp_path / "model.pth")
    save_checkpoint(path, build_model())
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    model, _ = load_checkpoint(path)
    expected = predict_probabilities(model, image_to_tensor(rgb))[0]
    assert live_demo.make_predictor(path, "cpu")(rgb[:, :, ::-1]) == expected


def test_live_demo_main_stops_motors_and_camera(monkeypatch):
    robot = FakeRobot()

    class Camera(FakeCamera):
        stopped = False

        @classmethod
        def instance(cls, width, height):
            return cls()

        def stop(self):
            Camera.stopped = True

    class FakeJetbot:
        Robot = staticmethod(lambda: robot)

    FakeJetbot.Camera = Camera
    monkeypatch.setitem(sys.modules, "jetbot", FakeJetbot)
    monkeypatch.setattr(
        live_demo, "make_predictor", lambda *a: predictions_then(KeyboardInterrupt(), FREE)
    )
    live_demo.main(["--checkpoint", "unused.pth"])
    assert robot.calls[0] == ("forward", 0.12)
    assert not robot.moving and Camera.stopped


def test_teleop_step_stops_even_if_interrupted(monkeypatch):
    def interrupted(_):
        raise KeyboardInterrupt

    robot = FakeRobot()
    monkeypatch.setattr(teleop.time, "sleep", interrupted)
    with pytest.raises(KeyboardInterrupt):
        teleop.step(robot, "w")
    assert robot.calls == [("forward", 0.4), ("stop",)]


def test_missing_jetbot_gives_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "jetbot", None)  # makes `import jetbot` fail
    with pytest.raises(ImportError, match="only works on a Jetson Nano"):
        import_jetbot()


def test_snapshots_go_into_class_folders(tmp_path):
    path = collect_data.save_snapshot(str(tmp_path), "stop", b"jpeg")
    assert path.startswith(str(tmp_path / "stop")) and path.endswith(".jpg")
    assert collect_data.count_images(str(tmp_path), "stop") == 1
    assert collect_data.count_images(str(tmp_path), "free") == 0
    with pytest.raises(ValueError):
        collect_data.save_snapshot(str(tmp_path), "left", b"jpeg")
