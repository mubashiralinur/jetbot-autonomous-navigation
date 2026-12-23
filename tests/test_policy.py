import math

import pytest

from jetbot_nav.policy import (
    CLASS_NAMES,
    Action,
    SafePolicy,
    apply_action,
    calibrate,
    choose_action,
)


@pytest.mark.parametrize(
    "probabilities, expected",
    [
        ([0.8, 0.1, 0.1], Action.LEFT),
        ([0.1, 0.8, 0.1], Action.FORWARD),
        ([0.1, 0.1, 0.8], Action.STOP),
        ([0.34, 0.33, 0.33], Action.LEFT),  # no threshold by default
    ],
)
def test_highest_probability_wins(probabilities, expected):
    assert choose_action(probabilities) is expected


def test_threshold_stops_only_when_unsure():
    assert choose_action([0.5, 0.4, 0.1], confidence_threshold=0.6) is Action.STOP
    assert choose_action([0.6, 0.3, 0.1], confidence_threshold=0.6) is Action.LEFT
    assert choose_action([0.1, 0.9, 0.0], confidence_threshold=0.6) is Action.FORWARD


def test_exact_tie_stops():
    assert choose_action([0.45, 0.45, 0.1]) is Action.STOP


@pytest.mark.parametrize("bad", [[0.5, 0.5], [float("nan"), 0.5, 0.5], []])
def test_bad_probabilities_are_rejected(bad):
    with pytest.raises(ValueError):
        choose_action(bad)


def test_class_order_is_the_image_folder_order():
    assert list(CLASS_NAMES) == sorted(CLASS_NAMES) == ["blocked", "free", "stop"]


def test_apply_action_uses_the_2022_speeds():
    class Recorder:
        def __init__(self):
            self.calls = []

        def left(self, speed):
            self.calls.append(("left", speed))

        def forward(self, speed):
            self.calls.append(("forward", speed))

        def stop(self):
            self.calls.append(("stop", None))

    robot = Recorder()
    for action in (Action.LEFT, Action.FORWARD, Action.STOP):
        apply_action(robot, action)
    assert robot.calls == [("left", 0.1), ("forward", 0.12), ("stop", None)]


def test_calibration_equals_dividing_the_scores():
    scores = [2.0, 0.5, -1.0]
    softmax = [math.exp(s) for s in scores]
    softmax = [s / sum(softmax) for s in softmax]
    expected = [math.exp(s / 3) for s in scores]
    expected = [s / sum(expected) for s in expected]
    assert calibrate(softmax, 3.0) == pytest.approx(expected)
    with pytest.raises(ValueError, match="temperature"):
        calibrate(softmax, 0)


def test_careful_rule_turns_when_it_is_not_sure_enough_to_drive():
    assert SafePolicy(window=1, forward_threshold=0.7)([0.3, 0.6, 0.1]) is Action.LEFT
    assert SafePolicy(window=1, forward_threshold=0.7)([0.1, 0.8, 0.1]) is Action.FORWARD
    assert SafePolicy(window=1, forward_threshold=0.7)([0.3, 0.1, 0.6]) is Action.STOP


def test_careful_rule_averages_the_last_images():
    policy = SafePolicy(window=3, forward_threshold=0.5)
    assert policy([0.0, 1.0, 0.0]) is Action.FORWARD
    assert policy([0.0, 0.4, 0.6]) is Action.FORWARD  # one odd image does not stop the robot
    assert policy([0.0, 0.0, 1.0]) is Action.STOP
    assert policy([0.0, 0.0, 1.0]) is Action.STOP


def test_careful_rule_rejects_bad_settings_and_values():
    with pytest.raises(ValueError):
        SafePolicy(window=0)
    with pytest.raises(ValueError):
        SafePolicy()([0.5, float("nan"), 0.5])
