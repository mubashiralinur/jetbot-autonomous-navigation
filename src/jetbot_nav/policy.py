"""Turn class probabilities into a robot action.

This module has no hardware or PyTorch imports, so the same rule runs on the
robot, in the simulator and in the tests. Python 3.6 syntax only.
"""

import math
from collections import deque
from enum import Enum
from typing import List, Optional, Sequence

# Alphabetical, because torchvision's ImageFolder numbers the class folders that way.
CLASS_NAMES = ("blocked", "free", "stop")

# Motor speeds used in the 2022 live demo (range 0 to 1).
FORWARD_SPEED = 0.12
TURN_SPEED = 0.1


class Action(Enum):
    LEFT = "left"
    FORWARD = "forward"
    STOP = "stop"


CLASS_TO_ACTION = {
    "blocked": Action.LEFT,
    "free": Action.FORWARD,
    "stop": Action.STOP,
}


def choose_action(
    probabilities: Sequence[float], confidence_threshold: Optional[float] = None
) -> Action:
    """Return the action for probabilities given in CLASS_NAMES order.

    The highest probability wins, as in 2022. An exact tie stops the robot (the
    2022 code sent no command on a tie). If `confidence_threshold` is set, the
    robot also stops when the highest probability is below it.
    """
    values = [float(p) for p in probabilities]
    if len(values) != len(CLASS_NAMES):
        raise ValueError("expected {} probabilities, got {}".format(len(CLASS_NAMES), len(values)))
    if not all(math.isfinite(p) for p in values):
        raise ValueError("probabilities must be finite, got {}".format(values))

    best = max(values)
    if values.count(best) > 1:
        return Action.STOP
    if confidence_threshold is not None and best < confidence_threshold:
        return Action.STOP
    return CLASS_TO_ACTION[CLASS_NAMES[values.index(best)]]


def calibrate(probabilities: Sequence[float], temperature: float) -> List[float]:
    """Soften (temperature above 1) or sharpen softmax probabilities.

    This equals dividing the network's raw scores by the temperature before softmax.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive, got {}".format(temperature))
    logs = [math.log(max(float(p), 1e-12)) / temperature for p in probabilities]
    top = max(logs)
    scaled = [math.exp(value - top) for value in logs]
    return [value / sum(scaled) for value in scaled]


class SafePolicy:
    """A more careful rule, added in 2026. It has a short memory, so use one per robot.

    It averages the calibrated probabilities of the last `window` images and drives
    forward only if the average for `free` reaches `forward_threshold`. When it is not
    sure enough, it turns left: turning on the spot cannot hit anything.
    """

    def __init__(
        self, window: int = 3, forward_threshold: float = 0.7, temperature: float = 1.0
    ) -> None:
        if window < 1 or not 0 <= forward_threshold <= 1:
            raise ValueError("window must be at least 1 and forward_threshold between 0 and 1")
        self.forward_threshold = forward_threshold
        self.temperature = temperature
        self.recent = deque(maxlen=window)  # type: deque

    def __call__(self, probabilities: Sequence[float]) -> Action:
        choose_action(probabilities)  # checks the length and that all values are finite
        self.recent.append(calibrate(probabilities, self.temperature))
        average = [sum(column) / len(self.recent) for column in zip(*self.recent)]
        action = choose_action(average)
        if action is Action.FORWARD and max(average) < self.forward_threshold:
            return Action.LEFT
        return action


def apply_action(
    robot, action: Action, forward_speed: float = FORWARD_SPEED, turn_speed: float = TURN_SPEED
) -> None:
    """Send an action to any object with `left`, `forward` and `stop` methods."""
    if action is Action.LEFT:
        robot.left(turn_speed)
    elif action is Action.FORWARD:
        robot.forward(forward_speed)
    else:
        robot.stop()
