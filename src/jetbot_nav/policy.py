"""Turn class probabilities into a robot action.

This module has no hardware or PyTorch imports, so the same rule runs on the
robot, in the simulator and in the tests. Python 3.6 syntax only.
"""

import math
from enum import Enum
from typing import Optional, Sequence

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
