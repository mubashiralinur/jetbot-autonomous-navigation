"""Move the robot in short steps from the keyboard, to test the motors.

New in 2026. The thesis mentions a teleoperation notebook but does not print it, so
this follows the button steps in Appendix I (basic motion).
"""

import argparse
import time
from typing import Optional, Sequence

from . import import_jetbot

# key: (robot method, speed), with the speeds used in Appendix I
KEYS = {
    "w": ("forward", 0.4),
    "s": ("backward", 0.4),
    "a": ("left", 0.3),
    "d": ("right", 0.3),
}


def step(robot, key: str, duration: float = 0.5) -> None:
    """Run one timed movement and always stop the motors after it."""
    method, speed = KEYS[key]
    try:
        getattr(robot, method)(speed)
        time.sleep(duration)
    finally:
        robot.stop()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=0.5, help="seconds per step")
    args = parser.parse_args(argv)

    robot = import_jetbot().Robot()
    print("w forward, s backward, a left, d right, q quit. Press Enter after each key.")
    try:
        while True:
            key = input("> ").strip().lower()
            if key == "q":
                break
            if key in KEYS:
                step(robot, key, args.duration)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        robot.stop()


if __name__ == "__main__":
    main()
