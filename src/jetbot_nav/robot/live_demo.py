"""Drive the robot from its camera: blocked -> left, free -> forward, stop -> stop.

The 2022 version ran inside a camera callback. This one uses a plain loop, so that
every way out of it, including an error or Ctrl+C, passes through `robot.stop()`.
"""

import argparse
import signal
import sys
import time
from typing import Callable, Optional, Sequence

from ..policy import FORWARD_SPEED, TURN_SPEED, apply_action, choose_action
from . import import_jetbot

CAMERA_TIMEOUT = 1.0  # seconds without a new frame before giving up


def drive(
    camera,
    robot,
    predict: Callable[..., Sequence[float]],
    confidence_threshold: Optional[float] = None,
    forward_speed: float = FORWARD_SPEED,
    turn_speed: float = TURN_SPEED,
    camera_timeout: float = CAMERA_TIMEOUT,
) -> None:
    """Run until interrupted. The motors are always stopped on the way out."""
    last_frame, last_time = None, time.time()
    try:
        while True:
            frame = camera.value
            if frame is last_frame:
                # JetBot's camera thread can end silently. Do not drive on an old image.
                if time.time() - last_time > camera_timeout:
                    raise RuntimeError("no new camera frame for {} s".format(camera_timeout))
                time.sleep(0.005)
                continue
            last_frame, last_time = frame, time.time()
            action = choose_action(predict(frame), confidence_threshold)
            apply_action(robot, action, forward_speed, turn_speed)
    finally:
        robot.stop()


def make_predictor(checkpoint: str, device: str) -> Callable[..., Sequence[float]]:
    from ..model import image_to_tensor, load_checkpoint, predict_probabilities

    model, _ = load_checkpoint(checkpoint, device)

    def predict(bgr_frame):
        return predict_probabilities(model, image_to_tensor(bgr_frame[:, :, ::-1]))[0]

    return predict


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--forward-speed", type=float, default=FORWARD_SPEED)
    parser.add_argument("--turn-speed", type=float, default=TURN_SPEED)
    parser.add_argument(
        "--confidence-threshold", type=float, help="stop when the best probability is below this"
    )
    args = parser.parse_args(argv)

    jetbot = import_jetbot()
    predict = make_predictor(args.checkpoint, args.device)
    # Turn a plain `kill` into a normal exit, so that `finally` still stops the motors.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))

    robot = jetbot.Robot()
    camera = None
    try:
        camera = jetbot.Camera.instance(width=224, height=224)
        print("Driving. Press Ctrl+C to stop.")
        drive(
            camera,
            robot,
            predict,
            args.confidence_threshold,
            args.forward_speed,
            args.turn_speed,
        )
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        robot.stop()
        if camera is not None:
            camera.stop()


if __name__ == "__main__":
    main()
