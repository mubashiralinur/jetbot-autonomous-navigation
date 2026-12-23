"""Code that runs on the robot. This is the only package that imports `jetbot`.

Python 3.6 syntax only. None of it has been run on a real Jetson or robot.
"""


def import_jetbot():
    """Return the `jetbot` package, or explain what is missing."""
    try:
        import jetbot
    except ImportError as error:
        raise ImportError(
            "The 'jetbot' package is not installed. This command only works on a Jetson Nano "
            "running the NVIDIA JetBot SD card image. See docs/hardware.md. "
            "To try the project without a robot, use the laptop commands in README.md."
        ) from error
    return jetbot
