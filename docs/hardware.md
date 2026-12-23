# Hardware and robot setup

**Status:** the robot was built and tested in 2022 and no longer exists. The cleaned code in
`src/jetbot_nav/robot/` was written in 2026 and has only been tested with fake hardware. It has not
been run on a Jetson or on a robot.

## Parts

As listed in the 2022 thesis:

| Part | Details in the thesis | Notes |
|---|---|---|
| Computer | NVIDIA Jetson Nano Developer Kit, 4 GB | Single-board computer with a quad-core Cortex-A57 and a 128-core Maxwell GPU |
| Camera | 8 MP CSI camera, 3280 x 2464, 160° wide-angle lens | Mounted at the front |
| Wi-Fi | Intel 8265 card with two antennas | The Jetson Nano has no built-in Wi-Fi |
| Storage | 64 GB microSD card | Holds the JetBot system image |
| Display | 0.91 inch PiOLED | Shows the IP address and basic system information |
| Motors | Two stepper motors with a motor driver | See the note below |
| Wheels | Two drive wheels and a caster ball | |
| Battery | 9000 mAh; 12 V | |
| Cooling | Fan on the Jetson heat sink | |

**Motors:** the thesis describes stepper motors, and I remember them that way too. The code, however,
is written for DC motors: the JetBot library sets a continuous speed for each wheel, and its parts
list uses DC gear motors with a "TT" shaft, which the thesis also mentions. The two motor
specifications in the thesis disagree as well (6 V / 0.8 A and 12 V / 400 mA). To build a new robot,
use the DC gear motors from NVIDIA's parts list.

## Assembly overview

The thesis does not record assembly steps. NVIDIA's
[JetBot hardware guide](https://jetbot.org/master/hardware_setup.html) covers this type of robot:
mount the motors, motor driver, caster ball and camera on the chassis, fit the Wi-Fi card under the
Jetson Nano module, then connect the display, the motor driver and the battery.

## Software setup

1. Write the JetBot SD card image for the 4 GB Jetson Nano to the card, following
   [NVIDIA's instructions](https://jetbot.org/master/software_setup/sd_card.html).
2. Connect the robot to Wi-Fi. The display then shows its IP address.
3. On a computer in the same network, open `http://<robot-ip>:8888` for JupyterLab.
4. Clone this repository onto the robot.

The JetBot image has an old Python and PyTorch, and its `pip` may not be able to install from
`pyproject.toml`. Run the code from the source folder instead:

```bash
cd jetbot-autonomous-navigation
export PYTHONPATH=src
```

## Running on the robot

**1. Check the motors.** Put the robot on a stand first, so the wheels turn freely.

```bash
python3 -m jetbot_nav.robot.teleop
```

**2. Collect images.** In a JupyterLab notebook started in the repository folder:

```python
import sys

sys.path.insert(0, "src")
from jetbot_nav.robot.collect_data import launch

camera = launch("dataset")  # one button per class
```

Run `camera.stop()` when you are done.

**3. Train.** Copy `dataset/` to a laptop or PC and train there (see the [README](../README.md)).
Training writes two checkpoints. Copy `best_model_jetson.pth` to the robot. It uses the older file
format, which old PyTorch versions can read.

**4. Drive.** Keep a hand near the robot. The commands below were never tested on real hardware.

```bash
python3 -m jetbot_nav.robot.live_demo --checkpoint best_model_jetson.pth
```

Press Ctrl+C to stop. The program stops the motors on Ctrl+C, on `kill`, on any error and if the
camera delivers no new image for one second. It cannot stop them after a power loss, a system
freeze or `kill -9`. Add `--confidence-threshold 0.6` to stop whenever the model is unsure.

## Compatibility

- `policy.py`, `model.py` and `robot/` use Python 3.6 syntax. CI checks this with
  [vermin](https://github.com/netromdk/vermin).
- I loaded a `best_model_jetson.pth` file with Python 3.8 and PyTorch 1.9 on a Mac, and its
  predictions matched the current PyTorch version exactly. That is the oldest combination I could
  install. Nothing was tested on a real Jetson Nano.
- Training, evaluation and the simulator need Python 3.10 or later and are meant for a laptop or PC.
