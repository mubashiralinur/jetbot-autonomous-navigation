# JetBot Autonomous Navigation

A small robot that avoids obstacles and stops at a red vase, using one camera and an image classifier.

[![CI](https://github.com/mubashiralinur/jetbot-autonomous-navigation/actions/workflows/ci.yml/badge.svg)](https://github.com/mubashiralinur/jetbot-autonomous-navigation/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Small green robot next to a red vase on a white floor with black boxes and cylinders](assets/robot-reaching-destination.jpg)

*The robot at its destination, the red vase, during testing in 2022.*

## What it does

This was our 2022 bachelor project in electrical engineering at NUML Islamabad. The robot has no map
and no planned path. It looks at one camera image at a time, and a neural network decides whether to
drive forward, turn left or stop. The interesting part is how far such a simple rule gets, and where
it fails.

In 2026 I went back to the thesis, fixed several bugs in the training and evaluation code, added
tests, and built a small simulator, because the original dataset, weights and robot are gone. **The
cleaned code has not been run on the physical robot.**

## How it works

```mermaid
flowchart LR
    A[CSI camera] --> B[224 x 224 image]
    B --> C[AlexNet, pretrained on ImageNet,<br/>new 3-class output layer]
    C --> D[Softmax]
    D --> E{Most likely class}
    E -->|blocked| F[Turn left]
    E -->|free| G[Drive forward]
    E -->|stop| H[Stop]
    F --> A
    G --> A
    H --> A
```

| Index | Class | The camera sees | Action |
|---|---|---|---|
| 0 | `blocked` | an obstacle or the edge right ahead | turn left |
| 1 | `free` | room to drive | drive forward |
| 2 | `stop` | the destination right ahead | stop |

We trained the network on images taken with the robot's own camera. The 2022 settings are still the
defaults: SGD, learning rate 0.001, momentum 0.9, batch size 16 and 40 epochs. More detail is in
[docs/how-it-works.md](docs/how-it-works.md).

## Photos from 2022

| | | |
|---|---|---|
| ![Green two-wheeled robot with a Jetson Nano board and two antennas on a yellow floor](assets/robot-basic-motion-test.jpg) | ![Robot on a white floor facing away from the camera, with black obstacles around it](assets/robot-detecting-obstacle.jpg) | ![Robot turned sideways on the white floor between black obstacles](assets/robot-avoiding-obstacle.jpg) |
| Testing basic motion | Detecting an obstacle | Turning away from it |

## Results reported in 2022

As reported in the 2022 thesis (Table 5.3), on the real robot:

| Route | Trials | Collision avoidance | Stopping at destination | Execution time |
|---|---|---|---|---|
| x to y | 5 | 83% | 74% | 300 s |
| y to z | 5 | 82% | 77% | 300 s |

**Read these with care.** There were only 5 trials per route, and the thesis does not explain how the
percentages were calculated. They cannot be simple success counts, because 5 trials only allow
multiples of 20%. The thesis also describes collisions with some obstacles and late stopping. See
[docs/results.md](docs/results.md).

## Simulation results (added 2026)

Separate from the 2022 results above. The images are **computer-generated**, are not the original
dataset, and do not show how the real robot would perform. I fixed the simulator's rules before the
first training run and did not tune them afterwards.

![Animated simulation: camera view on the left, map with the robot's path to the red vase on the right](assets/simulation/closed-loop-trial.gif)

*One of the 150 trials that reached the vase (layout 0, 88 simulated seconds, sped up).*

**Image classification:** 91.9% on test images from scenes not used in training (124 of 135 correct).

**Driving:** the trained model drove a simulated robot through 200 random layouts it had never seen.

| Outcome | Trained model | Perfect labels, same rule |
|---|---|---|
| Reached the destination | 75% | 68% |
| Collision | 2% | 0% |
| Stopped in the wrong place | 3% | 0% |
| Timeout after 300 s | 20% | 32% |

The second column replaces the network with the correct answer for every image. It shows that the
driving rule itself is the main limit: without a map or memory, the robot can repeat the same loop
until time runs out. The model probably does better because its occasional mistakes break these
loops. [docs/results.md](docs/results.md) describes how I tested this.

## Quick start on a laptop

You need Python 3.10 or later. No robot or GPU is required.

```bash
git clone https://github.com/mubashiralinur/jetbot-autonomous-navigation.git
cd jetbot-autonomous-navigation
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Then run the whole pipeline on a small **synthetic** dataset of drawn shapes. It only checks that
everything works. The drawings are easy on purpose, so high scores on them mean nothing.

```bash
python -m jetbot_nav.demo_data --output data/demo
python -m jetbot_nav.train --data data/demo --output runs/demo --epochs 3
python -m jetbot_nav.evaluate --data data/demo --checkpoint runs/demo/best_model.pth
python -m jetbot_nav.predict data/demo/stop/synthetic_stop_000.jpg --checkpoint runs/demo/best_model.pth
```

The first training run downloads the pretrained AlexNet weights (233 MB). Add `--no-pretrained` to
skip the download.

**Your own images** go into one folder per class. Training makes the 70/15/15 split itself.

```
dataset/
  blocked/   *.jpg
  free/      *.jpg
  stop/      *.jpg
```

To repeat the simulation:

```bash
python -m jetbot_nav.sim.generate --output data/sim
python -m jetbot_nav.train --data data/sim --output runs/sim
python -m jetbot_nav.sim.closed_loop --checkpoint runs/sim/best_model.pth
```

On my laptop (Apple M1), training took about 10 minutes and the 200 trials about 20 minutes. Add
`--trials 20` for a quick look.

To run the tests: `pip install -e ".[dev]"`, then `pytest`.

## Running on a JetBot

[docs/hardware.md](docs/hardware.md) lists the parts, the software setup and the commands for motor
tests, data collection and the live demo. The code for the robot keeps to Python 3.6 syntax for the
old JetBot system image, but none of it has been tested on a real Jetson Nano.

## What I fixed in 2026

- **Accuracy:** the old formula, `abs(labels - predictions)`, counted a mix-up of `blocked` (0) and
  `stop` (2) as two errors. It came from a two-class example, where it is correct.
- **Dropout:** the model was never switched to evaluation mode, so the same image could get
  different scores, even while driving.
- **Data split:** the best epoch was chosen on the same 50 images used to report accuracy. There are
  now separate training, validation and test sets with a fixed seed.

The full list, with corrections to the thesis text, is in
[docs/thesis-notes.md](docs/thesis-notes.md). The original code is in
[notebooks/original_2022](notebooks/original_2022/).

## Limitations

- The robot was trained and tested in one arena, with few trials.
- It hit some obstacles and often stopped late at the destination.
- It always turns left, whatever the obstacle's position.
- It does not search for the destination or plan a path, so it can miss it or drive in loops.
- The original dataset, trained weights and training curves are not available.
- The simulator is simple, and its results do not transfer to the real robot.

## Future work

- Collect a new dataset in several rooms and test the cleaned code on a real JetBot.
- Turn towards the side with more room instead of always left.
- Remember where the destination was last seen, and search for it when it is out of view.
- Add a path planner such as A*. The thesis proposed informed graph search for shorter routes.

## My contributions

I am Mubashir Ali Noor Qazi ([LinkedIn](https://www.linkedin.com/in/mqazi1)), listed as "Mubashir
Ali" in the thesis. I was the main contributor to this project. In 2022 I worked on:

- assembling the robot and setting up the Jetson Nano
- testing basic motion and running the route trials
- collecting the images and adding the `stop` class
- training the model and writing the live demo

In 2026 I published this repository with the corrected code, the tests and the simulator.

**Team:** this was a group project with Bilal Zafar, Hamza Farooq and Saba Haseeb, supervised by Engr. Faraz Ahmed.

**Acknowledgements:** the 2022 code closely follows the collision avoidance example of
[NVIDIA JetBot](https://github.com/NVIDIA-AI-IOT/jetbot), which has two classes. Our extension is
the third class, `stop`, and stopping at the destination.

## License

[MIT](LICENSE). NVIDIA's notice is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
