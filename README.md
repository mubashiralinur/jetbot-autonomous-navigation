# JetBot Autonomous Navigation

**A prototype robot that avoids obstacles and stops at a red vase, using one camera and an image classifier.**

[![CI](https://github.com/mubashiralinur/jetbot-autonomous-navigation/actions/workflows/ci.yml/badge.svg)](https://github.com/mubashiralinur/jetbot-autonomous-navigation/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Small green robot next to a red vase on a white floor with black boxes and cylinders](assets/robot-reaching-destination.jpg)

*The robot at its destination, the red vase, during testing in 2022.*

## The story

**My 2022 robot sometimes crashed and often stopped too late. Why, and can I fix it using only one camera?**

In 2022 our team built this robot. It worked much of the time, but it hit some obstacles and often
stopped late: the thesis reports 74% and 77% for stopping at the destination. In 2026 I reread the
code and found real mistakes, including dropout left on while driving and a wrong accuracy formula.
The robot and the data are gone, so I built a simulator and changed one thing at a time.

**The answer so far is only partial, and I have not fixed it yet.** In the simulator:

- **Turning dropout off made no clear difference:** 5 collisions in 300 trials before, 8 after.
- **A newer network did not help.** It was slightly more accurate on images, but one of its three
  trained copies crashed in 26 of 100 trials. The other two crashed once in 200.
- **A more careful driving rule helped the most.** With the newer network, it cut the collisions from
  27 to 14 in 300 trials.
- **No version clearly beat the 2022 setup,** and late stops almost never happened.
- **A slow reaction can cause late stops.** I then added a delay between the camera and the motors.
  With 0.8 seconds, the setup like 2022 stopped late in 33 of 300 trials instead of 1. With 0.4
  seconds or less, it was 3 at most. I do not know how slow the real robot was, so this is a possible
  cause and not a proven one.

![Two bar charts. Collisions: 1.7% for the setup like 2022, 2.7% with dropout off, 9.0% with the newer network and 4.7% with the careful rule. Late stops: 1 of 26, 0 of 17, 0 of 8 and 0 of 50](assets/benchmark/investigation.png)

*Each step keeps the changes above it. A stop is late if the robot drives more than 5 cm after it
should have stopped, or touches the vase. Most robots stopped a little early, so few trials count
for late stops. This chart is without the delay. The original robot cannot be retested, so this does not prove what caused the 2022
crashes.*

## The problem and how this can help

Many simple robots follow a fixed path or react to a basic distance sensor. A fixed path fails when
something is moved. A basic distance sensor can tell that something is there, but not what it is, so
the robot cannot tell an obstacle from the place it is meant to reach.

This project uses one camera instead. A small neural network learns from example pictures what is
blocked, what is free and what the destination looks like. To use the robot in a new place, you
collect new pictures and retrain it instead of writing new rules.

It could be a starting point for:

- **Hazardous places:** sending a robot where it is unsafe for people.
- **Cleaning and indoor delivery:** moving around furniture and stopping at a chosen spot.
- **People with limited mobility:** fetching or carrying small items.
- **Students and hobbyists:** a small, readable example of the full path from pictures to a driving
  robot, including the mistakes and how they were found.

The first three are uses named in the thesis, not things this prototype was tested for. A real
product would need more sensors and safety checks.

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

The robot looks at one image at a time and has no map, no memory and no planned path. In 2022 we
trained the network on images from the robot's own camera. Those settings are still the defaults:
SGD, learning rate 0.001, momentum 0.9, batch size 16 and 40 epochs. More detail is in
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

These are separate from the 2022 results. The images are **computer-generated**, are not the original
dataset, and do not show how the real robot would perform. I fixed the rules before the final runs
and did not tune the simulator towards the thesis figures.

<!-- results-table:start -->
| | AlexNet (2022) | MobileNetV3-Small | DINOv2-small |
|---|---|---|---|
| Accuracy | 91.7% (91.0 to 92.0) | 92.6% (91.0 to 93.7) | 88.7% (88.3 to 89.0) |
| Macro F1 | 91.6% (91.0 to 92.0) | 92.5% (91.0 to 93.6) | 88.7% (88.4 to 88.9) |
| Reached the vase | 78.0% (76.0 to 80.0) | 76.3% (65.0 to 87.0) | 58.0% (46.0 to 69.0) |
| Collisions | 2.7% (1.0 to 6.0) | 9.0% (0.0 to 26.0) | 4.7% (1.0 to 11.0) |
| Late stops, of stops due | 0 of 17 | 0 of 8 | 0 of 4 |
| Parameters | 57.0 million | 1.5 million | 21.6 million |
| File size | 228 MB | 6 MB | 87 MB |
| CPU time per image, median (p95) | 10 ms (13 ms) | 4 ms (4 ms) | 23 ms (26 ms) |
<!-- results-table:end -->

*Mean of 3 trained networks, with the lowest and highest in brackets. Accuracy is on 300 new images.
Each network drove 100 new layouts, the same ones for all three models. Speed was measured on an
Apple M1 processor and says nothing about a Jetson Nano.*

![Animated simulation: camera view on the left, map with the robot's path to the red vase on the right](assets/benchmark/driving.gif)

*MobileNetV3-Small on the first new layout where it stopped cleanly at the vase, sped up.*

![Camera images above heatmaps for AlexNet and MobileNetV3-Small, three correct and three wrong predictions each](assets/benchmark/heatmaps.png)

*Grad-CAM heatmaps: yellow areas mattered most for the decision. These are the first correct and the
first wrong image of each class, not a selection.*

**What I learned:** Better image accuracy did not mean safer driving, and training a network only once
can mislead: two of the three MobileNets drove almost without collisions and the third did not. The
driving rule matters as much as the network. Even with perfect labels, the robot ran out of time in
101 of 300 layouts, because it has no memory and always turns left.

### Does a slow reaction explain the late stops?

![Two line charts over a delay of 0, 0.2, 0.4 and 0.8 seconds. Late stops at 0.8 seconds: 11% for the setup like 2022, 17% for MobileNetV3-Small with the careful rule and 80% with perfect labels. Collisions at 0.8 seconds: 1.7%, 13.7% and 1%](assets/benchmark/delay.png)

*I added this test after seeing the results above, and fixed the delays and both measures before
running it.*

The robot acts on an image that is already 0.2, 0.4 or 0.8 seconds old. Only the longest delay made
the setup like 2022 stop late more often, and it did not add collisions (5 of 300 with and without
it). My final version, MobileNetV3-Small with the careful rule, coped worse: with 0.8 seconds it
stopped late in 51 trials instead of 0 and crashed in 41 instead of 14.

[docs/results.md](docs/results.md) has every number, the tests with darker, blurred and noisy images,
and the ONNX and INT8 versions.

## Quick start on a laptop

You need Python 3.10 or later. No robot or graphics card is required.

```bash
git clone https://github.com/mubashiralinur/jetbot-autonomous-navigation.git
cd jetbot-autonomous-navigation
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[upgrade]"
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
skip the download, or `--arch mobilenet_v3_small` to train the smaller network (10 MB).

**Your own images** go into one folder per class. Training makes the 70/15/15 split itself.

```
dataset/
  blocked/   *.jpg
  free/      *.jpg
  stop/      *.jpg
```

**To repeat the simulation results,** run one command. It makes the images, trains all networks, runs
every experiment and draws the figures. The first line is a quick check that takes about a minute.

```bash
python -m jetbot_nav.sim.benchmark --quick
python -m jetbot_nav.sim.benchmark
```

The full run took about three and a half hours on my laptop (Apple M1). If it is interrupted, start it
again and it continues where it stopped.

**To try the demo app,** install `".[app]"` and follow [app/README.md](app/README.md). You pick a
simulated scene or upload an image and see the probabilities, a heatmap and the chosen action.

To run the tests: `pip install -e ".[dev,upgrade]"`, then `pytest`.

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
- It has no memory and no path planning, so it can miss the destination or drive in loops.
- The original dataset, trained weights and training curves are not available.
- The simulator is simple: the images are plain drawings, and the delay of the real robot is unknown.
  Its results do not carry over to the real robot.
- Three trained networks per model are too few to say which model drives best.

## Future work

- Measure the delay between camera and motors on a real JetBot, and make the driving rule allow for it.
- Train more copies of each network, and try the careful rule with AlexNet too.
- Turn towards the side with more room, and remember where the destination was last seen.
- Collect a new dataset in several rooms and test the code on a real JetBot.
- Add a path planner such as A*. The thesis proposed informed graph search for shorter routes.

## My contributions

I am Mubashir Ali Noor Qazi ([LinkedIn](https://www.linkedin.com/in/mqazi1)), listed as "Mubashir
Ali" in the thesis. I was the main contributor to this project. In 2022 I worked on:

- assembling the robot and setting up the Jetson Nano
- testing basic motion and running the route trials
- collecting the images and adding the `stop` class
- training the model and writing the live demo

In 2026 I published this repository with the corrected code, the tests, the simulator, the
comparison with newer networks and the demo app.

**Team:** this was a group project with Bilal Zafar, Hamza Farooq and Saba Haseeb, supervised by Engr. Faraz Ahmed.

**Acknowledgements:** the 2022 code closely follows the collision avoidance example of
[NVIDIA JetBot](https://github.com/NVIDIA-AI-IOT/jetbot), which has two classes. Our extension is
the third class, `stop`, and stopping at the destination.

## License

[MIT](LICENSE). NVIDIA's notice is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
