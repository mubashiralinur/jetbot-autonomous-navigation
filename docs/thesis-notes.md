# Notes on the 2022 thesis

*Machine Learning Based Autonomous Robot*, BE Electrical Engineering, National University of Modern
Languages (NUML), Islamabad, November 2022. This page lists the errors I found when I went back to
the thesis in 2026 and what changed in the code. The appendix code is kept unchanged in
[`notebooks/original_2022/`](../notebooks/original_2022/).

## Where the code came from

The appendix code closely follows the basic motion and collision avoidance notebooks of
[NVIDIA JetBot](https://github.com/NVIDIA-AI-IOT/jetbot). It matches
[release v0.4.0](https://github.com/NVIDIA-AI-IOT/jetbot/tree/v0.4.0) (January 2020) most closely.

| | NVIDIA JetBot v0.4.0 | Our 2022 code |
|---|---|---|
| Classes | `blocked`, `free` | `blocked`, `free`, `stop` |
| Rule | turn left if `blocked` is at least 50% likely, else forward | the most likely of three classes picks the action |
| Epochs | 30 | 40 |
| Speeds in the live demo | 0.4 forward, 0.4 turning | 0.12 forward, 0.1 turning |
| Model, optimizer, learning rate, batch size | AlexNet, SGD, 0.001, 16 | the same |

## Bugs in the code

"Upstream" means that the same line is in NVIDIA's v0.4.0 example.

| Problem | Effect | Upstream? | In the new code |
|---|---|---|---|
| Accuracy uses `abs(labels - predictions)` | Mixing up `blocked` (0) and `stop` (2) counts as two errors | Yes, but correct there with two classes | Counts wrong predictions once |
| `model.eval()` is never called | Dropout stays on, so the same image gives different scores in testing and in the live demo | Yes | `eval()` for every prediction |
| No `torch.no_grad()` in evaluation | Wastes memory and time | Yes | Added |
| `ColorJitter` also applied to test images | Test scores vary at random | Yes | Training images only |
| Best epoch chosen on the 50 images used to report accuracy | Reported accuracy is too optimistic | Yes | Separate validation and test sets |
| Random split without a seed | Results cannot be repeated | Yes | Fixed seed, saved file list |
| Split needs more than 50 images | Crashes with exactly 50 images; with fewer, silently makes wrong split sizes | Yes | Splits by fraction, clear error if there are too few |
| Errors inside the camera callback | An error can end the camera thread while the wheels keep turning | Yes | Plain loop that always stops the motors |
| `models.AlexNet(pretrained=True)` | Fails; the function is `models.alexnet` | No | Fixed |
| `import torch.2optim`, `import2 torchvision` | Syntax errors | No | Fixed |
| `from Jetbot import ...` | Wrong package name; it is `jetbot` | No | Fixed |
| Four missing closing brackets (Appendices II and IV) | Syntax errors | No | Fixed |
| `traitlets` used without an import (Appendix I) | `NameError` | No | Not needed any more |

The printed code cannot have been the exact version that ran on the robot, because of the syntax
errors. They probably appeared while the code was copied into the document.

**Changed split:** the 2022 code held out 50 images and used the rest for training. The new default
is 70% training, 15% validation and 15% test, set in `configs/default.yaml`. The other training
settings are unchanged.

## Corrections to the text

| The thesis says | Correction |
|---|---|
| "DC stepper motor" | The code drives DC motors, and the text also mentions a TT motor shaft. Two different specifications are given (6 V / 0.8 A and 12 V / 400 mA). I remember stepper motors; see [hardware.md](hardware.md). |
| Cortex-A53 (section 3.2.3) and Cortex-A57 (Table 4.1) | The Jetson Nano has a Cortex-A57. |
| The Jetson Nano is a "microcontroller" | It is a single-board computer. |
| The last convolutional layer of AlexNet was replaced | The code replaces the last fully connected layer. |
| The last layer has "only two data outputs" (section 2.2.2) | That describes NVIDIA's example. Our code has three outputs, as section 4.2.1 says. |
| The accuracy is "one hundred percent" (section 6.2) | This contradicts the measured results in section 5.3. Use the measured figures. |
| The robot navigates an "unknown environment" (section 1.4) | It was trained and tested in the same arena (section 6.3). |
| Literature references | Several do not match the text that cites them. For example, [13] is cited for ONNX but is about agricultural sensor networks. The reference list is not reused here. |

YOLO, ONNX and ROS appear in the literature review only. The project did not use them.

## Not recorded in the thesis

- The number of training images, in total and per class
- Any training curve or classification accuracy
- How the percentages in Table 5.3 were calculated (see [results.md](results.md))
- The size of the arena and the obstacles, and the robot's real speed
- The code of the teleoperation notebook that section 4.2.4 mentions
