# Results

The results from the real robot and from the simulator come from different systems and cannot be
compared with each other.

## 1. Real robot, 2022

As reported in the 2022 thesis (Table 5.3):

| Route | Trials | Collision avoidance | Stopping at destination | Execution time |
|---|---|---|---|---|
| x to y | 5 | 83% | 74% | 300 s |
| y to z | 5 | 82% | 77% | 300 s |

What to keep in mind:

- **Few trials.** There were only 5 trials per route.
- **Unknown calculation.** The thesis does not explain how the percentages were calculated. Simple
  success counts out of 5 would be 0, 20, 40, 60, 80 or 100%, so they must be something else.
- **An overall figure that does not fit.** The text also gives a success ratio of 82% for avoiding
  the obstacles and stopping at the destination together. That cannot be higher than the 74% and
  77% for stopping alone, so I do not use it.
- **Unclear time.** Both routes show 300 s. The thesis does not say whether this was measured or was
  a fixed limit.
- **One arena.** The robot was trained and tested in the same arena.
- **Observed problems.** The thesis reports collisions with some obstacles, delayed stopping at the
  destination and wheels that sometimes got caught.
- **Not recorded:** classification accuracy, dataset size and training curves.

The bugs listed in [thesis-notes.md](thesis-notes.md) also affected the live demo. Dropout was active
while the robot was driving, which made its decisions noisier. How much this changed the 2022 results
is unknown. Section 2 tests it in the simulator.

## 2. Investigation and model comparison, 2026

**These results come from computer-generated images.** They are not the original dataset and do not
show how the real robot would perform. The rules are described in
[how-it-works.md](how-it-works.md#4-simulator-added-in-2026). I committed them, and all settings,
before the final runs. The table of the three models is in the
[README](../README.md#simulation-results-added-2026).

### Driving

Each row has 300 trials: 3 separately trained networks with 100 new layouts each. All rows use the
same layouts. The first four rows are the investigation, and each one keeps the changes above it.

| Setup | Reached the vase | Collisions | Collisions per network | Stopped in the wrong place | Timeout | Late stops | Median distance to the vase |
|---|---|---|---|---|---|---|---|
| Like 2022: AlexNet, dropout left on | 241 (80.3%) | 5 (1.7%) | 1, 1, 3 | 0 | 54 | 1 of 26 | 33.7 cm |
| Dropout off | 234 (78.0%) | 8 (2.7%) | 1, 1, 6 | 0 | 58 | 0 of 17 | 35.0 cm |
| Newer model: MobileNetV3-Small | 229 (76.3%) | 27 (9.0%) | 1, 0, 26 | 0 | 44 | 0 of 8 | 36.4 cm |
| Careful rule | 246 (82.0%) | 14 (4.7%) | 0, 0, 14 | 0 | 40 | 0 of 50 | 32.5 cm |
| DINOv2-small, original rule | 174 (58.0%) | 14 (4.7%) | 1, 2, 11 | 66 | 46 | 0 of 4 | 39.2 cm |
| True labels instead of a network | 199 (66.3%) | 0 (0.0%) | – | 0 | 101 | 0 of 199 | 29.0 cm |

Changes from one step to the next, with 95% intervals:

| Change | Collisions, percentage points | Reached, percentage points |
|---|---|---|
| Dropout off | +1.0 (−0.7 to +2.7) | −2.3 (−6.0 to +1.7) |
| AlexNet to MobileNetV3-Small | +6.3 (+3.0 to +9.7) | −1.7 (−7.0 to +3.3) |
| Original rule to careful rule | −4.3 (−7.3 to −1.7) | +5.7 (+0.7 to +10.3) |
| All changes together | +3.0 (+0.3 to +5.7) | +1.7 (−3.3 to +7.0) |

**The intervals are too narrow to compare the networks.** They cover the choice of layouts, but not
the luck in training. That luck was large here: 26 of the 27 collisions of MobileNetV3-Small came
from one of its three networks. I repeated that network's 100 trials, and every one came out the
same, so it is a property of that network and not a glitch.

What I conclude:

- **Dropout:** no clear difference in the simulator. This does not show that it was harmless on the
  real robot, only that I found no evidence that it caused the crashes.
- **Newer model:** no improvement. Two of the three networks drove about as safely as AlexNet and one
  was much worse. All three scored between 91.0% and 93.7% on the test images, so the accuracy did
  not warn me clearly. That network did call more `blocked` images `free` (17 of 100, against 10
  and 9).
- **Careful rule:** the only change with a clear benefit, but again mostly in one network (26 to 14
  collisions). In the 26 layouts where that network had crashed, it now reached the vase in 13,
  crashed in 10 and ran out of time in 3. The rule changes calibration, smoothing and the threshold
  together, so I cannot say which part helped.
- **All changes together:** not clearly better than the setup like 2022. It reached the vase about as
  often and had more collisions.

### Late stops

A stop is late if the robot drives more than 5 cm after it should have stopped, or touches the vase.
This happened once in the 1,200 trials of the investigation.

My definition turned out to have a weak point. A stop is only due once the camera is within 30 cm of
the vase, but the networks usually stopped a few centimeters before that. So few trials count, and
the rates are uncertain: 0 of 8 could still mean a true rate of up to about 32%.

Without a delay, the simulator therefore did not reproduce the late stops of 2022. That led to the
next experiment.

### Camera delay

A real robot needs time to take an image, run the network and start the motors. Meanwhile, it keeps
driving on its last decision. The simulator left this out, so I added a delay and drove the same 300
layouts again. I chose this experiment after seeing the results above, but fixed the delays and both
measures before running it.

Number of trials out of 300:

| Delay | Like 2022: late, crashed, reached | Careful MobileNetV3-Small: late, crashed, reached | Perfect labels: late, crashed, reached |
|---|---|---|---|
| none | 1, 5, 241 | 0, 14, 246 | 0, 0, 199 |
| 0.2 s | 0, 1, 244 | 2, 15, 245 | 12, 0, 215 |
| 0.4 s | 3, 0, 249 | 17, 9, 239 | 30, 0, 237 |
| 0.8 s | 33, 5, 227 | 51, 41, 210 | 240, 3, 212 |

"Late" and "reached" overlap: a robot can stop late and still stop at the vase.

![Two line charts of late stops and collisions for a delay of 0 to 0.8 seconds](../assets/benchmark/delay.png)

Change from no delay to 0.8 seconds, in percentage points with 95% bootstrap intervals over the
layouts:

| | Late stops | Collisions |
|---|---|---|
| Like 2022 | +10.7 (+7.3 to +14.3) | 0.0 (−2.0 to +2.0) |
| Careful MobileNetV3-Small | +17.0 (+13.0 to +21.3) | +9.0 (+4.7 to +13.3) |

What I conclude:

- **A long delay is enough to cause late stops in the simulator.** With 0.8 seconds, all three
  networks of the setup like 2022 stopped late more often (7, 9 and 17 of 100 trials, against 1, 0
  and 0).
- **A short delay is not.** Up to 0.4 seconds, the setup like 2022 stopped late in 3 of 300 trials at
  most.
- **Part of this follows from my own rule.** The robot drives about 7.6 cm in 0.8 seconds, and I call
  a stop late after 5 cm. Even perfect labels were then late in 240 trials. The networks were late
  less often because they usually stop a little early.
- **My final version suffers more.** With 0.8 seconds, all three networks crashed more often (7, 10
  and 24 of 100 trials, against 0, 0 and 14). The careful rule averages five images, so it already
  reacts later, which may be the reason. I did not test the newer network with the original rule and
  a delay, so I cannot separate the network from the rule.
- **This does not explain 2022.** I do not know the delay of the real robot. The thesis percentages
  also cannot be compared with these numbers.

With a short delay, some counts moved the other way, such as fewer collisions for the setup like 2022
and more arrivals with perfect labels. I did not look into why.

### Calibration and the careful rule

Fitting one temperature on the validation images made the confidence of AlexNet and MobileNetV3-Small
more realistic. The mean calibration error fell from 6.2% to 2.8% and from 5.3% to 3.2%.
DINOv2-small did not improve (4.2% to 4.4%).

I tried nine settings of the rule on 50 older layouts with one network. The best averaged the last 5
images with a threshold of 0.5, which gave 86% clean stops. Higher thresholds made the robot turn
too often and run out of time.

### Changed images

Accuracy on the same 300 test images after changes that are stronger than anything in training. Mean of 3 networks,
lowest and highest in brackets. This tests single images, not driving.

| Test images | AlexNet | MobileNetV3-Small | DINOv2-small |
|---|---|---|---|
| Unchanged | 91.7% (91.0 to 92.0) | 92.6% (91.0 to 93.7) | 88.7% (88.3 to 89.0) |
| Darker | 87.9% (78.7 to 93.3) | 91.6% (90.7 to 92.7) | 88.7% (88.0 to 89.3) |
| Blur | 83.4% (81.3 to 85.0) | 90.8% (87.3 to 93.0) | 87.3% (85.7 to 88.7) |
| Noise | 91.1% (88.7 to 93.0) | 90.8% (89.7 to 92.0) | 87.1% (86.7 to 87.3) |
| Bright obstacles | 87.9% (86.3 to 91.0) | 88.5% (88.0 to 89.3) | 88.0% (86.7 to 89.0) |
| Red obstacles | 83.9% (81.7 to 86.7) | 84.0% (82.7 to 85.3) | 88.4% (88.0 to 89.0) |

![Dot chart of the accuracy of the three models on unchanged, darker, blurred and noisy images and with bright or red obstacles](../assets/benchmark/robustness.png)

- **AlexNet** lost most with blur. In the dark, one of its three networks fell to 78.7%.
- **AlexNet and MobileNetV3-Small** both dropped to 84% with red obstacles. They probably rely on
  the red color to find the vase.
- **DINOv2-small** changed least, but started lower. While driving, it stopped in the wrong place in
  66 of 300 trials. Only its last layer was trained here, which may explain this.

### Smaller and faster versions

MobileNetV3-Small, first network, on an Apple M1 processor. These speeds say nothing about a Jetson
Nano.

| Version | File | Accuracy | Same class as PyTorch | CPU time per image, median (p95) |
|---|---|---|---|---|
| PyTorch | 6.2 MB | 93.0% | 100.0% | 4.0 ms (4.2 ms) |
| ONNX | 6.4 MB | 93.0% | 100.0% | 2.0 ms (3.6 ms) |
| ONNX INT8 | 1.8 MB | 85.7% | 87.3% | 1.1 ms (1.1 ms) |

ONNX gives the same class for all 300 images and takes half the time. INT8 is smaller and faster
again, but loses 7.3 points of accuracy, so I would not use it without more work.

### Files

- [`results/benchmark/`](../results/benchmark/) has all metrics and the outcome of every trial.
- `python -m jetbot_nav.sim.benchmark` repeats everything.

## 3. First simulation run, 2026

I ran this before the investigation above, with one AlexNet network and older test images and layouts.
I keep it here because it explains why perfect labels do not lead to perfect driving.

**These results come from computer-generated images.** They are not the original dataset and do not
show how the real robot would perform. The rules and settings are described in
[how-it-works.md](how-it-works.md#4-simulator-added-in-2026) and were fixed before the first
training run. The model was trained with the 2022 settings. I stopped a first run early to fix the
checkpoint file format and started again with the same settings. The 200 trials used the model from
that second run.

### Image classification

900 images from 300 scenes: 630 for training, 135 for validation, 135 for testing. No scene appears
in two sets. The best epoch on the validation set was number 32 of 40 (96.3%).

**Test accuracy: 91.9%** (124 of 135 images)

| True class | predicted `blocked` | predicted `free` | predicted `stop` | Recall |
|---|---|---|---|---|
| `blocked` | 39 | 5 | 1 | 86.7% |
| `free` | 4 | 41 | 0 | 91.1% |
| `stop` | 1 | 0 | 44 | 97.8% |

- The mistakes that matter most for driving are the 5 `blocked` images classified as `free`.
- Part of this error cannot be avoided with one front camera. In 55 of the 300 `blocked` images, the
  center of the object in the way (or the nearest point of the arena edge) is right beside the
  robot, outside the camera's view. I noticed this only after testing and left the rule as it was.
- With the 2022 accuracy formula, the same predictions would score 90.4%, because the 2
  mix-ups between `blocked` and `stop` would count twice.

### Driving in unseen layouts

| Outcome | Trained model | 95% interval (Wilson) | True labels instead of the model |
|---|---|---|---|
| Reached the destination | 150 of 200 (75%) | 69 to 80% | 136 of 200 (68%) |
| Collision | 4 (2%) | 1 to 5% | 0 |
| Stopped in the wrong place | 6 (3%) | 1 to 6% | 0 |
| Timeout after 300 s | 40 (20%) | 15 to 26% | 64 (32%) |

The median time to reach the destination was 33.7 simulated seconds with the model.

**The closeness of 75% to the 74% and 77% in the 2022 table is a coincidence.** The simulator
measures something else, in different arenas, with different rules.

### Why does the model beat perfect labels?

With perfect labels the robot never collides, but it often drives the same loop until time runs out,
because the rule has no memory and always turns left. I suspected that the model's mistakes help it
to break out of these loops. To test this, I swapped `blocked` and `free` at random in a small share
of the perfect decisions, on the same 200 layouts:

| Decisions swapped | Reached | Collision | Timeout |
|---|---|---|---|
| 0% | 68% | 0% | 32% |
| 2% | 83.5% | 0% | 16.5% |
| 5% | 89% | 0.5% | 10.5% |
| 10% | 81.5% | 1% | 17.5% |

A few random mistakes do help, which supports this explanation. It also means that better image
classification alone would not solve the task. The robot needs a better driving rule, for example
one that remembers where it has been or searches for the destination.

### Files

- [`results/simulation/`](../results/simulation/) has the metrics and the outcome of every trial.
- The image below shows the first four scenes of the dataset, not a selection. Rows: `blocked`,
  `free`, `stop`.

![Twelve computer-generated camera images: dark obstacles and borders, empty floor, and a red vase](../assets/simulation/sample-images.png)

To repeat the runs:

```bash
python -m jetbot_nav.sim.generate --output data/sim
python -m jetbot_nav.train --data data/sim --output runs/sim
python -m jetbot_nav.sim.closed_loop --checkpoint runs/sim/best_model.pth
python -m jetbot_nav.sim.closed_loop --true-labels
python -m jetbot_nav.sim.closed_loop --true-labels --mistakes 0.05
```

I repeated the training in a new environment on the same laptop, and every epoch and test result came
out the same. So did the first 20 driving trials. Results can differ slightly with other hardware or
PyTorch versions. These come from an Apple M1 with PyTorch 2.16.
