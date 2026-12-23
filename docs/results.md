# Results

There are two sets of results. They come from different systems and cannot be compared with each
other.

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
while the robot was driving, which made its decisions noisier. How much this changed the results is
unknown.

## 2. Simulation, added in 2026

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
