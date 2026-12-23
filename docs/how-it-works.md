# How it works

## 1. Data

The robot looks at the world through one front camera. Each training image belongs to one class:

| Class | Meaning | Action |
|---|---|---|
| `blocked` | an obstacle or the edge is right ahead | turn left on the spot |
| `free` | there is room to drive | drive forward |
| `stop` | the destination object is right ahead | stop |

In 2022 we collected the images with the robot's own camera and sorted them with one button per
class. How many images we took is not recorded in the thesis, and the dataset is lost.

`ImageFolder` numbers the class folders alphabetically, so `blocked` is 0, `free` is 1 and `stop`
is 2. A changed order would swap the robot's actions without any error message. The class names are
therefore stored in every checkpoint and compared when it is loaded.

**Splits.** Images are divided 70/15/15 into training, validation and test sets with a fixed seed.
The best epoch is chosen on the validation set, and the test set is used once at the end. If file
names contain `__`, the part before it is treated as a scene name, and a scene never ends up in two
sets. JetBot photos taken seconds apart look almost the same, so real data should be named that way
too (for example `run03__0012.jpg`). Otherwise, the test score will look better than it should.

## 2. Model

- **AlexNet**, pretrained on ImageNet, with its last fully connected layer (1000 outputs) replaced
  by a new one with 3 outputs. All layers are trained.
- **Input:** 224 x 224 RGB, scaled with the ImageNet mean and standard deviation. Training images
  also get small random color changes; validation, test and live images do not.
- **Training settings from 2022:** SGD, learning rate 0.001, momentum 0.9, batch size 16, 40 epochs.
- **Output:** softmax turns the three scores into probabilities.

Two newer networks were added in 2026 for comparison. `--arch` in the training command selects them:

- **MobileNetV3-Small**, pretrained on ImageNet: a small network made for phones. All layers are
  trained.
- **DINOv2-small**: a vision transformer pretrained without labels. It stays frozen, and only a
  linear layer on top is trained.

## 3. Decision

`policy.py` holds the whole rule: the class with the highest probability picks the action. The
robot, the simulator and the tests all use this one function. Two details:

- An optional `confidence_threshold`, off by default, stops the robot when the best probability is
  too low.
- An exact tie stops the robot. The 2022 code sent no command in that case, so the robot kept doing
  whatever it did before.

The rule looks at one image at a time and has no memory. This has consequences:

- **No search.** The robot drives straight until something is in the way, then turns left until the
  path looks free. It reaches the destination only if this happens to lead there, and it can end up
  repeating the same loop.
- **Stopping is not final.** After a `stop`, the next image can be classified differently and the
  robot drives off again. The 2022 code behaved the same way.

**The careful rule (added in 2026).** `SafePolicy` in `policy.py` is an optional second rule for
the comparison. It differs in three ways:

1. **Calibrated confidence.** The probabilities are softened or sharpened by one number, the
   temperature, so that "90% sure" is right about 90% of the time. The number is fitted on the
   validation images.
2. **Smoothing.** It averages the probabilities of the last few images.
3. **Drive only when sure.** If the average for `free` is below a threshold, the robot turns left
   instead. Turning on the spot cannot hit anything.

## 4. Simulator (added in 2026)

The simulator draws what a low, wide-angle front camera would see in an arena like the one in the
2022 photos: a light floor, a dark border, dark boxes and cylinders, and one red vase. It casts one
ray per pixel through a simple 160° fisheye lens, using only NumPy. Positions, colors, lighting,
camera height, camera tilt and noise change from scene to scene.

**These images are computer-generated.** They have no shadows, reflections, floor texture or lens
blur. The arena, obstacle and speed values are my estimates, because the thesis gives no
measurements. All of them are in [`configs/default.yaml`](../configs/default.yaml) and were fixed
before the first training run.

**Labels** come from the scene geometry, checked in this order:

1. `stop`: the destination is within 0.30 m of the camera and within 30° of straight ahead.
2. `blocked`: driving 0.25 m straight ahead would bring the robot closer than it is now to an
   obstacle, the destination or the arena edge, and within 2 cm of touching it.
3. `free`: everything else.

Poses are drawn at random until each class has one image per scene. Poses near the limits are kept,
so some images are hard to tell apart even for a person.

**Closed-loop trials.** A simulated robot starts in a new layout, at least 0.8 m from the
destination. Five times per simulated second it renders an image, runs the model, applies
`policy.py` and moves with a small random error. A trial ends when the robot:

| Outcome | Rule |
|---|---|
| reached | stood still for 1 s within 0.5 m of the destination |
| collision | touched an obstacle, the destination or the arena edge |
| stopped elsewhere | stood still for 1 s anywhere else |
| timeout | did none of these within 300 s |

**Late stops.** The thesis reports late stopping but does not define it. In the simulator, a stop is
due at the first moment when the true label is `stop`. It is late if the robot drives more than 5 cm
further (about half a second) before standing still, or touches the vase. Driving past the vase also
counts. The rate covers only trials in which a stop was due.

Training scenes and trial layouts use separate random streams, so no trial layout was seen in
training. The `--true-labels` option replaces the model with the geometric labels. It shows how far
the driving rule alone gets when every image is classified correctly. Adding `--mistakes 0.05` swaps
`blocked` and `free` in 5% of those decisions. The results are in [results.md](results.md).

## 5. Experiments (added in 2026)

One command runs everything: `python -m jetbot_nav.sim.benchmark`. The settings are in
[`configs/benchmark.yaml`](../configs/benchmark.yaml) and were committed before the final runs.

- **Same conditions for all:** the three networks use the same training images, the same split and
  the same layouts. Each is trained with 3 seeds, and each seed drives 100 layouts.
- **Learning rate:** AlexNet keeps its 2022 value. The newer networks try three values with the first
  seed, and the validation accuracy decides.
- **New test data:** I had already seen results on the first test images and layouts. The comparison
  therefore uses 300 new images and 300 new layouts, which were used once.
- **The careful rule** is tuned on 50 of the old layouts. The setting with the most clean stops wins:
  the vase reached, no collision, not late.
- **"Like 2022"** means the same network, training settings and driving rule as in the thesis, with
  dropout left on while driving. It is not the original robot: the network is trained on simulated
  images, and the training code is the corrected version.
- **Camera delay:** the simulator first had no delay between taking an image and moving the motors,
  and almost no late stops. I therefore added an experiment afterwards. The first and the last step
  of the investigation drive the same layouts again with a delay of 0.2, 0.4 and 0.8 seconds. The
  delay of the 2022 robot is unknown, so these values only cover a small to a large delay. I fixed
  them, and the two measures (late stops and collisions, out of all trials), before the runs.
- **Robustness:** the test images are changed in five ways that go beyond the training images: half the
  brightness, blur, strong noise, brightly colored obstacles and red obstacles.
- **Intervals:** 95% Wilson intervals for single rates, and bootstrap intervals over the shared
  layouts for changes between two runs. Both cover the choice of layouts, not the chance differences
  between trained networks. The results therefore also show each network.
