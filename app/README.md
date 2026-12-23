---
title: JetBot camera demo
colorFrom: gray
colorTo: red
sdk: gradio
app_file: app.py
license: mit
---

# JetBot camera demo

Pick a simulated scene or upload an image. The demo shows the class probabilities, a heatmap and the
action the robot would take. The network was trained only on computer-generated images.

## Run it on a laptop

From the repository folder:

```bash
pip install -e ".[app]"
JETBOT_MODEL=runs/benchmark/mobilenet_v3_small_lr0.01_seed42/best_model.pth python app/app.py
```

The path contains the learning rate that was chosen on your computer. No trained network is part of
the repository, so run the benchmark or a single training first.

## Prepare a Hugging Face Space

```bash
python app/build_space.py --checkpoint runs/benchmark/mobilenet_v3_small_lr0.01_seed42/best_model.pth
```

This collects the files in `runs/space` and uploads nothing. The demo has not been published.
