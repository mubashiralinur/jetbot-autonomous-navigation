"""Demo: pick a simulated scene or upload an image, and see what the robot would do."""

import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if (HERE.parent / "src").exists():  # running from the repository instead of a Space
    sys.path.insert(0, str(HERE.parent / "src"))

from jetbot_nav.explain import CONVOLUTIONAL, grad_cam, overlay  # noqa: E402
from jetbot_nav.model import IMAGE_SIZE, load_checkpoint  # noqa: E402
from jetbot_nav.policy import CLASS_NAMES, CLASS_TO_ACTION, choose_action  # noqa: E402
from jetbot_nav.sim.generate import scene_images  # noqa: E402
from jetbot_nav.sim.scene import SimConfig  # noqa: E402

DEMO_STREAM = 6  # scenes that no experiment used
ACTIONS = {"left": "Turn left", "forward": "Drive forward", "stop": "Stop"}


def find(name: str) -> Path:
    return next(p for p in (HERE / name, HERE.parent / "configs" / name) if p.exists())


CONFIG = SimConfig.load(find("default.yaml"))
MODEL, _ = load_checkpoint(os.environ.get("JETBOT_MODEL", str(HERE / "model.pth")))
if MODEL.arch not in CONVOLUTIONAL:
    raise SystemExit(f"the demo needs a convolutional network: {CONVOLUTIONAL}")


def simulated_view(scene: float, view: str) -> np.ndarray:
    return scene_images(CONFIG, int(scene), DEMO_STREAM)[view]


def explain(image: np.ndarray | None, view: str | None = None):
    """Classify an image. `view` is the correct class, known only for simulated scenes."""
    if image is None:
        raise gr.Error("Pick a scene or upload an image first.")
    resized = Image.fromarray(image).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    rgb = np.array(resized)
    heat, probabilities = grad_cam(MODEL, rgb)
    action = choose_action(probabilities)
    text = ACTIONS[action.value]
    if view:
        correct = CLASS_TO_ACTION[view]
        text += " (correct)" if action == correct else f" (wrong: {ACTIONS[correct.value]})"
    return dict(zip(CLASS_NAMES, probabilities)), overlay(rgb, heat), text


def build() -> gr.Blocks:
    with gr.Blocks(title="JetBot camera demo") as demo:
        gr.Markdown(
            "# What would the robot do?\n"
            "A small network looks at one camera image and picks an action. It was trained only on "
            "**computer-generated** images of a white floor, dark obstacles and a red vase, so it "
            "will often be wrong on real photos. This is a prototype from a student project."
        )
        with gr.Row():
            with gr.Column():
                scene = gr.Slider(0, 999, value=0, step=1, label="Simulated scene")
                view = gr.Radio(
                    list(CLASS_NAMES), value="blocked", label="What the robot is facing"
                )
                image = gr.Image(label="Camera image (or upload your own)", type="numpy")
            with gr.Column():
                action = gr.Textbox(label="What the network decides")
                scores = gr.Label(label="Class probabilities")
                heatmap = gr.Image(label="Yellow: what mattered for the decision")
        outputs = [scores, heatmap, action]
        for control in (scene, view):
            control.input(simulated_view, [scene, view], image, api_visibility="private").then(
                explain, [image, view], outputs, api_visibility="private"
            )
        image.upload(explain, image, outputs, api_name="predict")
        demo.load(simulated_view, [scene, view], image, api_visibility="private").then(
            explain, [image, view], outputs, api_visibility="private"
        )
    return demo


if __name__ == "__main__":
    build().launch()
