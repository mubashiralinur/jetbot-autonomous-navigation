"""Save labeled camera images from JupyterLab on the robot.

In a notebook on the Jetson:

    from jetbot_nav.robot.collect_data import launch
    camera = launch("dataset")   # shows the camera and one button per class
    camera.stop()                # when finished
"""

import os
from uuid import uuid1

from ..policy import CLASS_NAMES
from . import import_jetbot


def save_snapshot(dataset_dir: str, label: str, jpeg: bytes) -> str:
    """Write one JPEG into its class folder and return the path."""
    if label not in CLASS_NAMES:
        raise ValueError("label must be one of {}, got {!r}".format(CLASS_NAMES, label))
    folder = os.path.join(dataset_dir, label)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, str(uuid1()) + ".jpg")
    with open(path, "wb") as file:
        file.write(jpeg)
    return path


def count_images(dataset_dir: str, label: str) -> int:
    folder = os.path.join(dataset_dir, label)
    return len(os.listdir(folder)) if os.path.isdir(folder) else 0


def launch(dataset_dir: str = "dataset"):
    """Show the live image with an 'add' button and a counter for each class."""
    jetbot = import_jetbot()
    import ipywidgets as widgets
    import traitlets
    from IPython.display import display

    camera = jetbot.Camera.instance(width=224, height=224)
    image = widgets.Image(format="jpeg", width=224, height=224)
    traitlets.dlink((camera, "value"), (image, "value"), transform=jetbot.bgr8_to_jpeg)

    def make_row(label):
        button = widgets.Button(description="add " + label)
        counter = widgets.IntText(value=count_images(dataset_dir, label), disabled=True)

        def on_click(_):
            save_snapshot(dataset_dir, label, image.value)
            counter.value = count_images(dataset_dir, label)

        button.on_click(on_click)
        return widgets.HBox([counter, button])

    display(widgets.VBox([image] + [make_row(label) for label in CLASS_NAMES]))
    return camera
