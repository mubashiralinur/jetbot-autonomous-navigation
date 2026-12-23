"""Networks with a three-class output, their input format and their checkpoint format.

AlexNet is the 2022 model. MobileNetV3-Small and DINOv2-small were added in 2026.

Written for Python 3.6 syntax and both old and new torchvision, because it also
has to run on the Jetson Nano's JetBot image.
"""

import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torchvision import models

from .policy import CLASS_NAMES

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ARCHITECTURES = ("alexnet", "mobilenet_v3_small", "dinov2_small")


def _from_torchvision(name: str, weights: str, pretrained: bool) -> nn.Module:
    builder = getattr(models, name)
    if not pretrained:
        return builder()
    if hasattr(models, weights):  # torchvision 0.13 and later
        return builder(weights=getattr(models, weights).IMAGENET1K_V1)
    return builder(pretrained=True)


def _dinov2(num_classes: int, pretrained: bool) -> nn.Module:
    """A frozen DINOv2 backbone. Only the linear layer on top is trained."""
    try:
        import timm
    except ImportError:
        raise ImportError('DINOv2 needs the timm package: pip install -e ".[upgrade]"')  # noqa: B904
    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=pretrained,
        img_size=IMAGE_SIZE,
        num_classes=num_classes,
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("head.")
    return model


def build_model(
    num_classes: int = len(CLASS_NAMES), pretrained: bool = False, arch: str = "alexnet"
) -> nn.Module:
    """Build a network and replace its last fully connected layer.

    `pretrained=True` downloads the pretrained weights the first time (233 MB for AlexNet).
    """
    if arch == "alexnet":
        model = _from_torchvision("alexnet", "AlexNet_Weights", pretrained)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        model = _from_torchvision(arch, "MobileNet_V3_Small_Weights", pretrained)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch == "dinov2_small":
        model = _dinov2(num_classes, pretrained)
    else:
        raise ValueError("unknown architecture {!r}, choose from {}".format(arch, ARCHITECTURES))
    model.arch = arch
    return model


def image_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Convert one 224x224 RGB uint8 image to a normalized 1x3x224x224 batch."""
    if rgb.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError(
            "expected a {0}x{0}x3 uint8 image, got {1} {2}".format(IMAGE_SIZE, rgb.shape, rgb.dtype)
        )
    tensor = torch.from_numpy(rgb.transpose((2, 0, 1)).copy()).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def predict_probabilities(
    model: nn.Module, batch: torch.Tensor, dropout: bool = False
) -> List[List[float]]:
    """Return softmax probabilities, one row per image.

    `eval()` turns dropout off. The 2022 code never called it, so its predictions
    changed from run to run. `dropout=True` repeats that mistake for the comparison.
    """
    model.eval()
    if dropout:
        for layer in model.modules():
            if isinstance(layer, nn.Dropout):
                layer.train()
    device = next(model.parameters()).device
    with torch.no_grad():
        return torch.softmax(model(batch.to(device)), dim=1).cpu().tolist()


def save_checkpoint(
    path: str,
    model: nn.Module,
    class_names: Sequence[str] = CLASS_NAMES,
    info: Optional[Dict[str, Any]] = None,
    for_jetson: bool = False,
) -> None:
    """Save weights and class names.

    `for_jetson=True` writes the file format from before PyTorch 1.6. Current PyTorch
    refuses to open that format in its safe mode, so it is only meant for the robot.
    """
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    checkpoint = {
        "arch": getattr(model, "arch", "alexnet"),
        "class_names": list(class_names),
        "state_dict": state,
        "info": info or {},
    }
    torch.save(checkpoint, path, _use_new_zipfile_serialization=not for_jetson)


def load_checkpoint(path: str, device: str = "cpu") -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a checkpoint, check its class order and return the model in eval mode."""
    options = {}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True  # refuse arbitrary pickled code where supported
    checkpoint = torch.load(path, map_location=device, **options)

    if not isinstance(checkpoint, dict) or "class_names" not in checkpoint:
        raise ValueError(
            "{} has no class names. It was not saved by this project's train command.".format(path)
        )
    if tuple(checkpoint["class_names"]) != CLASS_NAMES:
        raise ValueError(
            "class order mismatch: checkpoint has {}, code expects {}".format(
                checkpoint["class_names"], list(CLASS_NAMES)
            )
        )
    model = build_model(len(CLASS_NAMES), arch=checkpoint.get("arch", "alexnet"))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint.get("info", {})
