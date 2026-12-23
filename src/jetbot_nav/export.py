"""Export a checkpoint to ONNX and to a smaller INT8 version, and compare all three.

Speed is measured on this computer's CPU. It says nothing about a Jetson Nano.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import load_folder, load_split, make_loader
from .evaluate import compute_metrics
from .model import IMAGE_SIZE, load_checkpoint

Predict = Callable[[np.ndarray], np.ndarray]  # image batch -> scores


def export_onnx(model: nn.Module, path: str | Path) -> None:
    """Write a model that accepts any number of images at once."""
    model.eval()
    example = torch.zeros(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            (example,),
            str(path),
            input_names=["image"],
            output_names=["scores"],
            dynamic_shapes=({0: torch.export.Dim("batch")},),
            dynamo=True,
            external_data=False,
            verbose=False,
        )


def quantize(source: str | Path, target: str | Path, images: list[np.ndarray]) -> None:
    """Store weights and activations as 8-bit integers. `images` are used to find the ranges."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.items = iter(images)

        def get_next(self) -> dict | None:
            image = next(self.items, None)
            return None if image is None else {"image": image}

    prepared = Path(target).with_suffix(".prepared.onnx")
    logging.getLogger().setLevel(logging.ERROR)
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    quantize_static(
        str(prepared),
        str(target),
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    prepared.unlink()


def onnx_predictor(path: str | Path) -> Predict:
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return lambda batch: session.run(None, {"image": batch})[0]


def torch_predictor(model: nn.Module) -> Predict:
    def predict(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(batch)).numpy()

    model.eval()
    return predict


def cpu_name() -> str:
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.exists() else []
    names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    return names[0] if names else platform.processor() or platform.machine()


def latency_ms(predict: Predict, repeats: int = 200, warmup: int = 20) -> dict:
    """Median and 95th percentile of the time for one image, without loading or resizing it."""
    image = np.random.default_rng(0).standard_normal((1, 3, IMAGE_SIZE, IMAGE_SIZE), np.float32)
    times = []
    for i in range(repeats + warmup):
        start = time.perf_counter()
        predict(image)
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def compare(
    checkpoint: str, output: str, train_batches: list, test_batches: list, repeats: int = 200
) -> dict:
    """Export, quantize and score. Batches are (images, labels) pairs of tensors."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = load_checkpoint(checkpoint)
    export_onnx(model, out / "model.onnx")
    singles = [image[None].numpy() for images, _ in train_batches for image in images]
    quantize(out / "model.onnx", out / "model_int8.onnx", singles)

    versions = {
        "PyTorch": (torch_predictor(model), Path(checkpoint)),
        "ONNX": (onnx_predictor(out / "model.onnx"), out / "model.onnx"),
        "ONNX INT8": (onnx_predictor(out / "model_int8.onnx"), out / "model_int8.onnx"),
    }
    labels = torch.cat([y for _, y in test_batches])
    scores = {
        name: np.concatenate([predict(x.numpy()) for x, _ in test_batches])
        for name, (predict, _) in versions.items()
    }
    rows = {}
    for name, (predict, path) in versions.items():
        choice = scores[name].argmax(axis=1)
        rows[name] = {
            "file_mb": round(path.stat().st_size / 1e6, 1),
            "accuracy": compute_metrics(torch.from_numpy(choice), labels)["accuracy"],
            "macro_f1": compute_metrics(torch.from_numpy(choice), labels)["macro_f1"],
            "same_prediction_as_pytorch": round(
                float((choice == scores["PyTorch"].argmax(axis=1)).mean()), 4
            ),
            "largest_score_difference": round(
                float(np.abs(scores[name] - scores["PyTorch"]).max()), 6
            ),
            **latency_ms(predict, repeats),
        }
    return {"arch": model.arch, "cpu": cpu_name(), "images": len(labels), "versions": rows}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="the folder the model was trained on")
    parser.add_argument("--checkpoint", required=True, help="best_model.pth from training")
    parser.add_argument("--output", required=True, help="folder for the ONNX files")
    args = parser.parse_args(argv)

    folder = load_folder(args.data)
    split = Path(args.checkpoint).with_name("split.json")
    batches = {
        name: list(make_loader(folder, load_split(split, folder, name), training=False))
        for name in ("train", "test")
    }
    result = compare(args.checkpoint, args.output, batches["train"][:10], batches["test"])
    (Path(args.output) / "export.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
