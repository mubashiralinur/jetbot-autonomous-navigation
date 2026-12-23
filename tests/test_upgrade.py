"""Heatmaps, export and the experiment runner. Networks are untrained, so scores mean nothing."""

import json

import numpy as np
import pytest
import torch

from jetbot_nav import explain
from jetbot_nav.model import build_model, save_checkpoint
from jetbot_nav.sim import benchmark, report


def random_image(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (224, 224, 3), dtype=np.uint8)


@pytest.mark.parametrize("arch", explain.CONVOLUTIONAL)
def test_heatmap_has_the_size_of_the_image(arch):
    torch.manual_seed(0)
    heat, probabilities = explain.grad_cam(build_model(arch=arch), random_image(), target=2)
    assert heat.shape == (224, 224)
    assert 0 <= heat.min() and heat.max() <= 1
    assert sum(probabilities) == pytest.approx(1, abs=1e-5)
    assert explain.overlay(random_image(), heat).dtype == np.uint8


def test_heatmap_needs_a_convolutional_network():
    model = build_model()
    model.arch = "dinov2_small"
    with pytest.raises(ValueError, match="convolutional"):
        explain.grad_cam(model, random_image())


def test_exported_model_gives_the_same_predictions(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from jetbot_nav.export import compare

    torch.manual_seed(0)
    path = str(tmp_path / "model.pth")
    save_checkpoint(path, build_model(arch="mobilenet_v3_small"))
    batch = (torch.randn(3, 3, 224, 224), torch.tensor([0, 1, 2]))
    versions = compare(path, str(tmp_path), [batch], [batch], repeats=2)["versions"]
    assert versions["ONNX"]["same_prediction_as_pytorch"] == 1
    assert versions["ONNX"]["largest_score_difference"] < 1e-3
    assert versions["ONNX INT8"]["file_mb"] < 0.5 * versions["ONNX"]["file_mb"]


def test_temperature_fit_corrects_overconfident_scores():
    labels = torch.tensor([0, 1, 2, 0] * 50)
    scores = torch.nn.functional.one_hot(labels, 3).float() * 10
    scores[::4] = scores[::4].roll(1, dims=1)  # a quarter is wrong, but just as confident
    temperature = benchmark.fit_temperature(scores, labels)
    assert temperature > 3
    before = benchmark.calibration_error(scores, labels)
    assert benchmark.calibration_error(scores / temperature, labels) < before / 5


def trial(layout, outcome="reached", late=False):
    return {"layout": layout, "outcome": outcome, "late_stop": late}


def test_change_intervals_compare_the_same_layouts():
    before = [trial(i, late=i % 2 == 0) for i in range(100)]
    after = [trial(i) for i in range(100)]
    change = benchmark.change_intervals(before, after)
    assert change["late_stop"]["change"] == -0.5
    assert change["late_stop"]["interval"][1] < -0.3
    assert change["collision"] == {"change": 0.0, "interval": [0.0, 0.0]}
    with pytest.raises(AssertionError):
        benchmark.change_intervals(before, after[::-1])


def test_intervals_are_not_zero_wide_when_nothing_happened():
    low, high = benchmark.rate_intervals([trial(i) for i in range(300)])["collision"]
    assert low == 0
    assert 0.005 < high < 0.02


def test_table_replaces_only_the_text_between_the_markers(tmp_path):
    row = {"mean": 0.9, "min": 0.8, "max": 1.0}
    model = {"accuracy": row, "macro_f1": row, "parameters": 1.5e6, "file_mb": 6.2}
    summary = {
        "models": {"alexnet": {**model, "median_ms": 5.0, "p95_ms": 7.0}},
        "driving": {
            "alexnet": {
                "by_seed": dict.fromkeys(benchmark.RATES, row),
                "late_stops": 2,
                "stop_due": 9,
            }
        },
    }
    page = tmp_path / "page.md"
    page.write_text(f"before\n{report.START}\nold\n{report.END}\nafter\n")
    report.write_table(summary, page)
    text = page.read_text()
    assert text.startswith("before\n") and text.endswith("\nafter\n")
    assert "old" not in text
    assert "90.0% (80.0 to 100.0)" in text
    assert "| 2 of 9 |" in text


def test_heatmap_examples_follow_the_file_order():
    labels, choices = [0, 0, 1, 1, 2, 2], [1, 0, 1, 1, 0, 2]
    assert report.pick_examples(labels, choices) == [1, 2, 5, 0, 4]


def test_quick_benchmark_runs_from_start_to_end(tmp_path):
    for package in ("matplotlib", "onnxruntime", "onnxscript"):
        pytest.importorskip(package)
    argv = ["--quick", "--device", "cpu", "--workers", "0", "--work", str(tmp_path)]
    benchmark.main(argv)
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["investigation"]["steps"][0] == "alexnet_dropout"
    assert summary["driving"]["true_labels"]["trials"] == 3
    names = {p.name for p in (tmp_path / "figures").iterdir()}
    charts = {"investigation.png", "delay.png", "robustness.png", "heatmaps.png"}
    assert names == charts | {"driving.gif"}
    assert list(summary["delay"]["true_labels"]) == ["0.0", "0.4"]
    saved = (tmp_path / "results" / "training.json").stat().st_mtime_ns
    benchmark.main(argv)  # a second run continues from the saved steps
    assert (tmp_path / "results" / "training.json").stat().st_mtime_ns == saved


def test_quick_results_cannot_be_published():
    with pytest.raises(SystemExit):
        benchmark.main(["--quick", "--publish"])
