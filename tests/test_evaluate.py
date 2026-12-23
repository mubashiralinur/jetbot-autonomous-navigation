import torch

from jetbot_nav.evaluate import compute_metrics, count_errors, format_metrics


def test_confusing_class_0_and_2_counts_as_one_error():
    labels, predictions = torch.tensor([0, 1, 2, 2]), torch.tensor([2, 1, 2, 2])
    formula_2022 = int(torch.sum(torch.abs(labels - predictions)))
    assert formula_2022 == 2  # one wrong image was counted twice
    assert count_errors(predictions, labels) == 1
    assert compute_metrics(predictions, labels)["accuracy"] == 0.75


def test_confusion_matrix_and_per_class_metrics():
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    predictions = torch.tensor([0, 1, 1, 1, 0, 2])
    metrics = compute_metrics(predictions, labels)
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert metrics["errors"] == 2
    assert metrics["per_class"]["free"] == {"images": 2, "precision": 0.6667, "recall": 1.0}
    assert metrics["per_class"]["stop"] == {"images": 2, "precision": 1.0, "recall": 0.5}


def test_class_that_is_never_predicted_has_no_precision():
    metrics = compute_metrics(torch.tensor([0, 0, 0]), torch.tensor([0, 1, 2]))
    assert metrics["per_class"]["stop"]["precision"] is None
    assert "n/a" in format_metrics(metrics)
