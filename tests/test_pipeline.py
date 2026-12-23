"""One tiny run through every laptop command. The scores are meaningless."""

import json

import pytest

from jetbot_nav import demo_data, evaluate, predict, train
from jetbot_nav.sim import closed_loop

CONFIG = "configs/default.yaml"


@pytest.fixture(scope="module")
def run(tiny_dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    argv = ["--data", str(tiny_dataset), "--output", str(out), "--epochs", "1", "--no-pretrained"]
    train.main(argv)
    return out


def test_training_writes_checkpoint_split_and_metrics(run):
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["split_sizes"] == {"train": 18, "val": 6, "test": 6}
    assert metrics["test"]["images"] == 6
    assert (run / "best_model.pth").exists()
    assert (run / "best_model_jetson.pth").exists()


def test_evaluate_repeats_the_test_score_from_training(run, tiny_dataset, tmp_path):
    output = tmp_path / "eval.json"
    argv = ["--data", str(tiny_dataset), "--checkpoint", str(run / "best_model.pth")]
    evaluate.main([*argv, "--output", str(output)])
    trained = json.loads((run / "metrics.json").read_text())["test"]
    assert json.loads(output.read_text()) == trained


def test_predict_gives_the_same_output_twice(run, tiny_dataset, capsys):
    argv = [str(tiny_dataset / "stop"), "--checkpoint", str(run / "best_model.pth")]
    predict.main(argv)
    first = capsys.readouterr().out
    predict.main(argv)
    assert capsys.readouterr().out == first
    assert len(first.splitlines()) == 10


def test_default_config_has_the_2022_settings():
    settings = train.load_config(CONFIG)["train"]
    assert settings["learning_rate"] == 0.001
    assert settings["momentum"] == 0.9
    assert settings["batch_size"] == 16
    assert settings["epochs"] == 40


def test_demo_data_says_it_is_synthetic(tmp_path, capsys):
    demo_data.main(["--output", str(tmp_path), "--per-class", "2"])
    assert "SYNTHETIC" in capsys.readouterr().out
    assert len(list(tmp_path.rglob("*.jpg"))) == 6


def test_closed_loop_command(run, tmp_path, capsys):
    checkpoint = str(run / "best_model.pth")
    out, gif = tmp_path / "trials.json", tmp_path / "trial.gif"
    config = tmp_path / "short.yaml"
    text = open(CONFIG).read()
    assert "time_limit: 300" in text
    config.write_text(text.replace("time_limit: 300", "time_limit: 2"))
    argv = ["--checkpoint", checkpoint, "--trials", "2", "--workers", "1", "--config", str(config)]
    closed_loop.main([*argv, "--output", str(out), "--gif", str(gif)])
    assert "SIMULATION" in capsys.readouterr().out
    results = json.loads(out.read_text())
    assert sum(results["counts"].values()) == 2
    assert gif.stat().st_size > 0
