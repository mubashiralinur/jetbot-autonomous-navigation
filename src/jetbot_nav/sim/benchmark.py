"""Reproduce every 2026 result with one command.

Trains three networks with three seeds, tunes the careful rule, runs the investigation and
the comparison on new layouts, tests a camera delay, robustness and export, then draws the
figures and the table. Every step saves its result, so an interrupted run continues where it
stopped.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from ..data import SplitDataset, load_folder, load_split, make_loader
from ..evaluate import compute_metrics
from ..export import compare, cpu_name, latency_ms, torch_predictor
from ..model import image_to_tensor, load_checkpoint
from ..policy import CLASS_NAMES
from ..train import load_config, train
from .closed_loop import Driver, clean_stop, run_trials, summarize
from .corrupt import CORRUPTIONS
from .generate import (
    DATASET_STREAM,
    FINAL_TEST_STREAM,
    FINAL_TRIAL_STREAM,
    TRIAL_STREAM,
    generate,
)
from .report import model_table, write_report, write_table
from .scene import SimConfig

BASELINE = "alexnet"
QUICK = {
    "seeds": [42],
    "models": {"alexnet": [0.001], "mobilenet_v3_small": [0.001]},
    "test_scenes": 3,
    "layouts_per_seed": 3,
    "development_layouts": 2,
    "safe_rule": {"window": [1], "forward_threshold": [0.5]},
    "delays": [0.4],
    "latency_repeats": 5,
}


def network_scores(model: torch.nn.Module, images: list[np.ndarray]) -> torch.Tensor:
    """Raw scores before softmax, one row per image."""
    device = next(model.parameters()).device
    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(images), 64):
            batch = torch.cat([image_to_tensor(image) for image in images[i : i + 64]])
            parts.append(model(batch.to(device)).cpu())
    return torch.cat(parts)


def fit_temperature(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """The temperature with the lowest cross-entropy on validation images."""
    options = np.geomspace(0.25, 8, 201)
    losses = [float(torch.nn.functional.cross_entropy(scores / t, labels)) for t in options]
    return round(float(options[int(np.argmin(losses))]), 3)


def calibration_error(scores: torch.Tensor, labels: torch.Tensor, bins: int = 10) -> float:
    """Expected calibration error: the average gap between confidence and accuracy."""
    confidence, predicted = torch.softmax(scores, dim=1).max(dim=1)
    correct = (predicted == labels).float()
    bucket = (confidence * bins).long().clamp(max=bins - 1)
    gaps = [
        (bucket == b).float().mean()
        * (confidence[bucket == b].mean() - correct[bucket == b].mean())
        for b in bucket.unique()
    ]
    return round(float(torch.stack(gaps).abs().sum()), 4)


def rate_intervals(results: list[dict]) -> dict:
    """95% Wilson intervals. Unlike a bootstrap, they stay honest when nothing happened."""
    intervals = {}
    for name, rate in RATES.items():
        n = len(results)
        if name == "late_stop":
            n = sum(r["late_stop"] is not None for r in results)
        intervals[name] = wilson(rate(results), n) if n else [0.0, 1.0]
    return intervals


def wilson(share: float, n: int, z: float = 1.96) -> list[float]:
    middle = share + z * z / (2 * n)
    reach = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    low, high = ((middle + side * reach) / (1 + z * z / n) for side in (-1, 1))
    return [round(max(0.0, low), 4), round(min(1.0, high), 4)]


def change_intervals(before: list[dict], after: list[dict], samples: int = 2000) -> dict:
    """Change in each rate, with a 95% bootstrap interval over the shared layouts.

    With only 3 trained networks, it cannot show how much another training run would change.
    """
    assert [r["layout"] for r in before] == [r["layout"] for r in after]
    return {
        name: {
            "change": round(rate(after) - rate(before), 4),
            "interval": _interval(lambda a, b, f=rate: f(b) - f(a), [before, after], samples),
        }
        for name, rate in RATES.items()
    }


def _late_rate(results: list[dict]) -> float:
    due = [r["late_stop"] for r in results if r["late_stop"] is not None]
    return sum(due) / len(due) if due else 0.0


RATES: dict[str, Callable] = {
    "reached": lambda rs: sum(r["outcome"] == "reached" for r in rs) / len(rs),
    "collision": lambda rs: sum(r["outcome"] == "collision" for r in rs) / len(rs),
    "late_stop": _late_rate,
    "clean_stop": lambda rs: sum(clean_stop(r) for r in rs) / len(rs),
}


def _interval(statistic: Callable, runs: list[list[dict]], samples: int) -> list[float]:
    rng = np.random.default_rng(0)
    n = len(runs[0])
    values = []
    for _ in range(samples):
        pick = rng.integers(0, n, n)
        values.append(statistic(*[[run[i] for i in pick] for run in runs]))
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


class Benchmark:
    def __init__(
        self, settings: dict, defaults: dict, cfg: SimConfig, work: Path, out: Path, device, workers
    ) -> None:
        self.settings, self.defaults, self.cfg = settings, defaults, cfg
        self.work, self.out, self.device, self.workers = work, out, device, workers
        self.seeds = settings["seeds"]

    def saved(self, name: str, compute: Callable[[], dict]) -> dict:
        """Load a finished step, or compute and save it."""
        path = self.out / f"{name}.json"
        if not path.exists():
            print(f"--- {name}", flush=True)
            result = compute()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=1) + "\n")
        return json.loads(path.read_text())

    # Data

    def dataset(self, name: str, scenes: int, stream: int, paint: str | None = None) -> Path:
        path = self.work / "data" / name
        if not (path / "done").exists():
            generate(path, self.cfg, scenes, stream, paint)
            (path / "done").touch()
        return path

    def training_data(self) -> Path:
        return self.dataset("train", self.cfg.scenes, DATASET_STREAM)

    def test_data(self, paint: str | None = None) -> Path:
        name = f"test_{paint}" if paint else "test"
        return self.dataset(name, self.settings["test_scenes"], FINAL_TEST_STREAM, paint)

    @staticmethod
    def images(folder, indices=None) -> tuple[list[np.ndarray], torch.Tensor]:
        indices = range(len(folder)) if indices is None else indices
        pairs = SplitDataset(folder, indices, np.array)
        images, labels = zip(*[pairs[i] for i in range(len(pairs))])
        return list(images), torch.tensor(labels)

    # Training

    def folder(self, arch: str, rate: float, seed: int) -> Path:
        return self.work / f"{arch}_lr{rate}_seed{seed}"

    def fit(self, arch: str, rate: float, seed: int) -> dict:
        out = self.folder(arch, rate, seed)
        if not (out / "metrics.json").exists():
            print(f"--- training {arch}, learning rate {rate}, seed {seed}", flush=True)
            config = copy.deepcopy(self.defaults)
            config["train"].update(arch=arch, learning_rate=rate, seed=seed)
            train(str(self.training_data()), str(out), config, self.device)
        return json.loads((out / "metrics.json").read_text())

    def training(self) -> dict:
        def compute() -> dict:
            result = {}
            for arch, rates in self.settings["models"].items():
                tried = {r: self.fit(arch, r, self.seeds[0])["val_accuracy"] for r in rates}
                best = max(sorted(tried), key=lambda r: tried[r])  # a tie goes to the lowest rate
                runs = {
                    str(seed): self.fit(arch, best, seed)["val_accuracy"] for seed in self.seeds
                }
                result[arch] = {
                    "learning_rate": best,
                    "validation_accuracy_tried": {str(r): v for r, v in tried.items()},
                    "validation_accuracy": runs,
                    "mean_validation_accuracy": round(float(np.mean(list(runs.values()))), 4),
                }
            return result

        return self.saved("training", compute)

    def checkpoint(self, arch: str, seed: int) -> str:
        rate = self.training()[arch]["learning_rate"]
        return str(self.folder(arch, rate, seed) / "best_model.pth")

    def newer_model(self) -> str:
        """The 2026 network with the best mean validation accuracy."""
        rows = {a: r["mean_validation_accuracy"] for a, r in self.training().items()}
        return max((a for a in rows if a != BASELINE), key=lambda a: rows[a])

    # Images

    def classification(self) -> dict:
        def compute() -> dict:
            result = {}
            train_folder = load_folder(self.training_data())
            images, labels = self.images(load_folder(self.test_data()))
            for arch in self.settings["models"]:
                result[arch] = {}
                for seed in self.seeds:
                    path = self.checkpoint(arch, seed)
                    model, _ = load_checkpoint(path, self.device)
                    split = load_split(Path(path).with_name("split.json"), train_folder, "val")
                    val_images, val_labels = self.images(train_folder, split)
                    temperature = fit_temperature(network_scores(model, val_images), val_labels)
                    scores = network_scores(model, images)
                    result[arch][str(seed)] = {
                        **compute_metrics(scores.argmax(dim=1), labels),
                        "temperature": temperature,
                        "calibration_error": calibration_error(scores, labels),
                        "calibration_error_after": calibration_error(scores / temperature, labels),
                    }
            return result

        return self.saved("classification", compute)

    def robustness(self) -> dict:
        def compute() -> dict:
            clean, labels = self.images(load_folder(self.test_data()))
            sets = {"unchanged": clean}
            for name, change in CORRUPTIONS.items():
                rng = np.random.default_rng([self.cfg.seed, 5])
                sets[name] = [change(image, rng) for image in clean]
            for paint in ("bright", "red"):
                sets[f"{paint} obstacles"] = self.images(load_folder(self.test_data(paint)))[0]
            result = {}
            for arch in self.settings["models"]:
                result[arch] = {name: {} for name in sets}
                for seed in self.seeds:
                    model, _ = load_checkpoint(self.checkpoint(arch, seed), self.device)
                    for name, images in sets.items():
                        choice = network_scores(model, images).argmax(dim=1)
                        metrics = compute_metrics(choice, labels)
                        kept = ("accuracy", "macro_f1", "confusion_matrix")
                        result[arch][name][str(seed)] = {k: metrics[k] for k in kept}
            return result

        return self.saved("robustness", compute)

    # Driving

    def drive(self, name: str, driver: Driver, seed: int) -> list[dict]:
        """One block of new layouts per seed. Every condition uses the same blocks."""
        n = self.settings["layouts_per_seed"]
        start = self.seeds.index(seed) * n

        def compute() -> dict:
            results = run_trials(
                self.cfg, driver, range(start, start + n), self.workers, FINAL_TRIAL_STREAM, seed
            )
            return {"condition": name, "seed": seed, **summarize(results), "layouts": results}

        return self.saved(f"driving/{name}_seed{seed}", compute)["layouts"]

    def safe_rule(self) -> dict:
        """Tune the careful rule with the first seed on development layouts."""

        def compute() -> dict:
            arch, seed = self.newer_model(), self.seeds[0]
            temperature = self.classification()[arch][str(seed)]["temperature"]
            layouts = range(self.settings["development_layouts"])
            grid = self.settings["safe_rule"]
            tried = []
            for window in grid["window"]:
                for threshold in grid["forward_threshold"]:
                    rule = {"window": window, "forward_threshold": threshold}
                    driver = Driver(
                        self.checkpoint(arch, seed),
                        device=self.device,
                        safe_rule={**rule, "temperature": temperature},
                    )
                    results = run_trials(self.cfg, driver, layouts, self.workers, TRIAL_STREAM)
                    tried.append({**rule, **summarize(results)})
                    print(rule, "clean stops", tried[-1]["clean_stop_rate"], flush=True)
            best = max(tried, key=lambda row: row["clean_stop_rate"])
            chosen = {k: best[k] for k in ("window", "forward_threshold")}
            return {"arch": arch, "chosen": chosen, "tried": tried}

        return self.saved("safe_rule", compute)

    def driver(self, name: str, seed: int, delay: float = 0.0) -> Driver:
        """The driver behind the name of a condition."""
        if name == "true_labels":
            return Driver(delay=delay)
        arch = name.removesuffix("_dropout").removesuffix("_careful")
        rule = {}
        if name.endswith("_careful"):
            temperature = self.classification()[arch][str(seed)]["temperature"]
            rule = {**self.safe_rule()["chosen"], "temperature": temperature}
        return Driver(
            self.checkpoint(arch, seed),
            dropout=name.endswith("_dropout"),
            device=self.device,
            delay=delay,
            safe_rule=rule,
        )

    def driving(self) -> dict[str, list[dict]]:
        """Run all conditions and return the results of all seeds together."""
        names = [*self.settings["models"], f"{BASELINE}_dropout"]
        names += [f"{self.newer_model()}_careful", "true_labels"]
        runs: dict[str, list[dict]] = {name: [] for name in names}
        for seed in self.seeds:
            for name in names:
                runs[name] += self.drive(name, self.driver(name, seed), seed)
        return runs

    def delayed_driving(self) -> dict[str, dict[float, list[dict]]]:
        """The first and last step of the investigation again, with a delay before the motors."""
        names = [f"{BASELINE}_dropout", f"{self.newer_model()}_careful", "true_labels"]
        undelayed = self.driving()
        runs = {name: {0.0: undelayed[name]} for name in names}
        for delay in self.settings["delays"]:
            for name in names:
                runs[name][delay] = []
                for seed in self.seeds:
                    driver = self.driver(name, seed, delay)
                    runs[name][delay] += self.drive(f"delay_{delay}/{name}", driver, seed)
        return runs

    # Deployment

    def deployment(self) -> dict:
        def compute() -> dict:
            result = {"cpu": cpu_name(), "threads": torch.get_num_threads(), "models": {}}
            seed, repeats = self.seeds[0], self.settings["latency_repeats"]
            for arch in self.settings["models"]:
                path = Path(self.checkpoint(arch, seed))
                model, _ = load_checkpoint(str(path))
                result["models"][arch] = {
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "file_mb": round(path.stat().st_size / 1e6, 1),
                    **latency_ms(torch_predictor(model), repeats),
                }
            path = self.checkpoint(self.settings["export"], seed)
            train_folder, test_folder = (
                load_folder(self.training_data()),
                load_folder(self.test_data()),
            )
            split = load_split(Path(path).with_name("split.json"), train_folder, "train")
            step = max(1, len(split) // 100)  # about 100 training images to find the value ranges
            batches = [
                list(make_loader(folder, indices, training=False))
                for folder, indices in (
                    (train_folder, split[::step]),
                    (test_folder, range(len(test_folder))),
                )
            ]
            result["export"] = compare(path, str(self.work / "export"), *batches, repeats)
            return result

        return self.saved("deployment", compute)

    # Summary

    def summary(self) -> dict:
        def spread(values: list[float]) -> dict:
            return {
                "mean": round(float(np.mean(values)), 4),
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "values": [round(v, 4) for v in values],  # one per training seed
            }

        training, classes, runs = self.training(), self.classification(), self.driving()
        deploy, robust, newer = self.deployment(), self.robustness(), self.newer_model()
        n = self.settings["layouts_per_seed"]

        def describe(results: list[dict]) -> dict:
            blocks = [results[i : i + n] for i in range(0, len(results), n)]
            return {
                **summarize(results),
                "intervals": rate_intervals(results),
                "by_seed": {
                    rate: spread([f(block) for block in blocks]) for rate, f in RATES.items()
                },
            }

        def describe_delay(results: list[dict]) -> dict:
            blocks = [results[i : i + n] for i in range(0, len(results), n)]
            late = [sum(bool(r["late_stop"]) for r in block) / n for block in blocks]
            touched = sum(r["hit"] == "destination" for r in results)
            return {**describe(results), "late_share": spread(late), "touched_destination": touched}

        driving = {name: describe(results) for name, results in runs.items()}
        steps = [f"{BASELINE}_dropout", BASELINE, newer, f"{newer}_careful"]
        result = {
            "note": "Computer-generated images and simulated driving, added in 2026. The intervals "
            "cover the choice of layouts, not the chance differences between trained networks.",
            "seeds": self.seeds,
            "test_images": 3 * self.settings["test_scenes"],
            "layouts_per_condition": n * len(self.seeds),
            "late_stop_distance_cm": round(self.cfg.late_stop_distance * 100, 1),
            "newer_model": newer,
            "careful_rule": self.safe_rule()["chosen"],
            "cpu": deploy["cpu"],
            "models": {
                arch: {
                    "learning_rate": training[arch]["learning_rate"],
                    "accuracy": spread([r["accuracy"] for r in classes[arch].values()]),
                    "macro_f1": spread([r["macro_f1"] for r in classes[arch].values()]),
                    "calibration_error": spread(
                        [r["calibration_error"] for r in classes[arch].values()]
                    ),
                    "calibration_error_after": spread(
                        [r["calibration_error_after"] for r in classes[arch].values()]
                    ),
                    "robustness": {
                        name: spread([r["accuracy"] for r in seeds.values()])
                        for name, seeds in robust[arch].items()
                    },
                    **deploy["models"][arch],
                }
                for arch in self.settings["models"]
            },
            "driving": driving,
            "investigation": {
                "steps": steps,
                "changes": {
                    f"{a} -> {b}": change_intervals(runs[a], runs[b])
                    for a, b in [*zip(steps, steps[1:]), (steps[0], steps[-1])]
                },
            },
            "delay": {
                name: {str(delay): describe_delay(rs) for delay, rs in by_delay.items()}
                for name, by_delay in self.delayed_driving().items()
            },
            "export": deploy["export"],
            "classes": list(CLASS_NAMES),
        }
        (self.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
        return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--defaults", default="configs/default.yaml")
    parser.add_argument("--work", help="folder for images, networks, results and figures")
    parser.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
        help="for training and driving; speed is always measured on the CPU",
    )
    parser.add_argument("--workers", type=int, default=4, help="processes that draw images")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="copy the results and figures into the repository and update the README table",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="tiny run without pretrained weights that only checks the code",
    )
    args = parser.parse_args(argv)
    if args.quick and args.publish:
        parser.error("--quick results mean nothing and cannot be published")

    settings = yaml.safe_load(Path(args.config).read_text())
    defaults, cfg = load_config(args.defaults), SimConfig.load(args.defaults)
    if args.quick:
        settings.update(QUICK)
        defaults["train"].update(epochs=1, pretrained=False)
        cfg = replace(cfg, scenes=8, time_limit=4)
    work = Path(args.work or ("runs/quick" if args.quick else "runs/benchmark"))
    bench = Benchmark(settings, defaults, cfg, work, work / "results", args.device, args.workers)
    summary = bench.summary()
    write_report(bench, summary, work / "figures")
    print(model_table(summary))
    print(f"done: {work / 'results'} and {work / 'figures'}")
    if args.publish:
        shutil.copytree(work / "results", "results/benchmark", dirs_exist_ok=True)
        shutil.copytree(work / "figures", "assets/benchmark", dirs_exist_ok=True)
        write_table(summary, "README.md")
        print("updated results/benchmark, assets/benchmark and the README table")


if __name__ == "__main__":
    main()
