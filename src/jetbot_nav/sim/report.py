"""Draw the figures and write the README table from results/benchmark/summary.json."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data import load_folder
from ..explain import CONVOLUTIONAL, grad_cam, overlay
from ..model import load_checkpoint
from ..policy import CLASS_NAMES
from .closed_loop import Trial, clean_stop, model_decider, save_gif
from .generate import FINAL_TRIAL_STREAM

NAMES = {
    "alexnet": "AlexNet (2022)",
    "mobilenet_v3_small": "MobileNetV3-Small",
    "dinov2_small": "DINOv2-small",
}
COLORS = {"alexnet": "#257de0", "mobilenet_v3_small": "#f47230", "dinov2_small": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
START, END = "<!-- results-table:start -->", "<!-- results-table:end -->"


def percent(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def spread(row: dict) -> str:
    """Mean over the seeds, with the lowest and highest seed in brackets."""
    return f"{percent(row['mean'])} ({100 * row['min']:.1f} to {100 * row['max']:.1f})"


def model_table(summary: dict) -> str:
    lines = [
        "| Model | Accuracy | Macro F1 | Reached the vase | Collisions | Late stops "
        "| Parameters | File | CPU time per image, median (p95) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arch, row in summary["models"].items():
        drive = summary["driving"][arch]["by_seed"]
        cells = [
            NAMES[arch],
            spread(row["accuracy"]),
            spread(row["macro_f1"]),
            spread(drive["reached"]),
            spread(drive["collision"]),
            spread(drive["late_stop"]),
            f"{row['parameters'] / 1e6:.1f} M",
            f"{row['file_mb']:.0f} MB",
            f"{row['median_ms']:.0f} ms ({row['p95_ms']:.0f} ms)",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_table(summary: dict, path: str | Path) -> None:
    """Replace the text between the two markers."""
    text = Path(path).read_text()
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"{path} must contain {START} and {END} once")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    Path(path).write_text(f"{before}{START}\n{model_table(summary)}\n{END}{after}")


def step_names(summary: dict) -> list[str]:
    newer = NAMES[summary["newer_model"]]
    return [
        "Like 2022: AlexNet,\ndropout left on",
        "Dropout off",
        f"Newer model:\n{newer}",
        "Careful rule: calibrated,\nsmoothed, sure before driving",
    ]


def _axes(plt, columns: int, size: tuple[float, float], **options):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
    figure, axes = plt.subplots(1, columns, figsize=size, dpi=160, **options)
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.tick_params(length=0, colors=MUTED)
        ax.xaxis.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
    return figure, axes


def draw_investigation(summary: dict, path: str | Path) -> None:
    """Collisions and late stops after each change, with 95% intervals."""
    import matplotlib.pyplot as plt

    steps = [summary["driving"][name] for name in summary["investigation"]["steps"]]
    panels = [
        ("collision", "Collisions, % of all trials"),
        ("late_stop", "Late stops, % of trials with a stop due"),
    ]
    figure, axes = _axes(plt, 2, (10.5, 3.9), sharey=True)
    rows = np.arange(len(steps))[::-1]
    for ax, (rate, title) in zip(axes, panels):
        values = np.array([100 * _pooled(s, rate) for s in steps])
        low, high = 100 * np.array([s["intervals"][rate] for s in steps]).T
        ax.barh(rows, values, height=0.45, color=COLORS["alexnet"])
        errors = np.clip([values - low, high - values], 0, None)
        ax.errorbar(values, rows, xerr=errors, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
        limit = min(118.0, max(5.0, 1.22 * high.max()))
        ax.set_xticks([t for t in ax.get_xticks() if t <= 100])
        for row, value, end in zip(rows, values, high):
            ax.text(end + 0.02 * limit, row, f"{value:.1f}%", va="center", color=INK)
        ax.set_xlim(0, limit)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
        ax.set_yticks(rows, step_names(summary), color=INK)
    figure.text(
        0.01,
        0.01,
        f"Simulation, {summary['layouts_per_condition']} trials per row. "
        "Lines show 95% intervals. Lower is better.",
        color=MUTED,
        fontsize=9.5,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def _pooled(row: dict, rate: str) -> float:
    return {
        "collision": row["rates"]["collision"],
        "late_stop": row["late_stop_rate"] or 0.0,
    }[rate]


def draw_robustness(summary: dict, path: str | Path) -> None:
    """Accuracy of each model on changed test images."""
    import matplotlib.pyplot as plt

    conditions = list(next(iter(summary["models"].values()))["robustness"])
    figure, ax = _axes(plt, 1, (8.5, 4.4))
    rows = np.arange(len(conditions))[::-1]
    offsets = np.linspace(0.2, -0.2, len(summary["models"]))
    for offset, (arch, model) in zip(offsets, summary["models"].items()):
        cells = [model["robustness"][c] for c in conditions]
        mean = 100 * np.array([c["mean"] for c in cells])
        low, high = (100 * np.array([c[k] for c in cells]) for k in ("min", "max"))
        ax.hlines(rows + offset, low, high, color=COLORS[arch], linewidth=2)
        ax.scatter(
            mean,
            rows + offset,
            s=62,
            color=COLORS[arch],
            edgecolor="white",
            label=NAMES[arch],
            zorder=3,
        )
    ax.axvline(100 / 3, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(100 / 3 + 0.8, rows[0] + 0.42, "guessing: 33%", color=MUTED, fontsize=9.5)
    ax.set_yticks(rows, [c.capitalize() for c in conditions], color=INK)
    ax.set_xlim(20, 102)
    ax.set_ylim(-0.6, len(conditions) - 0.3)
    ax.set_xlabel("Accuracy on 300 simulated test images, %", color=MUTED)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False)
    note = "Dots: mean of 3 training seeds. Lines: lowest to highest seed."
    figure.text(0.01, 0.01, note, color=MUTED, fontsize=9.5)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def pick_examples(labels: list[int], choices: list[int]) -> list[int]:
    """The first correct and the first wrong image of each class, in file order."""
    picked = []
    for wanted in (True, False):
        for label in range(len(CLASS_NAMES)):
            matches = (
                i for i, y in enumerate(labels) if y == label and (choices[i] == y) == wanted
            )
            picked += [i for i in [next(matches, None)] if i is not None]
    return picked


def draw_heatmaps(bench, path: str | Path) -> None:
    """Grad-CAM for the convolutional networks. The images are not hand-picked."""
    import matplotlib.pyplot as plt

    images, labels = bench.images(load_folder(bench.test_data()))
    archs = [a for a in bench.settings["models"] if a in CONVOLUTIONAL]
    size = (11, 4.3 * len(archs))
    figure, axes = plt.subplots(2 * len(archs), 6, figsize=size, dpi=130)
    for ax in axes.flat:
        ax.axis("off")
    for k, arch in enumerate(archs):
        model, _ = load_checkpoint(bench.checkpoint(arch, bench.seeds[0]))
        choices = [int(np.argmax(grad_cam(model, image)[1])) for image in images]
        for column, i in enumerate(pick_examples(labels.tolist(), choices)):
            heat, probabilities = grad_cam(model, images[i])
            truth, choice = CLASS_NAMES[labels[i]], CLASS_NAMES[choices[i]]
            verdict = "correct" if truth == choice else "wrong"
            axes[2 * k, column].imshow(images[i])
            axes[2 * k, column].set_title(
                f"{verdict}: {truth}\nseen as {choice}, {max(probabilities):.0%}", fontsize=10
            )
            axes[2 * k + 1, column].imshow(overlay(images[i], heat))
        axes[2 * k, 0].text(-0.08, -0.05, NAMES[arch], rotation=90, va="center", ha="right",
                            transform=axes[2 * k, 0].transAxes, fontsize=12)  # fmt: skip
    figure.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.01, wspace=0.05, hspace=0.12)
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def draw_trial(bench, path: str | Path) -> dict:
    """The newer model on the first new layout that it finished with a clean stop."""
    arch, seed = bench.newer_model(), bench.seeds[0]
    results = bench.driving()[arch][: bench.settings["layouts_per_seed"]]
    layout = next((r["layout"] for r in results if clean_stop(r)), results[0]["layout"])
    trial = Trial(bench.cfg, layout, stream=FINAL_TRIAL_STREAM)
    decide = model_decider(bench.checkpoint(arch, seed), bench.device)
    return save_gif(bench.cfg, trial, decide, str(path))


def write_report(bench, summary: dict, assets: str = "assets/benchmark") -> None:
    folder = Path(assets)
    folder.mkdir(parents=True, exist_ok=True)
    draw_investigation(summary, folder / "investigation.png")
    draw_robustness(summary, folder / "robustness.png")
    draw_heatmaps(bench, folder / "heatmaps.png")
    trial = draw_trial(bench, folder / "driving.gif")
    print(f"GIF: layout {trial['layout']}, {trial['outcome']}, {trial['seconds']} s")
    write_table(summary, "README.md")
