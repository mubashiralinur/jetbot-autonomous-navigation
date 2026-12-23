"""Draw the figures and write the results table of the benchmark."""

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
    """One column per model, so that the table fits on a narrow page."""
    rows: dict[str, list[str]] = {}
    for arch, row in summary["models"].items():
        runs = summary["driving"][arch]
        drive = runs["by_seed"]
        speed = f"{row['median_ms']:.0f} ms ({row['p95_ms']:.0f} ms)"
        cells = {
            "Accuracy": spread(row["accuracy"]),
            "Macro F1": spread(row["macro_f1"]),
            "Reached the vase": spread(drive["reached"]),
            "Collisions": spread(drive["collision"]),
            "Late stops, of stops due": f"{runs['late_stops']} of {runs['stop_due']}",
            "Parameters": f"{row['parameters'] / 1e6:.1f} million",
            "File size": f"{row['file_mb']:.0f} MB",
            "CPU time per image, median (p95)": speed,
        }
        for name, cell in cells.items():
            rows.setdefault(name, []).append(cell)
    lines = ["| | " + " | ".join(NAMES[arch] for arch in summary["models"]) + " |"]
    lines.append("|---" * (len(summary["models"]) + 1) + "|")
    lines += [f"| {name} | " + " | ".join(cells) + " |" for name, cells in rows.items()]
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
    """Collisions and late stops after each change. Dots show the separately trained networks."""
    import matplotlib.pyplot as plt

    steps = [summary["driving"][name] for name in summary["investigation"]["steps"]]
    collisions = [(s["counts"]["collision"], s["trials"]) for s in steps]
    late = [(s["late_stops"], s["stop_due"]) for s in steps]
    networks = [s["by_seed"]["collision"]["values"] for s in steps]
    limit = max(
        5.0, 118 * max(max(v) for v in networks), 160 * max(n / max(1, of) for n, of in late)
    )

    figure, axes = _axes(plt, 2, (10.5, 4.1), sharey=True)
    rows = np.arange(len(steps))[::-1]
    panels = [("Collisions, % of all trials", collisions), ("Late stops, % of stops due", late)]
    for ax, (title, cells) in zip(axes, panels):
        rates = [100 * count / max(1, total) for count, total in cells]
        ax.barh(rows, rates, height=0.4, color=COLORS["alexnet"])
        for row, rate, (count, total) in zip(rows, rates, cells):
            text = f"{rate:.1f}% ({count} of {total})"
            ax.text(0, row + 0.27, text, va="bottom", color=INK, fontsize=10)
        ax.set_xlim(-0.01 * limit, limit)
        ax.set_ylim(-0.45, len(steps) - 0.35)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
        ax.set_yticks(rows, step_names(summary), color=INK)
    offsets = np.linspace(0.12, -0.12, len(summary["seeds"]))  # so that equal dots stay visible
    dots = [
        (100 * v, row + d) for row, values in zip(rows, networks) for v, d in zip(values, offsets)
    ]
    axes[0].scatter(
        *zip(*dots), s=34, color="white", edgecolor=INK, linewidth=1.3, zorder=3, clip_on=False,
        label="one trained network (100 trials)",
    )  # fmt: skip
    axes[0].legend(loc="upper right", frameon=False, fontsize=9.5, handletextpad=0.2)
    figure.text(0.01, 0.01, "Simulation. Lower is better.", color=MUTED, fontsize=9.5)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def draw_delay(summary: dict, path: str | Path) -> None:
    """Late stops and collisions as the motors react later and later to the camera."""
    import matplotlib.pyplot as plt

    first, last, perfect = summary["delay"]
    newer = NAMES[summary["newer_model"]]
    series = [
        (first, "Like 2022", COLORS["alexnet"], 2),
        (last, f"{newer}, careful rule", COLORS["mobilenet_v3_small"], 2),
        (perfect, "Perfect labels", "#8a8a8a", 1.5),
    ]
    figure, axes = _axes(plt, 2, (10.5, 4.3), sharey=True)
    for ax, title in zip(axes, ("Late stops, % of all trials", "Collisions, % of all trials")):
        for name, label, color, width in series:
            rows = summary["delay"][name]
            delays = [float(d) for d in rows]
            late = title.startswith("Late")
            cells = [r["late_share"] if late else r["by_seed"]["collision"] for r in rows.values()]
            style = (0, (5, 3)) if name == perfect else "solid"
            means = [100 * c["mean"] for c in cells]
            ax.plot(delays, means, color=color, linewidth=width, linestyle=style, label=label)
            ax.scatter(delays, means, s=52, color=color, edgecolor="white", zorder=3)
            if name != perfect:  # every network with perfect labels is the same
                points = [(d, 100 * v) for d, c in zip(delays, cells) for v in c["values"]]
                ax.scatter(*zip(*points), s=12, color=color, alpha=0.55, linewidth=0, zorder=2)
        ax.xaxis.grid(False)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.set_xticks(delays, [f"{d:g}" for d in delays])
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
        ax.set_xlabel("Delay between image and motors, seconds", color=MUTED)
    box = {"facecolor": "white", "edgecolor": "none", "framealpha": 1}
    axes[0].legend(loc="upper left", fontsize=10, **box)
    note = "Simulation, 300 trials per point. Small dots: one trained network. Lower is better."
    figure.text(0.01, 0.01, note, color=MUTED, fontsize=9.5)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, facecolor="white")
    plt.close(figure)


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
    ax.set_yticks(rows, [c.capitalize() for c in conditions], color=INK)
    lowest = min(c["min"] for m in summary["models"].values() for c in m["robustness"].values())
    ax.set_xlim(10 * int(10 * lowest) - 1, 100)
    ax.set_ylim(-0.6, len(conditions) - 0.3)
    ax.set_xlabel("Accuracy on 300 simulated test images, %", color=MUTED)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False)
    note = (
        "Dots: mean of 3 trained networks. Lines: lowest to highest. The axis does not start at 0."
    )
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


def write_report(bench, summary: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    draw_investigation(summary, folder / "investigation.png")
    draw_delay(summary, folder / "delay.png")
    draw_robustness(summary, folder / "robustness.png")
    draw_heatmaps(bench, folder / "heatmaps.png")
    trial = draw_trial(bench, folder / "driving.gif")
    print(f"GIF: layout {trial['layout']}, {trial['outcome']}, {trial['seconds']} s")
