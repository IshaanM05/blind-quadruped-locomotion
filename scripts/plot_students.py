"""Figures for docs/40_distillation, drawn from the JSON files in results/. No Isaac Sim needed.

python scripts/plot_students.py   # redraw everything; policies without results yet are left out
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from plot_teacher import AQUA, BLUE, INK, MAGENTA, MUTED, ORANGE, RESULTS, ROOT, YELLOW, save

OUT = ROOT / "docs" / "40_distillation"
# result name -> (label, colour). The same policy has the same colour in every figure.
LINES = {
    "teacher": ("Teacher (sees the ground)", BLUE),
    "dagger_gru": ("Student with memory", ORANGE),
    "dagger_mlp": ("Student without memory", AQUA),
    "bc_gru": ("Student that only watched", YELLOW),
    "blind_gru": ("Blind, no teacher", MAGENTA),
}
MEMORIES = {
    "dagger_gru": "GRU",
    "dagger_ssm": "State-space",
    "rma_gru": "GRU, copies what\nthe teacher saw",
    "blind_gru": "GRU, no teacher",
}
GAIN = LinearSegmentedColormap.from_list("gain", ["#f5f8fd", "#8fbcf0", "#257de0", "#0c3f7d"])


def load(kind: str, name: str) -> dict | None:
    """One policy's results. The teacher's files are named after its Phase 2 runs."""
    if name == "teacher":
        file, key = {
            "terrain": ("terrain_eval_teacher_v3_ext2_nominal", "v3_2999"),
            "push": ("push_eval_final", "teacher_v3"),
        }[kind]
    else:
        file = {
            "terrain": f"terrain_eval_{name}_nominal",
            "push": f"push_eval_{name}",
            "probe": f"probe_{name}",
        }[kind]
        key = name
    path = RESULTS / f"{file}.json"
    return json.loads(path.read_text())["policies"][key] if path.exists() else None


def lines(ax, kind: str, series) -> None:
    for name, (label, color) in LINES.items():
        policy = load(kind, name)
        if policy:
            x, y = series(policy)
            ax.plot(x, y, color=color, label=label, marker="o", markersize=5, mec="white")


def stairs() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.axvspan(15.5, 20, color="#f3f3f3", zorder=0)
    ax.text(17.75, 104, "Phase 2 gate", ha="center", color=MUTED, fontsize=9)
    height = [5 + 1.5 * (level + 0.5) for level in range(10)]  # middle of each level's range
    lines(
        ax,
        "terrain",
        lambda p: (height, [100 * c["success"] for c in p["cells"]["pyramid_stairs_inv"]]),
    )
    ax.set(xlabel="Step height (cm)", ylabel="Robots that climb out (%)", ylim=(-3, 110))
    ax.set_yticks(range(0, 101, 25))
    ax.legend(ncols=2, fontsize=9, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    ax.set_title("Going up stairs without seeing them", loc="left", fontsize=12, pad=62)
    save(fig, "students_stairs.png", OUT)


def pushes() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.axvline(1.41, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(1.37, 6, "Hardest push\nin training: 1.41", ha="right", color=MUTED, fontsize=9)
    lines(
        ax,
        "push",
        lambda p: ([r["push"] for r in p["rows"]], [100 * r["survival"] for r in p["rows"]]),
    )
    ax.set(
        xlabel="Sudden change in velocity (m/s)", ylabel="Robots still standing (%)", ylim=(0, 105)
    )
    ax.legend(ncols=2, fontsize=9, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    ax.set_title("Surviving a push", loc="left", fontsize=12, pad=62)
    save(fig, "students_pushes.png", OUT)


def memory_map(terrain: str = "pyramid_stairs_inv") -> None:
    """Where around the robot does the memory know the steps, beyond an untrained memory?"""
    found = {
        n: json.loads((RESULTS / f"probe_{n}.json").read_text())
        for n in MEMORIES
        if load("probe", n)
    }
    found = {n: d for n, d in found.items() if "map" in d["policies"][n]}
    if not found:
        raise FileNotFoundError("results/probe_*.json with step maps")
    fig, axes = plt.subplots(1, len(found), figsize=(2.6 * len(found) + 1, 4.4), squeeze=False)
    for ax, (name, data) in zip(axes[0], found.items(), strict=True):
        xy = np.array(data["scan_xy"])
        scores = data["policies"][name]["map"][terrain]
        gain = np.array(scores["memory"]) - np.array(scores["untrained"])
        image = ax.imshow(
            gain.reshape(11, 17).T,  # rows of the picture run front to back
            origin="lower",
            extent=(xy[:, 1].min() - 0.05, xy[:, 1].max() + 0.05, -0.85, 0.85),
            cmap=GAIN,
            vmin=0,
            vmax=0.4,
        )
        ax.add_patch(Rectangle((-0.155, -0.35), 0.31, 0.7, fill=False, ec=INK, lw=1.2))
        ax.text(0, 0, "robot", ha="center", va="center", fontsize=8, color=INK)
        ax.set_title(MEMORIES[name], fontsize=10, loc="left")
        ax.set_xticks([-0.5, 0, 0.5])
        ax.invert_xaxis()  # the robot's left is on the left
        ax.grid(False)
    axes[0][0].set_ylabel("Behind  ←  distance (m)  →  ahead")
    bar = fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8)
    bar.set_label("Extra share of the steps' height explained (R²)", color=MUTED)
    save(fig, f"memory_map_{terrain}.png", OUT)


if __name__ == "__main__":
    for figure in (stairs, pushes, memory_map):
        try:
            figure()
        except FileNotFoundError as missing:
            print(f"skipped {figure.__name__}: no {missing} yet")
