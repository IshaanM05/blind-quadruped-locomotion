"""Figures for docs/40_distillation, drawn from the JSON files in results/. No Isaac Sim needed.

python scripts/plot_students.py   # redraw everything; policies without results yet are left out
"""

import json

import matplotlib.pyplot as plt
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
READOUTS = {
    "memory": ("Student's memory", ORANGE),
    "recent": ("Last 0.5 s of readings", BLUE),
    "untrained": ("Untrained memory", "#a8a8a8"),
}
# row label -> (part of the probe results, where in it)
KNOWN = {
    "Forward speed error": ("scalars", "speed_error_x"),
    "Vertical speed": ("scalars", "speed_up"),
    "Sideways speed error": ("scalars", "speed_error_y"),
    "Trunk height": ("scalars", "trunk_height"),
    "Up stairs: steps behind": ("steps", ("pyramid_stairs_inv", "behind")),
    "Up stairs: steps ahead": ("steps", ("pyramid_stairs_inv", "ahead")),
    "Obstacles: ground behind": ("steps", ("discrete_obstacles", "behind")),
    "Obstacles: ground ahead": ("steps", ("discrete_obstacles", "ahead")),
    "Bumpy: ground behind": ("steps", ("random_rough", "behind")),
    "Bumpy: ground ahead": ("steps", ("random_rough", "ahead")),
    "Friction": ("scalars", "friction"),
}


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


def heading(ax, title: str) -> None:
    """Legend above the plot in two columns, title above the legend."""
    rows = (len(ax.get_legend_handles_labels()[0]) + 1) // 2
    ax.legend(ncols=2, fontsize=9, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    ax.set_title(title, loc="left", fontsize=12, pad=16 + 15 * rows)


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
    heading(ax, "Going up stairs without seeing them")
    save(fig, "students_stairs.png", OUT)


def pushes() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.axvline(1.41, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(1.37, 48, "Hardest push\nin training: 1.41", ha="right", color=MUTED, fontsize=9)
    lines(
        ax,
        "push",
        lambda p: ([r["push"] for r in p["rows"]], [100 * r["survival"] for r in p["rows"]]),
    )
    ax.set(
        xlabel="Sudden change in velocity (m/s)", ylabel="Robots still standing (%)", ylim=(0, 105)
    )
    heading(ax, "Surviving a push")
    save(fig, "students_pushes.png", OUT)


def memory_contents(name: str = "dagger_gru") -> None:
    """What can be read out of a student's memory, next to what needs no trained memory."""
    probe = load("probe", name)
    if not probe:
        raise FileNotFoundError(f"results/probe_{name}.json")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    rows = list(range(len(KNOWN)))[::-1]
    for i, (readout, (label, color)) in enumerate(READOUTS.items()):
        x = []
        for part, where in KNOWN.values():
            if part == "scalars":
                x.append(probe["scalars"][readout][where])
            else:
                x.append(probe["steps"][where[0]][where[1]][readout]["r2"])
        ax.scatter(x, rows, s=64, color=color, label=label, ec="white", lw=1.5, zorder=5 - i)
    ax.set_yticks(rows, list(KNOWN), color=INK)
    ax.axhline(rows[3] - 0.5, color=MUTED, lw=1)
    ax.set(xlabel="Share of the variation explained (R²)", xlim=(-0.03, 1), ylim=(-0.6, 10.6))
    ax.legend(ncols=3, fontsize=9, loc="lower left", bbox_to_anchor=(-0.4, 1.0))
    ax.set_title("What a linear readout finds in the student's memory", loc="left", x=-0.38, pad=34)
    save(fig, "memory_contents.png", OUT)


def who_drives() -> None:
    """How far each student is from the teacher's action, with the teacher and then itself driving."""
    path = RESULTS / "student_drift.json"
    if not path.exists():
        raise FileNotFoundError(path.name)
    drift = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(7.2, 4))
    window = 10  # steps, 0.2 s
    for name in ("bc_gru", "dagger_gru"):
        label, color = LINES[name]
        for driver, style in (("student", "-"), ("teacher", (0, (4, 2)))):
            e = drift["policies"][name][driver]["error"]
            y = [sum(e[i : i + window]) / window for i in range(len(e) - window + 1)]
            x = [(i + window / 2) * drift["step_dt"] for i in range(len(y))]
            ax.plot(x, y, color=color, ls=style, label=f"{label}, {driver} drives")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter("{x:g}")
    ax.set(xlabel="Time since the start (s)", ylabel="Distance from teacher's action\n(squared)")
    heading(ax, "Copying well is not the same as walking well")
    save(fig, "who_drives.png", OUT)


if __name__ == "__main__":
    for figure in (stairs, pushes, memory_contents, who_drives):
        try:
            figure()
        except FileNotFoundError as missing:
            print(f"skipped {figure.__name__}: no {missing} yet")
