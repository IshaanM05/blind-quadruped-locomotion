"""Figures for docs/30_teacher, drawn from the JSON files in results/. No Isaac Sim needed.

python scripts/plot_teacher.py                 # redraw every figure whose data exists
python scripts/plot_teacher.py --export-curves # first re-read the training curves from logs/
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "docs" / "30_teacher"
LOGS = ROOT / "logs" / "rsl_rl" / "quadruped_distill_rough_go2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TERRAIN = {
    "pyramid_stairs_inv": ("Up stairs", BLUE),
    "random_rough": ("Bumpy ground", ORANGE),
    "pyramid_stairs": ("Down stairs", AQUA),
    "slope": ("Slopes", YELLOW),
    "discrete_obstacles": ("Obstacles", MAGENTA),
}
RUNS = {
    "teacher_v3": ["*teacher_v3", "*teacher_v3_ext", "*teacher_v3_ext2"],
    "no_curriculum": ["*ablation_no_curriculum"],
    "symmetric_critic": ["*ablation_symmetric_critic"],
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
    }
)


def policies(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())["policies"]


def save(fig, name: str, folder: Path = OUT) -> None:
    fig.savefig(folder / name, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"wrote {folder / name}")


def export_curves() -> None:
    """TensorBoard files are too large for git, so keep every 10th iteration of what is plotted."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    for run, patterns in RUNS.items():
        curves: dict[str, list] = {}
        for pattern in patterns:
            for folder in sorted(LOGS.glob(pattern)):
                events = EventAccumulator(str(folder), size_guidance={"scalars": 0})
                events.Reload()
                for tag in events.Tags()["scalars"]:
                    if tag.startswith("Curriculum/") or tag in (
                        "Train/mean_reward",
                        "Episode_Reward/track_lin_vel_xy_exp",
                    ):
                        curves.setdefault(tag, []).append(
                            [[e.step, round(e.value, 4)] for e in events.Scalars(tag)[::10]]
                        )
        if curves:
            (RESULTS / f"curves_{run}.json").write_text(json.dumps(curves))
            print(f"exported {run}")


def stairs_by_height() -> None:
    v3 = policies("terrain_eval_teacher_v3_ext2_nominal")["v3_2999"]
    early = policies("terrain_eval_v3_nominal")["teacher_v3"]
    old = policies("terrain_eval_v2_nominal")
    lines = [
        ("Teacher v3, 3000 iterations", v3, BLUE),
        ("Teacher v1, 1900 iterations", old["teacher_v1"], ORANGE),
        ("Isaac Lab stock, 1500 iterations", old["stock"], AQUA),
        ("Teacher v3, 1500 iterations", early, YELLOW),
    ]
    height = [5 + 1.5 * (level + 0.5) for level in range(10)]  # middle of each level's range
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.axvspan(15.5, 20, color="#f3f3f3", zorder=0)
    ax.text(17.75, 104, "Phase 2 gate", ha="center", color=MUTED, fontsize=9)
    for label, policy, color in lines:
        rate = [100 * cell["success"] for cell in policy["cells"]["pyramid_stairs_inv"]]
        ax.plot(height, rate, color=color, label=label, marker="o", markersize=5, mec="white")
    ax.set(xlabel="Step height (cm)", ylabel="Robots that climb out (%)", ylim=(-3, 110))
    ax.set_yticks(range(0, 101, 25))
    ax.legend(ncols=2, fontsize=9, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    ax.set_title("Going up stairs: success by step height", loc="left", fontsize=12, pad=46)
    save(fig, "stairs_by_height.png")


def levels_by_terrain() -> None:
    curves = json.loads((RESULTS / "curves_teacher_v3.json").read_text())
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.axhline(5.8, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(20, 5.9, "Simulated perfect\nwalker: 5.8", color=MUTED, fontsize=9)
    for kind, (label, color) in TERRAIN.items():
        for i, part in enumerate(curves[f"Curriculum/terrain_levels/{kind}"]):
            part = [p for p in part if p[0] <= (1499, 2400, 3000)[i]]
            ax.plot(*zip(*part, strict=True), color=color, label=label if i == 0 else None)
    for x in (1500, 2400):
        ax.axvline(x, color=MUTED, lw=1)
        ax.text(x + 20, 0.15, "levels reset", color=MUTED, fontsize=8)
    ax.set(
        xlabel="Training iteration", ylabel="Mean terrain level (0–9)", ylim=(0, 7), xlim=(0, 3020)
    )
    ax.legend(
        ncols=5, fontsize=8.5, loc="upper left", bbox_to_anchor=(-0.01, 1.1), columnspacing=1.2
    )
    ax.set_title("Teacher v3: terrain level by type", loc="left", fontsize=12, pad=26)
    save(fig, "levels_by_terrain.png")


def push_survival() -> None:
    v3 = policies("push_eval_final")["teacher_v3"]
    old = policies("push_eval_v2")
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.axvline(1.41, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(1.37, 6, "Hardest push\nin training: 1.41", ha="right", color=MUTED, fontsize=9)
    for label, policy, color in (
        ("Teacher v3", v3, BLUE),
        ("Teacher v1", old["teacher_v1"], ORANGE),
        ("Isaac Lab stock", old["stock"], AQUA),
    ):
        x = [r["push"] for r in policy["rows"]]
        y = [100 * r["survival"] for r in policy["rows"]]
        ax.plot(x, y, color=color, label=label, marker="o", markersize=5, mec="white")
    ax.set(
        xlabel="Sudden change in velocity (m/s)", ylabel="Robots still standing (%)", ylim=(0, 105)
    )
    ax.legend(loc="lower left", fontsize=9, bbox_to_anchor=(0.0, 0.2))
    ax.set_title("Surviving a push", loc="left", fontsize=12, pad=12)
    save(fig, "push_survival.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-curves", action="store_true")
    if parser.parse_args().export_curves:
        export_curves()
    for figure in (stairs_by_height, levels_by_terrain, push_survival):
        try:
            figure()
        except FileNotFoundError as missing:
            print(f"skipped {figure.__name__}: no {Path(missing.filename).name} yet")
