"""Fixed-protocol terrain evaluation: every terrain type x every difficulty level.

This is the test for the Phase 2 gate ("walks up/down 15-20 cm stairs"), which a single
averaged tracking number cannot answer.

Protocol, identical for every policy:
  - our terrain grid, generated from a seed not used in training, curriculum frozen;
  - envs spread evenly over the 10 levels x 20 columns (5 types);
  - each robot starts at a tile's centre and is told to walk straight at 0.5-1.0 m/s;
  - SUCCESS = gets 3.5 m from the centre (the tile ends at 4 m) within 12 s without its trunk
    touching the ground. Anything else is a fall or a timeout ("stuck");
  - velocity error = mean of |command - velocity| over the steps before that point.

"nominal" fixes friction at 0.8/0.6 with no pushes, noise, or mass/gain changes.
"randomized" keeps the training randomization on.

``--tall-up-stairs`` puts every robot on up stairs of 15.5-20 cm instead (levels 7-9, 12 tiles), for
differences too small for the 240 robots the full grid has there. It also reports each tile, because
robots on one tile meet the same steps.

    python -u scripts/eval_terrain.py --policy teacher=/path/a.pt --policy stock=/path/b.pt \
        --out results/terrain_eval.json
"""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
parser.add_argument("--physics", choices=["nominal", "randomized"], default="nominal")
parser.add_argument(
    "--num-envs", type=int, default=2000, help="multiple of 200 fills every cell evenly"
)
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--terrain-seed", type=int, default=2026)
parser.add_argument("--tall-up-stairs", action="store_true")
parser.add_argument("--sim-device", default="cuda", help="cpu is only for smoke tests")
parser.add_argument("--out", type=Path)
args = parser.parse_args()
if args.num_envs % 200:
    parser.error("--num-envs must be a multiple of 200 (10 levels x 20 columns)")
simulation_app = AppLauncher(headless=True, device=args.sim_device).app

import quadruped_distill.tasks  # noqa: E402,F401  (registers the gym IDs)
import torch  # noqa: E402
from quadruped_distill.algorithms.distill import load_policy  # noqa: E402
from quadruped_distill.evaluation import MaskedMean, wilson_interval  # noqa: E402
from quadruped_distill.tasks.rough.eval_env import (  # noqa: E402
    make_eval_env,
    spread_over_terrain,
    start_trial,
)

GOAL_M, LIMIT_S, SPEED = 3.5, 12.0, (0.5, 1.0)


def run_round(env, policy, seed: int) -> dict[str, torch.Tensor]:
    obs = start_trial(env, seed, SPEED)
    policy.reset()
    n, device = env.num_envs, env.device
    robot, term = env.scene["robot"], env.command_manager.get_term("base_velocity")
    origin = env.scene.env_origins[:, :2].clone()

    active = torch.ones(n, dtype=torch.bool, device=device)
    success, fell = torch.zeros_like(active), torch.zeros_like(active)
    err_xy, err_yaw = MaskedMean(n, device), MaskedMean(n, device)
    progress = torch.zeros(n, device=device)
    for _ in range(round(LIMIT_S / env.step_dt)):
        command = term.vel_command_b.clone()
        obs, _, terminated, _, _ = env.step(policy(obs))
        policy.reset(terminated)
        fell |= active & terminated
        active &= ~terminated  # terminated envs were already teleported home: drop this step
        err_xy.update((command[:, :2] - robot.data.root_lin_vel_b[:, :2]).norm(dim=1), active)
        err_yaw.update((command[:, 2] - robot.data.root_ang_vel_b[:, 2]).abs(), active)
        distance = (robot.data.root_pos_w[:, :2] - origin).norm(dim=1)
        progress = torch.where(active, torch.maximum(progress, distance), progress)
        success |= active & (distance >= GOAL_M)
        active &= ~success
        if not active.any():
            break
    return {
        "success": success,
        "fell": fell,
        "err_xy": err_xy.mean,
        "err_yaw": err_yaw.mean,
        "progress": progress,
    }


def summarise(r: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, float]:
    n, wins = int(mask.sum()), int(r["success"][mask].sum())
    lo, hi = wilson_interval(wins, n)
    return {
        "n": n,
        "success": wins / n,
        "ci95": [lo, hi],
        "fell": r["fell"][mask].float().mean().item(),
        "err_xy": r["err_xy"][mask].nanmean().item(),
        "err_yaw": r["err_yaw"][mask].nanmean().item(),
        "progress_m": r["progress"][mask].mean().item(),
    }


def main() -> None:
    env = make_eval_env(args.num_envs, args.physics, args.terrain_seed, device=args.sim_device)
    terrain, gen = env.scene.terrain, env.cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains)
    rows, cols = gen.num_rows, gen.num_cols
    ids = torch.arange(env.num_envs, device=env.device)
    if args.tall_up_stairs:
        per_type = cols // len(names)
        first = names.index("pyramid_stairs_inv") * per_type
        spread_over_terrain(env, 7 + ids % 3, first + (ids // 3) % per_type)
    else:
        spread_over_terrain(env, ids % rows, (ids // rows) % cols)
    level = terrain.terrain_levels.repeat(args.rounds)
    column = terrain.terrain_types.repeat(args.rounds)
    kind = column // (cols // len(names))

    results = {
        "protocol": {
            **{k: str(v) for k, v in vars(args).items()},
            "goal_m": GOAL_M,
            "limit_s": LIMIT_S,
            "speed": SPEED,
        },
        "policies": {},
    }
    for spec in args.policy:
        name, path = spec.split("=", 1)
        policy = load_policy(path, env.device)
        with torch.inference_mode():
            parts = [run_round(env, policy, seed=100 + i) for i in range(args.rounds)]
        r = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        if args.tall_up_stairs:
            gate = summarise(r, torch.ones_like(level, dtype=torch.bool))
            tiles = [
                {"level": lv, "column": c, **summarise(r, (level == lv) & (column == c))}
                for lv in level.unique().tolist()
                for c in column.unique().tolist()
            ]
            results["policies"][name] = {
                "checkpoint": path,
                "gate_pyramid_stairs_inv": gate,
                "tiles": tiles,
            }
            print(
                f"tall up stairs | {name:22s} n={gate['n']} success {gate['success']:.1%} "
                f"[{gate['ci95'][0]:.1%}, {gate['ci95'][1]:.1%}]  fell {gate['fell']:.1%}  "
                f"err_xy {gate['err_xy']:.3f} m/s  tiles "
                + " ".join(f"{t['success']:.0%}" for t in tiles),
                flush=True,
            )
            continue
        out = {
            "checkpoint": path,
            "overall": summarise(r, torch.ones_like(level, dtype=torch.bool)),
            "by_type": {t: summarise(r, kind == i) for i, t in enumerate(names)},
            "by_level": [summarise(r, level == lv) for lv in range(rows)],
            "cells": {
                t: [summarise(r, (kind == i) & (level == lv)) for lv in range(rows)]
                for i, t in enumerate(names)
            },
        }
        stairs = torch.tensor(["stairs" in names[k] for k in kind.tolist()], device=level.device)
        for i, t in enumerate(names):
            if "stairs" in t:  # levels 7-9 are steps of 15.5-20 cm: the Phase 2 gate
                out[f"gate_{t}"] = summarise(r, (kind == i) & (level >= 7))
        out["gate_stairs"] = summarise(r, stairs & (level >= 7))
        results["policies"][name] = out

        print(f"\n===== {name} | {args.physics} | {path}")
        print(f"{'success by level':22s}" + "".join(f"{lv:>6d}" for lv in range(rows)) + "     all")
        for t in names:
            cells = "".join(f"{c['success']:6.0%}" for c in out["cells"][t])
            print(f"{t:22s}{cells}  {out['by_type'][t]['success']:6.1%}")
        o, g = out["overall"], out["gate_stairs"]
        print(
            f"overall  n={o['n']} success {o['success']:.1%}  fell {o['fell']:.1%}  "
            f"err_xy {o['err_xy']:.3f} m/s  err_yaw {o['err_yaw']:.3f} rad/s"
        )
        print(
            f"GATE stairs 15.5-20 cm  n={g['n']} success {g['success']:.1%} "
            f"[{g['ci95'][0]:.1%}, {g['ci95'][1]:.1%}]  fell {g['fell']:.1%}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
        print(f"\nwrote {args.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
