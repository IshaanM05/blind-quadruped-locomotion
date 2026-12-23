"""How far does a student stray from its teacher when it drives, and when it only watches?

Every student runs twice from the same starts on the test terrain: once while the teacher drives, once
while it drives itself. At every step both are asked for an action. A student that is only good on the
teacher's path has a small error in the first case and a growing one in the second.

    python -u scripts/student_drift.py --teacher T.pt --policy bc_gru=B.pt --out results/drift.json
"""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--teacher", required=True)
parser.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
parser.add_argument("--num-envs", type=int, default=2000, help="multiple of 200")
parser.add_argument("--seconds", type=float, default=6.0)
parser.add_argument("--terrain-seed", type=int, default=2026)
parser.add_argument("--sim-device", default="cuda", help="cpu is only for smoke tests")
parser.add_argument("--out", type=Path)
args = parser.parse_args()
if args.num_envs % 200:
    parser.error("--num-envs must be a multiple of 200 (10 levels x 20 columns)")
simulation_app = AppLauncher(headless=True, device=args.sim_device).app

import quadruped_distill.tasks  # noqa: E402,F401  (registers the gym IDs)
import torch  # noqa: E402
from quadruped_distill.algorithms.distill import load_policy  # noqa: E402
from quadruped_distill.tasks.rough.eval_env import (  # noqa: E402
    make_eval_env,
    spread_over_terrain,
    start_trial,
)


def main() -> None:
    env = make_eval_env(args.num_envs, "nominal", args.terrain_seed, device=args.sim_device)
    ids = torch.arange(env.num_envs, device=env.device)
    spread_over_terrain(env, ids % 10, (ids // 10) % 20)
    teacher = load_policy(args.teacher, env.device)
    results = {"protocol": {k: str(v) for k, v in vars(args).items()}, "policies": {}}
    for spec in args.policy:
        name, path = spec.split("=", 1)
        student = load_policy(path, env.device)
        results["policies"][name] = {"checkpoint": path}
        for driver in ("teacher", "student"):
            error, standing = [], []
            with torch.inference_mode():
                obs = start_trial(env, seed=100)
                student.reset()
                teacher.reset()
                alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
                for _ in range(round(args.seconds / env.step_dt)):
                    label, guess = teacher(obs), student(obs)
                    gap = (label - guess).square().mean(dim=1)[alive]  # robots still on their feet
                    error.append(gap.mean().item() if len(gap) else None)
                    standing.append(alive.float().mean().item())
                    obs, _, terminated, _, _ = env.step(label if driver == "teacher" else guess)
                    teacher.reset(terminated)
                    student.reset(terminated)
                    alive &= ~terminated
            results["policies"][name][driver] = {"error": error, "standing": standing}
            times = sorted({s for s in (0.5, 1, 2, 4, args.seconds) if s <= args.seconds})
            marks = [round(s / env.step_dt) - 1 for s in times]
            print(
                f"{name:12s} {driver} drives | error at "
                + "/".join(f"{s:g}" for s in times)
                + " s "
                + " ".join("-" if error[i] is None else f"{error[i]:.3f}" for i in marks)
                + " | standing "
                + " ".join(f"{100 * standing[i]:.1f}%" for i in marks),
                flush=True,
            )
    if args.out:
        args.out.write_text(json.dumps({**results, "step_dt": env.step_dt}))
        print(f"wrote {args.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
