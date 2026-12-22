"""Push robustness: how hard a sideways shove can each policy take and stay on its feet?

Flat ground, nominal physics, walking straight at 0.5-1.0 m/s. After 2 s every robot's velocity is
changed instantly by a fixed amount in a random horizontal direction; it survives if its trunk does
not touch the ground in the next 3 s. All magnitudes run side by side, including 0 as a control.
Training pushes are up to 1 m/s per axis (1.41 m/s along the diagonal).

    python -u scripts/eval_push.py --policy teacher=/path/a.pt --policy stock=/path/b.pt --out results/push.json
"""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
parser.add_argument("--num-envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--sim-device", default="cuda", help="cpu is only for smoke tests")
parser.add_argument("--out", type=Path)
args = parser.parse_args()
simulation_app = AppLauncher(headless=True, device=args.sim_device).app

import quadruped_distill.tasks  # noqa: E402,F401  (registers the gym IDs)
import torch  # noqa: E402
from quadruped_distill.algorithms.distill import load_policy  # noqa: E402
from quadruped_distill.evaluation import wilson_interval  # noqa: E402
from quadruped_distill.tasks.rough.eval_env import make_eval_env, start_trial  # noqa: E402

MAGNITUDES = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
SETTLE_S, WATCH_S = 2.0, 3.0


def run(env, policy) -> list[dict]:
    obs = start_trial(env, args.seed)
    policy.reset()
    robot, n, device = env.scene["robot"], env.num_envs, env.device
    group = torch.arange(n, device=device) % len(MAGNITUDES)
    speed = torch.tensor(MAGNITUDES, device=device)[group]
    angle = torch.rand(n, device=device) * 2 * torch.pi
    fell_early, fell = (
        torch.zeros(n, dtype=torch.bool, device=device),
        torch.zeros(n, dtype=torch.bool, device=device),
    )
    settle = round(SETTLE_S / env.step_dt)
    for step in range(settle + round(WATCH_S / env.step_dt)):
        if step == settle:
            velocity = robot.data.root_vel_w.clone()
            velocity[:, 0] += speed * torch.cos(angle)
            velocity[:, 1] += speed * torch.sin(angle)
            robot.write_root_velocity_to_sim(velocity)
        obs, _, terminated, _, _ = env.step(policy(obs))
        policy.reset(terminated)
        if step < settle:
            fell_early |= terminated
        else:
            fell |= terminated
    rows = []
    for i, magnitude in enumerate(MAGNITUDES):
        valid = (group == i) & ~fell_early
        count, stood = int(valid.sum()), int((valid & ~fell).sum())
        rows.append(
            {
                "push": magnitude,
                "n": count,
                "survival": stood / count if count else float("nan"),
                "ci95": wilson_interval(stood, count),
                "fell_before_push": int(((group == i) & fell_early).sum()),
            }
        )
    return rows


def main() -> None:
    env = make_eval_env(args.num_envs, "nominal", args.seed, flat=True, device=args.sim_device)
    results = {
        "protocol": {"settle_s": SETTLE_S, "watch_s": WATCH_S, "seed": args.seed},
        "policies": {},
    }
    print("push (m/s)      " + "".join(f"{m:7.1f}" for m in MAGNITUDES))
    for spec in args.policy:
        name, path = spec.split("=", 1)
        with torch.inference_mode():
            rows = run(env, load_policy(path, env.device))
        results["policies"][name] = {"checkpoint": path, "rows": rows}
        print(
            f"{name:16s}"
            + "".join(f"{r['survival']:7.1%}" for r in rows)
            + f"   n={rows[0]['n']}/push, fell before push: {sum(r['fell_before_push'] for r in rows)}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
        print(f"wrote {args.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
