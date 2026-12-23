"""What does a blind student's memory know about the things it cannot sense?

Runs each student over the test terrain and records its memory state next to the simulator's truth.
A linear readout is then fitted from memory to truth, and scored on terrain columns it never saw.

Two controls run on the same steps, because a good score means nothing without them:
  - "reading":   the readout gets only the current sensor values, so no memory at all;
  - "untrained": the same kind and size of memory with random weights. Random memories already hold some
                 history, so only what the student adds beyond this was learned.

Targets: the ground's shape at each of the 187 height-scan points (relative to their mean), trunk
height, vertical speed, how far the speed is off the command, and friction.

    python -u scripts/probe_memory.py --policy dagger=/path/student_1000.pt --out results/probe.json
"""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
parser.add_argument("--physics", choices=["nominal", "randomized"], default="randomized")
parser.add_argument("--num-envs", type=int, default=2000, help="multiple of 200")
parser.add_argument("--terrain-seed", type=int, default=2026)
parser.add_argument("--sim-device", default="cuda", help="cpu is only for smoke tests")
parser.add_argument("--out", type=Path)
args = parser.parse_args()
if args.num_envs % 200:
    parser.error("--num-envs must be a multiple of 200 (10 levels x 20 columns)")
simulation_app = AppLauncher(headless=True, device=args.sim_device).app

import quadruped_distill.tasks  # noqa: E402,F401  (registers the gym IDs)
import torch  # noqa: E402
from quadruped_distill.algorithms.distill import Policy, Student, load_policy  # noqa: E402
from quadruped_distill.evaluation import ridge_probe  # noqa: E402
from quadruped_distill.tasks.rough.eval_env import (  # noqa: E402
    make_eval_env,
    spread_over_terrain,
    start_trial,
)

GOAL_M, LIMIT_S, FIRST_S, EVERY_S = 3.5, 12.0, 1.0, 0.5
SCALARS = ("trunk_height", "speed_up", "speed_error_x", "speed_error_y", "friction")
SCAN = slice(48, 235)  # position of the height scan in the noise-free critic observation


def truth(obs: dict[str, torch.Tensor]) -> torch.Tensor:
    """(n, 5 scalars + 187 ground heights) from the critic's observation."""
    c = obs["critic"]
    scan = c[:, SCAN]
    trunk = scan.mean(dim=1, keepdim=True)
    velocity, command = c[:, :3], c[:, 9:12]
    return torch.cat(
        [trunk, velocity[:, 2:3], velocity[:, :2] - command[:, :2], c[:, 235:236], trunk - scan],
        dim=1,
    )


def record(env, policy, untrained, seed: int) -> dict[str, torch.Tensor]:
    obs = start_trial(env, seed)
    policy.reset()
    untrained.reset()
    robot, origin = env.scene["robot"], env.scene.env_origins[:, :2].clone()
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    first, every = round(FIRST_S / env.step_dt), round(EVERY_S / env.step_dt)
    rows = {"memory": [], "untrained": [], "reading": [], "truth": [], "env": []}
    for step in range(round(LIMIT_S / env.step_dt)):
        action = policy(obs)
        untrained(obs)
        if step >= first and step % every == 0:
            ids = active.nonzero().squeeze(1)
            rows["memory"].append(policy.state[ids])
            rows["untrained"].append(untrained.state[ids])
            rows["reading"].append(obs["student"][ids])
            rows["truth"].append(truth(obs)[ids])
            rows["env"].append(ids)
        obs, _, terminated, _, _ = env.step(action)
        policy.reset(terminated)
        untrained.reset(terminated)
        distance = (robot.data.root_pos_w[:, :2] - origin).norm(dim=1)
        active &= ~terminated & (distance < GOAL_M)
        if not active.any():
            break
    return {k: torch.cat(v) for k, v in rows.items()}


def main() -> None:
    env = make_eval_env(args.num_envs, args.physics, args.terrain_seed, device=args.sim_device)
    ids = torch.arange(env.num_envs, device=env.device)
    column = (ids // 10) % 20
    spread_over_terrain(env, ids % 10, column)
    held_out = column % 4 == 3  # one of the four columns of every terrain type
    rays = env.scene["height_scanner"].ray_starts[0, :, :2]
    results = {
        "protocol": {k: str(v) for k, v in vars(args).items()},
        "scan_xy": [[round(v, 3) for v in p] for p in rays.tolist()],
        "policies": {},
    }
    for spec in args.policy:
        name, path = spec.split("=", 1)
        policy = load_policy(path, env.device)
        if policy.net.memory_a is None:
            raise ValueError(f"{name} has no memory to probe")
        torch.manual_seed(0)
        untrained = Policy(
            Student(policy.net.obs_dim, 12, policy.net.hidden, kind=policy.net.kind), env.device
        )
        with torch.inference_mode():
            data = record(env, policy, untrained, seed=100)
            test = held_out[data["env"]]
            scores = {
                k: ridge_probe(data[k], data["truth"], test)
                for k in ("memory", "untrained", "reading")
            }
        spread = data["truth"][test].std(0)
        results["policies"][name] = {
            "checkpoint": path,
            "n_fit": int((~test).sum()),
            "n_test": int(test.sum()),
            "std": dict(zip(SCALARS, spread[:5].tolist(), strict=True)),
            "scalars": {
                k: dict(zip(SCALARS, r[:5].tolist(), strict=True)) for k, r in scores.items()
            },
            "ground": {k: r[5:].tolist() for k, r in scores.items()},
        }
        behind, ahead = rays[:, 0] < -0.25, rays[:, 0] > 0.25
        print(f"\n===== {name} | R2 on unseen terrain columns, n={int(test.sum())}")
        print(
            f"{'':12s}" + "".join(f"{s:>15s}" for s in (*SCALARS, "ground behind", "ground ahead"))
        )
        for k, r in scores.items():
            values = [*r[:5].tolist(), r[5:][behind].mean().item(), r[5:][ahead].mean().item()]
            print(f"{k:12s}" + "".join(f"{v:15.3f}" for v in values))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
        print(f"\nwrote {args.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
