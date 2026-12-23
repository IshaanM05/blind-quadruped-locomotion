"""What does a blind student's memory know about the things it cannot sense?

Runs each student over the test terrain and records its memory state next to the simulator's truth.
A linear readout is then fitted from memory to truth and scored on terrain columns it never saw (each
of the four columns per terrain type takes a turn as the unseen one).

Three controls run on the same steps, because a good score means nothing without them:
  - "reading":   the readout gets only the current sensor values, so no memory at all;
  - "recent":    it gets every reading of the last 0.5 s, about as far back as training gradients reach;
  - "untrained": the same kind and size of memory with random weights. Random memories already hold some
                 history, so only what the student adds beyond this was learned.

The ground around the robot (187 height-scan points) is split into its overall tilt, which the robot's
own tilt gives away, and what is left after removing that plane: steps, bumps and edges. Only the
second part ("steps") tests for a map. Behind the robot against ahead of it only means something on
irregular ground: stairs repeat, so knowing the last step gives away the next. Other targets: trunk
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
from quadruped_distill.evaluation import (  # noqa: E402
    bootstrap_r2,
    r_squared,
    ridge_predict,
)
from quadruped_distill.tasks.rough.eval_env import (  # noqa: E402
    make_eval_env,
    spread_over_terrain,
    start_trial,
)

GOAL_M, LIMIT_S, FIRST_S, EVERY_S, RECENT_S = 3.5, 12.0, 1.0, 0.5, 0.5
SCALARS = (
    "trunk_height",
    "speed_up",
    "speed_error_x",
    "speed_error_y",
    "friction",
    "ground_tilt_x",
    "ground_tilt_y",
)
SCAN = slice(48, 235)  # position of the height scan in the noise-free critic observation
READOUTS = ("memory", "recent", "untrained", "reading")
ROWS = Path("logs/probe_rows")


def truth(obs: dict[str, torch.Tensor], rays: torch.Tensor) -> torch.Tensor:
    """(n, 7 scalars + 187 ground heights with the best-fitting plane removed), from the critic."""
    c = obs["critic"]
    trunk = c[:, SCAN].mean(dim=1, keepdim=True)
    ground = trunk - c[:, SCAN]
    plane = torch.linalg.lstsq(rays, ground.T).solution  # rays are centred, so no offset is needed
    velocity, command = c[:, :3], c[:, 9:12]
    return torch.cat(
        [
            trunk,
            velocity[:, 2:3],
            velocity[:, :2] - command[:, :2],
            c[:, 235:236],
            plane.T,
            ground - (rays @ plane).T,
        ],
        dim=1,
    )


def record(env, policy, untrained, rays: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
    obs = start_trial(env, seed)
    policy.reset()
    untrained.reset()
    robot, origin = env.scene["robot"], env.scene.env_origins[:, :2].clone()
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    first, every = round(FIRST_S / env.step_dt), round(EVERY_S / env.step_dt)
    recent = torch.zeros(
        env.num_envs, round(RECENT_S / env.step_dt), obs["student"].shape[1], device=env.device
    )
    rows = {k: [] for k in (*READOUTS, "truth", "env")}
    for step in range(round(LIMIT_S / env.step_dt)):
        action = policy(obs)
        untrained(obs)
        recent = torch.cat([recent[:, 1:], obs["student"][:, None]], dim=1)
        if step >= first and step % every == 0:
            ids = active.nonzero().squeeze(1)
            rows["memory"].append(policy.state[ids])
            rows["recent"].append(recent[ids].flatten(1))
            rows["untrained"].append(untrained.state[ids])
            rows["reading"].append(obs["student"][ids])
            rows["truth"].append(truth(obs, rays)[ids])
            rows["env"].append(ids)
        obs, _, terminated, _, _ = env.step(action)
        policy.reset(terminated)
        untrained.reset(terminated)
        distance = (robot.data.root_pos_w[:, :2] - origin).norm(dim=1)
        active &= ~terminated & (distance < GOAL_M)
        if not active.any():
            break
    return {k: torch.cat(v) for k, v in rows.items()}


def summarise(y: torch.Tensor, predicted: dict, tile: torch.Tensor, regions: dict) -> dict:
    """R2 of the ground's steps, pooled over each region, with 95% intervals over terrain tiles."""
    out = {}
    for region, points in regions.items():
        draws = bootstrap_r2(y[:, points], {k: p[:, points] for k, p in predicted.items()}, tile)
        entry = {}
        for k, p in predicted.items():
            entry[k] = {
                "r2": r_squared(y[:, points], p[:, points], pooled=True).item(),
                "ci95": draws[k].quantile(torch.tensor([0.025, 0.975]).to(draws[k])).tolist(),
            }
            if k != "memory":
                gain = draws["memory"] - draws[k]
                entry[k]["memory_gain"] = entry["memory"]["r2"] - entry[k]["r2"]
                entry[k]["memory_gain_ci95"] = gain.quantile(
                    torch.tensor([0.025, 0.975]).to(gain)
                ).tolist()
        out[region] = entry
    return out


def main() -> None:
    env = make_eval_env(args.num_envs, args.physics, args.terrain_seed, device=args.sim_device)
    ids = torch.arange(env.num_envs, device=env.device)
    column = (ids // 10) % 20
    spread_over_terrain(env, ids % 10, column)
    kinds = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    rays = env.scene["height_scanner"].ray_starts[0, :, :2]
    rays = rays - rays.mean(0)
    regions = {
        "behind": rays[:, 0] < -0.25,
        "under": rays[:, 0].abs() <= 0.25,
        "ahead": rays[:, 0] > 0.25,
    }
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
            data = record(env, policy, untrained, rays, seed=100)
            y, row_column = data["truth"].double(), column[data["env"]]
            tile = data["env"] % 200  # level and column together
            ROWS.mkdir(parents=True, exist_ok=True)  # for probe_nonlinear.py; too large for git
            saved = {k: data[k].half().cpu() for k in READOUTS}
            saved |= {"truth": data["truth"].cpu(), "column": row_column.cpu(), "tile": tile.cpu()}
            torch.save(saved | {"kinds": kinds, "rays": rays.cpu()}, ROWS / f"{name}.pt")
            n = len(SCALARS)
            groups = {"all": torch.ones_like(tile, dtype=torch.bool)}
            groups |= {kind: row_column // 4 == i for i, kind in enumerate(kinds)}
            result = {"checkpoint": path, "n": len(y), "scalars": {}, "map": {}, "steps": {}}
            for group, rows in groups.items():  # each terrain type gets its own readout
                target, fold = y[rows], row_column[rows] % 4
                predicted = {k: ridge_predict(data[k][rows], target, fold) for k in READOUTS}
                scores = {k: r_squared(target, p) for k, p in predicted.items()}
                if group == "all":
                    result["scalars"] = {
                        k: dict(zip(SCALARS, v[:n].tolist(), strict=True))
                        for k, v in scores.items()
                    }
                result["map"][group] = {
                    k: [round(v, 4) for v in r2[n:].tolist()] for k, r2 in scores.items()
                }
                result["map"][group]["std"] = [round(v, 4) for v in target[:, n:].std(0).tolist()]
                parts = {k: p[:, n:] for k, p in predicted.items()}
                result["steps"][group] = {
                    "n": int(rows.sum()),
                    **summarise(target[:, n:], parts, tile[rows], regions),
                }
        results["policies"][name] = result
        print(f"\n===== {name} | R2 on unseen terrain columns, n={len(y)}")
        print(f"{'':12s}" + "".join(f"{s:>15s}" for s in SCALARS))
        for k in READOUTS:
            print(f"{k:12s}" + "".join(f"{v:15.3f}" for v in result["scalars"][k].values()))
        print(
            "steps in the ground: R2 of the memory, and its gain over each control [95% interval]"
        )
        for group, parts in result["steps"].items():
            for region in regions:
                p, line = parts[region], f"{group:20s}{region:7s}"
                line += f" memory {p['memory']['r2']:6.3f}"
                for k in READOUTS[1:]:
                    lo, hi = p[k]["memory_gain_ci95"]
                    line += f" | {k} {p[k]['memory_gain']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                print(line)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
        print(f"\nwrote {args.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
