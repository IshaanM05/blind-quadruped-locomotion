"""Film each policy on each terrain type at one difficulty level. Same tile, heading and speed for all.

The clip shows whatever happens, including falls: robots are not picked for looking good. The first
robot assigned to each terrain type is the one filmed.

    python -u scripts/record_terrain.py --policy teacher=/path/a.pt --policy stock=/path/b.pt --level 8 --out videos/phase2
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
parser.add_argument(
    "--level", type=int, default=8, help="0-9; stairs are 5 + 1.5*(level+U) cm, so 8 is 17-18.5 cm"
)
parser.add_argument("--seconds", type=float, default=8.0)
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
simulation_app = AppLauncher(headless=True, enable_cameras=True).app

import imageio.v2 as imageio  # noqa: E402
import quadruped_distill.tasks  # noqa: E402,F401  (registers the gym IDs)
import torch  # noqa: E402
from quadruped_distill.algorithms.distill import load_policy  # noqa: E402
from quadruped_distill.tasks.rough.eval_env import (  # noqa: E402
    make_eval_env,
    spread_over_terrain,
    start_trial,
)


def main() -> None:
    names = ["pyramid_stairs", "pyramid_stairs_inv", "random_rough", "slope", "discrete_obstacles"]
    env = make_eval_env(len(names), "nominal", args.seed, film=True)
    gen = env.cfg.scene.terrain.terrain_generator
    if list(gen.sub_terrains) != names:
        raise RuntimeError(f"terrain types changed: {list(gen.sub_terrains)}")
    kinds = torch.arange(len(names), device=env.device)
    spread_over_terrain(
        env, torch.full_like(kinds, args.level), kinds * (gen.num_cols // len(names))
    )
    args.out.mkdir(parents=True, exist_ok=True)
    fps = round(1 / env.step_dt / 2)  # every second step
    for spec in args.policy:
        policy_name, path = spec.split("=", 1)
        policy = load_policy(path, env.device)
        for i, terrain in enumerate(names):  # one pass per terrain, because there is one camera
            env.viewport_camera_controller.set_view_env_index(i)
            with torch.inference_mode():
                obs = start_trial(env, args.seed)
                policy.reset()
                for _ in range(10):  # let the camera settle on the new robot
                    env.sim.render()
                target = args.out / f"{policy_name}_{terrain}_L{args.level}.mp4"
                with imageio.get_writer(target, fps=fps, codec="libx264", quality=7) as video:
                    for step in range(round(args.seconds / env.step_dt)):
                        obs, _, terminated, _, _ = env.step(policy(obs))
                        policy.reset(terminated)
                        if step % 2 == 0:
                            video.append_data(env.render())
            print(f"wrote {target}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
