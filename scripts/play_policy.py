"""Headless velocity-tracking check on a task's own command distribution.

Runs every env for one full episode and reports the mean INSTANTANEOUS error |command - velocity|
up to the first fall, plus the fall rate. For per-terrain success rates use `eval_terrain.py`.

An earlier version averaged Isaac Lab's `error_vel_xy` metric over steps. That metric is a running
sum within the episode, so those numbers were not mean errors (see `quadruped_distill.evaluation`).

Run with `python -u`: `simulation_app.close()` ends the process without flushing stdout.
    python -u scripts/play_policy.py --task QuadrupedDistill-Flat-Go2-StageC-v0 --checkpoint model_499.pt
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num-envs", type=int, default=256, help="= number of episodes")
parser.add_argument("--headless", action="store_true", default=True)
args_cli, _ = parser.parse_known_args()

app_launcher = AppLauncher(headless=args_cli.headless)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import quadruped_distill.tasks  # noqa: E402,F401  (registers QuadrupedDistill-* gym IDs)
import torch  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from quadruped_distill.algorithms.distill import load_policy  # noqa: E402
from quadruped_distill.evaluation import MaskedMean  # noqa: E402


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device="cuda", num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    policy = load_policy(retrieve_file_path(args_cli.checkpoint), env.device)
    robot, term = env.scene["robot"], env.command_manager.get_term("base_velocity")

    with torch.inference_mode():
        obs = env.reset()[0]
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        err_xy, err_yaw = MaskedMean(env.num_envs, env.device), MaskedMean(env.num_envs, env.device)
        for _ in range(int(env.max_episode_length) - 1):
            command = term.vel_command_b.clone()
            obs, _, terminated, _, _ = env.step(policy(obs))
            policy.reset(terminated)
            alive &= ~terminated
            err_xy.update((command[:, :2] - robot.data.root_lin_vel_b[:, :2]).norm(dim=1), alive)
            err_yaw.update((command[:, 2] - robot.data.root_ang_vel_b[:, 2]).abs(), alive)

    print(f"\n{args_cli.task} | {args_cli.checkpoint} | {env.num_envs} episodes")
    print(f"fell: {(~alive).float().mean():.1%}")
    print(f"mean |error| xy : {err_xy.mean.nanmean():.4f} m/s")
    print(f"mean |error| yaw: {err_yaw.mean.nanmean():.4f} rad/s")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
