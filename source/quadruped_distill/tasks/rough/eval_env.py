"""The one environment every evaluation script uses, so that policies differ and nothing else does."""

from __future__ import annotations

import gymnasium as gym
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils import parse_env_cfg

TASK = "QuadrupedDistill-Rough-Go2-Distill-v0"


def make_eval_env(
    num_envs: int,
    physics: str,
    seed: int,
    flat: bool = False,
    device: str = "cuda",
    film: bool = False,
) -> ManagerBasedRLEnv:
    """``physics="nominal"``: friction 0.8/0.6, no pushes, sensor noise, or mass/gain changes.
    ``physics="randomized"``: everything as in training.

    ``device="cpu"`` is for smoke tests only. The simulator keeps robots from touching each other only
    on the GPU; on the CPU they bump into one another on flat ground and fall."""
    cfg = parse_env_cfg(TASK, device=device, num_envs=num_envs)
    cfg.seed = seed
    cfg.scene.terrain.terrain_generator.seed = seed
    if flat:
        cfg.scene.terrain.terrain_type, cfg.scene.terrain.terrain_generator = "plane", None
    cfg.episode_length_s = 1000.0  # the scripts decide when a trial ends
    command = cfg.commands.base_velocity
    command.resampling_time_range = (1000.0, 1000.0)
    command.rel_standing_envs = 0.0
    if physics == "nominal":
        cfg.observations.student.enable_corruption = False
        cfg.events.push_robot = cfg.events.add_base_mass = cfg.events.randomize_actuator_gains = (
            None
        )
        cfg.events.physics_material.params["static_friction_range"] = (0.8, 0.8)
        cfg.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.6)
    else:
        cfg.observations.policy.enable_corruption = True
    if film:  # a camera that follows the robot from behind and to the side
        cfg.viewer.origin_type, cfg.viewer.asset_name = "asset_root", "robot"
        cfg.viewer.eye, cfg.viewer.lookat = (-2.2, -2.2, 1.3), (0.0, 0.0, 0.0)
    return gym.make(TASK, cfg=cfg, render_mode="rgb_array" if film else None).unwrapped


def spread_over_terrain(
    env: ManagerBasedRLEnv, levels: torch.Tensor, columns: torch.Tensor
) -> None:
    """Pin each robot to a difficulty level (row) and terrain column. Takes effect at the next reset."""
    terrain = env.scene.terrain
    terrain.terrain_levels[:], terrain.terrain_types[:] = levels, columns
    terrain.env_origins[:] = terrain.terrain_origins[levels, columns]


def start_trial(
    env: ManagerBasedRLEnv, seed: int, speed: tuple[float, float] = (0.5, 1.0)
) -> dict[str, torch.Tensor]:
    """Reset everyone and tell each robot to walk straight ahead. Same seed, same trial."""
    torch.manual_seed(seed)
    env.reset()
    term = env.command_manager.get_term("base_velocity")
    term.vel_command_b[:, 0] = speed[0] + torch.rand(env.num_envs, device=env.device) * (
        speed[1] - speed[0]
    )
    term.vel_command_b[:, 1:] = 0.0
    term.heading_target[:] = env.scene["robot"].data.heading_w
    term.is_heading_env[:], term.is_standing_env[:] = True, False
    return env.observation_manager.compute()
