"""Evaluation logic shared by the scripts. Pure torch, no Isaac Sim, so CI can test it.

Two mistakes this module exists to prevent (both were made, then corrected, in Phase 2):

1. Reporting Isaac Lab's ``Metrics/base_velocity/error_vel_xy`` as a velocity error. It is a
   running SUM over the episode divided by ``max_resampling_time / step_dt``, so a 20 s episode
   with a 10 s resampling time logs twice the mean error. Use ``MaskedMean`` on the
   instantaneous error instead.
2. Judging a curriculum by its level without knowing what level is reachable. See
   ``curriculum_ceiling``.
"""

from __future__ import annotations

import math

import torch


class MaskedMean:
    """Per-env mean over only the steps where ``mask`` is true."""

    def __init__(self, num_envs: int, device: str | torch.device = "cpu"):
        self.total = torch.zeros(num_envs, device=device)
        self.count = torch.zeros(num_envs, device=device)

    def update(self, value: torch.Tensor, mask: torch.Tensor) -> None:
        self.total += torch.where(mask, value, torch.zeros_like(value))
        self.count += mask.float()

    @property
    def mean(self) -> torch.Tensor:
        """NaN for envs that never had a valid step."""
        return torch.where(self.count > 0, self.total / self.count.clamp(min=1), torch.nan)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. Unlike mean +- std it stays inside [0, 1]."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def ridge_probe(
    x: torch.Tensor, y: torch.Tensor, test: torch.Tensor, penalties=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)
) -> torch.Tensor:
    """How well a linear readout of ``x`` (n, features) predicts ``y`` (n, targets): R2 per target.

    Fitted on rows where ``test`` is false and scored on rows where it is true. 1 = perfect, 0 = no
    better than the average, negative = worse. The penalty is chosen on a fifth of the fitting rows,
    so the test rows play no part in it.
    """
    x, y = x.double(), y.double()
    fit = ~test
    mean, std = x[fit].mean(0), x[fit].std(0).clamp(min=1e-6)
    x = torch.cat([(x - mean) / std, torch.ones_like(x[:, :1])], dim=1)

    def solve(rows: torch.Tensor, penalty: float) -> torch.Tensor:
        a = x[rows]
        eye = torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
        eye[-1, -1] = 0.0  # never shrink the intercept
        return torch.linalg.solve(a.T @ a + penalty * len(a) * eye, a.T @ y[rows])

    def r2(rows: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        residual = (y[rows] - x[rows] @ weights).square().sum(0)
        spread = (y[rows] - y[rows].mean(0)).square().sum(0)
        return 1 - residual / spread.clamp(min=1e-12)

    rows = fit.nonzero().squeeze(1)
    cut = len(rows) - len(rows) // 5  # rows come in time order, so this holds out the latest ones
    best = max(penalties, key=lambda p: r2(rows[cut:], solve(rows[:cut], p)).mean().item())
    return r2(test.nonzero().squeeze(1), solve(rows, best)).float()


def curriculum_ceiling(
    vel_y_max: float,
    resample_s: tuple[float, float],
    heading_command: bool,
    standing_fraction: float,
    episode_s: float = 20.0,
    tile_size: float = 8.0,
    num_levels: int = 10,
    num_envs: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Mean terrain level a PERFECT velocity tracker settles at under a given command config.

    Applies the same promote/demote rule as ``mdp.terrain_levels`` to a point that follows its
    command exactly and never falls. A trained policy cannot be expected to exceed this, so a
    low value means the command config, not the policy, is holding the curriculum back.
    """
    gen = torch.Generator().manual_seed(seed)
    dt = 0.02

    def uniform(n: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.rand(n, generator=gen) * 2 - 1) * scale

    pos, vel = torch.zeros(num_envs, 2), torch.zeros(num_envs, 2)
    yaw, target = uniform(num_envs, math.pi), torch.zeros(num_envs)
    yaw_rate, time_left = torch.zeros(num_envs), torch.zeros(num_envs)
    standing = torch.zeros(num_envs, dtype=torch.bool)
    for _ in range(round(episode_s / dt)):
        new = time_left <= 0
        k = int(new.sum())
        if k:
            vel[new, 0], vel[new, 1] = uniform(k), uniform(k, vel_y_max)
            yaw_rate[new], target[new] = uniform(k), uniform(k, math.pi)
            standing[new] = torch.rand(k, generator=gen) < standing_fraction
            time_left[new] = resample_s[0] + torch.rand(k, generator=gen) * (
                resample_s[1] - resample_s[0]
            )
        if heading_command:
            error = torch.atan2(torch.sin(target - yaw), torch.cos(target - yaw))
            yaw_rate = (0.5 * error).clamp(-1, 1)
        vel[standing] = 0.0
        yaw_rate = torch.where(standing, torch.zeros_like(yaw_rate), yaw_rate)
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        pos += dt * torch.stack(
            [cos * vel[:, 0] - sin * vel[:, 1], sin * vel[:, 0] + cos * vel[:, 1]], dim=1
        )
        yaw = yaw + dt * yaw_rate
        time_left -= dt

    distance = pos.norm(dim=1)
    up = distance > tile_size / 2
    down = (distance < vel.norm(dim=1) * episode_s * 0.5) & ~up
    p_up, p_down = up.float().mean().item(), down.float().mean().item()

    level = torch.randint(0, 6, (num_envs,), generator=gen).float()
    for _ in range(400):
        r = torch.rand(num_envs, generator=gen)
        level += (r < p_up).float() - ((r >= p_up) & (r < p_up + p_down)).float()
        recycled = torch.randint(0, num_levels, (num_envs,), generator=gen).float()
        level = torch.where(level >= num_levels, recycled, level.clamp(min=0))
    return {"promote": p_up, "demote": p_down, "mean_level": level.mean().item()}
