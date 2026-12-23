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


def ridge_predict(
    x: torch.Tensor,
    y: torch.Tensor,
    fold: torch.Tensor,
    penalties: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> torch.Tensor:
    """Predict ``y`` (n, targets) from ``x`` (n, features) with a linear readout, by cross-validation.

    Every row is predicted by a readout fitted without that row's ``fold`` (0 .. k-1, k >= 3). The
    penalty is chosen per target on the next fold, so the predicted fold plays no part in it. Rows
    that are not independent, such as robots on the same patch of ground, must share a fold.
    """
    x, y = x.double(), y.double()
    ones = torch.ones_like(x[:, :1])
    out, folds = torch.empty_like(y), int(fold.max()) + 1

    def fit(rows: torch.Tensor, penalty: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Standardised design matrix for all rows, and weights fitted on ``rows``."""
        mean, std = x[rows].mean(0), x[rows].std(0).clamp(min=1e-6)
        design = torch.cat([(x - mean) / std, ones], dim=1)
        a = design[rows]
        eye = torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
        eye[-1, -1] = 0.0  # never shrink the intercept
        return design, torch.linalg.solve(a.T @ a + penalty * len(a) * eye, a.T @ y[rows])

    for k in range(folds):
        test, choose = fold == k, fold == (k + 1) % folds
        errors = []
        for penalty in penalties:
            design, weights = fit(~test & ~choose, penalty)
            errors.append((y[choose] - design[choose] @ weights).square().sum(0))
        best = torch.stack(errors).argmin(0)
        for i, penalty in enumerate(penalties):
            targets = best == i
            if targets.any():
                design, weights = fit(~test, penalty)
                out[:, targets] = torch.where(
                    test[:, None], design @ weights[:, targets], out[:, targets]
                )
    return out


def mlp_predict(
    x: torch.Tensor,
    y: torch.Tensor,
    fold: torch.Tensor,
    hidden: int = 256,
    max_epochs: int = 60,
    patience: int = 6,
    seed: int = 0,
) -> torch.Tensor:
    """Like ``ridge_predict``, with a two-layer network as the readout.

    A linear readout misses what is stored in a tangled form. This one can untangle it, but may also do
    work of its own, so it only means something next to the same network on the controls. The next fold
    decides when to stop training. Targets are standardised so that each counts equally.
    """
    x, y = x.float(), y.double()
    out, folds = torch.empty_like(y), int(fold.max()) + 1
    for k in range(folds):
        test, choose = fold == k, fold == (k + 1) % folds
        fit = (~test & ~choose).nonzero().squeeze(1)
        mean, std = x[fit].mean(0), x[fit].std(0).clamp(min=1e-3)
        y_mean, y_std = y[fit].mean(0), y[fit].std(0).clamp(min=1e-9)
        inputs, targets = ((x - mean) / std).clamp(-10, 10), ((y - y_mean) / y_std).float()
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], hidden),
            torch.nn.ELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ELU(),
            torch.nn.Linear(hidden, y.shape[1]),
        ).to(x.device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        best, best_error, waited = None, float("inf"), 0
        for _ in range(max_epochs):
            net.train()
            for rows in fit[torch.randperm(len(fit), device=x.device)].split(256):
                loss = (net(inputs[rows]) - targets[rows]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            net.eval()
            with torch.no_grad():
                error = (net(inputs[choose]) - targets[choose]).square().mean().item()
                if error < best_error:
                    best, best_error, waited = net(inputs[test]), error, 0
                else:
                    waited += 1
            if waited >= patience:
                break
        out[test] = best.double() * y_std + y_mean
    return out


def r_squared(y: torch.Tensor, predicted: torch.Tensor, pooled: bool = False) -> torch.Tensor:
    """Share of each target's variance explained: 1 = perfect, 0 = no better than the average.

    ``pooled`` gives one number for all targets together, so targets that vary more count for more.
    """
    y = y.double()
    error = (y - predicted).square().sum(0)
    spread = (y - y.mean(0)).square().sum(0)
    if pooled:
        error, spread = error.sum(), spread.sum()
    return 1 - error / spread.clamp(min=1e-12)


def bootstrap_r2(
    y: torch.Tensor,
    predicted: dict[str, torch.Tensor],
    cluster: torch.Tensor,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """R2 pooled over all targets, recomputed on ``draws`` random resamples of whole clusters.

    Robots on the same patch of ground are not independent, so patches are resampled, not rows. Every
    readout gets the same resamples: subtract two entries for the uncertainty of their difference.
    """
    y = y.double()
    n = int(cluster.max()) + 1

    def per_cluster(squares: torch.Tensor) -> torch.Tensor:
        return torch.zeros(n, dtype=y.dtype, device=y.device).index_add_(0, cluster, squares.sum(1))

    generator = torch.Generator().manual_seed(seed)
    picks = torch.randint(n, (draws, n), generator=generator).to(y.device)
    spread = per_cluster((y - y.mean(0)).square())[picks].sum(1)
    return {
        k: 1 - per_cluster((y - p).square())[picks].sum(1) / spread for k, p in predicted.items()
    }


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
