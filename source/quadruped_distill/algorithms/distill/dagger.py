"""DAgger distillation, written out: who drives, who labels, and what the loss sees.

The student never gets a reward. At every state the TEACHER is asked what it would do, and the
student is regressed onto that answer. What separates the variants is who DRIVES the robot, i.e.
whose states end up in the data:

    behaviour cloning   teacher drives: the student only sees states an expert reaches
    DAgger              student drives: it is labelled on the mistakes it actually makes
    RMA                 student drives too, but learns the teacher's hidden input, not its action
"""

from __future__ import annotations

import torch

from .student import Student


def teacher_share(iteration: int, warmup: int, mode: str) -> float:
    """Fraction of envs the teacher drives. BC: always all. DAgger and RMA: 1 -> 0 over ``warmup``."""
    if mode == "bc":
        return 1.0
    if mode in ("dagger", "rma"):
        return max(0.0, 1.0 - iteration / warmup) if warmup > 0 else 0.0
    raise ValueError(f"unknown mode {mode!r}")


class Window:
    """Fixed-length slice of experience for all envs: (T, N, ...)."""

    def __init__(
        self, steps: int, num_envs: int, obs_dim: int, act_dim: int, device: torch.device | str
    ):
        self.obs = torch.zeros(steps, num_envs, obs_dim, device=device)
        self.label = torch.zeros(steps, num_envs, act_dim, device=device)
        self.start = torch.zeros(steps, num_envs, dtype=torch.bool, device=device)


def update(
    student: Student,
    optimizer: torch.optim.Optimizer,
    window: Window,
    state: torch.Tensor,
    epochs: int = 2,
    minibatches: int = 4,
    max_grad_norm: float = 1.0,
) -> float:
    """Regress onto the teacher's labels with truncated backprop through the window.

    Minibatches split the ENVS, never time, so each sequence stays whole. ``state`` is the memory
    at the window's first step; gradients stop there (that is the truncation).
    """
    num_envs, total, count = window.obs.shape[1], 0.0, 0
    for _ in range(epochs):
        for ids in torch.randperm(num_envs, device=window.obs.device).chunk(minibatches):
            predictions, _ = student.unroll(
                window.obs[:, ids], window.start[:, ids], state[ids].detach()
            )
            loss = torch.nn.functional.mse_loss(predictions, window.label[:, ids])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
            optimizer.step()
            total, count = total + loss.item(), count + 1
    return total / count
