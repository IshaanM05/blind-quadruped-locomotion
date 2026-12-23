"""Student networks and a loader that can run any policy in this project.

Parameter names follow rsl_rl (``actor.N``, ``memory_a.rnn``), so one loader handles the PPO
teacher, Isaac Lab's stock policy, blind RL baselines and the distilled students alike.
"""

from __future__ import annotations

import torch
import torch.nn as nn

STUDENT_OBS_DIM = 45  # teacher's 235 minus the height scan (187) and base linear velocity (3)

# Policies see their own last action. Without a limit that loop can run away: teacher v3's first
# continuation went from normal actions to infinity within 15 iterations. Walking policies exceed 10
# in about 1 action in 10,000.
ACTION_LIMIT = 10.0


class _Memory(nn.Module):
    def __init__(self, obs_dim: int, hidden: int):
        super().__init__()
        self.rnn = nn.GRU(obs_dim, hidden)


class Student(nn.Module):
    """GRU(256) -> MLP[256, 128] -> 12 actions, or the same MLP without memory (``hidden=0``)."""

    def __init__(
        self, obs_dim: int, act_dim: int, hidden: int = 256, mlp: tuple[int, ...] = (256, 128)
    ):
        super().__init__()
        self.obs_dim, self.hidden = obs_dim, hidden
        self.memory_a = _Memory(obs_dim, hidden) if hidden else None
        sizes, layers = [hidden or obs_dim, *mlp], []
        for a, b in zip(sizes[:-1], sizes[1:], strict=True):
            layers += [nn.Linear(a, b), nn.ELU()]
        self.actor = nn.Sequential(*layers, nn.Linear(sizes[-1], act_dim))

    def initial_state(self, num_envs: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(num_envs, self.hidden, device=device)

    def step(self, obs: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.memory_a is None:
            return self.actor(obs), state
        out, new_state = self.memory_a.rnn(obs.unsqueeze(0), state.unsqueeze(0))
        return self.actor(out.squeeze(0)), new_state.squeeze(0)

    def unroll(
        self, obs: torch.Tensor, starts: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Actions for a window ``obs`` (T, N, obs_dim), with gradients through all T steps.

        ``starts[t]`` marks envs whose episode BEGINS at step t; their memory is wiped before that
        step. Without the wipe the student would carry the terrain it remembers from a robot that
        fell into the next robot's episode.
        """
        if self.memory_a is None:
            return self.actor(obs), state
        actions = []
        for t in range(obs.shape[0]):
            action, state = self.step(obs[t], state * (~starts[t]).unsqueeze(-1))
            actions.append(action)
        return torch.stack(actions), state


class Policy:
    """A loaded policy: call it with the env's observation dict, tell it about resets."""

    def __init__(self, net: Student, device: torch.device | str):
        self.net = net.to(device).eval()
        self.group = "student" if net.obs_dim == STUDENT_OBS_DIM else "policy"
        self.device, self.state = device, None

    def reset(self, done: torch.Tensor | None = None) -> None:
        if done is None:
            self.state = None
        elif self.state is not None:
            self.state = self.state * (~done).unsqueeze(-1)

    def __call__(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = obs[self.group]
        if self.state is None:
            self.state = self.net.initial_state(x.shape[0], self.device)
        action, self.state = self.net.step(x, self.state)
        return action.clamp(-ACTION_LIMIT, ACTION_LIMIT)


def load_policy(checkpoint: str, device: torch.device | str = "cpu") -> Policy:
    """Rebuild any of the project's actors from its weights; the critic is ignored."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    state = {k: v for k, v in state.items() if k.startswith(("actor.", "memory_a."))}
    idx = sorted(
        int(k.split(".")[1]) for k in state if k.startswith("actor.") and k.endswith(".weight")
    )
    if not idx:
        raise ValueError(f"no 'actor.N.weight' entries in {checkpoint}")
    widths = [state[f"actor.{i}.weight"].shape[0] for i in idx]
    rnn = state.get("memory_a.rnn.weight_ih_l0")
    obs_dim = rnn.shape[1] if rnn is not None else state[f"actor.{idx[0]}.weight"].shape[1]
    hidden = state["memory_a.rnn.weight_hh_l0"].shape[1] if rnn is not None else 0
    if rnn is not None and rnn.shape[0] != 3 * hidden:  # a GRU stacks 3 gates, an LSTM 4
        raise ValueError("only GRU memories are supported")
    net = Student(obs_dim, widths[-1], hidden, tuple(widths[:-1]))
    net.load_state_dict(state)
    return Policy(net, device)
