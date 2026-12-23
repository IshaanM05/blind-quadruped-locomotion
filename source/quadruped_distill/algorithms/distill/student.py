"""Student networks and a loader that can run any policy in this project.

Parameter names follow rsl_rl (``actor.N``, ``memory_a.rnn``), so one loader handles the PPO
teacher, Isaac Lab's stock policy, blind RL baselines and the distilled students alike.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

STUDENT_OBS_DIM = 45  # teacher's 235 minus the height scan (187) and base linear velocity (3)

# Policies see their own last action. Without a limit that loop can run away: teacher v3's first
# continuation went from normal actions to infinity within 15 iterations. Walking policies exceed 10
# in about 1 action in 10,000.
ACTION_LIMIT = 10.0


class LinearMemory(nn.Module):
    """A state-space memory: ``hidden / 2`` decaying oscillators driven by the observation.

        z[t] = lam * z[t-1] + B x[t]        (z, lam complex, |lam| < 1)

    This is the linear recurrent unit of Orvieto et al. (2023), one layer. Unlike a GRU it has no gates:
    each oscillator forgets at a fixed rate that training can tune. The rates start spread between
    ``fastest`` and ``slowest`` seconds, so long memory is there from the first step instead of having
    to be discovered. Same call signature as ``nn.GRU``.
    """

    def __init__(self, obs_dim: int, hidden: int, fastest=0.04, slowest=10.0, step_dt=0.02):
        super().__init__()
        n = hidden // 2
        seconds = torch.logspace(math.log10(fastest), math.log10(slowest), n)
        self.log_rate = nn.Parameter(torch.log(step_dt / seconds))  # |lam| = exp(-exp(log_rate))
        self.angle = nn.Parameter(torch.rand(n) * math.pi / 10)
        self.inp = nn.Linear(obs_dim, hidden, bias=False)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (T, N, obs_dim), state (1, N, hidden) -> states (T, N, hidden), last state."""
        rate = self.log_rate.exp()
        size, scale = torch.exp(-rate), torch.sqrt(1 - torch.exp(-2 * rate))  # unit-size states
        cos, sin = size * self.angle.cos(), size * self.angle.sin()
        drive = self.inp(x) * torch.cat([scale, scale])
        re, im = state[0].chunk(2, dim=-1)
        out = []
        for u in drive:
            u_re, u_im = u.chunk(2, dim=-1)
            re, im = cos * re - sin * im + u_re, sin * re + cos * im + u_im
            out.append(torch.cat([re, im], dim=-1))
        return torch.stack(out), out[-1].unsqueeze(0)


class _Memory(nn.Module):
    def __init__(self, obs_dim: int, hidden: int, kind: str):
        super().__init__()
        self.rnn = {"gru": nn.GRU, "ssm": LinearMemory}[kind](obs_dim, hidden)


class Student(nn.Module):
    """Memory(256) -> MLP[256, 128] -> 12 actions, or the same MLP without memory (``hidden=0``).

    ``kind="gru"`` feeds the MLP the memory alone, as rsl_rl does. ``kind="ssm"`` also feeds it the
    current observation, because a linear memory has no gates to let a reading straight through.

    ``hide_last_action`` blanks the last ``act_dim`` numbers of the observation. Next to the joint
    angles they show where a leg was sent but did not get, which may be how a student without
    memory feels a step.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 256,
        mlp: tuple[int, ...] = (256, 128),
        kind: str = "gru",
        hide_last_action: bool = False,
    ):
        super().__init__()
        self.obs_dim, self.hidden, self.kind = obs_dim, hidden, kind
        visible = None  # saved with the weights, but only if something is hidden
        if hide_last_action:
            visible = torch.ones(obs_dim)
            visible[-act_dim:] = 0
        self.register_buffer("visible", visible)
        self.memory_a = _Memory(obs_dim, hidden, kind) if hidden else None
        sizes, layers = [hidden + (obs_dim if kind == "ssm" else 0) or obs_dim, *mlp], []
        for a, b in zip(sizes[:-1], sizes[1:], strict=True):
            layers += [nn.Linear(a, b), nn.ELU()]
        self.actor = nn.Sequential(*layers, nn.Linear(sizes[-1], act_dim))

    def initial_state(self, num_envs: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(num_envs, self.hidden, device=device)

    def predict(self, obs: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What the loss compares with the teacher; for a plain student that is the action."""
        if self.visible is not None:
            obs = obs * self.visible
        if self.memory_a is None:
            return self.actor(obs), state
        out, new_state = self.memory_a.rnn(obs.unsqueeze(0), state.unsqueeze(0))
        out = out.squeeze(0)
        if self.kind == "ssm":
            out = torch.cat([out, obs], dim=-1)
        return self.actor(out), new_state.squeeze(0)

    def target(self, teacher_obs: torch.Tensor, teacher_action: torch.Tensor) -> torch.Tensor:
        """What ``predict`` should have said."""
        return teacher_action

    def act(self, obs: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        return prediction

    def step(self, obs: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prediction, state = self.predict(obs, state)
        return self.act(obs, prediction), state

    def unroll(
        self, obs: torch.Tensor, starts: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predictions for a window ``obs`` (T, N, obs_dim), with gradients through all T steps.

        ``starts[t]`` marks envs whose episode BEGINS at step t; their memory is wiped before that
        step. Without the wipe the student would carry the terrain it remembers from a robot that
        fell into the next robot's episode.
        """
        if self.memory_a is None:
            return self.predict(obs, state)
        predictions = []
        for t in range(obs.shape[0]):
            prediction, state = self.predict(obs[t], state * (~starts[t]).unsqueeze(-1))
            predictions.append(prediction)
        return torch.stack(predictions), state


class AdaptedTeacher(Student):
    """RMA-style student: the frozen teacher, with a learned guess in place of what it can't see.

    The teacher's first layer computes ``W_seen x + W_hidden e + b``, where ``e`` is the base velocity
    and height scan. ``e`` reaches the action only through ``z = W_hidden e``, so a GRU learns to
    predict ``z`` from the history of ``x`` and the teacher does the rest. In the original RMA (Kumar
    et al. 2021) an encoder for ``z`` is trained together with the base policy; here the teacher's own
    first layer plays that part, so the same teacher serves both distillation methods.
    """

    def __init__(
        self,
        obs_dim: int,
        teacher: nn.Sequential,
        hidden: int = 256,
        mlp: tuple[int, ...] = (256, 128),
    ):
        super().__init__(obs_dim, teacher[0].out_features, hidden, mlp)
        self.teacher = teacher.requires_grad_(False)

    def _split(self) -> tuple[torch.Tensor, torch.Tensor]:
        """First-layer weights for what the student can see, and for velocity + height scan."""
        w, seen = self.teacher[0].weight, slice(3, 3 + self.obs_dim)
        return w[:, seen], torch.cat([w[:, : seen.start], w[:, seen.stop :]], dim=1)

    def target(self, teacher_obs: torch.Tensor, teacher_action: torch.Tensor) -> torch.Tensor:
        hidden = torch.cat([teacher_obs[:, :3], teacher_obs[:, 3 + self.obs_dim :]], dim=1)
        return hidden @ self._split()[1].T

    def act(self, obs: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        first = obs @ self._split()[0].T + self.teacher[0].bias + prediction
        return self.teacher[1:](first)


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
    state = {
        k: v
        for k, v in state.items()
        if k.startswith(("actor.", "memory_a.", "teacher.", "visible"))
    }
    if not any(k.startswith("actor.") for k in state):
        raise ValueError(f"no 'actor.N.weight' entries in {checkpoint}")

    def layers(name: str) -> tuple[int, list[int]]:
        """Input size and output widths of the MLP stored under ``name``."""
        keys = [k for k in state if k.startswith(f"{name}.") and k.endswith(".weight")]
        weights = [state[k] for k in sorted(keys, key=lambda k: int(k.split(".")[1]))]
        return weights[0].shape[1], [w.shape[0] for w in weights]

    actor_in, widths = layers("actor")
    kind = "ssm" if "memory_a.rnn.log_rate" in state else "gru"
    rnn = state.get("memory_a.rnn.weight_ih_l0")
    obs_dim = rnn.shape[1] if rnn is not None else actor_in
    hidden = state["memory_a.rnn.weight_hh_l0"].shape[1] if rnn is not None else 0
    if kind == "ssm":
        hidden, obs_dim = state["memory_a.rnn.inp.weight"].shape
    if rnn is not None and rnn.shape[0] != 3 * hidden:  # a GRU stacks 3 gates, an LSTM 4
        raise ValueError("only GRU memories are supported")
    if any(k.startswith("teacher.") for k in state):
        teacher_in, teacher_widths = layers("teacher")
        teacher = Student(teacher_in, teacher_widths[-1], 0, tuple(teacher_widths[:-1])).actor
        net = AdaptedTeacher(obs_dim, teacher, hidden, tuple(widths[:-1]))
    else:
        net = Student(obs_dim, widths[-1], hidden, tuple(widths[:-1]), kind, "visible" in state)
    net.load_state_dict(state)
    return Policy(net, device)
