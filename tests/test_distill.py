import pytest
import torch
from quadruped_distill.algorithms.distill import (
    ACTION_LIMIT,
    AdaptedTeacher,
    LinearMemory,
    Policy,
    Student,
    Window,
    load_policy,
    teacher_share,
    update,
)


def _rollout(student, obs, starts):
    """Reference: step one env at a time, creating fresh memory whenever an episode starts."""
    out = torch.zeros(obs.shape[0], obs.shape[1], 12)
    for n in range(obs.shape[1]):
        state = student.initial_state(1)
        for t in range(obs.shape[0]):
            if starts[t, n]:
                state = student.initial_state(1)
            out[t, n], state = student.step(obs[t, n : n + 1], state)
    return out


@pytest.mark.parametrize("kind", ["gru", "ssm"])
def test_unroll_resets_memory_exactly_at_episode_starts(kind):
    torch.manual_seed(0)
    student, obs = Student(45, 12, kind=kind), torch.randn(9, 4, 45)
    starts = torch.rand(9, 4) < 0.3
    with torch.no_grad():
        actions, _ = student.unroll(obs, starts, student.initial_state(4))
        assert torch.allclose(actions, _rollout(student, obs, starts), atol=1e-5)


def test_no_information_or_gradient_crosses_a_reset():
    student, obs = Student(45, 12), torch.randn(6, 1, 45, requires_grad=True)
    starts = torch.zeros(6, 1, dtype=torch.bool)
    starts[3] = True
    student.unroll(obs, starts, student.initial_state(1))[0][5].sum().backward()
    per_step = obs.grad.abs().sum(dim=(1, 2))
    assert (per_step[:3] == 0).all() and (per_step[3:] > 0).all()


def test_split_windows_match_one_long_window():
    """The rollout carries memory between windows; splitting must not change the actions."""
    student, obs = Student(45, 12), torch.randn(10, 3, 45)
    starts = torch.zeros(10, 3, dtype=torch.bool)
    with torch.no_grad():
        full, _ = student.unroll(obs, starts, student.initial_state(3))
        a, state = student.unroll(obs[:4], starts[:4], student.initial_state(3))
        b, _ = student.unroll(obs[4:], starts[4:], state)
    assert torch.allclose(full, torch.cat([a, b]), atol=1e-5)


def test_only_the_student_with_memory_can_solve_a_memory_task():
    """Label = the first observation of the episode, which later steps no longer show."""
    final = {}
    for kind, hidden in (("gru", 32), ("ssm", 32), ("none", 0)):
        torch.manual_seed(0)
        student = Student(4, 2, hidden=hidden, mlp=(32,), kind=kind)
        optimizer = torch.optim.Adam(student.parameters(), lr=3e-3)
        for _ in range(250):
            window = Window(6, 64, 4, 2, "cpu")
            cue = torch.randn(64, 2)
            window.obs[0, :, :2] = cue
            window.start[0] = True
            window.label[:] = cue
            final[kind] = update(
                student, optimizer, window, student.initial_state(64), epochs=1, minibatches=1
            )
    assert final["gru"] < 0.15 and final["ssm"] < 0.15 and final["none"] > 0.6


def test_teacher_share_schedule():
    assert teacher_share(10**6, 100, "bc") == 1.0
    assert [teacher_share(i, 100, "dagger") for i in (0, 50, 100, 500)] == [1.0, 0.5, 0.0, 0.0]


def test_checkpoint_roundtrip_selects_the_right_observations(tmp_path):
    for obs_dim, hidden, kind, group in (
        (45, 256, "gru", "student"),
        (45, 256, "ssm", "student"),
        (45, 0, "gru", "student"),
        (235, 0, "gru", "policy"),
    ):
        net = Student(obs_dim, 12, hidden, kind=kind)
        path = tmp_path / f"{obs_dim}_{hidden}_{kind}.pt"
        torch.save(
            {
                "model_state_dict": net.state_dict()
                | {"critic.0.weight": torch.zeros(1), "std": torch.ones(12)}
            },
            path,
        )
        policy, obs = load_policy(str(path)), {group: torch.randn(3, obs_dim)}
        assert policy.group == group
        with torch.no_grad():
            first = policy(obs)
            assert torch.allclose(first, net.step(obs[group], net.initial_state(3))[0])
            policy(obs)
            policy.reset(torch.tensor([True, True, True]))
            assert torch.allclose(policy(obs), first)


def test_policy_cannot_feed_itself_runaway_actions():
    net = Student(obs_dim=45, act_dim=12, hidden=0)
    with torch.no_grad():
        net.actor[-1].bias.fill_(1e6)
    action = Policy(net, "cpu")({"student": torch.zeros(3, 45)})
    assert action.abs().max() == ACTION_LIMIT


def _adapted():
    torch.manual_seed(0)
    teacher = Student(235, 12, 0, (64, 32))
    return teacher, AdaptedTeacher(45, teacher.actor, hidden=16, mlp=(32,))


def test_adapted_teacher_with_a_perfect_guess_is_the_teacher():
    """Proves the split of the first layer is right: student obs = teacher obs[3:48]."""
    teacher, student = _adapted()
    obs = torch.randn(7, 235)
    with torch.no_grad():
        expert = teacher.actor(obs)
        assert torch.allclose(
            student.act(obs[:, 3:48], student.target(obs, expert)), expert, atol=1e-5
        )


def test_adaptation_trains_the_guess_and_never_the_teacher():
    teacher, student = _adapted()
    before = [p.clone() for p in teacher.parameters()]
    optimizer = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=3e-3)
    window = Window(5, 32, 45, 64, "cpu")
    obs = torch.randn(5, 32, 235)
    window.obs[:] = obs[..., 3:48]
    window.label[:] = torch.stack([student.target(o, o) for o in obs])
    losses = [update(student, optimizer, window, student.initial_state(32)) for _ in range(60)]
    assert losses[-1] < 0.8 * losses[0]
    assert all(torch.equal(a, b) for a, b in zip(before, teacher.parameters(), strict=True))


def test_adapted_teacher_checkpoint_roundtrip(tmp_path):
    _, student = _adapted()
    path, obs = tmp_path / "rma.pt", torch.randn(3, 45)
    torch.save({"model_state_dict": student.state_dict()}, path)
    policy = load_policy(str(path))
    with torch.no_grad():
        expected = student.step(obs, student.initial_state(3))[0].clamp(-ACTION_LIMIT, ACTION_LIMIT)
        assert policy.group == "student" and torch.allclose(policy({"student": obs}), expected)


def test_state_space_memory_forgets_at_its_set_rate():
    memory = LinearMemory(3, 8, fastest=0.1, slowest=1.0)
    x = torch.zeros(51, 1, 3)
    x[0] = 1.0
    with torch.no_grad():
        states, _ = memory(x, torch.zeros(1, 1, 8))
    size = states[:, 0].unflatten(-1, (2, 4)).norm(dim=1)  # (T, oscillators)
    expected = torch.exp(-1.0 / torch.logspace(-1, 0, 4))  # one second = 50 steps later
    assert torch.allclose(size[50] / size[0], expected, rtol=1e-3)


@pytest.mark.parametrize("hidden", [0, 16])
def test_hidden_last_action_changes_nothing_and_survives_saving(hidden, tmp_path):
    torch.manual_seed(0)
    net = Student(45, 12, hidden, (32,), hide_last_action=True)
    obs, starts = torch.randn(3, 5, 45), torch.zeros(3, 5, dtype=torch.bool)
    other = obs.clone()
    other[..., -12:] = torch.randn(3, 5, 12)
    state = net.initial_state(5)
    assert torch.equal(net.unroll(obs, starts, state)[0], net.unroll(other, starts, state)[0])
    other[..., 0] += 1.0  # anything else still counts
    assert not torch.equal(net.unroll(obs, starts, state)[0], net.unroll(other, starts, state)[0])

    torch.save({"model_state_dict": net.state_dict()}, tmp_path / "s.pt")
    policy = load_policy(str(tmp_path / "s.pt"))
    expected = net.step(obs[0], state)[0].clamp(-ACTION_LIMIT, ACTION_LIMIT)
    assert torch.equal(policy({"student": obs[0]}), expected)
