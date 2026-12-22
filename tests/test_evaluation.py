import math

import torch
import torch.nn as nn
from quadruped_distill.evaluation import (
    MaskedMean,
    curriculum_ceiling,
    load_mlp_actor,
    wilson_interval,
)


def test_masked_mean_ignores_steps_after_a_fall():
    m = MaskedMean(3)
    m.update(torch.tensor([1.0, 1.0, 9.0]), torch.tensor([True, True, False]))
    m.update(torch.tensor([3.0, 99.0, 9.0]), torch.tensor([True, False, False]))
    assert m.mean[:2].tolist() == [2.0, 1.0]
    assert math.isnan(m.mean[2])


def test_wilson_interval_stays_in_range_and_brackets_the_rate():
    lo, hi = wilson_interval(100, 100)
    assert 0.95 < lo < 1.0 and math.isclose(hi, 1.0)
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi


def test_curriculum_ceiling_catches_the_phase2_command_bug():
    """Random yaw rates resampled every 5-10 s make even a perfect tracker walk in circles."""
    buggy = curriculum_ceiling(0.5, (5.0, 10.0), heading_command=False, standing_fraction=0.1)
    fixed = curriculum_ceiling(0.5, (10.0, 10.0), heading_command=True, standing_fraction=0.1)
    assert buggy["mean_level"] < 3.5
    assert fixed["mean_level"] > 5.0


def test_load_mlp_actor_reproduces_the_network(tmp_path):
    net = nn.Sequential(nn.Linear(5, 8), nn.ELU(), nn.Linear(8, 2))
    state = {f"actor.{k}": v for k, v in net.state_dict().items()} | {"critic.0.weight": torch.zeros(1, 9)}
    path = tmp_path / "model.pt"
    torch.save({"model_state_dict": state}, path)
    x = torch.randn(4, 5)
    assert torch.allclose(load_mlp_actor(str(path))(x), net(x))
