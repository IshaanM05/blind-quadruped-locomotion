import math

import torch
from quadruped_distill.evaluation import (
    MaskedMean,
    curriculum_ceiling,
    ridge_probe,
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


def test_ridge_probe_finds_a_linear_signal_and_reports_none_where_there_is_none():
    torch.manual_seed(0)
    x = torch.randn(4000, 20)
    signal = x[:, :2] @ torch.tensor([[1.0], [2.0]]) + 0.5 * torch.randn(4000, 1) + 7.0
    y = torch.cat([signal, torch.randn(4000, 1)], dim=1)
    r2 = ridge_probe(x, y, torch.arange(4000) % 4 == 3)
    assert abs(r2[0] - 5 / 5.25) < 0.02  # variance explained: (1 + 4) / (1 + 4 + 0.25)
    assert abs(r2[1]) < 0.05
