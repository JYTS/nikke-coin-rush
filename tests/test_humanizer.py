from __future__ import annotations

import random

from coinrush.config import HumanizerConfig
from coinrush.humanizer import Humanizer


def test_humanizer_bounds_with_seed() -> None:
    cfg = HumanizerConfig(
        enabled=True,
        reaction_mean_ms=60.0,
        reaction_sd_ms=50.0,
        reaction_min_ms=25.0,
        reaction_max_ms=120.0,
        tap_mean_ms=70.0,
        tap_sd_ms=50.0,
        tap_min_ms=40.0,
        tap_max_ms=120.0,
        hold_jitter_sd=0.2,
        hold_jitter_max=0.10,
    )
    h = Humanizer(cfg, rng=random.Random(12345))
    for _ in range(200):
        r = h.reaction_delay()
        assert 0.025 <= r <= 0.120
        t = h.tap_duration()
        assert 0.040 <= t <= 0.120
        j = h.jitter_hold(0.5)
        assert 0.45 <= j <= 0.55


def test_humanizer_disabled_and_zero_reaction() -> None:
    cfg = HumanizerConfig(enabled=False, tap_mean_ms=75.0)
    h = Humanizer(cfg, rng=random.Random(1))
    assert h.reaction_delay() == 0.0
    assert h.tap_duration() == 0.075
    assert h.jitter_hold(0.4) == 0.4

    cfg_zero = HumanizerConfig(
        enabled=True,
        reaction_mean_ms=0.0,
        reaction_sd_ms=0.0,
        reaction_min_ms=0.0,
        reaction_max_ms=0.0,
    )
    h_zero = Humanizer(cfg_zero, rng=random.Random(1))
    assert h_zero.reaction_delay() == 0.0
