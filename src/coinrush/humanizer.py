"""Human-like timing jitter for reactions, taps, and holds."""

from __future__ import annotations

import random

from coinrush.config import HumanizerConfig


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class Humanizer:
    """Produces bounded Gaussian timing variations with optional disable mode."""

    def __init__(self, cfg: HumanizerConfig, rng: random.Random | None = None) -> None:
        self._cfg = cfg
        self._rng = rng if rng is not None else random.Random()

    def reaction_delay(self) -> float:
        """Return reaction delay in seconds (0.0 when disabled)."""
        if not self._cfg.enabled:
            return 0.0
        if self._cfg.reaction_max_ms <= 0.0:
            return 0.0
        ms = self._rng.gauss(self._cfg.reaction_mean_ms, self._cfg.reaction_sd_ms)
        clamped_ms = _clamp(ms, self._cfg.reaction_min_ms, self._cfg.reaction_max_ms)
        return clamped_ms / 1000.0

    def tap_duration(self) -> float:
        """Return key tap hold duration in seconds."""
        if not self._cfg.enabled:
            return max(0.0, self._cfg.tap_mean_ms / 1000.0)
        ms = self._rng.gauss(self._cfg.tap_mean_ms, self._cfg.tap_sd_ms)
        clamped_ms = _clamp(ms, self._cfg.tap_min_ms, self._cfg.tap_max_ms)
        return clamped_ms / 1000.0

    def jitter_hold(self, duration: float) -> float:
        """Apply bounded multiplicative jitter to ``duration`` (seconds)."""
        if duration <= 0.0:
            return 0.0
        if not self._cfg.enabled or self._cfg.hold_jitter_max <= 0.0:
            return duration
        delta = self._rng.gauss(0.0, self._cfg.hold_jitter_sd)
        clamped_delta = _clamp(delta, -self._cfg.hold_jitter_max, self._cfg.hold_jitter_max)
        return max(0.0, duration * (1.0 + clamped_delta))
