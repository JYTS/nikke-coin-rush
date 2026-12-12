"""Stateful per-run perception tracker: scroll speed EMA, dropout bridging, chandelier filtering."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from coinrush.bot.config import BotConfig
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import Chandelier, FramePerception, GameState


@dataclass(frozen=True)
class TrackedState:
    t: float
    perception: FramePerception
    vx_px_s: float
    eff_feet_y: float | None
    vy_px_s: float
    grounded: bool
    valid_chandeliers: tuple[Chandelier, ...]


class PerceptionTracker:
    """Wraps stateless ``FramePerception`` outputs with per-run temporal tracking."""

    _MAX_BRIDGE_S = 0.15
    _INTERIOR_X1 = 410
    _INTERIOR_X2 = 850

    def __init__(
        self,
        bot_cfg: BotConfig | None = None,
        vision_cfg: VisionConfig | None = None,
    ) -> None:
        self._bot_cfg = bot_cfg if bot_cfg is not None else BotConfig()
        self._vis_cfg = vision_cfg if vision_cfg is not None else VisionConfig()
        self.reset()

    def reset(self, reset_vx: bool = True) -> None:
        if reset_vx:
            self._vx = self._bot_cfg.default_vx_px_s
        self._prev_t: float | None = None
        self._prev_track_x1s: list[int] = []
        self._prev_valid_ch_x1s: list[int] = []
        self._last_feet_y: float | None = None
        self._last_feet_t: float | None = None
        self._last_raw_airborne_y: float | None = None
        self._last_raw_airborne_t: float | None = None

    def update(self, t: float, perception: FramePerception) -> TrackedState:
        cfg = self._bot_cfg
        vcfg = self._vis_cfg

        if perception.state != GameState.PLAYING:
            reset_vx = perception.state in (
                GameState.LOADING,
                GameState.COUNTDOWN,
                GameState.SETTLEMENT,
                GameState.GAME_OVER_PENDING,
            )
            self.reset(reset_vx=reset_vx)
            return TrackedState(
                t=t,
                perception=perception,
                vx_px_s=self._vx,
                eff_feet_y=None,
                vy_px_s=0.0,
                grounded=False,
                valid_chandeliers=(),
            )

        if perception.is_transition:
            self.reset(reset_vx=False)
            return TrackedState(
                t=t,
                perception=perception,
                vx_px_s=self._vx,
                eff_feet_y=None,
                vy_px_s=0.0,
                grounded=False,
                valid_chandeliers=(),
            )

        dt = (t - self._prev_t) if self._prev_t is not None else 0.0

        # 1. Estimate horizontal scroll speed vx via nearest-neighbor to motion-predicted x1
        cur_track_x1s: list[int] = []
        for ch in perception.chandeliers:
            if self._INTERIOR_X1 < ch.bbox.x1 < self._INTERIOR_X2:
                cur_track_x1s.append(ch.bbox.x1)
        for cl in perception.cliffs:
            if self._INTERIOR_X1 < cl.x1 < self._INTERIOR_X2:
                cur_track_x1s.append(cl.x1)

        if 0.008 <= dt <= 0.15 and self._prev_track_x1s and cur_track_x1s:
            implied: list[float] = []
            max_match_err = max(45.0, 0.35 * self._vx * dt)
            for cx in cur_track_x1s:
                best_px = None
                best_err = max_match_err
                for px in self._prev_track_x1s:
                    pred_x = px - self._vx * dt
                    err = abs(cx - pred_x)
                    if err <= best_err:
                        best_err = err
                        best_px = px
                if best_px is not None:
                    v = (best_px - cx) / dt
                    if cfg.min_vx_px_s <= v <= cfg.max_vx_px_s:
                        implied.append(v)
            if implied:
                med_vx = float(statistics.median(implied))
                a = cfg.vx_ema_alpha
                self._vx = (1.0 - a) * self._vx + a * med_vx

        # 2. Player dropout bridging (zero-order hold, NO noisy velocity extrapolation)
        raw_y = perception.player.feet_y if perception.player.detected else None
        if raw_y is not None:
            eff_feet_y: float | None = max(
                float(vcfg.player_y1), min(float(vcfg.floor_surface_y), float(raw_y))
            )
            self._last_feet_y = eff_feet_y
            self._last_feet_t = t
        elif (
            self._last_feet_y is not None
            and self._last_feet_t is not None
            and 0.0 <= (t - self._last_feet_t) <= self._MAX_BRIDGE_S
        ):
            eff_feet_y = self._last_feet_y
        else:
            eff_feet_y = None

        grounded = bool(
            perception.has_ground_under_player
            and eff_feet_y is not None
            and eff_feet_y >= cfg.grounded_y_min
        )

        # 3. Compute damped vy_px_s only when both prev and current are raw & airborne
        vy_px_s = 0.0
        if grounded:
            self._last_raw_airborne_y = None
            self._last_raw_airborne_t = None
        elif raw_y is not None:
            if (
                self._last_raw_airborne_y is not None
                and self._last_raw_airborne_t is not None
                and 0.008 <= (t - self._last_raw_airborne_t) <= 0.15
            ):
                vy_px_s = (raw_y - self._last_raw_airborne_y) / (t - self._last_raw_airborne_t)
                vy_px_s = max(-1500.0, min(1500.0, vy_px_s))
            self._last_raw_airborne_y = raw_y
            self._last_raw_airborne_t = t

        # 4. Filter false chandeliers near somersaulting Ade unless matched to prior valid track
        valid_chandeliers: list[Chandelier] = []
        for ch in perception.chandeliers:
            near_high_ade = (
                ch.dist_px < 90.0
                and eff_feet_y is not None
                and eff_feet_y < 365.0
            )
            if near_high_ade:
                matched_prior = (
                    0.008 <= dt <= 0.15
                    and any(
                        abs(ch.bbox.x1 - (px - self._vx * dt)) <= 45.0
                        for px in self._prev_valid_ch_x1s
                    )
                )
                if not matched_prior:
                    continue
            valid_chandeliers.append(ch)

        self._prev_t = t
        self._prev_track_x1s = cur_track_x1s
        self._prev_valid_ch_x1s = [c.bbox.x1 for c in valid_chandeliers]

        return TrackedState(
            t=t,
            perception=perception,
            vx_px_s=self._vx,
            eff_feet_y=eff_feet_y,
            vy_px_s=vy_px_s,
            grounded=grounded,
            valid_chandeliers=tuple(valid_chandeliers),
        )
