"""Stateful per-run perception tracker: scroll speed EMA, dropout bridging, chandelier filtering."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, replace

from coinrush.bot.config import BotConfig
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, FramePerception, GameState


@dataclass(frozen=True)
class TrackedState:
    t: float
    perception: FramePerception
    vx_px_s: float
    eff_feet_y: float | None
    vy_px_s: float
    grounded: bool
    valid_chandeliers: tuple[Chandelier, ...]
    floor_y: float = VisionConfig().floor_surface_y
    floor_contact: bool = False
    fast_fall_near_floor: bool = False
    obstacle_right_limit_x: int = VisionConfig().playfield_x2 - 4
    measured_floor_approach: bool = False
    floor_pose_age_s: float = 0.0


def predict_ballistic_y(
    y0: float,
    vy0: float,
    dt: float,
    gravity_px_s2: float,
    max_fall_vy_px_s: float,
) -> tuple[float, float]:
    """Integrate 1D vertical free-fall over ``dt`` with terminal-velocity cap."""
    if dt <= 0.0:
        return float(y0), float(vy0)
    v0 = min(float(vy0), float(max_fall_vy_px_s))
    if gravity_px_s2 <= 0.0 or v0 >= max_fall_vy_px_s:
        return float(y0) + v0 * dt, v0
    t_term = (float(max_fall_vy_px_s) - v0) / float(gravity_px_s2)
    if dt <= t_term:
        y_pred = float(y0) + v0 * dt + 0.5 * float(gravity_px_s2) * dt * dt
        return y_pred, v0 + float(gravity_px_s2) * dt
    y_term = float(y0) + v0 * t_term + 0.5 * float(gravity_px_s2) * t_term * t_term
    return y_term + float(max_fall_vy_px_s) * (dt - t_term), float(max_fall_vy_px_s)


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
        self._vx_anchor_t: float | None = None
        self._vx_anchor_x1s: list[int] = []
        self._prev_valid_ch_x1s: list[int] = []
        self._last_feet_y: float | None = None
        self._last_feet_t: float | None = None
        self._last_player_center_y: float | None = None
        self._last_player_center_vy: float | None = None
        self._floor_pose: tuple[float, float, float, int] | None = None
        self._floor_pose_missed = False
        self._floor_pose_confirmed = False
        self._standing_center_y: float | None = None
        self._last_eff_feet_y: float | None = None
        self._last_raw_airborne_y: float | None = None
        self._last_raw_airborne_t: float | None = None
        self._was_grounded = False
        self._ground_streak = 0
        self._floor_band_streak = 0
        self._vy_ema = 0.0
        self._vy_rev_pending = False
        self._outlier_rejected_prev = False
        self._rejected_player_lamp: tuple[BBox, float] | None = None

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

        if cur_track_x1s:
            if self._vx_anchor_t is None or not self._vx_anchor_x1s:
                self._vx_anchor_t = t
                self._vx_anchor_x1s = cur_track_x1s
            else:
                dt_vx = t - self._vx_anchor_t
                if 0.048 <= dt_vx <= 0.18:
                    implied: list[float] = []
                    max_match_err = max(45.0, 0.35 * self._vx * dt_vx)
                    for cx in cur_track_x1s:
                        best_px = None
                        best_err = max_match_err
                        for px in self._vx_anchor_x1s:
                            pred_x = px - self._vx * dt_vx
                            err = abs(cx - pred_x)
                            if err <= best_err:
                                best_err = err
                                best_px = px
                        if best_px is not None:
                            v = (best_px - cx) / dt_vx
                            if cfg.min_vx_px_s <= v <= cfg.max_vx_px_s:
                                implied.append(v)
                    if implied:
                        med_vx = float(statistics.median(implied))
                        a = cfg.vx_ema_alpha
                        self._vx = (1.0 - a) * self._vx + a * med_vx
                    self._vx_anchor_t = t
                    self._vx_anchor_x1s = cur_track_x1s
                elif dt_vx > 0.18:
                    self._vx_anchor_t = t
                    self._vx_anchor_x1s = cur_track_x1s

        # 2. Player dropout bridging (flat when grounded, ballistic when airborne)
        #    + 1-frame downward glitch rejection + 2-frame grounded confirmation
        raw_y = perception.player.feet_y if perception.player.detected else None
        player_box = perception.player.bbox
        previous_lamp = self._rejected_player_lamp
        self._rejected_player_lamp = None
        if (
            raw_y is not None
            and player_box is not None
            and not perception.is_rush
            and not perception.has_ground_under_player
            and self._last_feet_y is not None
            and self._last_raw_airborne_y is not None
            and self._last_raw_airborne_t is not None
        ):
            since_player = t - self._last_raw_airborne_t
            # The bright lamp or claw can win the contour search during a swing.
            # Compare centers so feet curling below the lamp does not look like a teleport.
            unreachable = self._last_raw_airborne_y - player_box.cy > max(
                58.0, 1500.0 * since_player + 18.0,
            )
            if 0.0 < since_player <= self._MAX_BRIDGE_S:
                previous_box, rejected_center_y = previous_lamp or (None, player_box.cy)
                for ch in perception.chandeliers:
                    box = ch.bbox
                    if not box.y1 - 10 <= player_box.cy <= box.y2:
                        continue
                    jumped_into_lamp = (
                        unreachable
                        and box.x1 <= player_box.cx <= box.x2
                        and self._last_feet_y > box.y2 + 25.0
                    )
                    # After the first rejection, the physical travel bound widens with age.
                    # Keep rejecting the same almost stationary player contour while its
                    # lamp still overlaps it and continues to scroll past the player.
                    still_on_lamp = (
                        previous_box is not None
                        and abs(player_box.cy - rejected_center_y) <= 12.0
                        and min(box.x2, player_box.x2) - max(box.x1, player_box.x1) >= 8
                        and abs(box.x2 - (previous_box.x2 - self._vx * dt)) <= 30.0
                        and abs(box.y1 - previous_box.y1) <= 20
                    )
                    if still_on_lamp or jumped_into_lamp:
                        self._rejected_player_lamp = (box, rejected_center_y if still_on_lamp else player_box.cy)
                        break
            if self._rejected_player_lamp is not None:
                perception = replace(
                    perception,
                    player=replace(
                        perception.player, detected=False, bbox=None, feet_y=None,
                        on_ground=False, shield_center_y=None,
                    ),
                )
                raw_y = None
        prior_feet_y = self._last_feet_y
        prior_center_y = self._last_player_center_y
        prior_center_vy = self._last_player_center_vy
        sample_age = t - self._last_feet_t if self._last_feet_t is not None else 0.0
        is_outlier = False
        bridged_vy: float | None = None
        if raw_y is not None:
            clamped_y = max(float(vcfg.player_y1), min(float(vcfg.floor_surface_y), float(raw_y)))
            dt_jump = (t - self._last_feet_t) if self._last_feet_t is not None else -1.0
            dy_jump = (clamped_y - self._last_feet_y) if self._last_feet_y is not None else 0.0
            max_phys_dy = max(68.0, (cfg.max_fall_vy_px_s + 200.0) * max(0.0, dt_jump) + 32.0)
            if (
                not self._was_grounded
                and not self._outlier_rejected_prev
                and self._last_feet_y is not None
                and 0.0 < dt_jump <= 0.06
                and ((dy_jump > 95.0 and self._vy_ema < 600.0) or dy_jump > max_phys_dy)
                and clamped_y >= float(vcfg.floor_surface_y - 25)
            ):
                is_outlier = True
                eff_feet_y: float | None = (
                    self._last_eff_feet_y if self._last_eff_feet_y is not None else self._last_feet_y
                )
            else:
                eff_feet_y = clamped_y
                self._last_feet_y = eff_feet_y
                self._last_feet_t = t
                self._last_player_center_y = player_box.cy if player_box is not None else None
        elif (
            self._last_feet_y is not None
            and self._last_feet_t is not None
            and 0.0 <= (t - self._last_feet_t) <= self._MAX_BRIDGE_S
        ):
            if self._was_grounded and perception.has_ground_under_player:
                eff_feet_y = (
                    self._last_eff_feet_y if self._last_eff_feet_y is not None else self._last_feet_y
                )
            else:
                dt_miss = t - self._last_feet_t
                pred_y, pred_vy = predict_ballistic_y(
                    self._last_feet_y,
                    self._vy_ema,
                    dt_miss,
                    cfg.gravity_px_s2,
                    cfg.max_fall_vy_px_s,
                )
                eff_feet_y = max(float(vcfg.player_y1), min(float(vcfg.floor_surface_y), pred_y))
                bridged_vy = max(-1500.0, min(cfg.max_fall_vy_px_s, pred_vy))
        else:
            eff_feet_y = None
        self._last_eff_feet_y = eff_feet_y
        self._outlier_rejected_prev = is_outlier

        # The normal grounded latch also serves cliff rescue and can include
        # predictions. The swing handoff needs separate measured evidence.
        floor_y = vcfg.floor_surface_y
        floor_contact = False
        fast_fall_near_floor = False
        measured_floor_approach = False
        floor_pose_age_s = 0.0
        have_measurement = raw_y is not None and player_box is not None and not is_outlier
        have_center_pair = (
            have_measurement and prior_center_y is not None and 0.008 <= sample_age <= 0.070
        )
        center_delta = player_box.cy - prior_center_y if have_center_pair else 0.0
        center_vy = center_delta / sample_age if have_center_pair else None
        if raw_y is not None and not is_outlier:
            self._last_player_center_vy = center_vy

        # Ignore a foot box and center that simultaneously jump to the
        # standing pose when the earlier center trajectory cannot reach it.
        continuing_fall = (
            center_vy is not None
            and prior_center_vy is not None
            and prior_center_vy >= 40.0
            and (
                0.0 < center_delta
                <= min(prior_center_vy, cfg.max_fall_vy_px_s) * sample_age
                + 0.5 * cfg.gravity_px_s2 * sample_age**2 + 3.0
            )
        )
        standing_center_y = self._standing_center_y
        if standing_center_y is None:
            standing_center_y = floor_y - 27.5
        floor_platform = (
            perception.has_ground_under_player and not perception.is_rush
            and not any(
                ob.bbox.x1 <= vcfg.ref_player_x + 16 and ob.bbox.x2 >= vcfg.ref_player_x - 16
                for ob in perception.obstacles
            )
        )
        if floor_platform:
            if have_measurement and raw_y >= floor_y - 42.0:
                center_y = player_box.cy
                pose = self._floor_pose
                stable_s = 0.0
                pose_age_limit_s = 0.085 if self._floor_pose_missed else 0.070
                if pose is not None and 0.008 <= sample_age <= pose_age_limit_s:
                    pose_t, pose_min_y, pose_max_y, pose_height = pose
                    center_min = min(center_y, pose_min_y)
                    center_max = max(center_y, pose_max_y)
                    # Bound travel over the entire window. A turning swing
                    # can drift to both sides of one sample, while a running
                    # contour can wobble between adjacent pixels at high FPS.
                    if center_max - center_min <= 2.5:
                        stable_s = t - pose_t
                        self._floor_pose = (pose_t, center_min, center_max, pose_height)
                        if abs(player_box.h - pose_height) <= 4:
                            floor_pose_age_s = stable_s
                if stable_s == 0.0:
                    self._floor_pose = (t, center_y, center_y, player_box.h)
                    self._floor_pose_confirmed = False
                self._floor_pose_missed = False

                full_height_contact = abs(raw_y - floor_y) <= 2.0
                settled_floor_pose = stable_s >= 0.105
                floor_contact = (
                    self._floor_pose_confirmed or settled_floor_pose
                    or (full_height_contact and continuing_fall and center_y >= standing_center_y - 1.0)
                )
                self._floor_pose_confirmed = floor_contact
                if full_height_contact and (self._prev_t is None or settled_floor_pose):
                    self._standing_center_y = center_y

                # Near the floor, a fresh downwards trajectory can reserve the
                # key-up frame even after the catch has slowed the descent.
                center_gap = standing_center_y - center_y
                measured_floor_approach = (
                    continuing_fall and not floor_contact and center_vy >= 120.0
                    and raw_y >= floor_y - 16.0
                    and 0.5 <= center_gap <= min(16.0, center_vy * min(sample_age, 0.035))
                )
            elif raw_y is None and not self._floor_pose_missed and 0.008 <= sample_age <= 0.070:
                # Retain the last measured pose through one missed frame.
                self._floor_pose_missed = True
            else:
                self._floor_pose = None
                self._floor_pose_missed = False
                self._floor_pose_confirmed = False

            approach_vy = self._vy_ema if bridged_vy is None else bridged_vy
            fast_fall_near_floor = (
                not is_outlier and (raw_y is None or continuing_fall)
                and eff_feet_y is not None and eff_feet_y >= floor_y - 8.0
                and 0.008 <= sample_age <= 0.070
                and approach_vy >= 950.0
            )
        else:
            self._floor_pose = None
            self._floor_pose_missed = False
            self._floor_pose_confirmed = False

        if perception.is_rush:
            land_y_min = max(cfg.grounded_y_min, 512.0)
        elif self._was_grounded:
            land_y_min = max(cfg.grounded_y_min, 520.0)
        else:
            land_y_min = max(cfg.grounded_y_min, 542.0)
        raw_grounded = bool(
            perception.has_ground_under_player
            and eff_feet_y is not None
            and eff_feet_y >= land_y_min
        )
        if raw_grounded:
            self._ground_streak += 1
        else:
            self._ground_streak = 0

        if (
            not perception.is_rush
            and perception.has_ground_under_player
            and eff_feet_y is not None
            and eff_feet_y >= 520.0
        ):
            self._floor_band_streak += 1
        else:
            self._floor_band_streak = 0

        if self._was_grounded or self._prev_t is None:
            grounded = raw_grounded
        else:
            grounded = (self._ground_streak >= 2) or (
                self._floor_band_streak >= 12 and abs(self._vy_ema) <= 150.0
            )
        self._was_grounded = grounded

        # 3. EMA-smoothed vy_px_s (skip outlier frames; reset on grounded or dropout expiry)
        if grounded or eff_feet_y is None:
            self._vy_ema = 0.0
            self._vy_rev_pending = False
            self._last_raw_airborne_y = None
            self._last_raw_airborne_t = None
            vy_px_s = 0.0
        elif raw_y is not None and not is_outlier:
            # Prefer bbox.cy over bottom feet_y so somersault leg curl does not spike vertical speed
            vy_sample_y = (
                float(perception.player.bbox.cy)
                if perception.player.bbox is not None
                else eff_feet_y
            )
            if (
                self._last_raw_airborne_y is not None
                and self._last_raw_airborne_t is not None
                and 0.008 <= (t - self._last_raw_airborne_t) <= 0.15
            ):
                vy_raw = (vy_sample_y - self._last_raw_airborne_y) / (t - self._last_raw_airborne_t)
                vy_raw = max(-1500.0, min(1500.0, vy_raw))
                if self._vy_ema >= 400.0 and vy_raw < 0.0 and not self._vy_rev_pending:
                    # Single-frame upward bbox wobble during fast fall: defer reversal 1 frame
                    self._vy_rev_pending = True
                    self._vy_ema = max(400.0, self._vy_ema * 0.85)
                else:
                    self._vy_rev_pending = False
                    self._vy_ema = vy_raw if self._vy_ema == 0.0 else (0.78 * vy_raw + 0.22 * self._vy_ema)
                self._vy_ema = max(-1500.0, min(1500.0, self._vy_ema))
            self._last_raw_airborne_y = vy_sample_y
            self._last_raw_airborne_t = t
            vy_px_s = self._vy_ema
        elif bridged_vy is not None:
            vy_px_s = bridged_vy
        else:
            vy_px_s = self._vy_ema

        # 4. Filter false chandeliers near somersaulting Ade (unclipped narrow self-bleed or unmatched)
        valid_chandeliers: list[Chandelier] = []
        for ch in perception.chandeliers:
            ch_w = ch.bbox.x2 - ch.bbox.x1
            narrow_self_bleed = (
                ch.bbox.x1 > (vcfg.playfield_x1 + 8)
                and ch_w < 110
                and abs(ch.dist_px) < 50.0
                and eff_feet_y is not None
                and eff_feet_y < 395.0
            )
            if narrow_self_bleed:
                continue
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
        self._prev_valid_ch_x1s = [c.bbox.x1 for c in valid_chandeliers]

        return TrackedState(
            t=t,
            perception=perception,
            vx_px_s=self._vx,
            eff_feet_y=eff_feet_y,
            vy_px_s=vy_px_s,
            grounded=grounded,
            valid_chandeliers=tuple(valid_chandeliers),
            floor_y=floor_y,
            floor_contact=floor_contact,
            fast_fall_near_floor=fast_fall_near_floor,
            obstacle_right_limit_x=vcfg.playfield_x2 - 4,
            measured_floor_approach=measured_floor_approach,
            floor_pose_age_s=floor_pose_age_s,
        )
