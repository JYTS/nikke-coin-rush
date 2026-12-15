"""Calibrated 2D physics engine for MADE IN RUSH closed-loop simulation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from coinrush.bot.tracker import predict_ballistic_y
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import (
    BBox,
    Chandelier,
    CliffSegment,
    Collectible,
    FramePerception,
    GameState,
    Obstacle,
    PlayerState,
)


@dataclass(frozen=True)
class SimCliff:
    world_x1: float
    world_x2: float


@dataclass(frozen=True)
class SimObstacle:
    kind: str  # "laser" | "table"
    world_x1: float
    world_x2: float
    y1: float
    y2: float


@dataclass(frozen=True)
class SimChandelier:
    cid: int
    world_x1: float
    world_x2: float
    y1: float = 252.0
    y2: float = 325.0


@dataclass(frozen=True)
class SimCollectible:
    cid: int
    kind: str  # "gold_coin" | "silver_coin" | "shield" | "chocolate" | "blueprint"
    world_x1: float
    world_x2: float
    y1: float
    y2: float


@dataclass(frozen=True)
class SwingReleaseCurve:
    """Optional swing launch derived from the feet position at detachment."""

    gravity_px_s2: float
    apex_feet_y_px: float


@dataclass(frozen=True)
class WorldConfig:
    sim_fps: float = 40.0
    start_vx_px_s: float = 560.0
    max_vx_px_s: float = 910.0
    vx_ramp_px_per_m: float = 0.20
    px_per_meter: float = 42.0
    hp_drain_per_s: float = 0.0085
    jump_vy_px_s: float = -1080.0
    gravity_px_s2: float = 3400.0
    max_fall_vy_px_s: float = 1350.0
    claw_vx_px_s: float = 1900.0
    grapple_lag_s: float = 0.022
    hand_dx_px: float = 20.0
    hand_dy_px: float = 25.0
    claw_max_dx_px: float = 320.0
    claw_min_y: float = 205.0
    swing_target_y: float = 355.0
    swing_pull_accel: float = 2100.0
    swing_max_climb_vy: float = -520.0
    swing_max_attach_s: float = 0.62
    swing_detach_rel_x: float = -105.0
    swing_launch_vy_px_s: float = -520.0
    ceiling_y: float = 215.0
    pit_death_y: float = 575.0
    damage_hp: float = 0.103
    chocolate_heal_hp: float = 0.08
    invuln_s: float = 0.85
    max_episode_s: float = 135.0
    substep_max_s: float = 0.004
    swing_release_curve: SwingReleaseCurve | None = None
    claw_slope: float = 1.0
    second_grapple_lag_s: float | None = None


@dataclass(frozen=True)
class NoiseProfile:
    """Observation and frame-timing noise profile (``frame_dt_jitter_frac`` is sampled by the runner loop)."""

    enabled: bool = False
    frame_dt_jitter_frac: float = 0.12
    somersault_curl_px: float = 18.0
    dropout_prob: float = 0.04
    glitch_spike_prob: float = 0.01


@dataclass(frozen=True)
class SimStepResult:
    done: bool
    death_cause: str | None
    t: float
    distance_m: int
    hp_ratio: float
    damage_hits: int
    grapple_whiffs: int


class SimWorld:
    """Closed-loop 2D world advancing player, claw, and terrain with sub-stepping."""

    def __init__(
        self,
        cliffs: tuple[SimCliff, ...],
        obstacles: tuple[SimObstacle, ...],
        chandeliers: tuple[SimChandelier, ...],
        collectibles: tuple[SimCollectible, ...] = (),
        world_cfg: WorldConfig | None = None,
        vision_cfg: VisionConfig | None = None,
        noise_cfg: NoiseProfile | None = None,
        noise_rng: random.Random | None = None,
    ) -> None:
        self._wcfg = world_cfg if world_cfg is not None else WorldConfig()
        self._vcfg = vision_cfg if vision_cfg is not None else VisionConfig()
        self._ncfg = noise_cfg if noise_cfg is not None else NoiseProfile()
        self._noise_rng = noise_rng if noise_rng is not None else random.Random(0)

        self._cliffs = tuple(sorted(cliffs, key=lambda c: c.world_x1))
        self._obstacles = tuple(sorted(obstacles, key=lambda o: o.world_x1))
        self._chandeliers = tuple(sorted(chandeliers, key=lambda c: c.world_x1))
        self._collectibles = tuple(collectibles)
        self._collected_ids: set[int] = set()

        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self.world_x = 0.0
        self.vx = float(self._wcfg.start_vx_px_s)
        self.hp_ratio = 1.0
        self.shield_active = False
        self.invuln_until_t = -1.0

        self._reset_pose()
        self.has_grappled_ever = False
        self.jumps = 0
        self.grapples = 0
        self.damage_hits = 0
        self.grapple_whiffs = 0
        self.coins = 0
        self.done = False
        self.death_cause: str | None = None
        self._collected_ids.clear()

    def _reset_pose(self) -> None:
        self.player_y = float(self._vcfg.floor_surface_y)
        self.player_vy = 0.0
        self._flight_gravity_px_s2 = self._wcfg.gravity_px_s2
        self.on_ground = self._has_ground_at(self.world_x)
        self.grapple_phase = "IDLE"  # "IDLE" | "EXTENDING" | "ATTACHED"
        self.extend_elapsed_s = 0.0
        self.claw_screen_x = float(self._vcfg.ref_player_x) + self._wcfg.hand_dx_px
        self.claw_screen_y = self.player_y - self._wcfg.hand_dy_px
        self.attached_ch: SimChandelier | None = None
        self.attach_elapsed_s = 0.0
        self.ever_grappled_air = False
        self.prev_space_down = False

    @property
    def distance_m(self) -> int:
        return int(self.world_x / self._wcfg.px_per_meter)

    def _has_ground_at(self, wx: float) -> bool:
        lo = wx - 18.0
        hi = wx + 18.0
        span = hi - lo
        cliff_cov = 0.0
        for c in self._cliffs:
            if c.world_x2 <= lo or c.world_x1 >= hi:
                continue
            cliff_cov += min(hi, c.world_x2) - max(lo, c.world_x1)
        return (1.0 - min(1.0, cliff_cov / span)) >= 0.5

    def _next_vx(self) -> float:
        dist = self.world_x / self._wcfg.px_per_meter
        return min(self._wcfg.max_vx_px_s, self._wcfg.start_vx_px_s + self._wcfg.vx_ramp_px_per_m * dist)

    def _drain_hp(self, dt: float) -> None:
        self.hp_ratio -= self._wcfg.hp_drain_per_s * dt

    def _collect(self, collectible: SimCollectible) -> None:
        if collectible.kind == "chocolate":
            self.hp_ratio = min(1.0, self.hp_ratio + self._wcfg.chocolate_heal_hp)
        elif collectible.kind == "shield":
            self.shield_active = True
        else:
            self.coins += 1

    def _collectibles_in_x_range(self, lo: float, hi: float) -> tuple[SimCollectible, ...]:
        return self._collectibles

    def _apply_swing_launch(self, *, manual: bool) -> None:
        curve = self._wcfg.swing_release_curve
        if curve is None:
            launch_vy = self._wcfg.swing_launch_vy_px_s * (0.85 if manual else 1.0)
        else:
            rise_px = max(0.0, self.player_y - curve.apex_feet_y_px)
            launch_vy = -math.sqrt(2.0 * curve.gravity_px_s2 * rise_px)
            self._flight_gravity_px_s2 = curve.gravity_px_s2
        self.player_vy = min(self.player_vy, launch_vy)

    def _step_sub(self, sub_dt: float, desired_space_down: bool, rising_edge: bool) -> None:
        wcfg = self._wcfg
        vcfg = self._vcfg
        floor_y = float(vcfg.floor_surface_y)

        # 1. Input edges & grapple cancellation
        if rising_edge:
            if self.on_ground:
                self.player_vy = wcfg.jump_vy_px_s
                self.on_ground = False
                self.jumps += 1
            elif self.grapple_phase == "IDLE":
                self.grapple_phase = "EXTENDING"
                self.extend_elapsed_s = 0.0
                self.grapples += 1
                self.has_grappled_ever = True
                self.ever_grappled_air = True
                self.claw_screen_x = float(vcfg.ref_player_x) + wcfg.hand_dx_px
                self.claw_screen_y = self.player_y - wcfg.hand_dy_px

        if not desired_space_down:
            if self.grapple_phase == "EXTENDING":
                self.grapple_phase = "IDLE"
            elif self.grapple_phase == "ATTACHED":
                self.grapple_phase = "IDLE"
                self.attached_ch = None
                if self.player_vy < -150.0:
                    self._apply_swing_launch(manual=True)

        # 2. Horizontal world scroll & passive HP drain
        self.vx = self._next_vx()
        self.world_x += self.vx * sub_dt
        self.t += sub_dt
        self._drain_hp(sub_dt)
        if self.hp_ratio <= 0.0:
            self.hp_ratio = 0.0
            self.done = True
            self.death_cause = "hp_drained"
            return

        # 3. Vertical motion (ground / ballistic / swing)
        if self.on_ground:
            if self._has_ground_at(self.world_x):
                self.player_y = floor_y
                self.player_vy = 0.0
            else:
                self.on_ground = False
        elif self.grapple_phase == "ATTACHED" and self.attached_ch is not None:
            self.attach_elapsed_s += sub_dt
            ch_center_world = 0.5 * (self.attached_ch.world_x1 + self.attached_ch.world_x2)
            ch_rel_x = ch_center_world - self.world_x
            if self.player_y > wcfg.swing_target_y:
                accel = -wcfg.swing_pull_accel * (1.25 if self.player_y > 450.0 else 1.0)
                self.player_vy = max(wcfg.swing_max_climb_vy, self.player_vy + accel * sub_dt)
            else:
                self.player_vy = min(280.0, self.player_vy + 1400.0 * sub_dt)
            self.player_y += self.player_vy * sub_dt
            if ch_rel_x <= wcfg.swing_detach_rel_x or self.attach_elapsed_s >= wcfg.swing_max_attach_s:
                self.grapple_phase = "IDLE"
                self.attached_ch = None
                self._apply_swing_launch(manual=False)
        else:
            self.player_y, self.player_vy = predict_ballistic_y(
                self.player_y,
                self.player_vy,
                sub_dt,
                self._flight_gravity_px_s2,
                wcfg.max_fall_vy_px_s,
            )

        if self.player_y < wcfg.ceiling_y:
            self.player_y = wcfg.ceiling_y
            self.player_vy = max(0.0, self.player_vy)

        # 4. Ground landing & cliff death
        if not self.on_ground and self.player_vy >= 0.0 and self._has_ground_at(self.world_x):
            if self.player_y >= floor_y:
                self.player_y = floor_y
                self.player_vy = 0.0
                self.on_ground = True
                self._flight_gravity_px_s2 = wcfg.gravity_px_s2
                if self.grapple_phase in ("EXTENDING", "ATTACHED"):
                    self.grapple_phase = "IDLE"
                    self.attached_ch = None

        if self.player_y >= wcfg.pit_death_y:
            self.done = True
            self.death_cause = (
                "fell_in_cliff_after_grapple"
                if (self.grapple_phase in ("EXTENDING", "ATTACHED") or self.ever_grappled_air)
                else "fell_in_cliff"
            )
            return

        if self.on_ground:
            self.ever_grappled_air = False

        # 5. Claw ray extension & chandelier catch
        if self.grapple_phase == "EXTENDING":
            self.extend_elapsed_s += sub_dt
            lag_s = (wcfg.second_grapple_lag_s if self.grapples == 2 and wcfg.second_grapple_lag_s is not None
                     else wcfg.grapple_lag_s)
            if self.extend_elapsed_s > lag_s:
                x_hand = float(vcfg.ref_player_x) + wcfg.hand_dx_px
                dx_claw = wcfg.claw_vx_px_s * (self.extend_elapsed_s - lag_s)
                self.claw_screen_x = x_hand + dx_claw
                self.claw_screen_y = self.player_y - wcfg.hand_dy_px - wcfg.claw_slope * dx_claw
                for ch in self._chandeliers:
                    cx1 = float(vcfg.ref_player_x) + (ch.world_x1 - self.world_x)
                    cx2 = float(vcfg.ref_player_x) + (ch.world_x2 - self.world_x)
                    ch_w = max(40.0, cx2 - cx1)
                    ch_h = max(40.0, ch.y2 - ch.y1)
                    if (
                        (ch.y1 + 0.12 * ch_h) <= self.claw_screen_y <= (ch.y1 + 0.65 * ch_h)
                        and (cx1 + 0.10 * ch_w) <= self.claw_screen_x <= (cx2 - 0.12 * ch_w)
                    ):
                        self.grapple_phase = "ATTACHED"
                        self.attached_ch = ch
                        self.attach_elapsed_s = 0.0
                        self._flight_gravity_px_s2 = wcfg.gravity_px_s2
                        # Taut rope arrests high downward speed upon chandelier catch
                        self.player_vy = min(self.player_vy, 250.0)
                        break
                if self.grapple_phase == "EXTENDING" and (
                    dx_claw > wcfg.claw_max_dx_px or self.claw_screen_y < wcfg.claw_min_y
                ):
                    self.grapple_phase = "IDLE"
                    self.grapple_whiffs += 1

        # 6. Collectibles & obstacles
        px1 = self.world_x - 16.0
        px2 = self.world_x + 16.0
        py1 = self.player_y - 48.0
        py2 = self.player_y - 2.0

        for c in self._collectibles_in_x_range(px1 - 12.0, px2 + 12.0):
            if c.cid in self._collected_ids:
                continue
            if c.world_x2 >= (px1 - 12.0) and c.world_x1 <= (px2 + 12.0) and c.y2 >= (py1 - 12.0) and c.y1 <= (py2 + 12.0):
                self._collected_ids.add(c.cid)
                self._collect(c)

        if self.t >= self.invuln_until_t:
            for ob in self._obstacles:
                if ob.world_x2 < px1:
                    continue
                if ob.world_x1 > px2:
                    break
                if ob.y2 >= py1 and ob.y1 <= py2:
                    if self.shield_active:
                        self.shield_active = False
                        self.invuln_until_t = self.t + 0.40
                    else:
                        self.hp_ratio -= wcfg.damage_hp
                        self.damage_hits += 1
                        self.invuln_until_t = self.t + wcfg.invuln_s
                        if self.hp_ratio <= 0.0:
                            self.hp_ratio = 0.0
                            self.done = True
                            self.death_cause = (
                                "hit_laser_hp_zero" if ob.kind == "laser" else "hit_table_hp_zero"
                            )
                    break

        if self.t >= wcfg.max_episode_s and not self.done:
            self.done = True
            self.death_cause = "time_limit"

    def step(self, dt: float, desired_space_down: bool) -> SimStepResult:
        if self.done:
            return SimStepResult(
                done=True,
                death_cause=self.death_cause,
                t=self.t,
                distance_m=self.distance_m,
                hp_ratio=self.hp_ratio,
                damage_hits=self.damage_hits,
                grapple_whiffs=self.grapple_whiffs,
            )

        rising = desired_space_down and not self.prev_space_down
        self.prev_space_down = desired_space_down

        n_sub = max(1, int(math.ceil(dt / self._wcfg.substep_max_s)))
        sub_dt = dt / n_sub
        for i in range(n_sub):
            self._step_sub(sub_dt, desired_space_down, rising and i == 0)
            if self.done:
                break

        return SimStepResult(
            done=self.done,
            death_cause=self.death_cause,
            t=self.t,
            distance_m=self.distance_m,
            hp_ratio=self.hp_ratio,
            damage_hits=self.damage_hits,
            grapple_whiffs=self.grapple_whiffs,
        )

    def observe(self) -> FramePerception:
        """Project continuous world state into ``FramePerception`` matching ``VisionDetector``."""
        vcfg = self._vcfg
        ncfg = self._ncfg
        rng = self._noise_rng
        clip_x1 = float(vcfg.playfield_x1 + 4)  # 372
        clip_x2 = float(vcfg.playfield_x2 - 4)  # 908
        ref_x = float(vcfg.ref_player_x)
        floor_y = float(vcfg.floor_surface_y)

        # Clipped cliffs in playfield
        vis_cliffs: list[CliffSegment] = []
        next_cliff_dist: float | None = None
        for c in self._cliffs:
            sx1 = ref_x + (c.world_x1 - self.world_x)
            sx2 = ref_x + (c.world_x2 - self.world_x)
            if sx2 < clip_x1 or sx1 > clip_x2:
                continue
            cx1 = int(max(clip_x1, round(sx1)))
            cx2 = int(min(clip_x2, round(sx2)))
            if cx2 <= cx1:
                continue
            vis_cliffs.append(CliffSegment(x1=cx1, x2=cx2))
            if sx1 <= ref_x <= sx2:
                next_cliff_dist = 0.0
            elif sx1 > ref_x:
                d = float(cx1 - vcfg.ref_player_x)
                if next_cliff_dist is None or d < next_cliff_dist:
                    next_cliff_dist = d

        # Clipped obstacles (dist_px = left edge - ref_x, matching detector.py)
        vis_obs: list[Obstacle] = []
        for ob in self._obstacles:
            sx1 = ref_x + (ob.world_x1 - self.world_x)
            sx2 = ref_x + (ob.world_x2 - self.world_x)
            if sx2 < clip_x1 or sx1 > clip_x2:
                continue
            bx1 = int(max(clip_x1, round(sx1)))
            bx2 = int(min(clip_x2, round(sx2)))
            if bx2 <= bx1:
                continue
            bbox = BBox(bx1, int(round(ob.y1)), bx2, int(round(ob.y2)))
            vis_obs.append(Obstacle(kind=ob.kind, bbox=bbox, dist_px=float(bbox.x1 - vcfg.ref_player_x)))

        # Clipped chandeliers (dist_px = bbox.cx - ref_x, matching detector.py)
        vis_chs: list[Chandelier] = []
        for ch in self._chandeliers:
            sx1 = ref_x + (ch.world_x1 - self.world_x)
            sx2 = ref_x + (ch.world_x2 - self.world_x)
            if sx2 < clip_x1 or sx1 > clip_x2:
                continue
            bx1 = int(max(clip_x1, round(sx1)))
            bx2 = int(min(clip_x2, round(sx2)))
            if (bx2 - bx1) < 35:
                continue
            bbox = BBox(bx1, int(round(ch.y1)), bx2, int(round(ch.y2)))
            vis_chs.append(
                Chandelier(
                    bbox=bbox,
                    anchor_x=bbox.cx,
                    anchor_y=float(bbox.y2),
                    dist_px=bbox.cx - ref_x,
                )
            )

        # Clipped collectibles
        vis_cols: list[Collectible] = []
        for col in self._collectibles_in_x_range(clip_x1 - ref_x + self.world_x, clip_x2 - ref_x + self.world_x):
            if col.cid in self._collected_ids:
                continue
            sx1 = ref_x + (col.world_x1 - self.world_x)
            sx2 = ref_x + (col.world_x2 - self.world_x)
            if sx2 < clip_x1 or sx1 > clip_x2:
                continue
            bx1 = int(max(clip_x1, round(sx1)))
            bx2 = int(min(clip_x2, round(sx2)))
            if bx2 <= bx1:
                continue
            vis_cols.append(
                Collectible(
                    kind=col.kind,
                    bbox=BBox(bx1, int(round(col.y1)), bx2, int(round(col.y2))),
                )
            )

        # Player detection + optional somersault bbox.y2 curl around true CoM cy
        has_ground = self._has_ground_at(self.world_x)
        detected = True
        if ncfg.enabled and ncfg.dropout_prob > 0.0 and rng.random() < ncfg.dropout_prob:
            detected = False

        if not detected:
            player_state = PlayerState(
                detected=False,
                bbox=None,
                feet_y=None,
                on_ground=False,
                shielded=self.shield_active,
            )
        else:
            half_h = 27.5
            true_cy = self.player_y - half_h
            if ncfg.enabled and not self.on_ground:
                if ncfg.glitch_spike_prob > 0.0 and rng.random() < ncfg.glitch_spike_prob:
                    y2_obs = int(round(floor_y))
                    y1_obs = y2_obs - 55
                else:
                    curl = rng.uniform(-ncfg.somersault_curl_px, 6.0)
                    y2_obs = int(round(max(float(vcfg.player_y1 + 20), min(float(vcfg.player_y2), self.player_y + curl))))
                    y1_obs = int(round(max(float(vcfg.player_y1), 2.0 * true_cy - y2_obs)))
                    if y2_obs <= y1_obs + 12:
                        y1_obs = max(vcfg.player_y1, y2_obs - 24)
            else:
                y2_obs = int(round(max(float(vcfg.player_y1 + 20), min(float(vcfg.player_y2), self.player_y))))
                y1_obs = int(round(max(float(vcfg.player_y1), y2_obs - 55)))
            feet_obs = float(min(int(floor_y), y2_obs))
            p_bbox = BBox(vcfg.ref_player_x - 20, y1_obs, vcfg.ref_player_x + 20, y2_obs)
            player_state = PlayerState(
                detected=True,
                bbox=p_bbox,
                feet_y=feet_obs,
                on_ground=has_ground and feet_obs >= (floor_y - vcfg.on_ground_tol_y),
                shielded=self.shield_active,
            )

        return FramePerception(
            state=GameState.PLAYING,
            hp_ratio=max(0.0, min(1.0, self.hp_ratio)),
            player=player_state,
            has_ground_under_player=has_ground,
            cliffs=tuple(vis_cliffs),
            next_cliff_dist_px=next_cliff_dist,
            obstacles=tuple(vis_obs),
            chandeliers=tuple(vis_chs),
            collectibles=tuple(vis_cols),
            infer_ms=1.0,
            is_rush=False,
            is_transition=False,
        )
