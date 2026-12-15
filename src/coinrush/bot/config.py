"""Decision policy and perception tracker configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


LampPlanningMode = Literal["off", "shadow", "active"]
LampStrategy = Literal["route", "rolling"]
LAMP_PLANNING_LABELS: dict[LampPlanningMode, str] = {
    "off": "原策略",
    "shadow": "仅评估",
    "active": "动态接灯（实验）",
}
RushPlanningMode = Literal["off", "shadow", "active"]
RUSH_PLANNING_LABELS: dict[RushPlanningMode, str] = {
    "off": "关闭",
    "shadow": "仅评估",
    "active": "RUSH预测实验",
}
LAMP_EXAMPLES_PER_ACTION = 8
LAMP_EXAMPLE_TEXT_LIMIT = 120


def lamp_planning_mode(value: object) -> LampPlanningMode:
    """Require an exact, explicit opt-in to dynamic control."""
    if value == "active":
        return "active"
    if value == "shadow":
        return "shadow"
    return "off"


def rush_planning_mode(value: object) -> RushPlanningMode:
    """Require an exact opt-in to RUSH prediction control."""
    return lamp_planning_mode(value)


def lamp_strategy(value: object) -> LampStrategy:
    return "rolling" if value == "rolling" else "route"


@dataclass
class BotConfig:
    target_fps: int = 60
    default_vx_px_s: float = 560.0
    min_vx_px_s: float = 420.0
    max_vx_px_s: float = 950.0
    vx_ema_alpha: float = 0.25
    gravity_px_s2: float = 3400.0
    max_fall_vy_px_s: float = 1350.0
    grounded_y_min: float = 495.0
    obs_jump_ttc_s: float = 0.28
    obs_jump_min_px: float = 105.0
    obs_jump_max_px: float = 230.0
    cliff_jump_ttc_s: float = 0.108
    cliff_jump_min_px: float = 55.0
    cliff_jump_max_px: float = 80.0
    jump_cooldown_s: float = 0.22
    grapple_after_jump_min_s: float = 0.105
    grapple_release_cooldown_s: float = 0.075
    grapple_approach_lead_s: float = 0.16
    grapple_min_dist_px: float = 165.0
    grapple_max_dist_px: float = 275.0
    grapple_vx_lead_s: float = 0.075
    grapple_vy_lead_s: float = 0.14
    grapple_min_player_y: float = 295.0
    grapple_max_player_y: float = 505.0
    grapple_min_hold_s: float = 0.25
    grapple_max_hold_s: float = 0.78
    grapple_travel_px: float = 345.0
    grapple_ceiling_y: float = 240.0
    grapple_claw_vx_px_s: float = 1900.0
    grapple_input_lag_s: float = 0.022
    grapple_hand_dx_px: float = 20.0
    grapple_hand_dy_px: float = 25.0
    grapple_ray_max_dist_px: float = 375.0
    grapple_safe_catch_y: float = 535.0
    tap_mean_ms: float = 95.0
    tap_sd_ms: float = 10.0
    tap_min_ms: float = 70.0
    tap_max_ms: float = 120.0
    dist_jitter_px: float = 8.0
    hold_jitter_s: float = 0.025
    enable_human_jitter: bool = True
    jump_for_pickups: bool = True
    jump_for_safe_coins: bool = True
    coin_jump_clear_ahead_px: float = 450.0
    pickup_min_px: float = 65.0
    pickup_max_px: float = 135.0
    pickup_max_cy: float = 485.0
    pickup_clear_ahead_px: float = 240.0
    save_run_logs: bool = True
    save_death_clip: bool = True
    clip_seconds: float = 3.5
    auto_restart: bool = False
    max_runs: int = 0
    restart_delay_s: float = 1.1
    restart_retry_s: float = 2.5
    save_event_clips: bool = True
    max_events_per_run: int = 8
    save_lamp_evidence: bool = True
    lamp_planning: LampPlanningMode = "shadow"
    rush_planning: RushPlanningMode = "shadow"
    lamp_strategy: LampStrategy = "route"
