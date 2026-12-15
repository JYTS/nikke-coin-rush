"""Configuration dataclasses, TOML loading, and validation."""

from __future__ import annotations

import logging
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from coinrush.bot.config import BotConfig, lamp_planning_mode, lamp_strategy, rush_planning_mode
from coinrush.vision.config import VisionConfig


logger = logging.getLogger(__name__)


@dataclass
class WindowConfig:
    process_name: str = "nikke.exe"
    title_exact: str | None = None


@dataclass
class CaptureConfig:
    fps: int = 30
    jpeg_quality: int = 90
    out_w: int = 1280
    out_h: int = 720


@dataclass
class HotkeysConfig:
    toggle: str = "f8"
    stop: str = "f9"


@dataclass
class HumanizerConfig:
    enabled: bool = True
    reaction_mean_ms: float = 60.0
    reaction_sd_ms: float = 15.0
    reaction_min_ms: float = 25.0
    reaction_max_ms: float = 120.0
    tap_mean_ms: float = 70.0
    tap_sd_ms: float = 15.0
    tap_min_ms: float = 40.0
    tap_max_ms: float = 120.0
    hold_jitter_sd: float = 0.04
    hold_jitter_max: float = 0.10


@dataclass
class RecordingConfig:
    dir: str = "recordings"
    queue_size: int = 120


@dataclass
class AppConfig:
    window: WindowConfig = field(default_factory=WindowConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    hotkeys: HotkeysConfig = field(default_factory=HotkeysConfig)
    humanizer: HumanizerConfig = field(default_factory=HumanizerConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    bot: BotConfig = field(default_factory=BotConfig)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_config_path(explicit_path: str | Path | None = None) -> Path | None:
    """Resolve config.toml from explicit path, CWD, or repo root."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")
        return p

    cwd_cfg = Path.cwd() / "config.toml"
    if cwd_cfg.is_file():
        return cwd_cfg

    root_cfg = _repo_root() / "config.toml"
    if root_cfg.is_file():
        return root_cfg

    return None


def validate_config(cfg: AppConfig) -> None:
    """Validate configuration constraints; raise ValueError on invalid values."""
    if not cfg.window.process_name.strip():
        raise ValueError("window.process_name must not be empty")

    if cfg.capture.fps <= 0:
        raise ValueError("capture.fps must be > 0")
    if not (1 <= cfg.capture.jpeg_quality <= 100):
        raise ValueError("capture.jpeg_quality must be in 1..100")
    if cfg.capture.out_w <= 0 or cfg.capture.out_h <= 0:
        raise ValueError("capture.out_w and capture.out_h must be > 0")

    toggle = cfg.hotkeys.toggle.strip().lower()
    stop = cfg.hotkeys.stop.strip().lower()
    if not toggle or not stop:
        raise ValueError("hotkeys.toggle and hotkeys.stop must not be empty")
    if toggle == stop:
        raise ValueError("hotkeys.toggle and hotkeys.stop must be different")

    h = cfg.humanizer
    float_fields = (
        ("reaction_mean_ms", h.reaction_mean_ms),
        ("reaction_sd_ms", h.reaction_sd_ms),
        ("reaction_min_ms", h.reaction_min_ms),
        ("reaction_max_ms", h.reaction_max_ms),
        ("tap_mean_ms", h.tap_mean_ms),
        ("tap_sd_ms", h.tap_sd_ms),
        ("tap_min_ms", h.tap_min_ms),
        ("tap_max_ms", h.tap_max_ms),
        ("hold_jitter_sd", h.hold_jitter_sd),
        ("hold_jitter_max", h.hold_jitter_max),
    )
    for fname, fval in float_fields:
        if not math.isfinite(fval):
            raise ValueError(f"humanizer.{fname} must be finite")

    if h.reaction_mean_ms < 0 or h.reaction_min_ms < 0 or h.reaction_sd_ms < 0:
        raise ValueError("humanizer reaction timing must be >= 0")
    if h.reaction_min_ms > h.reaction_max_ms:
        raise ValueError("humanizer reaction_min_ms must be <= reaction_max_ms")
    if h.tap_mean_ms < 0 or h.tap_min_ms < 0 or h.tap_sd_ms < 0:
        raise ValueError("humanizer tap timing must be >= 0")
    if h.tap_min_ms > h.tap_max_ms:
        raise ValueError("humanizer tap_min_ms must be <= tap_max_ms")
    if h.hold_jitter_sd < 0 or h.hold_jitter_max < 0:
        raise ValueError("humanizer hold_jitter_sd and hold_jitter_max must be >= 0")

    if not cfg.recording.dir.strip():
        raise ValueError("recording.dir must not be empty")
    if cfg.recording.queue_size <= 0:
        raise ValueError("recording.queue_size must be > 0")

    v = cfg.vision
    w_lim, h_lim = cfg.capture.out_w, cfg.capture.out_h
    if not (0 <= v.playfield_x1 < v.playfield_x2 <= w_lim):
        raise ValueError("vision playfield_x1/x2 out of bounds")
    if not (v.playfield_x1 <= v.hp_x1 < v.hp_x2 <= v.playfield_x2 and 0 <= v.hp_y1 < v.hp_y2 <= h_lim):
        raise ValueError("vision hp ROI out of bounds")
    if not (0 <= v.floor_y1 < v.floor_y2 <= h_lim and 0 <= v.floor_surface_y <= h_lim):
        raise ValueError("vision floor_y1/y2 or floor_surface_y out of bounds")
    if not (
        v.playfield_x1 <= v.player_x1 < v.player_x2 <= v.playfield_x2
        and 0 <= v.player_y1 < v.player_y2 <= h_lim
    ):
        raise ValueError("vision player ROI out of bounds")
    if not (v.player_x1 <= v.ref_player_x <= v.player_x2):
        raise ValueError("vision.ref_player_x must lie within player_x1..player_x2")
    if not (0 <= v.chandelier_y1 < v.chandelier_y2 <= h_lim):
        raise ValueError("vision chandelier_y1/y2 out of bounds")
    if v.min_cliff_width <= 0 or v.floor_close_width <= 0 or v.on_ground_tol_y < 0:
        raise ValueError("vision widths/tolerances invalid")
    if not math.isfinite(v.loading_std_threshold) or v.loading_std_threshold <= 0:
        raise ValueError("vision.loading_std_threshold must be finite and > 0")
    for fname, fval in (
        ("settlement_white_frac", v.settlement_white_frac),
        ("countdown_box_frac", v.countdown_box_frac),
    ):
        if not math.isfinite(fval) or not (0.0 < fval <= 1.0):
            raise ValueError(f"vision.{fname} must be in (0, 1]")

    b = cfg.bot
    bot_floats = (
        ("default_vx_px_s", b.default_vx_px_s),
        ("min_vx_px_s", b.min_vx_px_s),
        ("max_vx_px_s", b.max_vx_px_s),
        ("vx_ema_alpha", b.vx_ema_alpha),
        ("gravity_px_s2", b.gravity_px_s2),
        ("max_fall_vy_px_s", b.max_fall_vy_px_s),
        ("grounded_y_min", b.grounded_y_min),
        ("obs_jump_ttc_s", b.obs_jump_ttc_s),
        ("obs_jump_min_px", b.obs_jump_min_px),
        ("obs_jump_max_px", b.obs_jump_max_px),
        ("cliff_jump_ttc_s", b.cliff_jump_ttc_s),
        ("cliff_jump_min_px", b.cliff_jump_min_px),
        ("cliff_jump_max_px", b.cliff_jump_max_px),
        ("jump_cooldown_s", b.jump_cooldown_s),
        ("grapple_after_jump_min_s", b.grapple_after_jump_min_s),
        ("grapple_release_cooldown_s", b.grapple_release_cooldown_s),
        ("grapple_approach_lead_s", b.grapple_approach_lead_s),
        ("grapple_min_dist_px", b.grapple_min_dist_px),
        ("grapple_max_dist_px", b.grapple_max_dist_px),
        ("grapple_vx_lead_s", b.grapple_vx_lead_s),
        ("grapple_vy_lead_s", b.grapple_vy_lead_s),
        ("grapple_min_player_y", b.grapple_min_player_y),
        ("grapple_max_player_y", b.grapple_max_player_y),
        ("grapple_min_hold_s", b.grapple_min_hold_s),
        ("grapple_max_hold_s", b.grapple_max_hold_s),
        ("grapple_travel_px", b.grapple_travel_px),
        ("grapple_ceiling_y", b.grapple_ceiling_y),
        ("grapple_claw_vx_px_s", b.grapple_claw_vx_px_s),
        ("grapple_input_lag_s", b.grapple_input_lag_s),
        ("grapple_hand_dx_px", b.grapple_hand_dx_px),
        ("grapple_hand_dy_px", b.grapple_hand_dy_px),
        ("grapple_ray_max_dist_px", b.grapple_ray_max_dist_px),
        ("grapple_safe_catch_y", b.grapple_safe_catch_y),
        ("tap_mean_ms", b.tap_mean_ms),
        ("tap_sd_ms", b.tap_sd_ms),
        ("tap_min_ms", b.tap_min_ms),
        ("tap_max_ms", b.tap_max_ms),
        ("dist_jitter_px", b.dist_jitter_px),
        ("hold_jitter_s", b.hold_jitter_s),
        ("pickup_min_px", b.pickup_min_px),
        ("pickup_max_px", b.pickup_max_px),
        ("pickup_max_cy", b.pickup_max_cy),
        ("pickup_clear_ahead_px", b.pickup_clear_ahead_px),
        ("coin_jump_clear_ahead_px", b.coin_jump_clear_ahead_px),
        ("clip_seconds", b.clip_seconds),
        ("restart_delay_s", b.restart_delay_s),
        ("restart_retry_s", b.restart_retry_s),
    )
    for fname, fval in bot_floats:
        if not math.isfinite(fval):
            raise ValueError(f"bot.{fname} must be finite")
    if b.target_fps <= 0:
        raise ValueError("bot.target_fps must be > 0")
    if not (0.0 < b.vx_ema_alpha <= 1.0):
        raise ValueError("bot.vx_ema_alpha must be in (0, 1]")
    if not (0.0 < b.min_vx_px_s <= b.default_vx_px_s <= b.max_vx_px_s):
        raise ValueError("bot vx bounds must satisfy 0 < min <= default <= max")
    if b.gravity_px_s2 <= 0 or b.max_fall_vy_px_s <= 0:
        raise ValueError("bot.gravity_px_s2 and max_fall_vy_px_s must be > 0")
    if not (0.0 <= b.grounded_y_min <= h_lim):
        raise ValueError("bot.grounded_y_min out of bounds")
    if b.obs_jump_ttc_s <= 0 or b.cliff_jump_ttc_s <= 0 or b.grapple_travel_px <= 0:
        raise ValueError("bot ttc and grapple_travel_px must be > 0")
    if (
        b.jump_cooldown_s < 0
        or b.grapple_after_jump_min_s < 0
        or b.grapple_release_cooldown_s < 0
        or b.grapple_approach_lead_s < 0
        or b.grapple_vx_lead_s < 0
        or b.grapple_vy_lead_s < 0
    ):
        raise ValueError("bot cooldown and lead seconds must be >= 0")
    if b.obs_jump_min_px > b.obs_jump_max_px or b.cliff_jump_min_px > b.cliff_jump_max_px:
        raise ValueError("bot jump px min must be <= max")
    if b.grapple_min_dist_px > b.grapple_max_dist_px or b.grapple_min_player_y > b.grapple_max_player_y:
        raise ValueError("bot grapple bounds min must be <= max")
    if b.grapple_claw_vx_px_s <= 0:
        raise ValueError("bot.grapple_claw_vx_px_s must be > 0")
    if not (0.0 <= b.grapple_input_lag_s < 0.16):
        raise ValueError("bot.grapple_input_lag_s must be in [0, 0.16)")
    if b.grapple_hand_dx_px < 0 or b.grapple_hand_dy_px < 0:
        raise ValueError("bot.grapple_hand_dx_px and grapple_hand_dy_px must be >= 0")
    if b.grapple_ray_max_dist_px < b.grapple_min_dist_px:
        raise ValueError("bot.grapple_ray_max_dist_px must be >= grapple_min_dist_px")
    if not (b.grapple_min_player_y <= b.grapple_safe_catch_y <= h_lim):
        raise ValueError("bot.grapple_safe_catch_y out of bounds")
    if not (0.0 <= b.grapple_min_hold_s <= b.grapple_max_hold_s):
        raise ValueError("bot grapple hold bounds invalid")
    if not (0.0 <= b.tap_min_ms <= b.tap_mean_ms <= b.tap_max_ms) or b.tap_sd_ms < 0:
        raise ValueError("bot tap timing bounds invalid")
    if b.dist_jitter_px < 0 or b.hold_jitter_s < 0:
        raise ValueError("bot jitter values must be >= 0")
    if b.pickup_min_px > b.pickup_max_px or b.pickup_clear_ahead_px < 0 or b.coin_jump_clear_ahead_px < 0:
        raise ValueError("bot pickup and safe-coin bounds invalid")
    if b.clip_seconds <= 0:
        raise ValueError("bot.clip_seconds must be > 0")
    if b.max_runs < 0 or b.max_events_per_run < 0:
        raise ValueError("bot.max_runs and bot.max_events_per_run must be >= 0")
    if b.restart_delay_s < 0.2 or b.restart_retry_s < 0.5:
        raise ValueError("bot.restart_delay_s must be >= 0.2 and restart_retry_s >= 0.5")


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from TOML file (falling back to defaults) and validate."""
    resolved = resolve_config_path(path)
    if resolved is None:
        cfg = AppConfig()
        validate_config(cfg)
        return cfg

    with resolved.open("rb") as f:
        raw = tomllib.load(f)

    def _section(name: str) -> dict:
        sec = raw.get(name, {})
        if not isinstance(sec, dict):
            raise ValueError(f"Config section [{name}] must be a table")
        return sec

    win_raw = _section("window")
    title_exact = win_raw.get("title_exact")
    if title_exact is not None and not isinstance(title_exact, str):
        raise ValueError("window.title_exact must be a string")
    if isinstance(title_exact, str) and not title_exact.strip():
        title_exact = None

    window_cfg = WindowConfig(
        process_name=str(win_raw.get("process_name", "nikke.exe")),
        title_exact=title_exact,
    )

    cap_raw = _section("capture")
    capture_cfg = CaptureConfig(
        fps=int(cap_raw.get("fps", 30)),
        jpeg_quality=int(cap_raw.get("jpeg_quality", 90)),
        out_w=int(cap_raw.get("out_w", 1280)),
        out_h=int(cap_raw.get("out_h", 720)),
    )

    hk_raw = _section("hotkeys")
    hotkeys_cfg = HotkeysConfig(
        toggle=str(hk_raw.get("toggle", "f8")).strip().lower(),
        stop=str(hk_raw.get("stop", "f9")).strip().lower(),
    )

    hum_raw = _section("humanizer")
    humanizer_cfg = HumanizerConfig(
        enabled=bool(hum_raw.get("enabled", True)),
        reaction_mean_ms=float(hum_raw.get("reaction_mean_ms", 60.0)),
        reaction_sd_ms=float(hum_raw.get("reaction_sd_ms", 15.0)),
        reaction_min_ms=float(hum_raw.get("reaction_min_ms", 25.0)),
        reaction_max_ms=float(hum_raw.get("reaction_max_ms", 120.0)),
        tap_mean_ms=float(hum_raw.get("tap_mean_ms", 70.0)),
        tap_sd_ms=float(hum_raw.get("tap_sd_ms", 15.0)),
        tap_min_ms=float(hum_raw.get("tap_min_ms", 40.0)),
        tap_max_ms=float(hum_raw.get("tap_max_ms", 120.0)),
        hold_jitter_sd=float(hum_raw.get("hold_jitter_sd", 0.04)),
        hold_jitter_max=float(hum_raw.get("hold_jitter_max", 0.10)),
    )

    rec_raw = _section("recording")
    recording_cfg = RecordingConfig(
        dir=str(rec_raw.get("dir", "recordings")),
        queue_size=int(rec_raw.get("queue_size", 120)),
    )

    vis_raw = _section("vision")
    vis_defaults = VisionConfig()
    vision_cfg = VisionConfig(
        playfield_x1=int(vis_raw.get("playfield_x1", vis_defaults.playfield_x1)),
        playfield_x2=int(vis_raw.get("playfield_x2", vis_defaults.playfield_x2)),
        hp_x1=int(vis_raw.get("hp_x1", vis_defaults.hp_x1)),
        hp_y1=int(vis_raw.get("hp_y1", vis_defaults.hp_y1)),
        hp_x2=int(vis_raw.get("hp_x2", vis_defaults.hp_x2)),
        hp_y2=int(vis_raw.get("hp_y2", vis_defaults.hp_y2)),
        floor_y1=int(vis_raw.get("floor_y1", vis_defaults.floor_y1)),
        floor_y2=int(vis_raw.get("floor_y2", vis_defaults.floor_y2)),
        floor_surface_y=int(vis_raw.get("floor_surface_y", vis_defaults.floor_surface_y)),
        min_cliff_width=int(vis_raw.get("min_cliff_width", vis_defaults.min_cliff_width)),
        floor_close_width=int(vis_raw.get("floor_close_width", vis_defaults.floor_close_width)),
        player_x1=int(vis_raw.get("player_x1", vis_defaults.player_x1)),
        player_x2=int(vis_raw.get("player_x2", vis_defaults.player_x2)),
        player_y1=int(vis_raw.get("player_y1", vis_defaults.player_y1)),
        player_y2=int(vis_raw.get("player_y2", vis_defaults.player_y2)),
        ref_player_x=int(vis_raw.get("ref_player_x", vis_defaults.ref_player_x)),
        on_ground_tol_y=int(vis_raw.get("on_ground_tol_y", vis_defaults.on_ground_tol_y)),
        chandelier_y1=int(vis_raw.get("chandelier_y1", vis_defaults.chandelier_y1)),
        chandelier_y2=int(vis_raw.get("chandelier_y2", vis_defaults.chandelier_y2)),
        loading_std_threshold=float(vis_raw.get("loading_std_threshold", vis_defaults.loading_std_threshold)),
        settlement_white_frac=float(vis_raw.get("settlement_white_frac", vis_defaults.settlement_white_frac)),
        countdown_box_frac=float(vis_raw.get("countdown_box_frac", vis_defaults.countdown_box_frac)),
        enable_provisional_pickups=bool(
            vis_raw.get("enable_provisional_pickups", vis_defaults.enable_provisional_pickups)
        ),
    )

    bot_raw = _section("bot")
    bd = BotConfig()
    raw_lamp_planning = bot_raw.get("lamp_planning", bd.lamp_planning)
    planning_mode = lamp_planning_mode(raw_lamp_planning)
    if raw_lamp_planning != planning_mode:
        logger.warning("无效的 bot.lamp_planning %r，使用原策略", raw_lamp_planning)
    raw_lamp_strategy = bot_raw.get("lamp_strategy", bd.lamp_strategy)
    strategy = lamp_strategy(raw_lamp_strategy)
    if raw_lamp_strategy != strategy:
        logger.warning("无效的 bot.lamp_strategy %r，使用 route", raw_lamp_strategy)
    raw_rush_planning = bot_raw.get("rush_planning", bd.rush_planning)
    rush_mode = rush_planning_mode(raw_rush_planning)
    if raw_rush_planning != rush_mode:
        logger.warning("无效的 bot.rush_planning %r，已关闭 RUSH 预测", raw_rush_planning)
    bot_cfg = BotConfig(
        target_fps=int(bot_raw.get("target_fps", bd.target_fps)),
        default_vx_px_s=float(bot_raw.get("default_vx_px_s", bd.default_vx_px_s)),
        min_vx_px_s=float(bot_raw.get("min_vx_px_s", bd.min_vx_px_s)),
        max_vx_px_s=float(bot_raw.get("max_vx_px_s", bd.max_vx_px_s)),
        vx_ema_alpha=float(bot_raw.get("vx_ema_alpha", bd.vx_ema_alpha)),
        gravity_px_s2=float(bot_raw.get("gravity_px_s2", bd.gravity_px_s2)),
        max_fall_vy_px_s=float(bot_raw.get("max_fall_vy_px_s", bd.max_fall_vy_px_s)),
        grounded_y_min=float(bot_raw.get("grounded_y_min", bd.grounded_y_min)),
        obs_jump_ttc_s=float(bot_raw.get("obs_jump_ttc_s", bd.obs_jump_ttc_s)),
        obs_jump_min_px=float(bot_raw.get("obs_jump_min_px", bd.obs_jump_min_px)),
        obs_jump_max_px=float(bot_raw.get("obs_jump_max_px", bd.obs_jump_max_px)),
        cliff_jump_ttc_s=float(bot_raw.get("cliff_jump_ttc_s", bd.cliff_jump_ttc_s)),
        cliff_jump_min_px=float(bot_raw.get("cliff_jump_min_px", bd.cliff_jump_min_px)),
        cliff_jump_max_px=float(bot_raw.get("cliff_jump_max_px", bd.cliff_jump_max_px)),
        jump_cooldown_s=float(bot_raw.get("jump_cooldown_s", bd.jump_cooldown_s)),
        grapple_after_jump_min_s=float(bot_raw.get("grapple_after_jump_min_s", bd.grapple_after_jump_min_s)),
        grapple_release_cooldown_s=float(bot_raw.get("grapple_release_cooldown_s", bd.grapple_release_cooldown_s)),
        grapple_approach_lead_s=float(bot_raw.get("grapple_approach_lead_s", bd.grapple_approach_lead_s)),
        grapple_min_dist_px=float(bot_raw.get("grapple_min_dist_px", bd.grapple_min_dist_px)),
        grapple_max_dist_px=float(bot_raw.get("grapple_max_dist_px", bd.grapple_max_dist_px)),
        grapple_vx_lead_s=float(bot_raw.get("grapple_vx_lead_s", bd.grapple_vx_lead_s)),
        grapple_vy_lead_s=float(bot_raw.get("grapple_vy_lead_s", bd.grapple_vy_lead_s)),
        grapple_min_player_y=float(bot_raw.get("grapple_min_player_y", bd.grapple_min_player_y)),
        grapple_max_player_y=float(bot_raw.get("grapple_max_player_y", bd.grapple_max_player_y)),
        grapple_min_hold_s=float(bot_raw.get("grapple_min_hold_s", bd.grapple_min_hold_s)),
        grapple_max_hold_s=float(bot_raw.get("grapple_max_hold_s", bd.grapple_max_hold_s)),
        grapple_travel_px=float(bot_raw.get("grapple_travel_px", bd.grapple_travel_px)),
        grapple_ceiling_y=float(bot_raw.get("grapple_ceiling_y", bd.grapple_ceiling_y)),
        grapple_claw_vx_px_s=float(bot_raw.get("grapple_claw_vx_px_s", bd.grapple_claw_vx_px_s)),
        grapple_input_lag_s=float(bot_raw.get("grapple_input_lag_s", bd.grapple_input_lag_s)),
        grapple_hand_dx_px=float(bot_raw.get("grapple_hand_dx_px", bd.grapple_hand_dx_px)),
        grapple_hand_dy_px=float(bot_raw.get("grapple_hand_dy_px", bd.grapple_hand_dy_px)),
        grapple_ray_max_dist_px=float(bot_raw.get("grapple_ray_max_dist_px", bd.grapple_ray_max_dist_px)),
        grapple_safe_catch_y=float(bot_raw.get("grapple_safe_catch_y", bd.grapple_safe_catch_y)),
        tap_mean_ms=float(bot_raw.get("tap_mean_ms", bd.tap_mean_ms)),
        tap_sd_ms=float(bot_raw.get("tap_sd_ms", bd.tap_sd_ms)),
        tap_min_ms=float(bot_raw.get("tap_min_ms", bd.tap_min_ms)),
        tap_max_ms=float(bot_raw.get("tap_max_ms", bd.tap_max_ms)),
        dist_jitter_px=float(bot_raw.get("dist_jitter_px", bd.dist_jitter_px)),
        hold_jitter_s=float(bot_raw.get("hold_jitter_s", bd.hold_jitter_s)),
        enable_human_jitter=bool(bot_raw.get("enable_human_jitter", bd.enable_human_jitter)),
        jump_for_pickups=bool(bot_raw.get("jump_for_pickups", bd.jump_for_pickups)),
        jump_for_safe_coins=bool(bot_raw.get("jump_for_safe_coins", bd.jump_for_safe_coins)),
        coin_jump_clear_ahead_px=float(bot_raw.get("coin_jump_clear_ahead_px", bd.coin_jump_clear_ahead_px)),
        pickup_min_px=float(bot_raw.get("pickup_min_px", bd.pickup_min_px)),
        pickup_max_px=float(bot_raw.get("pickup_max_px", bd.pickup_max_px)),
        pickup_max_cy=float(bot_raw.get("pickup_max_cy", bd.pickup_max_cy)),
        pickup_clear_ahead_px=float(bot_raw.get("pickup_clear_ahead_px", bd.pickup_clear_ahead_px)),
        save_run_logs=bool(bot_raw.get("save_run_logs", bd.save_run_logs)),
        save_death_clip=bool(bot_raw.get("save_death_clip", bd.save_death_clip)),
        save_lamp_evidence=bool(bot_raw.get("save_lamp_evidence", bd.save_lamp_evidence)),
        lamp_planning=planning_mode,
        lamp_strategy=strategy,
        rush_planning=rush_mode,
        clip_seconds=float(bot_raw.get("clip_seconds", bd.clip_seconds)),
        auto_restart=bool(bot_raw.get("auto_restart", bd.auto_restart)),
        max_runs=int(bot_raw.get("max_runs", bd.max_runs)),
        restart_delay_s=float(bot_raw.get("restart_delay_s", bd.restart_delay_s)),
        restart_retry_s=float(bot_raw.get("restart_retry_s", bd.restart_retry_s)),
        save_event_clips=bool(bot_raw.get("save_event_clips", bd.save_event_clips)),
        max_events_per_run=int(bot_raw.get("max_events_per_run", bd.max_events_per_run)),
    )

    cfg = AppConfig(
        window=window_cfg,
        capture=capture_cfg,
        hotkeys=hotkeys_cfg,
        humanizer=humanizer_cfg,
        recording=recording_cfg,
        vision=vision_cfg,
        bot=bot_cfg,
    )
    validate_config(cfg)
    return cfg
