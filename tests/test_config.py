from __future__ import annotations

import math
from pathlib import Path

import pytest

from coinrush.config import AppConfig, load_config, resolve_config_path, validate_config


def test_default_config_is_valid() -> None:
    cfg = AppConfig()
    validate_config(cfg)
    assert cfg.window.process_name == "nikke.exe"
    assert cfg.capture.fps == 30
    assert cfg.capture.out_w == 1280
    assert cfg.capture.out_h == 720


def test_load_config_from_toml(tmp_path: Path) -> None:
    cfg_path = tmp_path / "custom.toml"
    cfg_path.write_text(
        """
[window]
process_name = "nikke_game.exe"
title_exact = ""

[capture]
fps = 60
jpeg_quality = 85

[hotkeys]
toggle = "F6"
stop = "F7"

[humanizer]
enabled = false
reaction_min_ms = 0.0
reaction_max_ms = 0.0
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.window.process_name == "nikke_game.exe"
    assert cfg.window.title_exact is None
    assert cfg.capture.fps == 60
    assert cfg.capture.jpeg_quality == 85
    assert cfg.hotkeys.toggle == "f6"
    assert cfg.hotkeys.stop == "f7"
    assert cfg.humanizer.enabled is False
    assert cfg.humanizer.reaction_min_ms == 0.0


def test_load_config_explicit_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: setattr(c.capture, "fps", 0),
        lambda c: setattr(c.capture, "jpeg_quality", 101),
        lambda c: setattr(c.capture, "jpeg_quality", 0),
        lambda c: setattr(c.hotkeys, "stop", c.hotkeys.toggle),
        lambda c: setattr(c.humanizer, "reaction_min_ms", 200.0),
        lambda c: setattr(c.humanizer, "tap_min_ms", 200.0),
        lambda c: setattr(c.humanizer, "reaction_mean_ms", -1.0),
        lambda c: setattr(c.humanizer, "tap_mean_ms", -1.0),
        lambda c: setattr(c.humanizer, "reaction_sd_ms", math.nan),
        lambda c: setattr(c.recording, "queue_size", 0),
    ],
)
def test_validate_config_rejects_invalid(mutator) -> None:
    cfg = AppConfig()
    mutator(cfg)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_load_config_rejects_non_string_title_exact_and_non_table_section(tmp_path: Path) -> None:
    bad_title = tmp_path / "bad_title.toml"
    bad_title.write_text("[window]\ntitle_exact = 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="title_exact"):
        load_config(bad_title)

    bad_section = tmp_path / "bad_sec.toml"
    bad_section.write_text('window = "not-a-table"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="table"):
        load_config(bad_section)


def test_resolve_config_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = tmp_path / "explicit.toml"
    explicit.write_text("[capture]\nfps = 45\n", encoding="utf-8")
    assert resolve_config_path(explicit) == explicit

    cwd_dir = tmp_path / "work"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    # Falls back to repo root config.toml when CWD lacks one
    fallback = resolve_config_path(None)
    assert fallback is not None and fallback.name == "config.toml"

    # Prefers CWD/config.toml when present
    local_cfg = cwd_dir / "config.toml"
    local_cfg.write_text("[capture]\nfps = 20\n", encoding="utf-8")
    assert resolve_config_path(None) == local_cfg


def test_bot_config_toml_load_and_validation(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bot.toml"
    cfg_path.write_text(
        "[bot]\ntarget_fps = 50\ndefault_vx_px_s = 600.0\ngrapple_vx_lead_s = 0.18\nenable_human_jitter = false\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.bot.target_fps == 50
    assert cfg.bot.default_vx_px_s == 600.0
    assert cfg.bot.grapple_vx_lead_s == pytest.approx(0.18)
    assert cfg.bot.enable_human_jitter is False

    bad_vx = AppConfig()
    bad_vx.bot.default_vx_px_s = 1000.0
    with pytest.raises(ValueError, match="vx"):
        validate_config(bad_vx)

    bad_alpha = AppConfig()
    bad_alpha.bot.vx_ema_alpha = 0.0
    with pytest.raises(ValueError, match="vx_ema_alpha"):
        validate_config(bad_alpha)

    bad_lead_neg = AppConfig()
    bad_lead_neg.bot.grapple_vx_lead_s = -0.1
    with pytest.raises(ValueError, match="cooldown and lead"):
        validate_config(bad_lead_neg)

    bad_lead_nan = AppConfig()
    bad_lead_nan.bot.grapple_vx_lead_s = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_config(bad_lead_nan)

    # C10 + C11 auto_restart, event blackbox, and high-score fields
    c10_path = tmp_path / "c10.toml"
    c10_path.write_text(
        "[bot]\nauto_restart = true\nmax_runs = 10\nrestart_delay_s = 1.5\n"
        "restart_retry_s = 3.0\nsave_event_clips = false\nmax_events_per_run = 4\n"
        "grapple_vy_lead_s = 0.08\njump_for_safe_coins = false\ncoin_jump_clear_ahead_px = 420.0\n",
        encoding="utf-8",
    )
    c10 = load_config(c10_path)
    assert c10.bot.auto_restart is True
    assert c10.bot.max_runs == 10
    assert c10.bot.restart_delay_s == pytest.approx(1.5)
    assert c10.bot.restart_retry_s == pytest.approx(3.0)
    assert c10.bot.save_event_clips is False
    assert c10.bot.max_events_per_run == 4
    assert c10.bot.grapple_vy_lead_s == pytest.approx(0.08)
    assert c10.bot.jump_for_safe_coins is False
    assert c10.bot.coin_jump_clear_ahead_px == pytest.approx(420.0)

    for field_name, bad_val in [
        ("max_runs", -1),
        ("max_events_per_run", -2),
        ("restart_delay_s", 0.1),
        ("restart_retry_s", 0.4),
        ("restart_delay_s", float("nan")),
        ("grapple_vy_lead_s", -0.05),
        ("grapple_vy_lead_s", float("nan")),
        ("coin_jump_clear_ahead_px", -10.0),
        ("coin_jump_clear_ahead_px", float("nan")),
        ("gravity_px_s2", 0.0),
        ("gravity_px_s2", float("nan")),
        ("max_fall_vy_px_s", -100.0),
        ("max_fall_vy_px_s", float("nan")),
        ("grapple_claw_vx_px_s", 0.0),
        ("grapple_claw_vx_px_s", float("nan")),
        ("grapple_input_lag_s", -0.01),
        ("grapple_input_lag_s", 0.20),
        ("grapple_hand_dx_px", -1.0),
        ("grapple_hand_dy_px", -1.0),
        ("grapple_ray_max_dist_px", 100.0),
        ("grapple_safe_catch_y", 200.0),
        ("grapple_safe_catch_y", 800.0),
    ]:
        bad_c10 = AppConfig()
        setattr(bad_c10.bot, field_name, bad_val)
        with pytest.raises(ValueError):
            validate_config(bad_c10)
