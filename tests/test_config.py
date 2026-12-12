from __future__ import annotations

from pathlib import Path

import pytest

from coinrush.config import AppConfig, load_config, validate_config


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
        lambda c: setattr(c.recording, "queue_size", 0),
    ],
)
def test_validate_config_rejects_invalid(mutator) -> None:
    cfg = AppConfig()
    mutator(cfg)
    with pytest.raises(ValueError):
        validate_config(cfg)
