from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from coinrush import cli, window
from coinrush.bot import guarded_run
from coinrush.config import AppConfig
from tests.test_bot_runner import _win


@pytest.mark.parametrize("change", ["source", "layout", "success_routes", "configuration"])
def test_guarded_version_and_configuration_pins(tmp_path, monkeypatch, change):
    source = tmp_path / "src" / "coinrush" / "bot" / "guarded_run.py"
    source.parent.mkdir(parents=True)
    source.write_text("approved_source", encoding="utf-8")
    (tmp_path / "run.py").touch()
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.setattr(guarded_run, "__file__", str(source))
    cfg = AppConfig()
    build_hash = guarded_run.guarded_build_sha256()
    config_hash = guarded_run.guarded_config_sha256(cfg)
    guarded_run.verify_guarded_build(cfg, build_hash, config_hash)

    if change == "source":
        source.write_text("changed_source", encoding="utf-8")
    elif change in ("layout", "success_routes"):
        library = tmp_path / "build" / {"layout": "lamp-layouts.json", "success_routes": "success-routes.json"}[change]
        library.parent.mkdir()
        library.write_text("{}", encoding="utf-8")
        if change == "success_routes":
            with pytest.raises(ValueError, match="不同"):
                guarded_run.verify_guarded_build(cfg, build_hash, config_hash)
            build_hash = guarded_run.guarded_build_sha256()
            library.write_text('{"routes":[]}', encoding="utf-8")
    else:
        cfg.bot = replace(cfg.bot, enable_human_jitter=not cfg.bot.enable_human_jitter)
    with pytest.raises(ValueError, match="不同"):
        guarded_run.verify_guarded_build(cfg, build_hash, config_hash)


@pytest.mark.parametrize("extra, code", [
    ([], 0), (["--auto-start"], 2), (["--max-runs", "1"], 2),
    (["--debug-window"], 2), (["--guarded-single-run", "301"], 2),
    (["--guarded-build-sha256", "wrong"], 2),
])
def test_cli_guarded_opt_in_reaches_runner_only_after_verification(monkeypatch, extra, code):
    cfg = AppConfig()
    target = _win()
    cfg_hash = guarded_run.guarded_config_sha256(cfg)
    build_hash = "0" * 64
    backend = Mock()
    probe = Mock()
    live = Mock(return_value=0)
    monkeypatch.setattr(cli, "load_config", lambda _path: cfg)
    monkeypatch.setattr(guarded_run, "guarded_build_sha256", lambda: build_hash)
    backend_factory = Mock(return_value=backend)
    monkeypatch.setattr(cli, "Win32WindowBackend", backend_factory)
    monkeypatch.setattr(cli, "find_game_window", lambda *_args: target)
    monkeypatch.setattr(cli, "GuardedWindowProbe", lambda *_args: probe)
    monkeypatch.setattr(cli, "run_live", live)

    args = [
        "run", "--guarded-single-run", "120", "--guarded-build-sha256", build_hash,
        "--guarded-config-sha256", cfg_hash, *extra,
    ]
    assert cli.main(args) == code
    if code == 0:
        assert live.call_args.args[4].is_active
        assert live.call_args.kwargs["guarded_probe"] is probe
        assert isinstance(live.call_args.kwargs["guarded_run"], guarded_run.GuardedSingleRun)
    else:
        backend_factory.assert_not_called()
        live.assert_not_called()


def test_guarded_window_uses_same_process_generation_and_known_integrity(monkeypatch):
    target = _win()
    backend = SimpleNamespace(
        _user32=Mock(), _kernel32=Mock(), _advapi32=Mock(),
        _query_exe_basename=lambda _pid: target.exe,
        _get_client_rect_screen=lambda _hwnd: target.client_rect_screen,
        foreground_hwnd=lambda: target.hwnd,
    )
    probe_class = window.GuardedWindowProbe
    identities = {target.pid: (10, 0x2000, False), window.os.getpid(): (20, 0x2000, False)}
    monkeypatch.setattr(probe_class, "_window_owner", lambda _self: (target.pid, 66))
    monkeypatch.setattr(probe_class, "_process_identity", lambda _self, pid: identities[pid])
    monkeypatch.setattr(probe_class, "_session_id", lambda *_args: 1)
    monkeypatch.setattr(probe_class, "_object_name", lambda *_args: "winsta0")
    monkeypatch.setattr(probe_class, "_interactive", lambda _self: True)
    backend._user32.IsIconic.return_value = False
    probe = probe_class(backend, target)
    assert probe.view() == target
    identities[target.pid] = (50, 0x2000, False)
    with pytest.raises(window.GuardedTargetError, match="进程身份或权限"):
        probe.view()
    identities[target.pid] = (50, 0x3000, True)
    with pytest.raises(window.GuardedTargetError, match="普通权限"):
        probe_class(backend, target)
    identities[window.os.getpid()] = (20, 0x3000, True)
    with pytest.raises(window.GuardedTargetError, match="普通权限"):
        probe_class(backend, target)
    identities[target.pid] = None
    with pytest.raises(window.GuardedTargetError, match="进程身份"):
        probe_class(backend, target)
