from __future__ import annotations

from coinrush.config import WindowConfig
from coinrush.window import (
    Rect,
    WindowInfo,
    check_elevation,
    diagnostic_candidates,
    find_game_window,
)


class FakeWindowBackend:
    def __init__(
        self,
        windows: list[WindowInfo],
        fg_hwnd: int = 0,
        elevated_pids: dict[int, bool | None] | None = None,
    ) -> None:
        self._windows = windows
        self._fg_hwnd = fg_hwnd
        self._elevated_pids = elevated_pids or {}

    def enum_windows(self) -> list[WindowInfo]:
        return list(self._windows)

    def foreground_hwnd(self) -> int:
        return self._fg_hwnd

    def process_elevated(self, pid: int) -> bool | None:
        return self._elevated_pids.get(pid, False)


def _win(
    hwnd: int,
    pid: int,
    exe: str,
    title: str,
    w: int = 1280,
    h: int = 720,
    visible: bool = True,
    minimized: bool = False,
) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        pid=pid,
        exe=exe,
        title=title,
        cls="FakeClass",
        visible=visible,
        minimized=minimized,
        client_rect_screen=Rect(0, 0, w, h),
    )


def test_find_game_window_ignores_vscode_and_picks_largest_matching_exe() -> None:
    windows = [
        _win(1, 100, "code.exe", "nikke-coin-rush - Visual Studio Code", w=2560, h=1440),
        _win(2, 200, "nikke.exe", "NIKKE", w=1600, h=900, minimized=True),
        _win(3, 300, "NIKKE.EXE", "NIKKE", w=1280, h=720),
        _win(4, 301, "nikke.exe", "NIKKE", w=1920, h=1080),
        _win(5, 999, "nikke.exe", "Own Process", w=3840, h=2160),
    ]
    backend = FakeWindowBackend(windows)
    found = find_game_window(WindowConfig(process_name="nikke.exe"), backend, current_pid=999)
    assert found is not None
    assert found.hwnd == 4


def test_find_game_window_title_exact_and_zero_size_skip() -> None:
    windows = [
        _win(1, 10, "nikke.exe", "Launcher", w=1280, h=720),
        _win(2, 11, "nikke.exe", "GODDESS OF VICTORY: NIKKE", w=0, h=0),
        _win(3, 12, "nikke.exe", "GODDESS OF VICTORY: NIKKE", w=1280, h=720),
    ]
    backend = FakeWindowBackend(windows)
    cfg = WindowConfig(process_name="nikke.exe", title_exact="GODDESS OF VICTORY: NIKKE")
    found = find_game_window(cfg, backend, current_pid=999)
    assert found is not None
    assert found.hwnd == 3


def test_diagnostic_candidates_matches_title_or_exe_visible_only() -> None:
    windows = [
        _win(1, 10, "code.exe", "nikke-coin-rush - Visual Studio Code", visible=True),
        _win(2, 11, "nikke_launcher.exe", "Launcher", visible=True),
        _win(3, 12, "nikke.exe", "Hidden", visible=False),
        _win(4, 13, "notepad.exe", "notes.txt", visible=True),
    ]
    backend = FakeWindowBackend(windows)
    cands = diagnostic_candidates(backend, needle="nikke")
    assert [c.hwnd for c in cands] == [1, 2]


def test_check_elevation_warns_when_target_elevated_and_bot_not_admin() -> None:
    target = _win(10, 4242, "nikke.exe", "NIKKE")
    backend = FakeWindowBackend([target], elevated_pids={4242: True})

    ok, msg = check_elevation(target, backend, current_is_admin=False)
    assert ok is False
    assert msg is not None
    assert "4242" in msg

    ok_admin, msg_admin = check_elevation(target, backend, current_is_admin=True)
    assert ok_admin is True
    assert msg_admin is None

    backend_unknown = FakeWindowBackend([target], elevated_pids={4242: None})
    assert check_elevation(target, backend_unknown, current_is_admin=False) == (True, None)

    backend_normal = FakeWindowBackend([target], elevated_pids={4242: False})
    assert check_elevation(target, backend_normal, current_is_admin=False) == (True, None)
