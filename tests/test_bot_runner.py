from __future__ import annotations

import csv
from pathlib import Path
import random
import threading

import cv2
import numpy as np
import pytest

import coinrush.capture as capture_mod
from coinrush.bot import BotConfig, BotPolicy, PerceptionTracker
from coinrush.bot.runner import BotRunner
from coinrush.capture import Capture, VirtualScreen
from coinrush.config import AppConfig, HumanizerConfig
from coinrush.hotkeys import HotkeyListener
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController
from coinrush.window import Rect, WindowInfo
from tests.test_vision import _blank_frame, _draw_floor, _draw_hud, _draw_player


class FakeKeyBackend:
    def __init__(self) -> None:
        self.events: list[tuple[int, bool]] = []

    def send(self, scancode: int, up: bool) -> bool:
        self.events.append((scancode, up))
        return True


class FakeCapture:
    def __init__(self, frames: list[np.ndarray | None]) -> None:
        self._frames = frames
        self._idx = 0
        self.closed = False

    def grab_playfield_canvas(
        self,
        client_rect: Rect,
        x1: int,
        x2: int,
        out_w: int = 1280,
        out_h: int = 720,
    ) -> np.ndarray | None:
        if self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
            return f
        return self._frames[-1] if self._frames else None

    def close_thread(self) -> None:
        self.closed = True


class FakeWindowProvider:
    def __init__(self, wins: list[WindowInfo | None], fg_fn) -> None:
        self._wins = wins
        self._idx = 0
        self._fg_fn = fg_fn

    def find_window(self) -> WindowInfo | None:
        if self._idx < len(self._wins):
            w = self._wins[self._idx]
            self._idx += 1
            return w
        return self._wins[-1]

    def is_foreground(self, hwnd: int) -> bool:
        return self._fg_fn(hwnd)


def _win(hwnd: int = 0x100) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        pid=100,
        exe="nikke.exe",
        title="NIKKE",
        cls="UnityWndClass",
        visible=True,
        minimized=False,
        client_rect_screen=Rect(0, 0, 1280, 720),
    )


def _jump_frame() -> np.ndarray:
    f = _blank_frame()
    _draw_hud(f, hp_frac=0.8)
    _draw_floor(f, [(372, 908)])
    _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
    cv2.rectangle(f, (500, 530), (545, 560), (25, 30, 210), -1)  # table at +55px -> triggers jump
    return f


def _settle_frame() -> np.ndarray:
    f = _blank_frame()
    cv2.rectangle(f, (480, 150), (800, 620), (245, 245, 245), -1)
    cv2.rectangle(f, (650, 610), (770, 655), (20, 140, 245), -1)
    cv2.rectangle(f, (510, 612), (630, 656), (50, 50, 50), -1)
    cv2.rectangle(f, (500, 395), (780, 458), (15, 15, 15), -1)
    cv2.rectangle(f, (500, 470), (780, 488), (20, 20, 20), -1)
    cv2.rectangle(f, (580, 496), (690, 518), (30, 220, 245), -1)
    return f


class FakeOcrBackend:
    def recognize_png(self, _png_bytes: bytes) -> list[str]:
        return ["DIST 500", "COIN 300", "SCORE 45000"]


def test_grab_playfield_canvas_partial_clip_preserves_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = Capture()
    monkeypatch.setattr(
        capture_mod,
        "get_virtual_screen",
        lambda: VirtualScreen(left=0, top=0, width=1920, height=1080),
    )

    class _FakeSct:
        def __init__(self) -> None:
            self.last_mon = None

        def grab(self, mon):
            self.last_mon = mon
            # Return solid green BGRA of requested monitor size
            arr = np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)
            arr[:, :, 1] = 200
            return arr

        def close(self) -> None:
            pass

    sct = _FakeSct()
    monkeypatch.setattr(cap, "_get_sct", lambda: sct)

    # 1883x1059 window starting at top=31 -> bottom=1090 (10px below 1080 virtual screen!)
    client = Rect(0, 31, 1883, 1090)
    canvas = cap.grab_playfield_canvas(client, x1=368, x2=912, out_w=1280, out_h=720)
    assert canvas is not None
    assert canvas.shape == (720, 1280, 3)
    assert sct.last_mon is not None
    assert sct.last_mon["height"] == 1049  # clipped 10px at bottom
    # Bottom ~7px of playfield must stay zeroed (un-stretched), while y=0..700 has green
    assert int(canvas[360, 640, 1]) == 200
    assert int(canvas[718, 640, 1]) == 0
    # Sidebars remain black
    assert int(canvas[360, 100, 1]) == 0

    # Stale-pixel clearing: narrow client_rect (< out_w) where rounding leaves edge col unwritten
    narrow_client = Rect(0, 0, 640, 360)
    canvas2 = cap.grab_playfield_canvas(narrow_client, x1=371, x2=911, out_w=1280, out_h=720)
    assert canvas2 is not None
    # Now re-grab with same key but shifted/clipped top so top rows must be cleared to 0
    clipped_top = Rect(0, -100, 640, 260)
    canvas3 = cap.grab_playfield_canvas(clipped_top, x1=371, x2=911, out_w=1280, out_h=720)
    assert canvas3 is not None
    assert int(canvas3[10, 640, 1]) == 0


def test_runner_releases_keys_on_settlement_focus_loss_and_canvas_none(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(target_fps=120, enable_human_jitter=False)
    active_hwnd = [0x100]
    fg = [True]

    hk = HotkeyListener("f8", "f9")
    hk._active = True  # active

    backend = FakeKeyBackend()
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: active_hwnd[0] != 0 and fg[0],
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )

    from coinrush.vision.detector import VisionDetector

    # Sequence: jump frame (presses SPACE), then settlement frame (releases SPACE), then None
    frames: list[np.ndarray | None] = [_jump_frame(), _settle_frame(), _jump_frame(), None]
    cap = FakeCapture(frames)
    wp = FakeWindowProvider([_win(0x100)], lambda h: fg[0] and h == 0x100)

    runner = BotRunner(
        capture_source=cap,
        window_provider=wp,
        key_controller=ctrl,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=active_hwnd,
        ocr_backend=FakeOcrBackend(),
    )

    def _stop_soon() -> None:
        import time

        time.sleep(0.12)
        hk.stop_event.set()

    t = threading.Thread(target=_stop_soon, daemon=True)
    t.start()
    rc = runner.run()
    t.join(timeout=2.0)

    assert rc == 0
    assert cap.closed is True
    assert ctrl.pressed_keys == set()
    # Must have emitted at least one down (False) followed by up (True)
    assert any(up is False for _, up in backend.events)
    assert backend.events[-1][1] is True
    # Settlement OCR + flight log saved to tmp_path/runs.csv
    runs_csv = tmp_path / "runs.csv"
    assert runs_csv.is_file()
    with runs_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["distance_m"] == "500"
    assert rows[0]["total_score"] == ""
    run_dir = tmp_path / rows[0]["run_dir"]
    assert (run_dir / "settlement.png").is_file()
    import json

    settlement = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))["settlement"]
    assert settlement["raw_values"]["total_score"] == 45000
    assert "implausible_total_score" in settlement["review_reasons"]


def test_runner_updates_active_hwnd_when_window_recreated(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(target_fps=120, enable_human_jitter=False, save_run_logs=False, save_death_clip=False)
    active_hwnd = [0x100]

    hk = HotkeyListener("f8", "f9")
    hk._active = True

    backend = FakeKeyBackend()
    # Foreground hwnd is 0x200 (the new window!), NOT 0x100
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: active_hwnd[0] == 0x200,
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )

    from coinrush.vision.detector import VisionDetector

    runner = BotRunner(
        capture_source=FakeCapture([_jump_frame()]),
        window_provider=FakeWindowProvider([_win(0x200)], lambda h: h == 0x200),
        key_controller=ctrl,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=active_hwnd,
        ocr_backend=FakeOcrBackend(),
    )

    def _stop_soon() -> None:
        import time

        time.sleep(0.08)
        hk.stop_event.set()

    t = threading.Thread(target=_stop_soon, daemon=True)
    t.start()
    runner.run()
    t.join(timeout=2.0)

    assert active_hwnd[0] == 0x200
    assert any(up is False for _, up in backend.events)
    assert ctrl.pressed_keys == set()


def test_runner_focus_loss_f8_pause_and_down_failure(tmp_path: Path) -> None:
    from pynput import keyboard
    from coinrush.cli import cmd_run
    from coinrush.vision.detector import VisionDetector

    # 1. cmd_run rejects non-1280x720 config
    bad_cfg = AppConfig()
    bad_cfg.capture.out_w = 1920
    assert cmd_run(bad_cfg, debug_window=False, no_jitter=False) == 2

    # 2. Focus loss while SPACE is held releases SPACE
    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(target_fps=120, enable_human_jitter=False, save_run_logs=False, save_death_clip=False)
    active_hwnd = [0x100]
    fg = [True]
    hk = HotkeyListener("f8", "f9")
    hk._active = True
    backend = FakeKeyBackend()
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: active_hwnd[0] == 0x100 and fg[0],
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )

    class _FocusDropCapture(FakeCapture):
        def grab_playfield_canvas(self, *args, **kwargs):
            if self._idx == 1:
                fg[0] = False
            return super().grab_playfield_canvas(*args, **kwargs)

    runner = BotRunner(
        capture_source=_FocusDropCapture([_jump_frame(), _jump_frame()]),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: fg[0] and h == 0x100),
        key_controller=ctrl,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=active_hwnd,
        ocr_backend=FakeOcrBackend(),
    )
    t = threading.Thread(target=lambda: (__import__("time").sleep(0.12), hk.stop_event.set()), daemon=True)
    t.start()
    runner.run()
    t.join(timeout=2.0)
    assert backend.events[0] == (0x39, False)
    assert backend.events[-1] == (0x39, True)
    assert ctrl.pressed_keys == set()

    # 3. F8 pause mid-run releases SPACE and resets; down() failure does not crash/stuck
    hk2 = HotkeyListener("f8", "f9")
    hk2.handle_key_event(keyboard.Key.f8, pressed=True, injected=False)
    hk2.handle_key_event(keyboard.Key.f8, pressed=False, injected=False)
    backend2 = FakeKeyBackend()
    ctrl2 = KeyController(
        backend=backend2,
        is_foreground=lambda: True,
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )

    class _PauseCapture(FakeCapture):
        def grab_playfield_canvas(self, *args, **kwargs):
            if self._idx == 1:
                hk2.handle_key_event(keyboard.Key.f8, pressed=True, injected=False)
            return super().grab_playfield_canvas(*args, **kwargs)

    runner2 = BotRunner(
        capture_source=_PauseCapture([_jump_frame(), _jump_frame()]),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=ctrl2,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk2,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=FakeOcrBackend(),
    )
    t2 = threading.Thread(target=lambda: (__import__("time").sleep(0.12), hk2.stop_event.set()), daemon=True)
    t2.start()
    runner2.run()
    t2.join(timeout=2.0)
    assert ctrl2.pressed_keys == set()
    assert backend2.events[-1] == (0x39, True)

    # 4. Explicit ctrl.down("space") failure does not busy-loop or stick
    class _FailDownBackend:
        def __init__(self) -> None:
            self.calls = 0

        def send(self, _scancode: int, up: bool) -> bool:
            self.calls += 1
            return up  # down fails, up succeeds

    hk3 = HotkeyListener("f8", "f9")
    hk3._active = True
    fail_backend = _FailDownBackend()
    ctrl3 = KeyController(
        backend=fail_backend,
        is_foreground=lambda: True,
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )
    runner3 = BotRunner(
        capture_source=FakeCapture([_jump_frame()]),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=ctrl3,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk3,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=FakeOcrBackend(),
    )
    t3 = threading.Thread(target=lambda: (__import__("time").sleep(0.12), hk3.stop_event.set()), daemon=True)
    t3.start()
    runner3.run()
    t3.join(timeout=2.0)
    assert ctrl3.pressed_keys == set()
    assert 1 <= fail_backend.calls <= 10  # paced by 50ms wait, not busy-spinning!


def _settle_unready_frame() -> np.ndarray:
    f = _blank_frame()
    cv2.rectangle(f, (480, 150), (800, 620), (245, 245, 245), -1)
    return f  # No orange restart button!


def test_runner_pending_settlement_early_restart_and_no_save_runs(tmp_path: Path) -> None:
    from coinrush.vision.detector import VisionDetector

    # 1. Early restart (unready settlement -> PLAYING) finalizes previous run
    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(target_fps=120, enable_human_jitter=False)
    hk = HotkeyListener("f8", "f9")
    hk._active = True
    ctrl = KeyController(
        backend=FakeKeyBackend(),
        is_foreground=lambda: True,
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )
    ocr_calls = 0

    class _CountingOcr:
        def recognize_png(self, _png: bytes) -> list[str]:
            nonlocal ocr_calls
            ocr_calls += 1
            return ["DIST 321", "COIN 111", "SCORE 12345"]

    runner = BotRunner(
        capture_source=FakeCapture([_jump_frame(), _settle_unready_frame(), _jump_frame()]),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=ctrl,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=_CountingOcr(),
    )
    t = threading.Thread(target=lambda: (__import__("time").sleep(0.12), hk.stop_event.set()), daemon=True)
    t.start()
    runner.run()
    t.join(timeout=2.0)

    assert ocr_calls == 1
    assert (tmp_path / "runs.csv").is_file()

    # 2. save_enabled=False (--no-save-runs) skips OCR completely
    cfg2 = AppConfig()
    cfg2.recording.dir = str(tmp_path / "nosave")
    cfg2.bot = BotConfig(target_fps=120, enable_human_jitter=False, save_run_logs=False, save_death_clip=False)
    hk2 = HotkeyListener("f8", "f9")
    hk2._active = True
    ocr_calls_2 = 0

    class _CountingOcr2:
        def recognize_png(self, _png: bytes) -> list[str]:
            nonlocal ocr_calls_2
            ocr_calls_2 += 1
            return []

    runner2 = BotRunner(
        capture_source=FakeCapture([_jump_frame(), _settle_frame()]),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=KeyController(
            backend=FakeKeyBackend(),
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
        ),
        detector=VisionDetector(cfg2.vision),
        tracker=PerceptionTracker(cfg2.bot, cfg2.vision),
        policy=BotPolicy(cfg2.bot, ref_player_x=cfg2.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk2,
        cfg=cfg2,
        active_hwnd_box=[0x100],
        ocr_backend=_CountingOcr2(),
    )
    t2 = threading.Thread(target=lambda: (__import__("time").sleep(0.12), hk2.stop_event.set()), daemon=True)
    t2.start()
    runner2.run()
    t2.join(timeout=2.0)
    assert ocr_calls_2 == 0
    assert not (tmp_path / "nosave" / "runs.csv").exists()


def test_runner_transition_flash_does_not_split_run(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(target_fps=120, enable_human_jitter=False)

    hk = HotkeyListener("f8", "f9")
    hk._active = True

    flash = _blank_frame()
    _draw_hud(flash, hp_frac=0.7)
    cv2.rectangle(flash, (480, 150), (800, 620), (30, 185, 250), -1)

    settle = _settle_frame()
    cv2.rectangle(settle, (510, 618), (625, 656), (50, 50, 50), -1)

    ocr_calls = 0

    class _CountingOcr3:
        def recognize_png(self, _png: bytes) -> list[str]:
            nonlocal ocr_calls
            ocr_calls += 1
            return ["DIST 800", "COIN 600", "SCORE 90000"]

    from coinrush.vision.detector import VisionDetector

    backend = FakeKeyBackend()
    runner = BotRunner(
        capture_source=FakeCapture([_jump_frame(), flash, _jump_frame(), settle]),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=KeyController(
            backend=backend,
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
        ),
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=_CountingOcr3(),
    )
    t = threading.Thread(target=lambda: (__import__("time").sleep(0.12), hk.stop_event.set()), daemon=True)
    t.start()
    rc = runner.run()
    t.join(timeout=2.0)

    assert rc == 0
    assert ocr_calls == 1
    with (tmp_path / "runs.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["total_score"] == "90000"


def test_runner_midrun_events_and_auto_restart_max_runs(tmp_path: Path) -> None:
    import json
    from coinrush.vision.detector import VisionDetector

    def _play_frame(hp: float = 0.8, rush: bool = False) -> np.ndarray:
        f = _blank_frame()
        _draw_hud(f, hp_frac=hp)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
        if rush:
            cv2.rectangle(f, (445, 62), (500, 118), (240, 200, 40), -1)
        return f

    class _FakeMouse:
        def __init__(self) -> None:
            self.clicks: list[tuple[int, int]] = []

        def move(self, x: int, y: int) -> bool:
            self.clicks.append((x, y))
            return True

        def left_button(self, up: bool) -> bool:
            return True

    # 1. Saving enabled: mid-run damage_hit (2 consecutive frames) + rush_entry + auto_restart max_runs=2
    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path / "save")
    cfg.bot = BotConfig(
        target_fps=120,
        enable_human_jitter=False,
        auto_restart=True,
        max_runs=2,
        restart_delay_s=0.20,
        restart_retry_s=0.50,
    )
    hk = HotkeyListener("f8", "f9")
    hk._active = True
    mb = _FakeMouse()
    settle = _settle_frame()
    # Run 1 includes a transient HP reading, confirmed damage and RUSH. Run 2 has
    # enough gameplay frames after restart to confirm recovery and then observe the HP drop.
    frames1: list[np.ndarray | None] = (
        [_play_frame(0.8)] * 3
        + [_play_frame(0.5)]
        + [_play_frame(0.8)]
        + [_play_frame(0.55)] * 2
        + [_play_frame(0.55, rush=True)] * 2
        + [settle] * 35
        + [_play_frame(0.9)] * 4
        + [_play_frame(0.05)] * 2  # > 0.45 sudden bar-clear drop (pre-RUSH animation) must NOT log damage_hit
        + [settle]
    )
    runner = BotRunner(
        capture_source=FakeCapture(frames1),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=KeyController(
            backend=FakeKeyBackend(),
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
            mouse_backend=mb,
        ),
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=FakeOcrBackend(),
    )
    # Safety stop fallback in case test stalls
    t_guard = threading.Thread(target=lambda: (__import__("time").sleep(2.5), hk.stop_event.set()), daemon=True)
    t_guard.start()
    rc = runner.run()
    assert rc == 0
    assert len(mb.clicks) == 1
    assert mb.clicks[0] == (715, 633)

    with (tmp_path / "save" / "runs.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    meta0 = json.loads((tmp_path / "save" / rows[0]["run_dir"] / "meta.json").read_text(encoding="utf-8"))
    assert meta0["run_stats"]["damage_hits"] == 1
    assert meta0["run_stats"]["rush_entries"] == 1
    assert len(meta0["events"]) == 2
    assert (tmp_path / "save" / rows[0]["run_dir"] / meta0["events"][0]["dir"] / "meta.json").is_file()
    meta1 = json.loads((tmp_path / "save" / rows[1]["run_dir"] / "meta.json").read_text(encoding="utf-8"))
    assert meta1["run_stats"]["damage_hits"] == 0

    # 2. --no-save-runs (save_enabled=False) with auto_restart=True & max_runs=2 still clicks & exits cleanly
    cfg2 = AppConfig()
    cfg2.recording.dir = str(tmp_path / "nosave")
    cfg2.bot = BotConfig(
        target_fps=120,
        enable_human_jitter=False,
        save_run_logs=False,
        save_death_clip=False,
        save_event_clips=False,
        auto_restart=True,
        max_runs=2,
        restart_delay_s=0.20,
        restart_retry_s=0.50,
    )
    hk2 = HotkeyListener("f8", "f9")
    hk2._active = True
    mb2 = _FakeMouse()
    runner2 = BotRunner(
        capture_source=FakeCapture([_play_frame(0.8)] * 2 + [settle] * 35 + [_play_frame(0.8)] * 4 + [settle]),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=KeyController(
            backend=FakeKeyBackend(),
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
            mouse_backend=mb2,
        ),
        detector=VisionDetector(cfg2.vision),
        tracker=PerceptionTracker(cfg2.bot, cfg2.vision),
        policy=BotPolicy(cfg2.bot, ref_player_x=cfg2.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk2,
        cfg=cfg2,
        active_hwnd_box=[0x100],
        ocr_backend=FakeOcrBackend(),
    )
    t_guard2 = threading.Thread(target=lambda: (__import__("time").sleep(2.5), hk2.stop_event.set()), daemon=True)
    t_guard2.start()
    rc2 = runner2.run()
    assert rc2 == 0
    assert len(mb2.clicks) == 1
    assert not (tmp_path / "nosave" / "runs.csv").exists()


def test_runner_grapple_whiff_requires_three_consecutive_low_frames(tmp_path: Path) -> None:
    import json
    from coinrush.vision.detector import VisionDetector

    def _air_ch_frame(fy: int) -> np.ndarray:
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=fy - 32, with_eyes=True, shield=False)
        # Laser ahead to trigger jump, then chandelier at +210px to enter GRAPPLING
        cv2.rectangle(f, (500, 540), (720, 550), (60, 235, 60), -1)
        cv2.rectangle(f, (605, 210), (705, 290), (10, 10, 10), -1)
        cv2.rectangle(f, (617, 230), (693, 275), (170, 235, 250), -1)
        return f

    def _low_grapple_frame(fy: int) -> np.ndarray:
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=fy - 32, with_eyes=True, shield=False)
        cv2.rectangle(f, (420, 540), (720, 550), (60, 235, 60), -1)
        return f

    # Hold timing at 30 FPS (0.033s per frame): jump at f0, release tap ~f4 (0.10s), grapple ~f6 (0.17s)
    # 2 low frames (f16, f17) -> recover to y=420 -> MUST NOT emit whiff;
    # then 3 consecutive low frames (f19, f20, f21) -> MUST emit 1 grapple_whiff!
    frames: list[np.ndarray | None] = (
        [_air_ch_frame(560)] * 2
        + [_air_ch_frame(420)] * 14
        + [_low_grapple_frame(535)] * 2
        + [_air_ch_frame(420)]
        + [_low_grapple_frame(535)] * 4
        + [_settle_frame()]
    )

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path / "whiff")
    cfg.bot = BotConfig(
        target_fps=30,
        enable_human_jitter=False,
        grapple_min_hold_s=0.80,
        grapple_max_hold_s=0.95,
    )
    hk = HotkeyListener("f8", "f9")
    hk._active = True
    runner = BotRunner(
        capture_source=FakeCapture(frames),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=KeyController(
            backend=FakeKeyBackend(),
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
        ),
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=FakeOcrBackend(),
    )
    t_guard = threading.Thread(target=lambda: (__import__("time").sleep(2.5), hk.stop_event.set()), daemon=True)
    t_guard.start()
    rc = runner.run()
    assert rc == 0
    with (tmp_path / "whiff" / "runs.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    meta = json.loads((tmp_path / "whiff" / rows[0]["run_dir"] / "meta.json").read_text(encoding="utf-8"))
    assert meta["run_stats"]["grapple_whiffs"] == 1


def test_runner_grapple_whiff_detected_with_default_ground_abort(tmp_path: Path) -> None:
    """With default grapple_min_hold_s=0.25, ground-abort release after 2+ low frames still emits 1 grapple_whiff."""
    import json
    from coinrush.vision.detector import VisionDetector

    def _air_ch_frame(fy: int) -> np.ndarray:
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=fy - 32, with_eyes=True, shield=False)
        cv2.rectangle(f, (500, 540), (720, 550), (60, 235, 60), -1)
        cv2.rectangle(f, (605, 210), (705, 290), (10, 10, 10), -1)
        cv2.rectangle(f, (617, 230), (693, 275), (170, 235, 250), -1)
        return f

    def _low_grapple_frame(fy: int) -> np.ndarray:
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=fy - 32, with_eyes=True, shield=False)
        return f

    frames: list[np.ndarray | None] = (
        [_air_ch_frame(560)] * 2
        + [_air_ch_frame(420)] * 14
        + [_low_grapple_frame(535)] * 3
        + [_settle_frame()]
    )

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path / "whiff_default")
    cfg.bot = BotConfig(target_fps=30, enable_human_jitter=False)
    hk = HotkeyListener("f8", "f9")
    hk._active = True
    runner = BotRunner(
        capture_source=FakeCapture(frames),
        window_provider=FakeWindowProvider([_win(0x100)], lambda h: True),
        key_controller=KeyController(
            backend=FakeKeyBackend(),
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
        ),
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=FakeOcrBackend(),
    )
    t_guard = threading.Thread(target=lambda: (__import__("time").sleep(2.5), hk.stop_event.set()), daemon=True)
    t_guard.start()
    rc = runner.run()
    assert rc == 0
    with (tmp_path / "whiff_default" / "runs.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    meta = json.loads((tmp_path / "whiff_default" / rows[0]["run_dir"] / "meta.json").read_text(encoding="utf-8"))
    assert meta["run_stats"]["grapple_whiffs"] == 1


def test_runner_blocks_terminal_false_playing_until_real_recovery(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import asdict, replace
    from types import SimpleNamespace

    from coinrush.bot import runner as runner_module
    from coinrush.vision.detector import VisionDetector
    from coinrush.vision.types import GameState

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    bot_cfg = replace(cfg.bot, target_fps=5, enable_human_jitter=False)
    hk = HotkeyListener("f8", "f9")
    hk._active = True
    jump = _jump_frame()
    empty_hp = _blank_frame()
    _draw_hud(empty_hp, hp_frac=0.0)
    false_playing = _blank_frame()
    _draw_hud(false_playing, hp_frac=0.25)
    white_flash = _blank_frame()
    white_flash[:, cfg.vision.playfield_x1 : cfg.vision.playfield_x2] = 248

    class FiniteCapture(FakeCapture):
        def grab_playfield_canvas(self, *args, **kwargs):
            if self._idx == len(self._frames):
                hk.stop_event.set()
                return None
            return super().grab_playfield_canvas(*args, **kwargs)

    capture = FiniteCapture([
        jump, empty_hp, false_playing, jump, white_flash, jump, jump, jump,
        empty_hp, empty_hp, false_playing, _settle_frame(), false_playing,
    ])

    monkeypatch.setattr(
        runner_module, "time", SimpleNamespace(perf_counter=lambda: capture._idx / bot_cfg.target_fps)
    )
    monkeypatch.setattr(hk.stop_event, "wait", lambda _seconds: hk.stop_event.is_set())

    class IndexedBackend(FakeKeyBackend):
        def send(self, scancode: int, up: bool) -> bool:
            return super().send(capture._idx, up)

    saved = []
    monkeypatch.setattr(runner_module, "save_run_artifacts", lambda **kwargs: saved.append(kwargs))
    backend = IndexedBackend()
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: True,
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )
    runner = BotRunner(
        capture_source=capture,
        window_provider=FakeWindowProvider([_win()], lambda _h: True),
        key_controller=ctrl,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(bot_cfg, cfg.vision),
        policy=BotPolicy(bot_cfg, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=[0x100],
        bot_cfg=bot_cfg,
        ocr_backend=FakeOcrBackend(),
    )

    assert runner.run() == 0
    assert backend.events == [(1, False), (2, True), (8, False), (9, True)]
    assert not ctrl.pressed_keys
    assert len(saved) == 1
    entries = saved[0]["entries"]
    assert all(not e.space_down for e in entries if e.perception.state != GameState.PLAYING)
    assert [e.perception.hp_ratio for e in entries if e.perception.state == GameState.PLAYING] == [
        entries[0].perception.hp_ratio,
        entries[0].perception.hp_ratio,
    ]
    assert saved[0]["run_stats"]["config_snapshot"] == {"bot": asdict(bot_cfg), "vision": asdict(cfg.vision)}


def test_runner_records_start_evidence_only_for_its_observation_segment(tmp_path: Path, monkeypatch) -> None:
    from coinrush.bot import runner as runner_module
    from coinrush.vision.detector import VisionDetector

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(target_fps=120, enable_human_jitter=False)
    hk = HotkeyListener("f8", "f9")
    hk._active = True
    countdown = _blank_frame()
    _draw_hud(countdown, hp_frac=1.0)
    cv2.rectangle(countdown, (510, 240), (770, 420), (20, 200, 240), -1)
    cv2.rectangle(countdown, (535, 265), (745, 395), (170, 95, 20), -1)
    play = _jump_frame()
    settle = _settle_frame()
    empty_hp = _blank_frame()
    _draw_hud(empty_hp, hp_frac=0.0)

    class ScriptedCapture(FakeCapture):
        def grab_playfield_canvas(self, *args, **kwargs):
            if self._idx == len(self._frames):
                hk.stop_event.set()
                return None
            if self._idx == 9:
                hk._active = False
            return super().grab_playfield_canvas(*args, **kwargs)

    capture = ScriptedCapture([
        countdown, play, settle,
        play, play, play, settle,
        countdown, play, play, play, settle,
        countdown, play, play, settle,
        countdown, None, play, settle,
        countdown, play, settle,
        countdown, play, empty_hp, None, play, play, play, settle,
    ])
    lost_focus = False

    def is_foreground(_hwnd):
        nonlocal lost_focus
        if capture._idx == 14 and not lost_focus:
            lost_focus = True
            return False
        return True

    def wait(_seconds):
        if not hk.is_active:
            hk._active = True
        return hk.stop_event.is_set()

    monkeypatch.setattr(hk.stop_event, "wait", wait)
    saved_starts = []

    def save_artifacts(**kwargs):
        saved_starts.append(kwargs["run_stats"]["start_observed"])

    monkeypatch.setattr(runner_module, "save_run_artifacts", save_artifacts)
    runner = BotRunner(
        capture_source=capture,
        window_provider=FakeWindowProvider([_win()], is_foreground),
        key_controller=KeyController(
            backend=FakeKeyBackend(),
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
        ),
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=FakeOcrBackend(),
    )

    assert runner.run() == 0
    assert lost_focus
    assert saved_starts == [True, None, False, False, None, True, None]


def test_runner_settlement_timeout_during_suppressed_playing(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from coinrush.bot import runner as runner_module
    from coinrush.vision.detector import VisionDetector

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(enable_human_jitter=False, auto_restart=True, max_runs=1)
    hk = HotkeyListener("f8", "f9")
    hk._active = True
    false_playing = _blank_frame()
    _draw_hud(false_playing, hp_frac=0.25)

    class FiniteCapture(FakeCapture):
        def grab_playfield_canvas(self, *args, **kwargs):
            if self._idx == len(self._frames):
                hk.stop_event.set()
                return None
            return super().grab_playfield_canvas(*args, **kwargs)

    capture = FiniteCapture([_jump_frame(), _settle_unready_frame()] + [false_playing] * 12)
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: capture._idx * 0.5))
    monkeypatch.setattr(hk.stop_event, "wait", lambda _seconds: hk.stop_event.is_set())
    saved = []
    monkeypatch.setattr(runner_module, "save_run_artifacts", lambda **kwargs: saved.append(kwargs))
    runner = BotRunner(
        capture_source=capture,
        window_provider=FakeWindowProvider([_win()], lambda _h: True),
        key_controller=KeyController(
            backend=FakeKeyBackend(),
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
        ),
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=[0x100],
        ocr_backend=FakeOcrBackend(),
    )

    assert runner.run() == 0
    assert capture._idx == 7
    assert len(saved) == 1
    assert saved[0]["run_stats"]["frames"] == 1


def test_manual_limit_stops_after_two_settlements_without_clicking(tmp_path):
    from coinrush.vision.detector import VisionDetector

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(target_fps=120, save_run_logs=False, save_death_clip=False)
    window = _win()
    frames = [_jump_frame()] * 3 + [_settle_frame()] * 3
    capture = FakeCapture(frames * 2)
    keys = FakeKeyBackend()
    hotkeys = HotkeyListener(initially_active=True)
    messages = []

    class NoMouse:
        def move(self, _x, _y):
            pytest.fail("Manual rounds must never click restart")

    runner = BotRunner(
        capture_source=capture,
        window_provider=FakeWindowProvider([window], lambda _hwnd: True),
        key_controller=KeyController(
            backend=keys,
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            register_atexit=False,
            mouse_backend=NoMouse(),
        ),
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x),
        hotkeys=hotkeys,
        cfg=cfg,
        active_hwnd_box=[window.hwnd],
        ocr_backend=FakeOcrBackend(),
        session_target=window,
        manual_limit=2,
        report=messages.append,
    )
    guard = threading.Timer(3, hotkeys.stop_event.set)
    guard.start()
    try:
        assert runner.run() == 0
    finally:
        guard.cancel()
        guard.join()
    assert any("[等待开局]" in message for message in messages)
    assert any("2/2" in message for message in messages)
    assert capture.closed and not (tmp_path / "runs.csv").exists()
    assert keys.events and keys.events[-1] == (0x39, True)

@pytest.mark.parametrize("interruption", ["early_restart", "focus_lost", "paused", "capture_failed"])
@pytest.mark.parametrize("save", [False, True])
def test_manual_limit_stops_on_pending_settlement(interruption, save, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from coinrush.bot import runner as runner_module
    from coinrush.vision.detector import VisionDetector

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = BotConfig(
        target_fps=120, enable_human_jitter=False, save_run_logs=save, save_death_clip=False,
    )
    next_canvas = None if interruption == "capture_failed" else _jump_frame()
    capture = FakeCapture([_jump_frame(), _settle_unready_frame(), next_canvas])
    keys = FakeKeyBackend()
    hotkeys = HotkeyListener(initially_active=True)
    messages = []
    waits = 0
    stopped_by_guard = False

    def wait(_seconds):
        nonlocal waits, stopped_by_guard
        if capture._idx >= 2 and not hotkeys.stop_event.is_set():
            waits += 1
            if waits == 1 and interruption == "paused":
                hotkeys.set_active(False)
            if waits > 3:
                stopped_by_guard = True
                hotkeys.stop_event.set()
        return hotkeys.stop_event.is_set()

    monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: capture._idx * 0.001))
    monkeypatch.setattr(hotkeys.stop_event, "wait", wait)
    window = _win()
    runner = BotRunner(
        capture_source=capture,
        window_provider=FakeWindowProvider(
            [window], lambda _hwnd: not (interruption == "focus_lost" and capture._idx >= 2),
        ),
        key_controller=KeyController(
            backend=keys,
            is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            register_atexit=False,
        ),
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x),
        hotkeys=hotkeys,
        cfg=cfg,
        active_hwnd_box=[window.hwnd],
        ocr_backend=FakeOcrBackend(),
        session_target=window,
        manual_limit=1,
        report=messages.append,
    )

    assert runner.run() == 0
    assert not stopped_by_guard
    assert hotkeys.stop_event.is_set()
    assert any(message.startswith("[批量完成]") and "1/1" in message for message in messages)
    assert keys.events == [(0x39, False), (0x39, True)]
    assert capture.closed
    assert (tmp_path / "runs.csv").is_file() == save
