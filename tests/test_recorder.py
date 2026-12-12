from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pytest
from pynput import keyboard, mouse

from coinrush.config import AppConfig
from coinrush.recorder import (
    InputEvent,
    PynputInputMonitor,
    SessionRecorder,
    _create_unique_session_dir,
)
from coinrush.window import Rect, WindowInfo


class FakeCaptureSource:
    def __init__(self, frame: np.ndarray | None = None) -> None:
        self.frame = (
            frame
            if frame is not None
            else np.full((720, 1280, 3), 64, dtype=np.uint8)
        )
        self.closed_threads = 0

    def grab(self, rect: Rect) -> np.ndarray | None:
        if rect.width <= 0 or rect.height <= 0:
            return None
        return self.frame

    def normalize(self, frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
        if frame.shape[1] == out_w and frame.shape[0] == out_h:
            return frame
        return cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

    def close_thread(self) -> None:
        self.closed_threads += 1


class FakeWindowProvider:
    def __init__(self, window: WindowInfo | None, foreground: bool = True) -> None:
        self.window = window
        self.foreground = foreground

    def find_window(self) -> WindowInfo | None:
        return self.window

    def is_foreground(self, hwnd: int) -> bool:
        return self.foreground and self.window is not None and self.window.hwnd == hwnd


class FakeInputMonitor:
    def __init__(self, events: list[InputEvent] | None = None) -> None:
        self._events = events or []
        self.started = False
        self.stopped = False

    def start(self, t0: float, on_event: Callable[[InputEvent], None]) -> None:
        self.started = True
        for ev in self._events:
            on_event(ev)

    def stop(self) -> None:
        self.stopped = True


def _sample_window() -> WindowInfo:
    return WindowInfo(
        hwnd=0x1234,
        pid=4321,
        exe="nikke.exe",
        title="胜利女神：新的希望",
        cls="UnityWndClass",
        visible=True,
        minimized=False,
        client_rect_screen=Rect(100, 100, 1380, 820),
    )


def test_unique_session_dir_suffix(tmp_path: Path) -> None:
    d1 = _create_unique_session_dir(tmp_path)
    d2 = _create_unique_session_dir(tmp_path)
    assert d1.is_dir()
    assert d2.is_dir()
    assert d1 != d2
    assert d2.name.startswith(d1.name)


def test_recorder_writes_frames_inputs_meta_and_jpeg(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.capture.fps = 30
    events = [
        InputEvent(t=0.01, device="keyboard", key="space", event="down", injected=False),
        InputEvent(t=0.08, device="keyboard", key="space", event="up", injected=False),
        InputEvent(t=0.10, device="mouse", key="left", event="down", injected=True),
    ]
    cap = FakeCaptureSource()
    rec = SessionRecorder(
        capture_source=cap,
        window_provider=FakeWindowProvider(_sample_window(), foreground=True),
        input_monitor=FakeInputMonitor(events),
        out_root=tmp_path,
        cfg=cfg,
    )
    rec.start()
    time.sleep(0.15)
    summary = rec.stop()

    assert cap.closed_threads == 1
    assert summary.total_frames >= 1
    assert summary.human_input_events == 2
    assert summary.injected_input_events == 1
    assert summary.warnings == []

    frames_csv = summary.session_dir / "frames.csv"
    inputs_csv = summary.session_dir / "inputs.csv"
    meta_json = summary.session_dir / "meta.json"
    assert frames_csv.is_file()
    assert inputs_csv.is_file()
    assert meta_json.is_file()

    with frames_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == summary.total_frames
    assert list(rows[0].keys()) == [
        "idx",
        "t",
        "grab_ms",
        "filename",
        "foreground",
        "client_w",
        "client_h",
        "skipped",
    ]
    first_jpg = summary.session_dir / rows[0]["filename"]
    assert first_jpg.is_file()
    decoded = cv2.imdecode(np.frombuffer(first_jpg.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (720, 1280, 3)

    with inputs_csv.open("r", encoding="utf-8", newline="") as f:
        in_rows = list(csv.DictReader(f))
    assert len(in_rows) == 3
    assert in_rows[0]["device"] == "keyboard"
    assert in_rows[2]["injected"] == "1"

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["normalized"] is True
    assert meta["out_size"] == [1280, 720]
    assert meta["total_frames"] == summary.total_frames


def test_recorder_zero_input_warning_and_skipped_frames(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.capture.fps = 30
    # Only injected event, zero human events -> warning expected
    events = [InputEvent(t=0.01, device="keyboard", key="space", event="down", injected=True)]
    rec = SessionRecorder(
        capture_source=FakeCaptureSource(),
        window_provider=FakeWindowProvider(_sample_window(), foreground=True),
        input_monitor=FakeInputMonitor(events),
        out_root=tmp_path,
        cfg=cfg,
    )
    rec.start()
    time.sleep(0.10)
    summary = rec.stop()
    assert summary.foreground_frames > 0
    assert summary.human_input_events == 0
    assert len(summary.warnings) == 1

    # Missing window -> skipped frames
    rec2 = SessionRecorder(
        capture_source=FakeCaptureSource(),
        window_provider=FakeWindowProvider(None, foreground=False),
        input_monitor=FakeInputMonitor(),
        out_root=tmp_path,
        cfg=cfg,
    )
    rec2.start()
    time.sleep(0.10)
    summary2 = rec2.stop()
    assert summary2.skipped_frames >= 1
    assert summary2.warnings == []


def test_recorder_counts_dropped_frames_when_queue_full(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg = AppConfig()
    cfg.capture.fps = 60
    cfg.recording.queue_size = 1

    def slow_imencode(*_args, **_kwargs):
        time.sleep(0.08)
        return True, np.frombuffer(b"jpg", dtype=np.uint8)

    monkeypatch.setattr(cv2, "imencode", slow_imencode)
    rec = SessionRecorder(
        capture_source=FakeCaptureSource(),
        window_provider=FakeWindowProvider(_sample_window(), foreground=True),
        input_monitor=FakeInputMonitor(),
        out_root=tmp_path,
        cfg=cfg,
    )
    rec.start()
    time.sleep(0.20)
    summary = rec.stop()
    assert summary.dropped_frames >= 1


def test_pynput_input_monitor_dedupe_and_injected() -> None:
    monitor = PynputInputMonitor()
    seen: list[InputEvent] = []
    monitor._t0 = time.perf_counter()
    monitor._on_event = seen.append

    # Ignore non-space keys and right mouse button
    monitor.handle_key_event(keyboard.Key.enter, pressed=True, injected=False)
    monitor.handle_click_event(mouse.Button.right, pressed=True, injected=False)
    assert seen == []

    # Space auto-repeat down dedupe
    monitor.handle_key_event(keyboard.Key.space, pressed=True, injected=False)
    monitor.handle_key_event(keyboard.Key.space, pressed=True, injected=False)
    monitor.handle_key_event(keyboard.Key.space, pressed=False, injected=False)
    assert [(e.device, e.key, e.event, e.injected) for e in seen] == [
        ("keyboard", "space", "down", False),
        ("keyboard", "space", "up", False),
    ]

    # Left mouse injected flag
    monitor.handle_click_event(mouse.Button.left, pressed=True, injected=True)
    monitor.handle_click_event(mouse.Button.left, pressed=False, injected=True)
    assert [(e.device, e.key, e.event, e.injected) for e in seen[2:]] == [
        ("mouse", "left", "down", True),
        ("mouse", "left", "up", True),
    ]


def test_recorder_start_failure_cleans_up_without_runtime_error(tmp_path: Path) -> None:
    class FailingInputMonitor:
        def __init__(self) -> None:
            self.stopped = False

        def start(self, t0: float, on_event: Callable[[InputEvent], None]) -> None:
            raise OSError("hook failed")

        def stop(self) -> None:
            self.stopped = True

    cfg = AppConfig()
    monitor = FailingInputMonitor()
    rec = SessionRecorder(
        capture_source=FakeCaptureSource(),
        window_provider=FakeWindowProvider(_sample_window(), foreground=True),
        input_monitor=monitor,
        out_root=tmp_path,
        cfg=cfg,
    )
    with pytest.raises(OSError, match="hook failed"):
        rec.start()

    assert monitor.stopped is True
    assert rec._writer_thread is None
    assert rec._frames_fp is None
    assert rec._inputs_fp is None
    # Idempotent stop() after failed start() does not raise
    summary = rec.stop()
    assert summary.session_dir.is_dir()


def test_recorder_unicode_out_root(tmp_path: Path) -> None:
    unicode_root = tmp_path / "录制_测试"
    cfg = AppConfig()
    cfg.capture.fps = 30
    rec = SessionRecorder(
        capture_source=FakeCaptureSource(),
        window_provider=FakeWindowProvider(_sample_window(), foreground=True),
        input_monitor=FakeInputMonitor(),
        out_root=unicode_root,
        cfg=cfg,
    )
    rec.start()
    time.sleep(0.08)
    summary = rec.stop()
    assert summary.total_frames >= 1
    assert (summary.session_dir / "meta.json").is_file()
