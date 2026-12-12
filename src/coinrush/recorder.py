"""Session recording: synchronized frame capture, input logging, and metadata output."""

from __future__ import annotations

import csv
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np
from pynput import keyboard, mouse

from coinrush import __version__
from coinrush.config import AppConfig, WindowConfig
from coinrush.window import Rect, WindowBackend, WindowInfo, find_game_window

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InputEvent:
    t: float
    device: str
    key: str
    event: str  # "down" | "up"
    injected: bool


@dataclass
class RecordingSummary:
    session_dir: Path
    total_frames: int
    skipped_frames: int
    dropped_frames: int
    foreground_frames: int
    human_input_events: int
    injected_input_events: int
    duration_s: float
    warnings: list[str] = field(default_factory=list)


class CaptureSource(Protocol):
    def grab(self, rect: Rect) -> np.ndarray | None: ...

    def normalize(self, frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray: ...

    def close_thread(self) -> None: ...


class WindowProvider(Protocol):
    def find_window(self) -> WindowInfo | None: ...

    def is_foreground(self, hwnd: int) -> bool: ...


class InputMonitor(Protocol):
    def start(self, t0: float, on_event: Callable[[InputEvent], None]) -> None: ...

    def stop(self) -> None: ...


class Win32WindowProvider:
    """Adapter bridging ``WindowConfig`` + ``WindowBackend`` to ``WindowProvider``."""

    def __init__(self, cfg: WindowConfig, backend: WindowBackend) -> None:
        self._cfg = cfg
        self._backend = backend

    def find_window(self) -> WindowInfo | None:
        return find_game_window(self._cfg, self._backend)

    def is_foreground(self, hwnd: int) -> bool:
        return self._backend.foreground_hwnd() == hwnd


class PynputInputMonitor:
    """Records physical/injected SPACE and left-mouse down/up events on a shared t0 clock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._t0 = 0.0
        self._on_event: Callable[[InputEvent], None] | None = None
        self._held: set[tuple[str, str]] = set()
        self._kb_listener: keyboard.Listener | None = None
        self._ms_listener: mouse.Listener | None = None

    def handle_key_event(
        self,
        key: keyboard.Key | keyboard.KeyCode | None,
        pressed: bool,
        injected: bool,
    ) -> None:
        if key != keyboard.Key.space:
            return
        self._emit("keyboard", "space", pressed=pressed, injected=injected)

    def handle_click_event(
        self,
        button: mouse.Button,
        pressed: bool,
        injected: bool,
    ) -> None:
        if button != mouse.Button.left:
            return
        self._emit("mouse", "left", pressed=pressed, injected=injected)

    def _emit(self, device: str, key: str, pressed: bool, injected: bool) -> None:
        token = (device, key)
        with self._lock:
            cb = self._on_event
            if cb is None:
                return
            if pressed:
                if token in self._held:
                    return
                self._held.add(token)
                ev_name = "down"
            else:
                self._held.discard(token)
                ev_name = "up"
            t = time.perf_counter() - self._t0
        cb(InputEvent(t=t, device=device, key=key, event=ev_name, injected=injected))

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode | None, injected: bool = False) -> None:
        self.handle_key_event(key, pressed=True, injected=injected)

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode | None, injected: bool = False) -> None:
        self.handle_key_event(key, pressed=False, injected=injected)

    def _on_click(
        self,
        _x: int,
        _y: int,
        button: mouse.Button,
        pressed: bool,
        injected: bool = False,
    ) -> None:
        self.handle_click_event(button, pressed=pressed, injected=injected)

    def start(self, t0: float, on_event: Callable[[InputEvent], None]) -> None:
        with self._lifecycle_lock:
            if self._kb_listener is not None or self._ms_listener is not None:
                return
            with self._lock:
                self._t0 = t0
                self._on_event = on_event
                self._held.clear()

            kb = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
            kb.start()
            kb.wait()

            ms = mouse.Listener(on_click=self._on_click)
            try:
                ms.start()
                ms.wait()
            except Exception:
                kb.stop()
                if threading.current_thread() is not kb:
                    kb.join(timeout=2.0)
                with self._lock:
                    self._on_event = None
                raise

            self._kb_listener = kb
            self._ms_listener = ms

    def stop(self) -> None:
        with self._lifecycle_lock:
            kb = self._kb_listener
            ms = self._ms_listener
            self._kb_listener = None
            self._ms_listener = None
            with self._lock:
                self._on_event = None
                self._held.clear()

        for listener in (kb, ms):
            if listener is not None:
                listener.stop()
                if threading.current_thread() is not listener:
                    listener.join(timeout=2.0)


def _create_unique_session_dir(out_root: Path) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = out_root / stem
    if not candidate.exists():
        candidate.mkdir(parents=True, exist_ok=False)
        return candidate
    suffix = 1
    while True:
        candidate = out_root / f"{stem}-{suffix}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        suffix += 1


class SessionRecorder:
    """Records normalized frames and synchronized SPACE/left-mouse events to disk."""

    def __init__(
        self,
        capture_source: CaptureSource,
        window_provider: WindowProvider,
        input_monitor: InputMonitor,
        out_root: Path,
        cfg: AppConfig,
    ) -> None:
        self._capture = capture_source
        self._window_provider = window_provider
        self._input_monitor = input_monitor
        self._out_root = out_root
        self._cfg = cfg

        self._session_dir = _create_unique_session_dir(out_root)
        self._frames_dir = self._session_dir / "frames"
        self._frames_dir.mkdir(parents=True, exist_ok=True)

        self._stop_event = threading.Event()
        self._queue: queue.Queue[tuple[Path, np.ndarray] | None] = queue.Queue(
            maxsize=cfg.recording.queue_size
        )
        self._csv_lock = threading.Lock()
        self._stats_lock = threading.Lock()

        self._frames_fp = None
        self._inputs_fp = None
        self._frames_writer = None
        self._inputs_writer = None
        self._last_flush = 0.0

        self._t0 = 0.0
        self._start_wall = ""
        self._started = False
        self._stopped = False
        self._summary: RecordingSummary | None = None

        self._capture_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None

        self._total_frames = 0
        self._skipped_frames = 0
        self._dropped_frames = 0
        self._foreground_frames = 0
        self._human_input_events = 0
        self._injected_input_events = 0
        self._window_title: str | None = None
        self._start_client_size: list[int] | None = None

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    def start(self) -> None:
        if self._started:
            return
        self._started = True

        self._frames_fp = (self._session_dir / "frames.csv").open(
            "w", encoding="utf-8", newline=""
        )
        self._inputs_fp = (self._session_dir / "inputs.csv").open(
            "w", encoding="utf-8", newline=""
        )
        self._frames_writer = csv.writer(self._frames_fp)
        self._inputs_writer = csv.writer(self._inputs_fp)
        self._frames_writer.writerow(
            ["idx", "t", "grab_ms", "filename", "foreground", "client_w", "client_h", "skipped"]
        )
        self._inputs_writer.writerow(["t", "device", "key", "event", "injected"])
        self._frames_fp.flush()
        self._inputs_fp.flush()

        self._t0 = time.perf_counter()
        self._last_flush = self._t0
        self._start_wall = datetime.now(timezone.utc).isoformat()

        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="coinrush-writer", daemon=True
        )
        self._writer_thread.start()
        try:
            self._input_monitor.start(self._t0, self._on_input_event)
            capture_thread = threading.Thread(
                target=self._capture_loop, name="coinrush-capture", daemon=True
            )
            capture_thread.start()
            self._capture_thread = capture_thread
        except Exception:
            self.stop()
            raise

    def _on_input_event(self, ev: InputEvent) -> None:
        with self._stats_lock:
            if ev.injected:
                self._injected_input_events += 1
            else:
                self._human_input_events += 1
        with self._csv_lock:
            if self._inputs_writer is None or self._inputs_fp is None:
                return
            self._inputs_writer.writerow(
                [f"{ev.t:.6f}", ev.device, ev.key, ev.event, int(ev.injected)]
            )
            now = time.perf_counter()
            if now - self._last_flush >= 1.0:
                self._inputs_fp.flush()
                if self._frames_fp is not None:
                    self._frames_fp.flush()
                self._last_flush = now

    def _writer_loop(self) -> None:
        quality = self._cfg.capture.jpeg_quality
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    break
                frame_path, frame = item
                ok, buf = cv2.imencode(".jpg", frame, encode_params)
                if ok:
                    frame_path.write_bytes(buf.tobytes())
                else:
                    logger.warning("JPEG 编码失败: %s", frame_path)
            except Exception as exc:
                logger.warning("写入帧失败: %s", exc)
            finally:
                self._queue.task_done()

    def _capture_loop(self) -> None:
        period = 1.0 / self._cfg.capture.fps
        next_tick = time.perf_counter()
        idx = 0
        try:
            while not self._stop_event.is_set():
                win = self._window_provider.find_window()
                t = time.perf_counter() - self._t0

                if win is None or win.minimized or win.client_rect_screen.width <= 0 or win.client_rect_screen.height <= 0:
                    self._record_frame_row(idx, t, 0.0, "", 0, 0, 0, "minimized_or_missing")
                    with self._stats_lock:
                        self._total_frames += 1
                        self._skipped_frames += 1
                else:
                    rect = win.client_rect_screen
                    fg = 1 if self._window_provider.is_foreground(win.hwnd) else 0
                    with self._stats_lock:
                        if self._window_title is None:
                            self._window_title = win.title
                        if self._start_client_size is None:
                            self._start_client_size = [rect.width, rect.height]
                        if fg:
                            self._foreground_frames += 1

                    g0 = time.perf_counter()
                    raw = self._capture.grab(rect)
                    grab_ms = (time.perf_counter() - g0) * 1000.0

                    if raw is None:
                        self._record_frame_row(
                            idx, t, grab_ms, "", fg, rect.width, rect.height, "grab_failed"
                        )
                        with self._stats_lock:
                            self._total_frames += 1
                            self._skipped_frames += 1
                    else:
                        norm = self._capture.normalize(
                            raw, self._cfg.capture.out_w, self._cfg.capture.out_h
                        )
                        rel_name = f"frames/{idx:06d}.jpg"
                        frame_path = self._session_dir / rel_name
                        try:
                            self._queue.put_nowait((frame_path, norm))
                            self._record_frame_row(
                                idx, t, grab_ms, rel_name, fg, rect.width, rect.height, ""
                            )
                            with self._stats_lock:
                                self._total_frames += 1
                        except queue.Full:
                            self._record_frame_row(
                                idx, t, grab_ms, "", fg, rect.width, rect.height, "queue_full"
                            )
                            with self._stats_lock:
                                self._total_frames += 1
                                self._dropped_frames += 1

                idx += 1
                next_tick += period
                now = time.perf_counter()
                if next_tick < now:
                    next_tick = now + period
                delay = next_tick - now
                if delay > 0.0:
                    self._stop_event.wait(delay)
        finally:
            self._capture.close_thread()

    def _record_frame_row(
        self,
        idx: int,
        t: float,
        grab_ms: float,
        filename: str,
        fg: int,
        cw: int,
        ch: int,
        skipped: str,
    ) -> None:
        with self._csv_lock:
            if self._frames_writer is None or self._frames_fp is None:
                return
            self._frames_writer.writerow(
                [idx, f"{t:.6f}", f"{grab_ms:.2f}", filename, fg, cw, ch, skipped]
            )
            now = time.perf_counter()
            if now - self._last_flush >= 1.0:
                self._frames_fp.flush()
                if self._inputs_fp is not None:
                    self._inputs_fp.flush()
                self._last_flush = now

    def stop(self) -> RecordingSummary:
        if self._stopped and self._summary is not None:
            return self._summary
        self._stopped = True
        self._stop_event.set()

        if self._capture_thread is not None:
            self._capture_thread.join(timeout=5.0)
            self._capture_thread = None

        self._input_monitor.stop()

        if self._writer_thread is not None:
            self._queue.put(None)
            self._writer_thread.join(timeout=10.0)
            self._writer_thread = None

        duration_s = max(0.0, time.perf_counter() - self._t0) if self._started else 0.0
        end_wall = datetime.now(timezone.utc).isoformat()

        with self._csv_lock:
            if self._frames_fp is not None:
                self._frames_fp.flush()
                self._frames_fp.close()
                self._frames_fp = None
                self._frames_writer = None
            if self._inputs_fp is not None:
                self._inputs_fp.flush()
                self._inputs_fp.close()
                self._inputs_fp = None
                self._inputs_writer = None

        with self._stats_lock:
            warnings: list[str] = []
            if self._foreground_frames > 0 and self._human_input_events == 0:
                msg = (
                    "警告：本次录制包含前台游戏帧，但未捕获到任何非注入的 SPACE 或鼠标左键输入。"
                    "请检查游戏是否以管理员权限运行而脚本未使用管理员权限启动。"
                )
                warnings.append(msg)
                logger.warning(msg)

            meta = {
                "app_version": __version__,
                "process_name": self._cfg.window.process_name,
                "window_title": self._window_title,
                "start_client_size": self._start_client_size,
                "out_size": [self._cfg.capture.out_w, self._cfg.capture.out_h],
                "normalized": True,
                "fps_target": self._cfg.capture.fps,
                "jpeg_quality": self._cfg.capture.jpeg_quality,
                "start_wall_time": self._start_wall,
                "end_wall_time": end_wall,
                "duration_s": round(duration_s, 6),
                "total_frames": self._total_frames,
                "skipped_frames": self._skipped_frames,
                "dropped_frames": self._dropped_frames,
                "foreground_frames": self._foreground_frames,
                "human_input_events": self._human_input_events,
                "injected_input_events": self._injected_input_events,
            }
            (self._session_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            self._summary = RecordingSummary(
                session_dir=self._session_dir,
                total_frames=self._total_frames,
                skipped_frames=self._skipped_frames,
                dropped_frames=self._dropped_frames,
                foreground_frames=self._foreground_frames,
                human_input_events=self._human_input_events,
                injected_input_events=self._injected_input_events,
                duration_s=duration_s,
                warnings=warnings,
            )
            return self._summary
