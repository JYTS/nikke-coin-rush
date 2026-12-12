"""Live non-blocking auto-play runner with async settlement OCR & death clip logging."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import time
from typing import Protocol

import cv2
import numpy as np

from coinrush.bot.config import BotConfig
from coinrush.bot.flight_log import (
    FlightRecorder,
    TraceEntry,
    classify_death,
    save_run_artifacts,
)
from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.config import AppConfig
from coinrush.hotkeys import HotkeyListener
from coinrush.input import KeyController
from coinrush.recorder import WindowProvider
from coinrush.vision.detector import VisionDetector
from coinrush.vision.overlay import draw_perception_overlay
from coinrush.vision.settlement import (
    OcrBackend,
    SettlementResult,
    WinRtOcrBackend,
    is_settlement_ready,
    read_settlement,
)
from coinrush.vision.types import GameState
from coinrush.window import Rect, WindowInfo

logger = logging.getLogger(__name__)


class PlayfieldCaptureSource(Protocol):
    def grab_playfield_canvas(
        self,
        client_rect: Rect,
        x1: int,
        x2: int,
        out_w: int = 1280,
        out_h: int = 720,
    ) -> np.ndarray | None: ...

    def close_thread(self) -> None: ...


class BotRunner:
    """Tick-driven live bot loop with focus, F8/F9, and state-change key safety."""

    _WINDOW_REFRESH_S = 0.50
    _SETTLEMENT_TIMEOUT_S = 2.50
    _MAX_GAME_OVER_PENDING_FRAMES = 6

    def __init__(
        self,
        capture_source: PlayfieldCaptureSource,
        window_provider: WindowProvider,
        key_controller: KeyController,
        detector: VisionDetector,
        tracker: PerceptionTracker,
        policy: BotPolicy,
        hotkeys: HotkeyListener,
        cfg: AppConfig,
        active_hwnd_box: list[int],
        bot_cfg: BotConfig | None = None,
        debug_window: bool = False,
        ocr_backend: OcrBackend | None = None,
    ) -> None:
        self._capture = capture_source
        self._window_provider = window_provider
        self._ctrl = key_controller
        self._detector = detector
        self._tracker = tracker
        self._policy = policy
        self._hk = hotkeys
        self._cfg = cfg
        self._bot_cfg = bot_cfg if bot_cfg is not None else cfg.bot
        self._active_hwnd_box = active_hwnd_box
        self._debug_window = debug_window
        self._ocr_backend: OcrBackend = ocr_backend if ocr_backend is not None else WinRtOcrBackend()

    def _reset_control(self) -> None:
        self._ctrl.release_all()
        self._tracker.reset()
        self._policy.reset()

    def run(self) -> int:
        """Run the main control loop until stop hotkey or Ctrl+C."""
        bcfg = self._bot_cfg
        vcfg = self._cfg.vision
        period = 1.0 / bcfg.target_fps
        win_name = "coinrush bot debug"
        save_enabled = bcfg.save_run_logs or bcfg.save_death_clip
        out_root = Path(self._cfg.recording.dir)

        if self._debug_window:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        cached_win: WindowInfo | None = None
        last_win_query = -1e9
        was_active = False

        flight_recorder = FlightRecorder(int(round(bcfg.clip_seconds * bcfg.target_fps)))
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coinrush-runlog")

        # Per-run stats
        in_run = False
        run_start_t: float | None = None
        last_playing_t: float | None = None
        run_jumps = 0
        run_grapples = 0
        run_max_vx = bcfg.default_vx_px_s
        run_frames = 0
        run_grab_ms = 0.0
        run_infer_ms = 0.0
        prev_state = "IDLE"
        game_over_pending_frames = 0
        pending_settlement = False
        pending_settlement_t0 = 0.0
        last_settlement_canvas: np.ndarray | None = None

        def _reset_run_stats() -> None:
            nonlocal in_run, run_start_t, last_playing_t, run_jumps, run_grapples
            nonlocal run_max_vx, run_frames, run_grab_ms, run_infer_ms, prev_state
            nonlocal game_over_pending_frames, pending_settlement, pending_settlement_t0, last_settlement_canvas
            in_run = False
            run_start_t = None
            last_playing_t = None
            run_jumps = 0
            run_grapples = 0
            run_max_vx = bcfg.default_vx_px_s
            run_frames = 0
            run_grab_ms = 0.0
            run_infer_ms = 0.0
            prev_state = "IDLE"
            game_over_pending_frames = 0
            pending_settlement = False
            pending_settlement_t0 = 0.0
            last_settlement_canvas = None
            flight_recorder.clear()

        def _finalize_worker(
            entries: list[TraceEntry],
            s_canvas: np.ndarray | None,
            stats: dict,
        ) -> None:
            try:
                settlement = (
                    read_settlement(s_canvas, backend=self._ocr_backend)
                    if s_canvas is not None
                    else SettlementResult(None, None, None, ())
                )
                death_cause = classify_death(entries, ref_player_x=vcfg.ref_player_x)
                run_dir: Path | None = None
                if save_enabled:
                    run_dir = save_run_artifacts(
                        out_root=out_root,
                        entries=entries,
                        settlement_canvas=s_canvas,
                        vision_cfg=vcfg,
                        settlement=settlement,
                        death_cause=death_cause,
                        run_stats=stats,
                        save_clip=bcfg.save_death_clip,
                        save_csv=bcfg.save_run_logs,
                    )

                dist_s = f"{settlement.distance_m}m" if settlement.distance_m is not None else "?"
                coin_s = str(settlement.coin_point) if settlement.coin_point is not None else "?"
                score_s = str(settlement.total_score) if settlement.total_score is not None else "?"
                dir_s = f" | 复盘={run_dir}" if run_dir is not None else ""
                print(
                    f"[本局结算] 距离={dist_s} 金币分={coin_s} 总分={score_s} 死因={death_cause} | "
                    f"帧数={stats['frames']} 跳跃={stats['jumps']} 钩爪={stats['grapples']} "
                    f"峰值速度={stats['max_vx']:.0f}px/s | 平均抓图={stats['avg_grab_ms']:.1f}ms "
                    f"识别={stats['avg_infer_ms']:.1f}ms{dir_s}"
                )
            except Exception as exc:
                logger.exception("后台保存结算日志失败: %s", exc)

        def _submit_pending_run() -> None:
            entries = flight_recorder.snapshot()
            s_canvas = last_settlement_canvas
            dur_s = (
                max(0.0, last_playing_t - run_start_t)
                if (run_start_t is not None and last_playing_t is not None)
                else 0.0
            )
            stats = {
                "duration_s": dur_s,
                "frames": run_frames,
                "jumps": run_jumps,
                "grapples": run_grapples,
                "max_vx": run_max_vx,
                "avg_grab_ms": run_grab_ms / max(1, run_frames),
                "avg_infer_ms": run_infer_ms / max(1, run_frames),
            }
            _reset_run_stats()
            if entries or s_canvas is not None:
                executor.submit(_finalize_worker, entries, s_canvas, stats)

        try:
            while not self._hk.stop_event.is_set():
                tick_t0 = time.perf_counter()

                if not self._hk.is_active:
                    if was_active or self._ctrl.pressed_keys or pending_settlement:
                        self._reset_control()
                        if pending_settlement:
                            _submit_pending_run()
                        else:
                            _reset_run_stats()
                        if was_active:
                            print("[暂停] 已暂停并释放按键（按 F8 继续，F9 退出）。")
                    was_active = False
                    self._hk.stop_event.wait(0.05)
                    continue

                if not was_active:
                    was_active = True
                    print("[运行中] 自动操作已启动（按 F8 暂停，F9 急停）。")

                # Throttle window enumeration; fast-check foreground every tick
                if cached_win is None or (tick_t0 - last_win_query) >= self._WINDOW_REFRESH_S:
                    cached_win = self._window_provider.find_window()
                    last_win_query = tick_t0
                    self._active_hwnd_box[0] = cached_win.hwnd if cached_win is not None else 0

                if (
                    cached_win is None
                    or cached_win.minimized
                    or cached_win.client_rect_screen.width <= 0
                    or cached_win.client_rect_screen.height <= 0
                    or not self._window_provider.is_foreground(cached_win.hwnd)
                ):
                    if self._ctrl.pressed_keys or in_run or pending_settlement:
                        self._reset_control()
                        if pending_settlement:
                            _submit_pending_run()
                        else:
                            _reset_run_stats()
                    cached_win = None
                    self._active_hwnd_box[0] = 0
                    self._hk.stop_event.wait(0.05)
                    continue

                g0 = time.perf_counter()
                canvas = self._capture.grab_playfield_canvas(
                    cached_win.client_rect_screen,
                    vcfg.playfield_x1,
                    vcfg.playfield_x2,
                    self._cfg.capture.out_w,
                    self._cfg.capture.out_h,
                )
                grab_ms = (time.perf_counter() - g0) * 1000.0
                if canvas is None:
                    self._reset_control()
                    if pending_settlement:
                        _submit_pending_run()
                    else:
                        _reset_run_stats()
                    self._hk.stop_event.wait(0.05)
                    continue

                now_t = time.perf_counter()
                perc = self._detector.analyze(canvas)

                # Finalize previous run BEFORE recording a new run on early restart
                if pending_settlement and perc.state in (
                    GameState.LOADING,
                    GameState.COUNTDOWN,
                    GameState.PLAYING,
                ):
                    _submit_pending_run()

                ts: TrackedState = self._tracker.update(now_t, perc)
                dec: ActionDecision = self._policy.step(ts)

                is_down = "space" in self._ctrl.pressed_keys
                if dec.desired_space_down and not is_down:
                    if not self._ctrl.down("space"):
                        self._reset_control()
                        if pending_settlement:
                            _submit_pending_run()
                        else:
                            _reset_run_stats()
                        self._hk.stop_event.wait(0.05)
                        continue
                elif not dec.desired_space_down and is_down:
                    self._ctrl.up("space")

                actual_down = "space" in self._ctrl.pressed_keys

                if perc.state == GameState.PLAYING:
                    if not in_run:
                        in_run = True
                        run_start_t = now_t
                    last_playing_t = now_t
                    run_frames += 1
                    run_grab_ms += grab_ms
                    run_infer_ms += perc.infer_ms
                    run_max_vx = max(run_max_vx, ts.vx_px_s)
                    if dec.state == "JUMP_TAP" and prev_state != "JUMP_TAP":
                        run_jumps += 1
                    elif dec.state == "GRAPPLING" and prev_state != "GRAPPLING":
                        run_grapples += 1
                    prev_state = dec.state
                    if save_enabled:
                        flight_recorder.append(
                            TraceEntry(
                                t=now_t,
                                pf_bgr=canvas[:, vcfg.playfield_x1 : vcfg.playfield_x2].copy(),
                                perception=perc,
                                ts=ts,
                                decision=dec,
                                space_down=actual_down,
                                grab_ms=grab_ms,
                            )
                        )
                elif perc.state == GameState.GAME_OVER_PENDING and in_run:
                    if save_enabled and game_over_pending_frames < self._MAX_GAME_OVER_PENDING_FRAMES:
                        game_over_pending_frames += 1
                        flight_recorder.append(
                            TraceEntry(
                                t=now_t,
                                pf_bgr=canvas[:, vcfg.playfield_x1 : vcfg.playfield_x2].copy(),
                                perception=perc,
                                ts=ts,
                                decision=dec,
                                space_down=actual_down,
                                grab_ms=grab_ms,
                            )
                        )
                elif perc.state == GameState.SETTLEMENT and in_run:
                    if not save_enabled:
                        avg_g = run_grab_ms / max(1, run_frames)
                        avg_i = run_infer_ms / max(1, run_frames)
                        print(
                            f"[本局结算] 帧数={run_frames} 跳跃={run_jumps} 钩爪={run_grapples} "
                            f"峰值速度={run_max_vx:.0f}px/s | 平均抓图={avg_g:.1f}ms 识别={avg_i:.1f}ms"
                        )
                        _reset_run_stats()
                    else:
                        if not pending_settlement:
                            pending_settlement = True
                            pending_settlement_t0 = now_t
                        last_settlement_canvas = canvas.copy()
                        if (
                            is_settlement_ready(canvas, vcfg)
                            or (now_t - pending_settlement_t0) >= self._SETTLEMENT_TIMEOUT_S
                        ):
                            _submit_pending_run()
                elif pending_settlement:
                    if (now_t - pending_settlement_t0) >= self._SETTLEMENT_TIMEOUT_S:
                        _submit_pending_run()

                if self._debug_window:
                    vis = draw_perception_overlay(canvas, perc, vcfg)
                    cv2.putText(
                        vis,
                        f"BOT: {dec.state} ({dec.reason}) vx={ts.vx_px_s:.0f} down={int(dec.desired_space_down)}",
                        (926, 365),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (80, 220, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(win_name, vis)
                    if cv2.waitKey(1) in (ord("q"), ord("Q"), 27):
                        self._hk.stop_event.set()
                        break

                elapsed = time.perf_counter() - tick_t0
                remain = period - elapsed
                if remain > 0.0:
                    self._hk.stop_event.wait(remain)
        except KeyboardInterrupt:
            print("\n[中断] 收到 Ctrl+C，正在释放所有按键...")
            return 130
        finally:
            self._ctrl.release_all()
            if pending_settlement:
                _submit_pending_run()
            executor.shutdown(wait=True)
            self._capture.close_thread()
            if self._debug_window:
                cv2.destroyAllWindows()

        return 0
