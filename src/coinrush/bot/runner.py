"""Live non-blocking auto-play runner with async settlement OCR & death clip logging."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import logging
from pathlib import Path
import random
from threading import BoundedSemaphore
import time
from typing import Protocol

import cv2
import numpy as np

from coinrush.bot.auto_start import AutoStartBatch, COUNTDOWN_MAX_GAP_S, update_countdown_evidence
from coinrush.bot.config import BotConfig
from coinrush.bot.flight_log import (
    FlightRecorder,
    RecordedEvent,
    TraceEntry,
    classify_death,
    save_pickup_observation,
    save_run_artifacts,
)
from coinrush.bot.frame_timing import RunTiming
from coinrush.bot.pickup_stats import PickupStats
from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.capture import norm_to_client
from coinrush.config import AppConfig
from coinrush.dpi import windows_timer_resolution_1ms
from coinrush.hotkeys import HotkeyListener
from coinrush.input import KeyController
from coinrush.recorder import WindowProvider
from coinrush.vision.detector import TerminalStateGuard, VisionDetector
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
        *,
        auto_start_target: WindowInfo | None = None,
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
        self._auto_start_target = auto_start_target

    def _reset_control(self) -> None:
        self._ctrl.release_all()
        self._tracker.reset()
        self._policy.reset()

    def _find_window(self) -> WindowInfo | None:
        window = self._window_provider.find_window()
        target = self._auto_start_target
        if window is not None and target is not None:
            # The bounded batch can send input only to the window checked by the CLI.
            if (window.hwnd, window.pid) != (target.hwnd, target.pid):
                return None
        return window

    def _click_restart(self, window: WindowInfo, rng: random.Random) -> bool:
        rect = window.client_rect_screen
        jitter = self._bot_cfg.enable_human_jitter
        dx = rng.uniform(-18.0, 18.0) if jitter else 0.0
        dy = rng.uniform(-6.0, 6.0) if jitter else 0.0
        cx, cy = norm_to_client(
            715.0 + dx,
            633.0 + dy,
            rect.width,
            rect.height,
            self._cfg.capture.out_w,
            self._cfg.capture.out_h,
        )
        return self._ctrl.click_screen(
            rect.left + int(round(cx)), rect.top + int(round(cy)), hold_s=0.055,
        )

    def run(self) -> int:
        """Run the main control loop, optionally with a bounded auto-start batch."""
        bcfg = self._bot_cfg
        vcfg = self._cfg.vision
        period = 1.0 / bcfg.target_fps
        win_name = "coinrush bot debug"
        save_enabled = bcfg.save_run_logs or bcfg.save_death_clip
        out_root = Path(self._cfg.recording.dir)
        batch = (
            AutoStartBatch(bcfg.max_runs, time.perf_counter())
            if self._auto_start_target is not None
            else None
        )

        if self._debug_window:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        cached_win: WindowInfo | None = None
        last_win_query = -1e9
        was_active = False
        terminal_guard = TerminalStateGuard(bcfg.target_fps)

        flight_recorder = FlightRecorder(int(round(bcfg.clip_seconds * bcfg.target_fps)))
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coinrush-runlog")
        event_clip_len = 60

        # Batch auto-restart state
        completed_runs = 0
        pause_count = 0
        settlement_ready_t: float | None = None
        last_restart_click_t = -1e9
        restart_rng = random.Random()

        # Per-run stats & mid-run event blackbox state
        in_run = False
        run_start_t: float | None = None
        run_start_observed: bool | None = None
        next_start_observed: bool | None = None
        last_countdown_t: float | None = None
        opening_countdown_t: float | None = None
        restart_transition = False
        last_frame_playing = False
        last_playing_t: float | None = None
        run_jumps = 0
        run_grapples = 0
        run_max_vx = bcfg.default_vx_px_s
        run_frames = 0
        run_grab_ms = 0.0
        run_infer_ms = 0.0
        run_timing = RunTiming(bcfg.target_fps) if save_enabled else None
        run_pickups = PickupStats(bcfg, vcfg.ref_player_x) if save_enabled else None
        pickup_ocr_slots = BoundedSemaphore(2)
        prev_state = "IDLE"
        game_over_pending_frames = 0
        pending_settlement = False
        pending_settlement_t0 = 0.0
        last_settlement_canvas: np.ndarray | None = None

        run_damage_hits = 0
        run_grapple_whiffs = 0
        run_rush_entries = 0
        hp_window: deque[tuple[float, float]] = deque()
        dmg_consec = 0
        last_non_normal_t = -1e9
        last_dmg_event_t = -1e9
        last_whiff_event_t = -1e9
        last_rush_event_t = -1e9
        whiff_consec = 0
        was_in_rush = False
        grapple_entered_t: float | None = None
        pending_events: list[dict] = []
        run_events: list[RecordedEvent] = []

        def _reset_run_stats() -> None:
            nonlocal in_run, run_start_t, run_start_observed, last_playing_t, run_jumps, run_grapples
            nonlocal run_max_vx, run_frames, run_grab_ms, run_infer_ms, prev_state, run_timing, run_pickups
            nonlocal game_over_pending_frames, pending_settlement, pending_settlement_t0, last_settlement_canvas
            nonlocal run_damage_hits, run_grapple_whiffs, run_rush_entries
            nonlocal dmg_consec, last_non_normal_t, last_dmg_event_t, last_whiff_event_t, last_rush_event_t
            nonlocal whiff_consec, was_in_rush, grapple_entered_t
            in_run = False
            run_start_t = None
            run_start_observed = None
            last_playing_t = None
            run_jumps = 0
            run_grapples = 0
            run_max_vx = bcfg.default_vx_px_s
            run_frames = 0
            run_grab_ms = 0.0
            run_infer_ms = 0.0
            if run_timing is not None:
                run_timing = RunTiming(bcfg.target_fps)
                run_pickups = PickupStats(bcfg, vcfg.ref_player_x)
            prev_state = "IDLE"
            game_over_pending_frames = 0
            pending_settlement = False
            pending_settlement_t0 = 0.0
            last_settlement_canvas = None
            run_damage_hits = 0
            run_grapple_whiffs = 0
            run_rush_entries = 0
            hp_window.clear()
            dmg_consec = 0
            last_non_normal_t = -1e9
            last_dmg_event_t = -1e9
            last_whiff_event_t = -1e9
            last_rush_event_t = -1e9
            whiff_consec = 0
            was_in_rush = False
            grapple_entered_t = None
            pending_events.clear()
            run_events.clear()
            flight_recorder.clear()

        def _enqueue_event(kind: str, run_t: float, detail: dict) -> None:
            if (
                bcfg.save_death_clip
                and bcfg.save_event_clips
                and (len(run_events) + len(pending_events)) < bcfg.max_events_per_run
            ):
                pending_events.append(
                    {
                        "kind": kind,
                        "run_t": run_t,
                        "detail": detail,
                        "post_left": 15,
                    }
                )

        def _reserve_pickup_ocr(pickups: PickupStats) -> bool:
            reserved = pickups.rush.needs_ocr and pickup_ocr_slots.acquire(blocking=False)
            if not reserved:
                pickups.rush.discard_images()
            return reserved

        def _pickup_summary(pickups: PickupStats, reserved: bool) -> dict:
            try:
                read_rows = getattr(self._ocr_backend, "recognize_png_with_rows", None) if reserved else None
                return pickups.summary(read_rows)
            finally:
                if reserved:
                    pickup_ocr_slots.release()

        def _submit_unsettled_pickups(reason: str) -> None:
            if run_pickups is None or not in_run:
                return
            run_pickups.interrupt(reason)
            if not run_pickups.has_evidence:
                return

            def save_partial(pickups: PickupStats, reserved: bool) -> None:
                try:
                    save_pickup_observation(out_root, reason, _pickup_summary(pickups, reserved))
                except Exception:
                    logger.exception("后台保存中断的道具观察失败")

            executor.submit(save_partial, run_pickups, _reserve_pickup_ocr(run_pickups))

        def _finalize_worker(
            entries: list[TraceEntry],
            s_canvas: np.ndarray | None,
            stats: dict,
            events: list[RecordedEvent],
            pickups: PickupStats | None,
            reserved: bool,
        ) -> None:
            try:
                if pickups is not None:
                    try:
                        stats["pickup_evidence"] = _pickup_summary(pickups, reserved)
                    except Exception:
                        logger.exception("后台汇总道具观察失败")
                settlement = (
                    read_settlement(s_canvas, backend=self._ocr_backend)
                    if s_canvas is not None
                    else SettlementResult(None, None, None, ())
                )
                death_cause = classify_death(
                    [entry for entry in entries if not entry.perception.is_transition],
                    ref_player_x=vcfg.ref_player_x,
                )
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
                        events=events,
                    )

                dist_s = f"{settlement.distance_m}m" if settlement.distance_m is not None else "?"
                coin_s = str(settlement.coin_point) if settlement.coin_point is not None else "?"
                score_s = str(settlement.total_score) if settlement.total_score is not None else "?"
                dir_s = f" | 复盘={run_dir}" if run_dir is not None else ""
                print(
                    f"[本局结算] 距离={dist_s} 金币分={coin_s} 总分={score_s} 死因={death_cause} | "
                    f"帧数={stats['frames']} 跳跃={stats['jumps']} 钩爪={stats['grapples']} "
                    f"受伤={stats['damage_hits']} 空钩={stats['grapple_whiffs']} 进RUSH={stats['rush_entries']} "
                    f"峰值速度={stats['max_vx']:.0f}px/s | 平均抓图={stats['avg_grab_ms']:.1f}ms "
                    f"识别={stats['avg_infer_ms']:.1f}ms{dir_s}"
                )
            except Exception as exc:
                logger.exception("后台保存结算日志失败: %s", exc)

        def _submit_pending_run() -> None:
            nonlocal completed_runs
            if not save_enabled:
                avg_g = run_grab_ms / max(1, run_frames)
                avg_i = run_infer_ms / max(1, run_frames)
                print(
                    f"[本局结算] 帧数={run_frames} 跳跃={run_jumps} 钩爪={run_grapples} "
                    f"受伤={run_damage_hits} 空钩={run_grapple_whiffs} 进RUSH={run_rush_entries} "
                    f"峰值速度={run_max_vx:.0f}px/s | 平均抓图={avg_g:.1f}ms 识别={avg_i:.1f}ms"
                )
                completed_runs += 1
                _reset_run_stats()
                return
            entries = flight_recorder.snapshot()
            if pending_events:
                clip_tail = entries[-event_clip_len:]
                for pev in pending_events:
                    run_events.append(
                        RecordedEvent(
                            kind=pev["kind"],
                            run_t=pev["run_t"],
                            detail=pev["detail"],
                            entries=list(clip_tail),
                        )
                    )
                pending_events.clear()
            events_snap = list(run_events)
            s_canvas = last_settlement_canvas
            dur_s = (
                max(0.0, last_playing_t - run_start_t)
                if (run_start_t is not None and last_playing_t is not None)
                else 0.0
            )
            stats = {
                "duration_s": dur_s,
                "start_observed": run_start_observed,
                "frames": run_frames,
                "jumps": run_jumps,
                "grapples": run_grapples,
                "damage_hits": run_damage_hits,
                "grapple_whiffs": run_grapple_whiffs,
                "rush_entries": run_rush_entries,
                "max_vx": run_max_vx,
                "avg_grab_ms": run_grab_ms / max(1, run_frames),
                "avg_infer_ms": run_infer_ms / max(1, run_frames),
                "config_snapshot": {"bot": asdict(bcfg), "vision": asdict(vcfg)},
            }
            if run_timing is not None:
                stats["frame_timing"] = run_timing.summary()
            if run_frames > 0 or s_canvas is not None:
                completed_runs += 1
            pickups = run_pickups
            if pickups is not None:
                pickups.interrupt("settlement")
            _reset_run_stats()
            if entries or s_canvas is not None:
                reserved = _reserve_pickup_ocr(pickups) if pickups is not None else False
                executor.submit(_finalize_worker, entries, s_canvas, stats, events_snap, pickups, reserved)

        def _break_observation(reason: str) -> None:
            if run_timing is not None:
                run_timing.intervals.break_sequence()
            if run_pickups is not None:
                run_pickups.interrupt(reason)

        def _interrupt_observation(reason: str) -> None:
            nonlocal next_start_observed, run_start_observed, last_countdown_t, opening_countdown_t, restart_transition
            terminal_guard.interrupt()
            self._reset_control()
            _break_observation(reason)
            last_countdown_t = None
            opening_countdown_t = None
            restart_transition = False
            if batch is not None:
                batch.interrupt(time.perf_counter())
                if batch.playing and in_run:
                    run_start_observed = False
                    return
            if pending_settlement:
                _submit_pending_run()
                next_start_observed = None
            else:
                if in_run:
                    next_start_observed = False if last_frame_playing else None
                    _submit_unsettled_pickups(reason)
                elif next_start_observed is True:
                    next_start_observed = None
                _reset_run_stats()

        try:
            with windows_timer_resolution_1ms():
                while not self._hk.stop_event.is_set():
                    tick_t0 = time.perf_counter()

                    if batch is not None:
                        reason = batch.stop_reason(tick_t0)
                        if reason is not None:
                            print(f"[自动启动停止] {reason}（已完成 {batch.completed_runs}/{batch.max_runs} 局）。")
                            break
                    current_pause_count = self._hk.pause_count
                    if current_pause_count != pause_count:
                        pause_count = current_pause_count
                        _interrupt_observation("paused")

                    if not self._hk.is_active:
                        settlement_ready_t = None
                        if was_active or self._ctrl.pressed_keys or pending_settlement:
                            _interrupt_observation("paused")
                            if was_active:
                                print("[暂停] 已暂停并释放按键（按 F8 继续，F9 退出）。")
                        else:
                            terminal_guard.interrupt()
                            self._ctrl.release_all()
                        was_active = False
                        self._hk.stop_event.wait(0.05)
                        continue

                    if not was_active:
                        was_active = True
                        if batch is None:
                            print("[运行中] 自动操作已启动（按 F8 暂停，F9 急停）。")

                    # Throttle window enumeration; fast-check foreground every tick
                    if cached_win is None or (tick_t0 - last_win_query) >= self._WINDOW_REFRESH_S:
                        cached_win = self._find_window()
                        last_win_query = tick_t0
                        self._active_hwnd_box[0] = cached_win.hwnd if cached_win is not None else 0

                    if (
                        cached_win is None
                        or cached_win.minimized
                        or cached_win.client_rect_screen.width <= 0
                        or cached_win.client_rect_screen.height <= 0
                        or not self._window_provider.is_foreground(cached_win.hwnd)
                    ):
                        settlement_ready_t = None
                        if batch is not None or self._ctrl.pressed_keys or in_run or pending_settlement or opening_countdown_t is not None:
                            _interrupt_observation("focus_lost")
                        else:
                            terminal_guard.interrupt()
                            self._ctrl.release_all()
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
                        settlement_ready_t = None
                        _interrupt_observation("capture_failed")
                        self._hk.stop_event.wait(0.05)
                        continue

                    now_t = time.perf_counter()
                    perc = self._detector.analyze(canvas)
                    if self._hk.stop_event.is_set():
                        self._ctrl.release_all()
                        break
                    current_pause_count = self._hk.pause_count
                    if not self._hk.is_active or current_pause_count != pause_count:
                        pause_count = current_pause_count
                        _interrupt_observation("paused")
                        continue

                    if perc.state == GameState.COUNTDOWN:
                        # A seen pause/load/terminal transition and a second nearby countdown
                        # frame are required to replace an already observed round.
                        confirmed_restart = (
                            (restart_transition or pending_settlement)
                            and last_countdown_t is not None
                            and now_t - last_countdown_t <= COUNTDOWN_MAX_GAP_S
                        )
                        last_countdown_t = now_t
                        if (in_run or (batch is not None and batch.playing)) and not confirmed_restart:
                            perc = replace(perc, state=GameState.UNKNOWN)
                    else:
                        last_countdown_t = None
                        if perc.state in (GameState.LOADING, GameState.PAUSED):
                            restart_transition = True
                        elif perc.state == GameState.PLAYING and not perc.is_transition:
                            restart_transition = False
                    perc = terminal_guard.update(now_t, perc)
                    if batch is None:
                        opening_countdown_t = update_countdown_evidence(opening_countdown_t, now_t, perc)

                    if perc.state == GameState.PAUSED:
                        self._reset_control()
                        _break_observation("paused")
                        if batch is not None:
                            batch.interrupt(now_t)
                            if batch.playing and in_run:
                                run_start_observed = False
                        # An earlier frame of the opening pause card may have looked like results.
                        pending_settlement = False
                        last_settlement_canvas = None
                        next_start_observed = None

                    batch_ready = False
                    if batch is not None:
                        if batch.stop_reason(time.perf_counter()) is not None:
                            self._ctrl.release_all()
                            continue
                        if not self._window_provider.is_foreground(cached_win.hwnd):
                            _interrupt_observation("focus_lost")
                            cached_win = None
                            self._active_hwnd_box[0] = 0
                            continue
                        batch_ready = (
                            perc.state == GameState.SETTLEMENT and not perc.is_transition
                            and is_settlement_ready(canvas, vcfg)
                        )
                        was_playing = batch.playing
                        if not batch.observe(now_t, perc, batch_ready):
                            self._ctrl.release_all()
                            if batch.can_click(now_t, batch_ready, bcfg.restart_delay_s):
                                fresh_win = self._find_window()
                                if (
                                    fresh_win is None
                                    or fresh_win.minimized
                                    or fresh_win.client_rect_screen != cached_win.client_rect_screen
                                    or not self._window_provider.is_foreground(fresh_win.hwnd)
                                ):
                                    _interrupt_observation("focus_lost")
                                    cached_win = None
                                    self._active_hwnd_box[0] = 0
                                else:
                                    click_t = time.perf_counter()
                                    if (
                                        self._hk.is_active
                                        and not self._hk.stop_event.is_set()
                                        and self._hk.pause_count == pause_count
                                        and batch.stop_reason(click_t) is None
                                    ):
                                        sent = self._click_restart(fresh_win, restart_rng)
                                        batch.record_click(click_t, sent)
                                        if sent:
                                            print(f"[自动启动] 已点击重新开始，等待第 {batch.completed_runs + 1} 局开局。")
                            self._hk.stop_event.wait(max(0.0, period - (time.perf_counter() - tick_t0)))
                            continue
                        if batch.playing and not was_playing:
                            next_start_observed = True

                    last_frame_playing = perc.state == GameState.PLAYING and not perc.is_transition
                    if run_timing is not None and not last_frame_playing:
                        run_timing.intervals.break_sequence()

                    # Finalize previous run before recording confirmed gameplay on early restart.
                    if pending_settlement and not perc.is_transition and perc.state in (
                        GameState.COUNTDOWN,
                        GameState.PLAYING,
                    ):
                        _submit_pending_run()

                    if perc.state == GameState.COUNTDOWN:
                        if in_run:
                            self._ctrl.release_all()
                            _submit_unsettled_pickups("new_countdown")
                            _reset_run_stats()
                    elif perc.state in (GameState.LOADING, GameState.SETTLEMENT):
                        next_start_observed = None

                    # Time the tracking, policy and dispatch path only for actual SPACE input samples.
                    decision_t0 = (
                        time.perf_counter() if run_timing is not None and last_frame_playing else None
                    )
                    input_sent = False
                    ts: TrackedState = self._tracker.update(now_t, perc)
                    dec: ActionDecision = self._policy.step(ts)

                    frame_interruption = None
                    if not last_frame_playing:
                        self._ctrl.release_all()
                    elif self._hk.stop_event.is_set():
                        self._ctrl.release_all()
                        break
                    elif batch is not None and batch.stop_reason(time.perf_counter()) is not None:
                        self._ctrl.release_all()
                        continue
                    else:
                        current_pause_count = self._hk.pause_count
                        if not self._hk.is_active or current_pause_count != pause_count:
                            pause_count = current_pause_count
                            self._ctrl.release_all()
                            if batch is None or not batch.playing or in_run:
                                _interrupt_observation("paused")
                                self._hk.stop_event.wait(max(0.0, period - (time.perf_counter() - tick_t0)))
                                continue
                            frame_interruption = "paused"
                        else:
                            is_down = "space" in self._ctrl.pressed_keys
                            if dec.desired_space_down and not is_down:
                                input_sent = self._ctrl.down("space")
                                if not input_sent:
                                    self._ctrl.release_all()
                                    frame_interruption = "input_failed"
                            elif not dec.desired_space_down and is_down:
                                input_sent = self._ctrl.up("space")

                    if frame_interruption is not None:
                        # Keep the observation without logging an action that failed or was cancelled.
                        dec = ActionDecision(False, "IDLE", frame_interruption)

                    if run_timing is not None and decision_t0 is not None:
                        input_ms = (time.perf_counter() - decision_t0) * 1000.0 if input_sent else None
                        run_timing.observe(g0, grab_ms, perc.infer_ms, input_ms)

                    actual_down = "space" in self._ctrl.pressed_keys
                    if in_run and run_pickups is not None and perc.state != GameState.PLAYING:
                        run_pickups.interrupt(perc.state.value)

                    if perc.state == GameState.PLAYING and (in_run or not perc.is_transition):
                        settlement_ready_t = None
                        if not perc.is_transition:
                            game_over_pending_frames = 0
                        if not in_run:
                            in_run = True
                            run_start_t = now_t
                            run_start_observed = True if opening_countdown_t is not None else next_start_observed
                            opening_countdown_t = None
                            if run_start_observed and (not perc.player.detected or (perc.hp_ratio or 0.0) < 0.80):
                                run_start_observed = False
                            next_start_observed = None
                        last_playing_t = now_t
                        run_frames += 1
                        run_grab_ms += grab_ms
                        run_infer_ms += perc.infer_ms
                        run_max_vx = max(run_max_vx, ts.vx_px_s)
                        was_grappling = prev_state == "GRAPPLING"
                        prev_grapple_entered_t = grapple_entered_t
                        if dec.state == "JUMP_TAP" and prev_state != "JUMP_TAP":
                            run_jumps += 1
                        elif dec.state == "GRAPPLING" and prev_state != "GRAPPLING":
                            run_grapples += 1
                            grapple_entered_t = now_t
                        elif dec.state != "GRAPPLING":
                            grapple_entered_t = None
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

                        run_elapsed = now_t - (run_start_t if run_start_t is not None else now_t)
                        if run_pickups is not None and frame_interruption is None:
                            run_pickups.observe(
                                run_elapsed, ts, dec.reason, input_sent and actual_down, canvas,
                                pickup_target=dec.pickup_target,
                            )

                        # Event 1: Mid-run damage hit (0.25s rolling max + 2 consecutive frames + post-RUSH settling)
                        if perc.is_rush or perc.is_transition:
                            hp_window.clear()
                            dmg_consec = 0
                            last_non_normal_t = now_t
                        elif perc.hp_ratio is not None:
                            while hp_window and (now_t - hp_window[0][0]) > 0.25:
                                hp_window.popleft()
                            if (now_t - last_non_normal_t) < 0.5:
                                dmg_consec = 0
                                hp_window.append((now_t, perc.hp_ratio))
                            else:
                                baseline = max((h for _, h in hp_window), default=None)
                                if baseline is not None and 0.08 <= (baseline - perc.hp_ratio) <= 0.45:
                                    dmg_consec += 1
                                else:
                                    dmg_consec = 0
                                hp_window.append((now_t, perc.hp_ratio))
                                if dmg_consec >= 2 and (now_t - last_dmg_event_t) >= 1.0:
                                    run_damage_hits += 1
                                    last_dmg_event_t = now_t
                                    _enqueue_event(
                                        "damage_hit",
                                        run_elapsed,
                                        {
                                            "hp_before": round(baseline, 4),
                                            "hp_after": round(perc.hp_ratio, 4),
                                            "delta": round(baseline - perc.hp_ratio, 4),
                                        },
                                    )
                                    hp_window.clear()
                                    dmg_consec = 0

                        # Event 2: Grapple whiff (3 consecutive low frames >= 520 after hold >= 0.25s,
                        # or 2+ low frames ending in hit_ground_abort release)
                        if (
                            dec.state == "GRAPPLING"
                            and grapple_entered_t is not None
                            and (now_t - grapple_entered_t) >= 0.25
                            and ts.eff_feet_y is not None
                            and ts.eff_feet_y >= 520.0
                        ):
                            whiff_consec += 1
                            if whiff_consec >= 3 and (now_t - last_whiff_event_t) >= 1.2:
                                run_grapple_whiffs += 1
                                last_whiff_event_t = now_t
                                whiff_consec = 0
                                _enqueue_event(
                                    "grapple_whiff",
                                    run_elapsed,
                                    {
                                        "hold_s": round(now_t - grapple_entered_t, 3),
                                        "feet_y": round(ts.eff_feet_y, 1),
                                    },
                                )
                        elif (
                            was_grappling
                            and dec.reason == "grapple_release"
                            and ts.grounded
                            and prev_grapple_entered_t is not None
                            and (now_t - prev_grapple_entered_t) >= 0.25
                            and ts.eff_feet_y is not None
                            and ts.eff_feet_y >= 520.0
                            and whiff_consec >= 1
                            and (now_t - last_whiff_event_t) >= 1.2
                        ):
                            run_grapple_whiffs += 1
                            last_whiff_event_t = now_t
                            whiff_consec = 0
                            _enqueue_event(
                                "grapple_whiff",
                                run_elapsed,
                                {
                                    "hold_s": round(now_t - prev_grapple_entered_t, 3),
                                    "feet_y": round(ts.eff_feet_y, 1),
                                },
                            )
                        else:
                            whiff_consec = 0

                        # Event 3: RUSH bonus stage entry
                        if not perc.is_transition:
                            if perc.is_rush and not was_in_rush and (now_t - last_rush_event_t) >= 3.0:
                                run_rush_entries += 1
                                last_rush_event_t = now_t
                                _enqueue_event(
                                    "rush_entry",
                                    run_elapsed,
                                    {
                                        "hp_ratio": round(perc.hp_ratio, 4)
                                        if perc.hp_ratio is not None
                                        else None,
                                    },
                                )
                            was_in_rush = perc.is_rush

                        # Advance pending post-event frame capture windows
                        if pending_events and save_enabled:
                            still_pending: list[dict] = []
                            snap_all: list[TraceEntry] | None = None
                            for pev in pending_events:
                                pev["post_left"] -= 1
                                if pev["post_left"] <= 0:
                                    if snap_all is None:
                                        snap_all = flight_recorder.snapshot()
                                    run_events.append(
                                        RecordedEvent(
                                            kind=pev["kind"],
                                            run_t=pev["run_t"],
                                            detail=pev["detail"],
                                            entries=list(snap_all[-event_clip_len:]),
                                        )
                                    )
                                else:
                                    still_pending.append(pev)
                            pending_events = still_pending

                        if frame_interruption is not None:
                            _interrupt_observation(frame_interruption)
                            self._hk.stop_event.wait(0.05)
                            continue

                    elif perc.state == GameState.GAME_OVER_PENDING and in_run:
                        settlement_ready_t = None
                        prev_state = "IDLE"
                        grapple_entered_t = None
                        whiff_consec = 0
                        hp_window.clear()
                        dmg_consec = 0
                        last_non_normal_t = now_t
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
                    elif perc.state == GameState.SETTLEMENT and in_run and (batch is None or batch_ready):
                        if not pending_settlement:
                            pending_settlement = True
                            pending_settlement_t0 = now_t
                        if save_enabled:
                            last_settlement_canvas = canvas.copy()
                        if batch_ready or is_settlement_ready(canvas, vcfg):
                            _submit_pending_run()

                    if pending_settlement and (now_t - pending_settlement_t0) >= self._SETTLEMENT_TIMEOUT_S:
                        _submit_pending_run()

                    if perc.state != GameState.SETTLEMENT:
                        settlement_ready_t = None

                    # Batch max-runs completion gate (works across ready, timeout, early-restart, --no-save-runs)
                    if (
                        batch is None
                        and bcfg.auto_restart
                        and bcfg.max_runs > 0
                        and completed_runs >= bcfg.max_runs
                        and not pending_settlement
                    ):
                        print(f"[批量完成] 已完成 {completed_runs}/{bcfg.max_runs} 局，自动停止。")
                        self._hk.stop_event.set()
                        break

                    # Safe auto-restart click on ready SETTLEMENT screen
                    if (
                        batch is None
                        and bcfg.auto_restart
                        and self._hk.is_active
                        and not self._hk.stop_event.is_set()
                        and perc.state == GameState.SETTLEMENT
                        and not pending_settlement
                    ):
                        if is_settlement_ready(canvas, vcfg):
                            if settlement_ready_t is None:
                                settlement_ready_t = now_t
                            elif (
                                (now_t - settlement_ready_t) >= bcfg.restart_delay_s
                                and (now_t - last_restart_click_t) >= bcfg.restart_retry_s
                            ):
                                fresh_win = self._find_window()
                                cached_win = fresh_win
                                last_win_query = now_t
                                self._active_hwnd_box[0] = fresh_win.hwnd if fresh_win is not None else 0
                                last_restart_click_t = now_t
                                if (
                                    fresh_win is not None
                                    and not fresh_win.minimized
                                    and fresh_win.client_rect_screen.width > 0
                                    and fresh_win.client_rect_screen.height > 0
                                    and self._window_provider.is_foreground(fresh_win.hwnd)
                                    and self._click_restart(fresh_win, restart_rng)
                                ):
                                    print(f"[自动重开] 点击重新开始 (已完成第 {completed_runs} 局)")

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
            else:
                _submit_unsettled_pickups("stopped")
            executor.shutdown(wait=True)
            self._capture.close_thread()
            if self._debug_window:
                cv2.destroyAllWindows()

        return 0
