"""Live non-blocking auto-play runner with async settlement OCR & death clip logging."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
import logging
from pathlib import Path
import random
from threading import BoundedSemaphore
import time
from typing import Protocol

import cv2
import numpy as np

from coinrush.bot.auto_start import AutoStartBatch, COUNTDOWN_MAX_GAP_S, update_countdown_evidence
from coinrush.bot.config import (
    BotConfig,
    LAMP_PLANNING_LABELS,
    RUSH_PLANNING_LABELS,
    lamp_planning_mode,
    lamp_strategy,
    rush_planning_mode,
)
from coinrush.bot.flight_log import (
    RecordedEvent,
    TraceEntry,
    classify_death,
    is_trusted_settlement,
    save_run_artifacts,
    save_run_observation,
    save_settlement_image,
)
from coinrush.bot.guarded_run import GuardedSingleRun, GuardedWork, GuardedWorkStopped
from coinrush.bot.guarded_vision import GuardedSceneEvidence, guarded_scene_evidence, is_low_cliff_player
from coinrush.bot.pickup_stats import PickupStats
from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.rolling_lamps import HistoricalHooks, configure_lamp_policy, load_rolling_history
from coinrush.bot.run_stats import (
    CliffPlanObservation,
    LampPlanningStats,
    LampPlanningStatus,
    LampRunStats,
    RunStats,
    RushPlanningStats,
    RushPlanningStatus,
)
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
    is_restart_button_at,
    read_settlement,
)
from coinrush.vision.types import FramePerception, GameState
from coinrush.window import Rect, WindowInfo

logger = logging.getLogger(__name__)
_RESTART_X, _RESTART_Y = 715, 633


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
        guarded_run: GuardedSingleRun | None = None,
        guarded_focus_ok: Callable[[], bool] | None = None,
        session_target: WindowInfo | None = None,
        manual_limit: int | None = None,
        report: Callable[[str], None] | None = None,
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
        self._guarded_run = guarded_run
        self._guarded_focus_ok = guarded_focus_ok
        if (guarded_run is None) != (guarded_focus_ok is None):
            raise ValueError("单局保护须同时提供运行状态和独立前台检查")
        self._session_target = session_target or auto_start_target
        self._manual_limit = manual_limit
        self._report = report if report is not None else print
        self._report_to_ui = report

    def _find_window(self) -> WindowInfo | None:
        window = self._window_provider.find_window()
        target = self._session_target
        if window is not None and target is not None:
            # Keep an explicitly pinned session on the window checked at launch.
            if (window.hwnd, window.pid) != (target.hwnd, target.pid):
                return None
        return window

    def _click_restart(self, window: WindowInfo, rng: random.Random) -> bool:
        rect = window.client_rect_screen
        jitter = self._guarded_run is None and self._bot_cfg.enable_human_jitter
        dx = rng.uniform(-18.0, 18.0) if jitter else 0.0
        dy = rng.uniform(-6.0, 6.0) if jitter else 0.0
        cx, cy = norm_to_client(
            _RESTART_X + dx,
            _RESTART_Y + dy,
            rect.width,
            rect.height,
            self._cfg.capture.out_w,
            self._cfg.capture.out_h,
        )
        x, y = rect.left + int(round(cx)), rect.top + int(round(cy))
        return self._ctrl.click_screen(x, y, hold_s=0.055)

    def _grab_frame(self, rect: Rect, work: GuardedWork | None) -> np.ndarray | None:
        vcfg = self._cfg.vision
        args = (rect, vcfg.playfield_x1, vcfg.playfield_x2, self._cfg.capture.out_w, self._cfg.capture.out_h)
        if work is None:
            return self._capture.grab_playfield_canvas(*args)
        return work.call(partial(self._capture.grab_playfield_canvas, *args), "游戏画面采集")

    def _analyze_guarded_frame(
        self, canvas: np.ndarray, work: GuardedWork, guarded: GuardedSingleRun, t: float,
        *, click: bool = False,
    ) -> tuple[FramePerception, bool, GuardedSceneEvidence | None]:
        previous = guarded.recent_visible_play(t)
        earlier = guarded.earlier_visible_play(t)
        prior_grapple = guarded.recent_grapple_contact(t)
        check_grapple = guarded.recent_grapple_input(t)
        playing, has_fallen = guarded.playing, guarded.has_fallen
        can_verify_exit, in_transition = guarded.can_verify_rush_exit(t), guarded.in_rush_transition

        def analyze() -> tuple[FramePerception, bool, GuardedSceneEvidence | None]:
            perc = self._detector.analyze(canvas)
            ready = (
                perc.state == GameState.SETTLEMENT and not perc.is_transition
                and is_settlement_ready(canvas, self._cfg.vision)
            )
            if ready and click:
                ready = is_restart_button_at(canvas, _RESTART_X, _RESTART_Y)
            evidence = None
            cfg = self._cfg.vision
            check_exit = can_verify_exit and not perc.is_rush and (perc.is_rush_transition or in_transition)
            check_player = not perc.is_transition and (
                not perc.player.detected or has_fallen or is_low_cliff_player(perc, cfg)
                or (check_grapple and not perc.is_rush)
            )
            if playing and perc.state == GameState.PLAYING and (
                check_exit or check_player or guarded.needs_rush_confirmation(perc)
            ):
                evidence = guarded_scene_evidence(
                    canvas, perc, previous, cfg, check_rush_exit=check_exit, check_grapple=check_grapple,
                    prior_grapple=prior_grapple, earlier=earlier,
                )
            return perc, ready, evidence

        return work.call(analyze, "游戏画面识别")

    def _confirm_guarded_click(
        self, window: WindowInfo, guarded: GuardedSingleRun, work: GuardedWork | None,
    ) -> bool:
        if work is None:
            guarded.abort("缺少单局识别监护")
            return False
        canvas = self._grab_frame(window.client_rect_screen, work)
        t = time.perf_counter()
        if canvas is None:
            guarded.abort("点击前无法重新捕获结算画面")
            return False
        _, ready, _ = self._analyze_guarded_frame(canvas, work, guarded, t, click=True)
        return (
            guarded.window(time.perf_counter(), window.client_rect_screen) is not None
            and guarded.authorize_click(t, ready)
        )

    def run(self) -> int:
        """Run the main control loop, optionally with a bounded auto-start batch."""
        bcfg = self._bot_cfg
        vcfg = self._cfg.vision
        period = 1.0 / bcfg.target_fps
        win_name = "coinrush bot debug"
        guarded = self._guarded_run
        configured_save = bcfg.save_run_logs or bcfg.save_death_clip
        save_enabled = configured_save or guarded is not None
        out_root = Path(self._cfg.recording.dir)
        save_lamps = configured_save and bcfg.save_lamp_evidence
        planning_mode = lamp_planning_mode(bcfg.lamp_planning)
        strategy = lamp_strategy(bcfg.lamp_strategy)
        self._report(f"[接灯] {LAMP_PLANNING_LABELS[planning_mode]}")
        if planning_mode != bcfg.lamp_planning:
            self._report("[接灯提示] 接灯模式配置无效，已使用原策略。")

        rush_mode = rush_planning_mode(bcfg.rush_planning)
        self._report(f"[RUSH预测] {RUSH_PLANNING_LABELS[rush_mode]}")
        if rush_mode != bcfg.rush_planning:
            self._report("[RUSH预测提示] 模式配置无效，已关闭 RUSH 预测。")

        lamp_factory = None
        library = None
        lamp_library_status = "missing"
        if save_lamps or planning_mode == "active":
            from coinrush.bot.lamp_layout import DEFAULT_LIBRARY_PATH, LampObserver, load_library

            try:
                library = load_library(DEFAULT_LIBRARY_PATH)
            except Exception as exc:
                logger.warning("无法读取吊灯布局库 %s（%s）", DEFAULT_LIBRARY_PATH, exc)
                self._report("[接灯提示] 吊灯模板库无法读取，继续使用可见证据。")
                lamp_library_status = "unreadable"
            else:
                lamp_library_status = "loaded" if library is not None else "missing"
                if library is None:
                    self._report("[接灯提示] 本机吊灯模板库缺失，继续使用可见证据。")
            if save_lamps:
                lamp_factory = partial(LampObserver, vcfg, library=library)

        def _restore_baseline() -> None:
            self._policy = BotPolicy(bcfg, ref_player_x=vcfg.ref_player_x)

        planning_status: LampPlanningStatus = "off" if planning_mode == "off" else "unavailable"
        planning_failure = None
        if planning_mode == "active" or (planning_mode == "shadow" and save_lamps):
            planning_status = "ready"
        elif planning_mode == "shadow":
            self._report("[接灯提示] 吊灯证据保存已关闭，本次使用原策略。")

        history = None
        if planning_status == "ready" and strategy == "rolling":
            try:
                history = load_rolling_history(vcfg)
            except FileNotFoundError:
                self._report("[接灯提示] 历史过崖库缺失，继续使用滚动物理规划。")
            except (OSError, ValueError, OverflowError, RecursionError) as exc:
                logger.warning("无法读取历史过崖库（%s）", exc)
                self._report("[接灯提示] 历史过崖库无法读取，继续使用滚动物理规划。")

        rush_status: RushPlanningStatus = "off"
        rush_failure = None
        if rush_mode == "active" or (rush_mode == "shadow" and save_enabled):
            rush_status = "ready"
        elif rush_mode == "shadow":
            rush_status = "unavailable"
            rush_failure = "saving_disabled"
            self._report("[RUSH预测提示] 局报保存已关闭，本次跳过评估。")

        lamp_observer_failed = False
        reported_planner_error = False
        reported_cliff_read_error = False
        reported_rush_error = False

        def _report_lamp_observer_failure() -> None:
            nonlocal lamp_observer_failed
            if not lamp_observer_failed:
                lamp_observer_failed = True
                self._report("[接灯提示] 吊灯观察记录失败，当前控制模式继续运行。")

        toggle_key = self._cfg.hotkeys.toggle.upper()
        stop_key = self._cfg.hotkeys.stop.upper()
        batch = guarded or (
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

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coinrush-runlog")

        # Batch auto-restart state
        completed_runs = 0
        pause_count = 0
        settlement_ready_t: float | None = None
        last_restart_click_t = -1e9
        restart_rng = random.Random()

        run: RunStats
        lamps: LampRunStats | None = None
        pickup_ocr_slots = BoundedSemaphore(2)
        next_start_observed: bool | None = None
        last_countdown_t: float | None = None
        opening_countdown_t: float | None = None
        restart_transition = False
        last_frame_playing = False
        pending_settlement = False
        pending_settlement_t0 = 0.0
        last_settlement_canvas: np.ndarray | None = None
        history_countdown: tuple[float, str] | None = None
        settlement_save_failed = False
        guarded_score_trusted = False

        def _disable_planning(reason: str) -> None:
            nonlocal planning_status, planning_failure
            planning_status = "unavailable"
            planning_failure = reason
            if lamps is not None:
                lamps.planning.fail(reason)

        def _configure_planners() -> None:
            nonlocal planning_status, rush_status, rush_failure
            # Rebuild only after an initializer could have left partial state.
            while True:
                if planning_status == "ready":
                    try:
                        if not configure_lamp_policy(
                            self._policy, vcfg, library, mode=planning_mode, strategy=strategy, history=history,
                        ):
                            planning_status = "unavailable"
                            self._report("[接灯提示] 当前策略缺少接灯规划接口，继续使用原策略。")
                    except Exception:
                        logger.exception("接灯规划初始化失败")
                        _disable_planning("init_error")
                        _restore_baseline()
                        self._report("[接灯提示] 接灯规划初始化失败，已恢复原策略。")
                        continue
                if rush_status == "ready":
                    try:
                        enable_rush = getattr(self._policy, "enable_rush_planning", None)
                        if callable(enable_rush) and hasattr(self._policy, "last_rush_plan"):
                            enable_rush(active=rush_mode == "active")
                        else:
                            rush_status, rush_failure = "unavailable", "interface_missing"
                            self._report("[RUSH预测提示] 当前策略缺少预测接口，已使用 RUSH 原策略。")
                    except Exception:
                        logger.exception("RUSH 预测初始化失败")
                        rush_status, rush_failure = "unavailable", "init_error"
                        self._report("[RUSH预测提示] 初始化失败，已使用 RUSH 原策略。")
                        if rush_mode == "active":
                            _restore_baseline()
                            continue
                return

        def _sync_rush_status() -> None:
            if run.rush_planning is not None:
                run.rush_planning.status = rush_status
                run.rush_planning.failure_reason = rush_failure

        def _degrade_planning(scope: str = "both") -> None:
            nonlocal rush_status, rush_failure
            self._ctrl.release_all()
            if planning_status == "ready" and scope != "rush":
                _disable_planning("policy_error")
                self._report("[接灯提示] 接灯规划运行失败，已释放按键并恢复原策略。")
            if rush_status == "ready" and scope != "lamp":
                rush_status, rush_failure = "failed", "policy_error"
                self._report("[RUSH预测提示] 运行失败，已释放按键并恢复 RUSH 原策略。")
            _restore_baseline()
            _configure_planners()
            _sync_rush_status()

        def _reset_control() -> None:
            nonlocal history_countdown
            self._ctrl.release_all()
            self._tracker.reset()
            if history is not None:
                history.interrupt()
                history_countdown = None
            try:
                self._policy.reset()
            except Exception:
                if planning_status != "ready" and rush_status != "ready":
                    raise
                logger.exception("重置策略失败")
                _degrade_planning()

        def _new_run() -> RunStats:
            rush = RushPlanningStats(rush_mode, rush_status, rush_failure) if save_enabled else None
            return RunStats(bcfg, vcfg, rush_planning=rush)

        def _reset_run() -> None:
            nonlocal run, pending_settlement, pending_settlement_t0, last_settlement_canvas
            nonlocal history_countdown
            run = _new_run()
            if history is not None:
                history.start_run(None)
                history_countdown = None
            pending_settlement = False
            pending_settlement_t0 = 0.0
            last_settlement_canvas = None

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

        def _submit_unsettled_observation(reason: str, *, finish_lamps: bool = True) -> None:
            nonlocal lamps
            stats = {}
            if finish_lamps and lamps is not None:
                lamps.interrupt(reason)
                evidence = lamps.summary()
                flight = evidence.get("release_flight", {})
                planning = evidence["planning"]
                cliff = planning.get("cliff", {})
                if (
                    evidence["encounters"] or flight.get("events") or flight.get("omitted_events")
                    or planning["examples"] or planning["error_frames"] or planning["status"] == "failed"
                    or cliff.get("examples") or cliff.get("read_error_frames")
                ):
                    stats["lamp_evidence"] = evidence
                lamps = None

            if run.rush_planning is not None and run.rush_planning.observed:
                stats["rush_planning"] = run.rush_planning.summary()
            pickups = run.pickups if run.active else None
            if pickups is not None:
                pickups.interrupt(reason)
                if not pickups.has_evidence:
                    pickups = None
            if not stats and pickups is None:
                return

            def save_partial(pickups: PickupStats | None, reserved: bool) -> None:
                if pickups is not None:
                    try:
                        stats["pickup_evidence"] = _pickup_summary(pickups, reserved)
                    except Exception:
                        logger.exception("后台汇总中断的道具观察失败")
                if stats:
                    try:
                        save_run_observation(out_root, reason, stats)
                    except Exception:
                        logger.exception("后台保存中断的跑局观察失败")

            reserved = _reserve_pickup_ocr(pickups) if pickups is not None else False
            executor.submit(save_partial, pickups, reserved)

        def _finalize_worker(
            entries: list[TraceEntry],
            s_canvas: np.ndarray | None,
            stats: dict,
            events: list[RecordedEvent],
            pickups: PickupStats | None,
            reserved: bool,
        ) -> None:
            nonlocal settlement_save_failed, guarded_score_trusted
            try:
                settlement_dir = None
                if guarded is not None:
                    if s_canvas is None:
                        raise ValueError("缺少结算画面")
                    settlement_dir = save_settlement_image(out_root, s_canvas)
                if pickups is not None:
                    try:
                        stats["pickup_evidence"] = _pickup_summary(pickups, reserved)
                    except Exception:
                        logger.exception("后台汇总道具观察失败")
                try:
                    settlement = (
                        read_settlement(s_canvas, backend=self._ocr_backend)
                        if s_canvas is not None
                        else SettlementResult(None, None, None, ())
                    )
                except Exception:
                    if guarded is None:
                        raise
                    logger.exception("单局结算 OCR 失败，继续保存原画面")
                    settlement = SettlementResult(None, None, None, confidence="missing", review_reasons=("ocr_error",))
                if guarded is not None:
                    guarded_score_trusted = is_trusted_settlement(stats, settlement)
                    stats["guarded_score_status"] = "trusted" if guarded_score_trusted else "review"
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
                        **({"settlement_dir": settlement_dir} if guarded is not None else {}),
                    )

                dist_s = f"{settlement.distance_m}m" if settlement.distance_m is not None else "?"
                coin_s = str(settlement.coin_point) if settlement.coin_point is not None else "?"
                score_s = str(settlement.total_score) if settlement.total_score is not None else "?"
                dir_s = f" | 复盘={run_dir}" if run_dir is not None else ""
                score_status = ""
                if guarded is not None:
                    score_status = " | 结算证据已保存，成绩可信" if guarded_score_trusted else " | 结算证据已保存，成绩待复核"
                    if not guarded_score_trusted:
                        score_s = "?"
                self._report(
                    f"[本局结算] 距离={dist_s} 金币分={coin_s} 总分={score_s} 死因={death_cause} | "
                    f"帧数={stats['frames']} 跳跃={stats['jumps']} 钩爪={stats['grapples']} "
                    f"受伤={stats['damage_hits']} 空钩={stats['grapple_whiffs']} 进RUSH={stats['rush_entries']} "
                    f"峰值速度={stats['max_vx']:.0f}px/s | 平均抓图={stats['avg_grab_ms']:.1f}ms "
                    f"识别={stats['avg_infer_ms']:.1f}ms{dir_s}{score_status}"
                )
            except Exception as exc:
                settlement_save_failed = True
                logger.exception("后台保存结算日志失败: %s", exc)
                if self._report_to_ui is not None:
                    self._report_to_ui(f"[保存失败] {exc}")

        def _submit_pending_run() -> None:
            nonlocal completed_runs, lamps
            stats = run.summary()
            if guarded is not None:
                stats["guarded_settlement_complete"] = bool(guarded.completed_runs)
            if lamps is not None:
                lamps.interrupt("settlement")
                stats["lamp_evidence"] = lamps.summary()
                lamps = None
            if not save_enabled:
                self._report(
                    f"[本局结算] 帧数={stats['frames']} 跳跃={stats['jumps']} 钩爪={stats['grapples']} "
                    f"受伤={stats['damage_hits']} 空钩={stats['grapple_whiffs']} 进RUSH={stats['rush_entries']} "
                    f"峰值速度={stats['max_vx']:.0f}px/s | 平均抓图={stats['avg_grab_ms']:.1f}ms "
                    f"识别={stats['avg_infer_ms']:.1f}ms"
                )
                completed_runs += 1
                _reset_run()
            else:
                entries, events = run.snapshot_trace()
                s_canvas = last_settlement_canvas
                stats["config_snapshot"] = {"bot": asdict(bcfg), "vision": asdict(vcfg)}
                if run.frames > 0 or s_canvas is not None:
                    completed_runs += 1
                pickups = run.pickups
                if pickups is not None:
                    pickups.interrupt("settlement")
                _reset_run()
                if entries or s_canvas is not None:
                    reserved = _reserve_pickup_ocr(pickups) if pickups is not None else False
                    executor.submit(_finalize_worker, entries, s_canvas, stats, events, pickups, reserved)

            limit = self._manual_limit
            if limit is not None:
                if completed_runs >= limit:
                    self._hk.stop_event.set()
                    self._report(f"[批量完成] 已完成 {completed_runs}/{limit} 局。")
                else:
                    self._report(f"[等待开局] 已结算 {completed_runs}/{limit} 局，请在游戏中手动重新开始。")

        def _interrupt_observation(
            reason: str, *, cliff_frame: tuple[float, CliffPlanObservation | None, ActionDecision] | None = None,
        ) -> None:
            nonlocal next_start_observed, last_countdown_t, opening_countdown_t, restart_transition
            terminal_guard.interrupt()
            _reset_control()
            run.break_observation(reason)
            if lamps is not None:
                if cliff_frame is not None:
                    lamps.cliff_interrupted(*cliff_frame, reason)
                lamps.interrupt(reason)
            last_countdown_t = None
            opening_countdown_t = None
            restart_transition = False
            if guarded is not None:
                guarded.abort(reason)
            elif batch is not None:
                batch.interrupt(time.perf_counter())
                if batch.playing and run.active:
                    run.start_observed = False
                    return
            if pending_settlement:
                _submit_pending_run()
                next_start_observed = None
            else:
                if run.active:
                    next_start_observed = False if last_frame_playing else None
                    _submit_unsettled_observation(reason, finish_lamps=False)
                elif next_start_observed is True:
                    next_start_observed = None
                _reset_run()

        def _guarded_work_stopped() -> bool:
            return self._hk.stop_event.is_set() or (
                guarded is not None and guarded.stop_reason(time.perf_counter()) is not None
            )

        def _step_with_history(
            observer: HistoricalHooks, tracked: TrackedState, step: Callable[[], ActionDecision], *,
            starts_round: bool, cutoff: str | None,
        ) -> ActionDecision:
            if starts_round:
                observer.start_run(cutoff)
            observer.observe(tracked)
            if guarded is not None and _guarded_work_stopped():
                raise GuardedWorkStopped
            return step()

        _configure_planners()
        run = _new_run()
        end_reason = "stopped"
        monitor = nullcontext()
        work = None
        if guarded is not None and self._guarded_focus_ok is not None:
            work = GuardedWork(
                self._capture.close_thread,
                _guarded_work_stopped,
                guarded.abort,
            )
            monitor = guarded.watch_input(
                time.perf_counter,
                lambda: not self._hk.stop_event.is_set() and self._hk.is_active and self._hk.pause_count == 0,
                self._guarded_focus_ok,
                self._ctrl.release_all,
            )
        try:
            with windows_timer_resolution_1ms(), monitor:
                while not self._hk.stop_event.is_set():
                    tick_t0 = time.perf_counter()

                    if batch is not None:
                        reason = batch.stop_reason(tick_t0)
                        if reason is not None:
                            end_reason = "batch_stopped"
                            if guarded is None:
                                self._report(f"[自动启动停止] {reason}（已完成 {batch.completed_runs}/{batch.max_runs} 局）。")
                            break
                    current_pause_count = self._hk.pause_count
                    if guarded is not None and (current_pause_count != pause_count or not self._hk.is_active):
                        guarded.abort("收到暂停指令")
                        break
                    if current_pause_count != pause_count:
                        pause_count = current_pause_count
                        _interrupt_observation("paused")
                        if self._hk.stop_event.is_set():
                            break

                    if not self._hk.is_active:
                        settlement_ready_t = None
                        if was_active or self._ctrl.pressed_keys or pending_settlement:
                            _interrupt_observation("paused")
                            if was_active:
                                self._report(f"[暂停] 已暂停并释放按键（按 {toggle_key} 继续，{stop_key} 退出）。")
                        else:
                            terminal_guard.interrupt()
                            self._ctrl.release_all()
                        was_active = False
                        self._hk.stop_event.wait(0.05)
                        continue

                    if not was_active:
                        was_active = True
                        if batch is None:
                            self._report(f"[运行中] 自动操作已启动（按 {toggle_key} 暂停，{stop_key} 急停）。")

                    # Throttle window enumeration; fast-check foreground every tick
                    if guarded is not None:
                        cached_win = guarded.window(tick_t0)
                        self._active_hwnd_box[0] = cached_win.hwnd if cached_win is not None else 0
                        if cached_win is None:
                            self._ctrl.release_all()
                            if guarded.stop_reason(time.perf_counter()) is not None:
                                break
                            self._hk.stop_event.wait(0.05)
                            continue
                    elif cached_win is None or (tick_t0 - last_win_query) >= self._WINDOW_REFRESH_S:
                        cached_win = self._find_window()
                        last_win_query = tick_t0
                        self._active_hwnd_box[0] = cached_win.hwnd if cached_win is not None else 0

                    if guarded is None and (
                        cached_win is None
                        or cached_win.minimized
                        or cached_win.client_rect_screen.width <= 0
                        or cached_win.client_rect_screen.height <= 0
                        or not self._window_provider.is_foreground(cached_win.hwnd)
                    ):
                        settlement_ready_t = None
                        if batch is not None or self._ctrl.pressed_keys or run.active or pending_settlement or opening_countdown_t is not None:
                            _interrupt_observation("focus_lost")
                        else:
                            terminal_guard.interrupt()
                            self._ctrl.release_all()
                        cached_win = None
                        self._active_hwnd_box[0] = 0
                        self._hk.stop_event.wait(0.05)
                        continue

                    g0 = time.perf_counter()
                    canvas = self._grab_frame(cached_win.client_rect_screen, work)
                    grab_ms = (time.perf_counter() - g0) * 1000.0
                    if canvas is None:
                        settlement_ready_t = None
                        if guarded is not None:
                            guarded.interrupt(time.perf_counter(), "无法捕获游戏画面")
                            self._ctrl.release_all()
                            if guarded.stop_reason(time.perf_counter()) is not None:
                                break
                        else:
                            _interrupt_observation("capture_failed")
                        self._hk.stop_event.wait(0.05)
                        continue

                    now_t = time.perf_counter()
                    if guarded is not None and work is not None:
                        perc, guarded_ready, evidence = self._analyze_guarded_frame(canvas, work, guarded, now_t)
                    else:
                        perc = self._detector.analyze(canvas)
                        guarded_ready, evidence = False, None
                    raw_player = perc.player
                    if self._hk.stop_event.is_set():
                        self._ctrl.release_all()
                        break
                    current_pause_count = self._hk.pause_count
                    if not self._hk.is_active or current_pause_count != pause_count:
                        pause_count = current_pause_count
                        if guarded is not None:
                            guarded.abort("收到暂停指令")
                            break
                        _interrupt_observation("paused")
                        continue
                    if guarded is not None and guarded.window(
                        time.perf_counter(), cached_win.client_rect_screen,
                    ) is None:
                        self._ctrl.release_all()
                        if guarded.stop_reason(time.perf_counter()) is not None:
                            break
                        self._hk.stop_event.wait(0.05)
                        continue

                    repeated_countdown = False
                    if guarded is None and perc.state == GameState.COUNTDOWN:
                        # A seen pause/load/terminal transition and a second nearby countdown
                        # frame are required to replace an already observed round.
                        repeated_countdown = (
                            last_countdown_t is not None and now_t - last_countdown_t <= COUNTDOWN_MAX_GAP_S
                        )
                        confirmed_restart = (restart_transition or pending_settlement) and repeated_countdown
                        last_countdown_t = now_t
                        if (run.active or (batch is not None and batch.playing)) and not confirmed_restart:
                            perc = replace(perc, state=GameState.UNKNOWN)
                    else:
                        last_countdown_t = None
                        if perc.state in (GameState.LOADING, GameState.PAUSED):
                            restart_transition = True
                        elif perc.state == GameState.PLAYING and not perc.is_transition:
                            restart_transition = False
                    if guarded is None:
                        perc = terminal_guard.update(now_t, perc)
                    if batch is None:
                        opening_countdown_t = update_countdown_evidence(opening_countdown_t, now_t, perc)

                    if guarded is None and perc.state == GameState.PAUSED:
                        _reset_control()
                        run.break_observation("paused")
                        if lamps is not None:
                            lamps.interrupt("paused")
                        if batch is not None:
                            batch.interrupt(now_t)
                            if batch.playing and run.active:
                                run.start_observed = False
                        # An earlier frame of the opening pause card may have looked like results.
                        pending_settlement = False
                        last_settlement_canvas = None
                        next_start_observed = None

                    batch_ready = False
                    if batch is not None:
                        if batch.stop_reason(time.perf_counter()) is not None:
                            self._ctrl.release_all()
                            continue
                        if guarded is None and not self._window_provider.is_foreground(cached_win.hwnd):
                            _interrupt_observation("focus_lost")
                            cached_win = None
                            self._active_hwnd_box[0] = 0
                            continue
                        if guarded is not None:
                            batch_ready = guarded_ready
                        else:
                            batch_ready = (
                                perc.state == GameState.SETTLEMENT and not perc.is_transition
                                and is_settlement_ready(canvas, vcfg)
                            )
                        was_playing = batch.playing
                        was_in_rush_transition = guarded is not None and guarded.in_rush_transition
                        if guarded is None:
                            frame_allowed = batch.observe(now_t, perc, batch_ready)
                        else:
                            frame_allowed = guarded.observe(
                                now_t, perc, batch_ready, evidence, space_down="space" in self._ctrl.pressed_keys,
                                clock=time.perf_counter,
                            )
                        if not frame_allowed:
                            if guarded is not None and history is not None:
                                # A guarded countdown never reaches the policy. Its wall-clock
                                # second is usable only after the single-run guard confirms play.
                                history.interrupt()
                                if not was_playing and guarded.armed and perc.state == GameState.COUNTDOWN:
                                    history_countdown = now_t, datetime.now().strftime("%Y%m%d-%H%M%S")
                                elif not was_playing:
                                    history_countdown = None
                            if guarded is not None and guarded.keep_grapple:
                                if (
                                    self._hk.stop_event.is_set() or not self._hk.is_active
                                    or self._hk.pause_count != pause_count
                                    or guarded.window(time.perf_counter(), cached_win.client_rect_screen) is None
                                    or not guarded.confirm_grapple_hold(
                                        time.perf_counter(), space_down="space" in self._ctrl.pressed_keys,
                                    )
                                ):
                                    guarded.abort("挂钩续持前复核失败")
                                    self._ctrl.release_all()
                                    break
                                run.break_observation("grapple_visual_bridge")
                                self._hk.stop_event.wait(max(0.0, period - (time.perf_counter() - tick_t0)))
                                continue
                            frame_released = self._ctrl.release_all()
                            if guarded is not None:
                                guarded.record_space_dispatch(now_t, grappling=False, down=False, pressed=False)
                            if guarded is not None and guarded.has_fallen and not frame_released:
                                guarded.abort("确认坠落后未能释放所有已按下的输入")
                                break
                            if guarded is not None and guarded.in_rush_transition and not was_in_rush_transition:
                                if not frame_released:
                                    guarded.abort("RUSH 转场时未能释放所有已按下的输入")
                                    break
                                _reset_control()
                                run.break_observation("rush_transition")
                                if lamps is not None:
                                    lamps.interrupt("rush_transition")
                            if guarded is None:
                                can_click = batch.can_click(now_t, batch_ready, bcfg.restart_delay_s)
                            else:
                                can_click = guarded.can_click(
                                    now_t, batch_ready, bcfg.restart_delay_s, cached_win.client_rect_screen,
                                )
                                if guarded.stop_reason(time.perf_counter()) is not None:
                                    break
                            if can_click:
                                fresh_win = (
                                    self._find_window() if guarded is None else
                                    guarded.window(time.perf_counter(), cached_win.client_rect_screen)
                                )
                                if (
                                    fresh_win is None
                                    or fresh_win.minimized
                                    or fresh_win.client_rect_screen != cached_win.client_rect_screen
                                    or (guarded is None and not self._window_provider.is_foreground(fresh_win.hwnd))
                                ):
                                    if guarded is not None:
                                        guarded.abort("点击前游戏窗口已失焦或变化")
                                        break
                                    _interrupt_observation("focus_lost")
                                    cached_win = None
                                    self._active_hwnd_box[0] = 0
                                else:
                                    if guarded is not None and not self._confirm_guarded_click(fresh_win, guarded, work):
                                        break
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
                                            self._report(f"[自动启动] 已点击重新开始，等待第 {batch.completed_runs + 1} 局开局。")
                                if guarded is not None and guarded.stop_reason(time.perf_counter()) is not None:
                                    break
                            self._hk.stop_event.wait(max(0.0, period - (time.perf_counter() - tick_t0)))
                            continue
                        if batch.playing and not was_playing:
                            next_start_observed = True
                            if self._report_to_ui is not None:
                                self._report_to_ui(f"[运行中] 第 {batch.completed_runs + 1}/{batch.max_runs} 局已开局。")
                        if guarded is not None and perc.state == GameState.SETTLEMENT and run.active:
                            if history is not None:
                                history.interrupt()
                            self._ctrl.release_all()
                            pending_settlement = True
                            last_settlement_canvas = canvas.copy()
                            if guarded.completed_runs:
                                _submit_pending_run()
                                break
                            if guarded.stop_reason(time.perf_counter()) is not None:
                                break
                            self._hk.stop_event.wait(max(0.0, period - (time.perf_counter() - tick_t0)))
                            continue

                    last_frame_playing = perc.state == GameState.PLAYING and not perc.is_transition
                    if guarded is not None and not last_frame_playing:
                        self._ctrl.release_all()
                    if run.timing is not None and not last_frame_playing:
                        run.timing.intervals.break_sequence()

                    # Finalize previous run before recording confirmed gameplay on early restart.
                    if pending_settlement and not perc.is_transition and perc.state in (
                        GameState.COUNTDOWN,
                        GameState.PLAYING,
                    ):
                        _submit_pending_run()
                        if self._hk.stop_event.is_set():
                            break

                    if perc.state == GameState.COUNTDOWN:
                        if run.active:
                            self._ctrl.release_all()
                            _submit_unsettled_observation("new_countdown")
                            _reset_run()
                        elif lamps is not None and repeated_countdown:
                            _submit_unsettled_observation("new_countdown")
                        if history is not None:
                            # The last observed countdown second is a conservative
                            # cutoff even if confirming the opening takes extra frames.
                            history_countdown = now_t, datetime.now().strftime("%Y%m%d-%H%M%S")
                    elif perc.state in (GameState.LOADING, GameState.SETTLEMENT):
                        next_start_observed = None
                        history_countdown = None

                    # Time the tracking, policy and dispatch path only for actual SPACE input samples.
                    decision_t0 = (
                        time.perf_counter() if run.timing is not None and last_frame_playing else None
                    )
                    input_sent = False
                    ts: TrackedState = self._tracker.update(now_t, perc)
                    plan = rush_plan = None
                    horizon_failed = False
                    planning_scope = "both"
                    try:
                        step = partial(self._policy.step, ts)
                        if history is not None and planning_status == "ready":
                            starts_round = last_frame_playing and not run.active
                            cutoff = None
                            if starts_round:
                                observed = opening_countdown_t is not None or next_start_observed is True
                                known_start = (
                                    observed and perc.player.detected and (perc.hp_ratio or 0.0) >= 0.80
                                    and history_countdown is not None
                                    and now_t - history_countdown[0] <= COUNTDOWN_MAX_GAP_S
                                )
                                cutoff = history_countdown[1] if known_start else None
                                history_countdown = None
                            step = partial(_step_with_history, history, ts, step, starts_round=starts_round, cutoff=cutoff)
                        dec: ActionDecision = step() if work is None else work.call(step, "策略决策")
                        planning_scope = "lamp"
                        if planning_status == "ready":
                            horizon_failed = getattr(self._policy, "lamp_horizon_failed", False)
                            if last_frame_playing and not horizon_failed:
                                plan = self._policy.last_lamp_plan
                        planning_scope = "rush"
                        if rush_status == "ready" and last_frame_playing and perc.is_rush:
                            rush_plan = self._policy.last_rush_plan
                    except GuardedWorkStopped:
                        raise
                    except Exception:
                        if planning_status != "ready" and rush_status != "ready":
                            raise
                        logger.exception("策略运行失败（%s）", planning_scope)
                        if planning_scope == "rush" and rush_mode == "shadow":
                            rush_status, rush_failure = "failed", "observer_error"
                            _sync_rush_status()
                            self._report("[RUSH预测提示] 读取失败，已停止记录 RUSH 建议。")
                        else:
                            failure = planning_scope
                            if failure == "both":
                                failure = "lamp" if rush_status != "ready" else (
                                    "rush" if planning_status != "ready" else "both"
                                )
                            _degrade_planning(planning_scope)
                            reason = "planning_failed" if failure == "both" else f"{failure}_planning_failed"
                            _interrupt_observation(reason)
                            continue

                    if horizon_failed:
                        _disable_planning("horizon_error")
                        self._report("[接灯提示] 接灯视野更新失败，已恢复原策略。")
                    cliff_plan: CliffPlanObservation | None = None
                    cliff_read_failed = False
                    if (
                        planning_status == "ready" and last_frame_playing and not perc.is_rush
                        and (save_lamps or planning_mode == "active")
                    ):
                        try:
                            cliff_plan = getattr(self._policy, "last_cliff_plan", None)
                        except Exception:
                            # Telemetry must not discard the decision, including a required release.
                            cliff_read_failed = True
                            if not reported_cliff_read_error:
                                reported_cliff_read_error = True
                                logger.exception("读取接灯路线记录失败")
                                self._report("[接灯提示] 路线记录读取失败，当前控制模式继续运行。")

                    if not reported_planner_error and (
                        (plan is not None and plan.reason == "planner_error")
                        or (cliff_plan is not None and cliff_plan.reason == "planner_error")
                    ):
                        reported_planner_error = True
                        self._report("[接灯提示] 接灯评估出现异常，该帧沿用原策略。")
                    if not reported_rush_error and rush_plan is not None and rush_plan.reason == "planner_error":
                        reported_rush_error = True
                        self._report("[RUSH预测提示] 评估出现异常，该帧沿用 RUSH 原策略。")

                    frame_interruption = None
                    if not last_frame_playing:
                        self._ctrl.release_all()
                    elif self._hk.stop_event.is_set():
                        self._ctrl.release_all()
                        if lamps is not None:
                            lamps.cliff_interrupted(ts.t, cliff_plan, dec, "stopped")
                        break
                    elif guarded is not None and (
                        not self._hk.is_active or self._hk.pause_count != pause_count
                        or not guarded.can_send_input(time.perf_counter())
                    ):
                        self._ctrl.release_all()
                        if lamps is not None:
                            lamps.cliff_interrupted(ts.t, cliff_plan, dec, "stopped")
                        guarded.abort("输入前复核失败或收到暂停指令")
                        break
                    elif batch is not None and batch.stop_reason(time.perf_counter()) is not None:
                        self._ctrl.release_all()
                        if lamps is not None:
                            lamps.cliff_interrupted(ts.t, cliff_plan, dec, "batch_stopped")
                        continue
                    elif (
                        (
                            (planning_mode == "active" and (
                                (plan is not None and plan.applied)
                                or (cliff_plan is not None and cliff_plan.applied)
                            ))
                            or (rush_mode == "active" and rush_plan is not None and rush_plan.applied)
                        )
                        and not self._window_provider.is_foreground(cached_win.hwnd)
                    ):
                        _interrupt_observation("focus_lost", cliff_frame=(ts.t, cliff_plan, dec))
                        cached_win = None
                        self._active_hwnd_box[0] = 0
                        continue
                    else:
                        current_pause_count = self._hk.pause_count
                        if not self._hk.is_active or current_pause_count != pause_count:
                            pause_count = current_pause_count
                            self._ctrl.release_all()
                            if batch is None or not batch.playing or run.active:
                                if lamps is not None:
                                    lamps.cliff_interrupted(ts.t, cliff_plan, dec, "paused")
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
                                if guarded is not None and not input_sent:
                                    self._ctrl.release_all()
                                    frame_interruption = "input_failed"

                    if frame_interruption is not None:
                        # Keep the observation without logging an action that failed or was cancelled.
                        dec = ActionDecision(False, "IDLE", frame_interruption)

                    if run.timing is not None and decision_t0 is not None:
                        input_ms = (time.perf_counter() - decision_t0) * 1000.0 if input_sent else None
                        run.timing.observe(g0, grab_ms, perc.infer_ms, input_ms)

                    actual_down = "space" in self._ctrl.pressed_keys
                    if guarded is not None:
                        guarded.record_space_dispatch(
                            time.perf_counter(), grappling=dec.state == "GRAPPLING", down=actual_down,
                            pressed=input_sent and actual_down,
                        )
                    if history is not None and planning_status == "ready" and frame_interruption is None:
                        history.note_dispatch(
                            ts.t, dec, space_pressed=input_sent and actual_down,
                            space_released=input_sent and not actual_down,
                        )
                    if perc.state != GameState.PLAYING:
                        if run.rush_planning is not None:
                            run.rush_planning.interrupt()
                        if lamps is not None:
                            lamps.interrupt("transition" if perc.is_transition else perc.state.value)
                        if run.active and run.pickups is not None:
                            run.pickups.interrupt(perc.state.value)

                    if perc.state == GameState.PLAYING and (run.active or not perc.is_transition):
                        settlement_ready_t = None
                        if not run.active:
                            observed = True if opening_countdown_t is not None else next_start_observed
                            if observed and (not perc.player.detected or (perc.hp_ratio or 0.0) < 0.80):
                                observed = False
                            run.start(now_t, observed)
                            opening_countdown_t = None
                            next_start_observed = None
                        space_pressed = input_sent and actual_down
                        if lamps is None and save_lamps:
                            lamps = LampRunStats(
                                lamp_factory, lamp_library_status,
                                LampPlanningStats(planning_mode, planning_status, failure_reason=planning_failure),
                                _report_lamp_observer_failure, started_at=now_t,
                            )
                        if lamps is not None:
                            lamps.observe(
                                ts, dec, space_pressed, space_released=input_sent and not actual_down,
                                input_interrupted=frame_interruption is not None,
                                space_down=actual_down, plan=plan,
                                cliff_plan=cliff_plan, cliff_read_failed=cliff_read_failed,
                            )
                        run.observe_playing(
                            canvas, ts, dec, grab_ms=grab_ms, space_down=actual_down,
                            space_pressed=space_pressed, input_interrupted=frame_interruption is not None,
                            raw_player=raw_player, rush_plan=rush_plan,
                        )
                        if frame_interruption is not None:
                            _interrupt_observation(frame_interruption)
                            if guarded is not None:
                                break
                            self._hk.stop_event.wait(0.05)
                            continue

                    elif perc.state == GameState.GAME_OVER_PENDING and run.active:
                        settlement_ready_t = None
                        run.observe_game_over(canvas, ts, dec, grab_ms, actual_down, raw_player=raw_player)
                    elif guarded is None and perc.state == GameState.SETTLEMENT and run.active and (batch is None or batch_ready):
                        if not pending_settlement:
                            pending_settlement = True
                            pending_settlement_t0 = now_t
                        if save_enabled:
                            last_settlement_canvas = canvas.copy()
                        if batch_ready or is_settlement_ready(canvas, vcfg):
                            _submit_pending_run()
                    elif (
                        guarded is None and perc.state == GameState.SETTLEMENT and not perc.is_transition
                        and not run.active and lamps is not None and is_settlement_ready(canvas, vcfg)
                    ):
                        # A pause card can briefly look like the settlement screen.
                        _submit_unsettled_observation("settlement_without_active_run")

                    if guarded is None and pending_settlement and (now_t - pending_settlement_t0) >= self._SETTLEMENT_TIMEOUT_S:
                        _submit_pending_run()

                    if perc.state != GameState.SETTLEMENT:
                        settlement_ready_t = None

                    if self._hk.stop_event.is_set():
                        break

                    # Batch max-runs completion gate (works across ready, timeout, early-restart, --no-save-runs)
                    if (
                        batch is None
                        and bcfg.auto_restart
                        and bcfg.max_runs > 0
                        and completed_runs >= bcfg.max_runs
                        and not pending_settlement
                    ):
                        self._report(f"[批量完成] 已完成 {completed_runs}/{bcfg.max_runs} 局，自动停止。")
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
                                    self._report(f"[自动重开] 点击重新开始 (已完成第 {completed_runs} 局)")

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
        except GuardedWorkStopped:
            pass
        except KeyboardInterrupt:
            self._report("\n[中断] 收到 Ctrl+C，正在释放所有按键...")
            return 130
        finally:
            release_ok = self._ctrl.release_all()
            if guarded is not None:
                self._active_hwnd_box[0] = 0
                guarded.abort("收到急停或运行中断")
                self._report(f"[单局保护停止] {guarded.stop_reason(time.perf_counter())}（已完成 {guarded.completed_runs}/1 局）。")
                if not release_ok:
                    self._report("[单局保护失败] Windows 未确认释放所有已按下的输入。")
            if pending_settlement:
                _submit_pending_run()
            else:
                if lamps is not None:
                    lamps.interrupt(end_reason)
                _submit_unsettled_observation("stopped")
            executor.shutdown(wait=True)
            if work is None:
                self._capture.close_thread()
            else:
                work.close()
            if self._debug_window:
                cv2.destroyAllWindows()

        if guarded is None:
            return 0
        if not guarded.completed_runs or settlement_save_failed or not release_ok or guarded.monitor_join_failed:
            return 1
        return 0 if guarded_score_trusted else 3
