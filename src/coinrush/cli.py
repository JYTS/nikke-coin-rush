"""Command-line interface for coinrush."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import logging
import math
import sys
import time
import tomllib
from collections import Counter
from dataclasses import fields, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from statistics import median
from typing import Sequence

import cv2

from coinrush.bot.config import BotConfig
from coinrush.bot.eval import evaluate_bot_session
from coinrush.bot.fault_eval import discover_run_dirs, evaluate_fault_bank
from coinrush.bot.flight_log import (
    cliff_planning_example_text,
    cliff_planning_text,
    lamp_encounter_counts,
    lamp_omitted_encounters,
    lamp_planning_example_text,
    lamp_planning_text,
    rush_planning_text,
    summarize_runs,
)
from coinrush.bot.guarded_run import PREPARE_SECONDS, GuardedRestartMouse, GuardedSingleRun, verify_guarded_build
from coinrush.bot.lamp_flight import release_flight_metrics
from coinrush.bot.policy import BotPolicy
from coinrush.bot.runner import BotRunner
from coinrush.bot.tracker import PerceptionTracker
from coinrush.capture import Capture, clip_rect_to_virtual_screen, get_virtual_screen, is_near_uniform
from coinrush.config import AppConfig, load_config
from coinrush.dpi import get_thread_dpi_awareness_name
from coinrush.hotkeys import HotkeyListener
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController, SendInputKeyBackend, SendInputMouseBackend
from coinrush.recorder import (
    PynputInputMonitor,
    RecordingSummary,
    SessionRecorder,
    Win32WindowProvider,
)
from coinrush.replay import run_replay
from coinrush.sim import NoiseProfile, SimSuiteReport, WorldConfig, evaluate_policy_suite, tune_bot_config
from coinrush.sim.scoring import ScoringSuiteReport, evaluate_scoring_suite
from coinrush.vision.detector import VisionDetector
from coinrush.vision.eval import evaluate_session
from coinrush.window import (
    GuardedTargetError,
    GuardedWindowProbe,
    Win32WindowBackend,
    WindowInfo,
    check_elevation,
    diagnostic_candidates,
    find_game_window,
    is_user_admin,
)


def cmd_probe(cfg: AppConfig) -> int:
    """Inspect DPI awareness, candidate windows, elevation, and save a probe screenshot."""
    backend = Win32WindowBackend()
    admin = is_user_admin()
    dpi_mode = get_thread_dpi_awareness_name()

    print(f"当前脚本管理员权限: {'是' if admin else '否'}")
    print(f"当前线程 DPI 感知模式: {dpi_mode}")
    print(f"配置目标进程名: {cfg.window.process_name!r} | 精确标题: {cfg.window.title_exact!r}")

    candidates = diagnostic_candidates(backend, needle="nikke")
    print(f"\n名称/标题包含 'nikke' 的可见顶层窗口共 {len(candidates)} 个:")
    for c in candidates:
        r = c.client_rect_screen
        elev = backend.process_elevated(c.pid)
        elev_str = "未知" if elev is None else ("是" if elev else "否")
        print(
            f"  - hwnd=0x{c.hwnd:X} pid={c.pid} exe={c.exe!r} cls={c.cls!r} "
            f"title={c.title!r} minimized={c.minimized} "
            f"client=({r.left},{r.top},{r.width}x{r.height}) elevated={elev_str}"
        )

    target = find_game_window(cfg.window, backend)
    if target is None:
        print("\n[未匹配] 未找到符合条件的游戏窗口。")
        if candidates:
            exes = sorted({c.exe for c in candidates if c.exe})
            print(f"提示：如果上方候选窗口中有游戏本体，请将 config.toml 的 window.process_name 改为对应进程名（例如 {exes}）。")
        else:
            print("提示：请先启动游戏并保持窗口可见（不要最小化）。")
        return 1

    r = target.client_rect_screen
    print(
        f"\n[已匹配] exe={target.exe!r} pid={target.pid} hwnd=0x{target.hwnd:X} "
        f"title={target.title!r} client=({r.left},{r.top},{r.width}x{r.height})"
    )

    ok_elev, elev_msg = check_elevation(target, backend, current_is_admin=admin)
    if not ok_elev and elev_msg:
        print(f"[警告] {elev_msg}")

    cap = Capture()
    try:
        frame = cap.grab(r)
        if frame is None:
            print("[错误] 截取客户区失败（窗口可能已最小化或完全超出屏幕范围）。")
            return 2
        norm = cap.normalize(frame, cfg.capture.out_w, cfg.capture.out_h)
        out_dir = Path(cfg.recording.dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = out_dir / f"probe-{ts}.png"
        ok_enc, buf = cv2.imencode(".png", norm)
        if not ok_enc:
            print(f"[错误] 编码截图失败: {out_path}")
            return 2
        try:
            out_path.write_bytes(buf.tobytes())
        except OSError as exc:
            print(f"[错误] 保存截图失败: {out_path} ({exc})")
            return 2
        print(f"已保存归一化截图 ({cfg.capture.out_w}x{cfg.capture.out_h}): {out_path}")
        if is_near_uniform(norm):
            print("[警告] 截图几乎为纯色/黑屏！如果游戏当前处于独占全屏模式，请改为窗口化或无边框窗口模式。")
    finally:
        cap.close_thread()

    return 0


def cmd_input_test(cfg: AppConfig) -> int:
    """Verify simulated SPACE input against the foreground game window."""
    backend = Win32WindowBackend()
    target = find_game_window(cfg.window, backend)
    if target is None:
        print("[错误] 未找到游戏窗口，请先运行 `probe` 确认窗口与进程名。")
        return 1

    ok_elev, elev_msg = check_elevation(target, backend)
    if not ok_elev and elev_msg:
        print(f"[错误] {elev_msg}")
        return 1

    print(f"已匹配窗口: {target.exe} (hwnd=0x{target.hwnd:X}, title={target.title!r})")
    print("请在 3 秒内点击/切换到 NIKKE 游戏窗口（小游戏画面）...")
    for sec in (3, 2, 1):
        print(f"  倒计时 {sec}...")
        time.sleep(1.0)

    if backend.foreground_hwnd() != target.hwnd:
        print("[错误] 游戏窗口当前不在前台，已取消按键测试。")
        return 1

    humanizer = Humanizer(cfg.humanizer)
    ctrl = KeyController(
        backend=SendInputKeyBackend(),
        is_foreground=lambda: backend.foreground_hwnd() == target.hwnd,
        humanizer=humanizer,
    )

    try:
        print("开始发送 5 次轻点 SPACE（间隔约 0.8s）...")
        for i in range(1, 6):
            if backend.foreground_hwnd() != target.hwnd:
                print(f"[中断] 第 {i} 次前游戏窗口失去焦点，已停止并释放按键。")
                ctrl.release_all()
                return 1
            actual = ctrl.tap("space")
            if actual is None:
                print(f"[失败] 第 {i} 次 tap 发送失败或窗口失焦。")
                return 1
            print(f"  Tap #{i}: 实际按住 {actual * 1000:.1f} ms")
            time.sleep(0.8)

        print("开始发送 1 次长按 SPACE（目标 0.50s）...")
        actual_hold = ctrl.hold(0.50, key="space")
        if actual_hold is None:
            print("[失败] 长按发送失败或窗口失焦。")
            return 1
        print(f"  Hold: 实际按住 {actual_hold * 1000:.1f} ms")
        print("按键测试完成！请确认游戏中角色是否正常起跳。")
        return 0
    except KeyboardInterrupt:
        print("\n[中断] 收到 Ctrl+C，正在释放所有按键...")
        return 130
    finally:
        ctrl.release_all()


def _print_recording_summary(summary: RecordingSummary) -> None:
    print(
        f"[录制完成] {summary.session_dir} | 时长 {summary.duration_s:.2f}s | "
        f"总帧 {summary.total_frames} (跳过 {summary.skipped_frames}, 丢帧 {summary.dropped_frames}) | "
        f"人工输入 {summary.human_input_events} 次 (注入 {summary.injected_input_events} 次)"
    )
    for w in summary.warnings:
        print(f"  {w}")


def cmd_record(cfg: AppConfig) -> int:
    """Interactive F8-toggle / F9-stop multi-session recorder."""
    backend = Win32WindowBackend()
    target = find_game_window(cfg.window, backend)
    if target is None:
        print("[错误] 未找到游戏窗口，请先启动游戏并运行 `probe` 确认。")
        return 1

    ok_elev, elev_msg = check_elevation(target, backend)
    if not ok_elev and elev_msg:
        print(f"[错误] {elev_msg}")
        return 1

    toggle_name = cfg.hotkeys.toggle.upper()
    stop_name = cfg.hotkeys.stop.upper()
    print(f"已匹配游戏窗口: {target.exe} (hwnd=0x{target.hwnd:X}, title={target.title!r})")
    print(f"操作说明：按 {toggle_name} 开始/停止录制一局（可连续录多局），按 {stop_name} 或 Ctrl+C 退出。")
    print("游玩时请使用 SPACE 键或鼠标左键操作，脚本会自动同步记录画面和输入事件。")

    win_provider = Win32WindowProvider(cfg.window, backend)
    out_root = Path(cfg.recording.dir)
    recorder: SessionRecorder | None = None

    with HotkeyListener(toggle_key=cfg.hotkeys.toggle, stop_key=cfg.hotkeys.stop) as hk:
        try:
            while not hk.stop_event.is_set():
                if hk.toggle_event.wait(timeout=0.1):
                    hk.toggle_event.clear()
                    should_record = hk.is_active
                    if should_record and recorder is None:
                        recorder = SessionRecorder(
                            capture_source=Capture(),
                            window_provider=win_provider,
                            input_monitor=PynputInputMonitor(),
                            out_root=out_root,
                            cfg=cfg,
                        )
                        recorder.start()
                        print(f"[开始录制] 输出目录: {recorder.session_dir} (再次按 {toggle_name} 结束本局)")
                    elif not should_record and recorder is not None:
                        summary = recorder.stop()
                        recorder = None
                        _print_recording_summary(summary)
        except KeyboardInterrupt:
            print("\n[中断] 收到 Ctrl+C，正在收尾当前录制...")
        finally:
            if recorder is not None:
                summary = recorder.stop()
                _print_recording_summary(summary)
                recorder = None

    print("录制程序已退出。")
    return 0


def cmd_replay(cfg: AppConfig, session_dir: str, speed: float, show_vision: bool) -> int:
    """Replay a recorded session directory."""
    if speed <= 0:
        print("[错误] --speed 必须大于 0。", file=sys.stderr)
        return 2
    try:
        return run_replay(
            Path(session_dir),
            initial_speed=speed,
            vision_cfg=cfg.vision,
            show_vision=show_vision,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[错误] 无法回放录制目录: {exc}", file=sys.stderr)
        return 1


def cmd_vision_eval(
    cfg: AppConfig,
    session_dirs: Sequence[str],
    dump_dir: str | None,
    sample_every: int,
) -> int:
    """Evaluate vision detector offline over one or more recorded sessions."""
    if sample_every < 0:
        print("[错误] --sample-every 不能为负数。", file=sys.stderr)
        return 2

    detector = VisionDetector(cfg.vision)
    out_dump = Path(dump_dir) if dump_dir else None

    for raw_dir in session_dirs:
        try:
            rep = evaluate_session(
                Path(raw_dir),
                detector=detector,
                dump_dir=out_dump,
                sample_every=sample_every,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"[错误] 评估失败 ({raw_dir}): {exc}", file=sys.stderr)
            return 1

        print(f"=== {rep.session_name} ===")
        print(
            f"  帧数: {rep.total_frames} (前台 {rep.foreground_frames}, 后台 {rep.background_frames}) | "
            f"耗时: mean={rep.mean_infer_ms:.2f}ms, p95={rep.p95_infer_ms:.2f}ms"
        )
        print(f"  前台状态分布: {rep.state_counts_fg}")
        print(
            f"  PLAYING 前台角色检出: {rep.player_detected_playing_fg}/{rep.playing_fg_frames} "
            f"({rep.player_detect_rate * 100:.1f}%) | 护盾帧: {rep.shielded_playing_fg}"
        )
        print(
            f"  要素检出帧数: cliffs={rep.cliff_frames} lasers={rep.laser_frames} "
            f"tables={rep.table_frames} chandeliers={rep.chandelier_frames} "
            f"coins={rep.coin_frames} pickups={rep.pickup_frames} | settlement={rep.settlement_detected}"
        )
        if out_dump is not None:
            print(f"  导出调试帧: {rep.dumped_images} 张 -> {out_dump}")

    return 0


def cmd_bot_eval(
    cfg: AppConfig,
    session_dirs: Sequence[str],
    seed: int,
    no_jitter: bool,
) -> int:
    """Evaluate BotPolicy + PerceptionTracker offline over recorded sessions."""
    bot_cfg = replace(cfg.bot, enable_human_jitter=False) if no_jitter else cfg.bot
    for raw_dir in session_dirs:
        try:
            rep = evaluate_bot_session(Path(raw_dir), bot_cfg, cfg.vision, seed=seed)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[错误] 影子评估失败 ({raw_dir}): {exc}", file=sys.stderr)
            return 1

        vx_e = f"{rep.vx_early:.0f}" if rep.vx_early is not None else "-"
        vx_m = f"{rep.vx_mid:.0f}" if rep.vx_mid is not None else "-"
        vx_l = f"{rep.vx_late:.0f}" if rep.vx_late is not None else "-"
        print(f"=== {rep.session_name} ===")
        print(
            f"  PLAYING 前台帧: {rep.playing_fg_frames} | 估算速度 vx (早/中/晚): {vx_e} / {vx_m} / {vx_l} px/s"
        )
        print(
            f"  机器人动作: 跳跃={rep.bot_jumps} 钩爪={rep.bot_grapples} "
            f"(人工前台按压={rep.human_playing_presses}) | 非 PLAYING 误触={rep.spurious_non_playing_presses}"
        )
        print(
            f"  危险覆盖率: {rep.hazards_covered}/{rep.hazards_total} ({rep.hazard_coverage * 100:.1f}%) | "
            f"触发原因={rep.reason_counts}"
        )
    return 0


def cmd_run(
    cfg: AppConfig,
    debug_window: bool,
    no_jitter: bool,
    no_save_runs: bool = False,
    auto_restart: bool = False,
    max_runs: int | None = None,
    *,
    auto_start: bool = False,
    guarded_single_run: int | None = None,
    guarded_build_sha256: str | None = None,
    guarded_config_sha256: str | None = None,
    guarded_config_path: str | Path | None = None,
) -> int:
    """Run a live session started manually or from a confirmed settlement page."""
    if cfg.capture.out_w != 1280 or cfg.capture.out_h != 720:
        print(
            "[错误] 自动跑图要求 capture.out_w=1280 且 capture.out_h=720。",
            file=sys.stderr,
        )
        return 2
    if auto_start and max_runs not in (None, 1, 2):
        print("[错误] --auto-start 只允许 --max-runs 1 或 2。", file=sys.stderr)
        return 2
    if max_runs is not None and max_runs < 0:
        print("[错误] --max-runs 不能为负数。", file=sys.stderr)
        return 2
    if guarded_single_run is not None:
        if (
            type(guarded_single_run) is not int or guarded_single_run not in PREPARE_SECONDS
            or auto_start or auto_restart or max_runs is not None or debug_window or no_save_runs or no_jitter
            or not guarded_build_sha256 or not guarded_config_sha256
        ):
            print(
                "[错误] 单局保护须指定 15～300 秒预备时间、--guarded-build-sha256 和 --guarded-config-sha256，"
                "仅使用已核验的配置，不接受其他 run 选项。",
                file=sys.stderr,
            )
            return 2
        try:
            verify_guarded_build(cfg, guarded_build_sha256, guarded_config_sha256)
        except ValueError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 2
    elif guarded_build_sha256 is not None or guarded_config_sha256 is not None:
        print("[错误] 版本与配置摘要参数需要配合 --guarded-single-run。", file=sys.stderr)
        return 2

    backend = Win32WindowBackend()
    target = find_game_window(cfg.window, backend)
    if target is None:
        print("[错误] 未找到游戏窗口，请先启动游戏并运行 `probe` 确认。")
        return 1

    probe = None
    if guarded_single_run is not None:
        try:
            probe = GuardedWindowProbe(backend, target)
        except GuardedTargetError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 1
    else:
        ok_elev, elev_msg = check_elevation(target, backend)
        if not ok_elev and elev_msg:
            print(f"[错误] {elev_msg}")
            return 1

    bot_cfg = cfg.bot
    if no_jitter:
        bot_cfg = replace(bot_cfg, enable_human_jitter=False)
    if no_save_runs:
        bot_cfg = replace(bot_cfg, save_run_logs=False, save_death_clip=False, save_event_clips=False)
    if auto_start:
        bot_cfg = replace(bot_cfg, auto_restart=True, max_runs=1 if max_runs is None else max_runs)
    elif auto_restart:
        bot_cfg = replace(bot_cfg, auto_restart=True)
    if not auto_start and max_runs is not None:
        bot_cfg = replace(bot_cfg, max_runs=max_runs)

    toggle_name = cfg.hotkeys.toggle.upper()
    stop_name = cfg.hotkeys.stop.upper()
    print(f"已匹配游戏窗口: {target.exe} (hwnd=0x{target.hwnd:X}, title={target.title!r})")
    if probe is not None and guarded_single_run is not None:
        def verify_before_click() -> None:
            try:
                current = load_config(guarded_config_path)
            except OSError as exc:
                raise ValueError("点击前无法重新读取已核验配置") from exc
            verify_guarded_build(current, guarded_build_sha256, guarded_config_sha256)

        def inspect_window() -> WindowInfo | None:
            window = probe.view()
            if window is not None:
                _, clipped = clip_rect_to_virtual_screen(window.client_rect_screen, get_virtual_screen())
                if not clipped:
                    return window
            return None

        print(
            f"[单局保护] 请在 {guarded_single_run} 秒内切回《MADE IN RUSH》可重新开始的结算页。"
            f"按 {toggle_name}、{stop_name} 或 Ctrl+C 退出。"
        )
        guarded = GuardedSingleRun(
            guarded_single_run, time.perf_counter(), inspect_window, verify_before_click=verify_before_click,
        )
        hk = HotkeyListener(toggle_key=cfg.hotkeys.toggle, stop_key=cfg.hotkeys.stop, initially_active=True)
        return run_live(
            cfg, bot_cfg, backend, target, hk, guarded_run=guarded, guarded_probe=probe,
        )
    if auto_start:
        print(
            f"[自动启动] 请切回《MADE IN RUSH》结算页，等待自动开局，最多 {bot_cfg.max_runs} 局。"
            f"按 {toggle_name} 暂停或继续，按 {stop_name} 或 Ctrl+C 急停退出。"
        )
    else:
        if bot_cfg.auto_restart:
            limit_s = f"{bot_cfg.max_runs} 局" if bot_cfg.max_runs > 0 else "不限局数"
            print(f"[自动连跑已启用] 结算后自动点击重新开始（目标：{limit_s}，{toggle_name} 暂停，{stop_name} 急停）。")
        print(f"操作说明：切回游戏并进入《MADE IN RUSH》后，按 {toggle_name} 开始/暂停自动跑图，按 {stop_name} 或 Ctrl+C 急停退出。")

    hk = HotkeyListener(toggle_key=cfg.hotkeys.toggle, stop_key=cfg.hotkeys.stop, initially_active=auto_start)
    return run_live(cfg, bot_cfg, backend, target, hk, auto_start=auto_start, debug_window=debug_window)


def run_live(
    cfg: AppConfig,
    bot_cfg: BotConfig,
    backend: Win32WindowBackend,
    target: WindowInfo,
    hk: HotkeyListener,
    *,
    auto_start: bool = False,
    debug_window: bool = False,
    manual_limit: int | None = None,
    pin_window: bool = False,
    report: Callable[[str], None] | None = None,
    guarded_run: GuardedSingleRun | None = None,
    guarded_probe: GuardedWindowProbe | None = None,
) -> int:
    """Wire the shared Windows runtime to an already validated window and controls."""
    active_hwnd_box = [target.hwnd]
    initial_pause_count = hk.pause_count
    if (guarded_run is None) != (guarded_probe is None):
        raise ValueError("单局保护须同时提供运行状态与窗口探测")

    def can_send_input() -> bool:
        if guarded_run is not None and guarded_probe is not None:
            return (
                hk.is_active and not hk.stop_event.is_set() and hk.pause_count == initial_pause_count
                and guarded_probe.dispatch_window_matches(guarded_run.armed_rect)
                and guarded_run.input_fresh(time.perf_counter())
            )
        if (auto_start or pin_window) and (not hk.is_active or hk.stop_event.is_set()):
            return False
        return active_hwnd_box[0] != 0 and backend.foreground_hwnd() == active_hwnd_box[0]

    mouse = SendInputMouseBackend()
    authorize_press = None
    guarded_focus_ok = None
    if guarded_run is not None and guarded_probe is not None:
        mouse = GuardedRestartMouse(mouse, guarded_probe.owns_click_point, guarded_run.abort)
        authorize_press = partial(
            guarded_run.authorize_press, clock=time.perf_counter, cursor_at_point=guarded_probe.cursor_at_click_point,
        )
        guarded_focus_ok = lambda: guarded_probe.input_desktop_ready(guarded_run.armed_rect)

    ctrl = KeyController(
        backend=SendInputKeyBackend(),
        is_foreground=can_send_input,
        humanizer=Humanizer(cfg.humanizer),
        mouse_backend=mouse,
        authorize_press=authorize_press,
        confirm_cursor=guarded_probe.cursor_position_matches if guarded_probe is not None else None,
    )
    detector = VisionDetector(cfg.vision)
    tracker = PerceptionTracker(bot_cfg, cfg.vision)
    policy = BotPolicy(bot_cfg, ref_player_x=cfg.vision.ref_player_x)
    win_provider = Win32WindowProvider(cfg.window, backend)

    with hk:
        runner = BotRunner(
            capture_source=Capture(),
            window_provider=win_provider,
            key_controller=ctrl,
            detector=detector,
            tracker=tracker,
            policy=policy,
            hotkeys=hk,
            cfg=cfg,
            active_hwnd_box=active_hwnd_box,
            bot_cfg=bot_cfg,
            debug_window=debug_window,
            auto_start_target=target if auto_start else None,
            guarded_run=guarded_run,
            guarded_focus_ok=guarded_focus_ok,
            session_target=target if pin_window else None,
            manual_limit=manual_limit,
            report=report,
        )
        return runner.run()


def _format_sim_outcomes(rep: SimSuiteReport) -> str:
    return (
        f"自然耗血={rep.hp_drained_count}/{rep.episodes} ({rep.hp_drained_rate * 100:.1f}%) | "
        f"超时={rep.time_limit_count}/{rep.episodes} ({rep.time_limit_rate * 100:.1f}%) | "
        f"坠崖={rep.cliff_death_count} ({rep.cliff_death_rate * 100:.1f}%) | "
        f"致命碰撞={rep.lethal_hit_count} | "
        f"生存（历史口径）={rep.survival_count}/{rep.episodes} ({rep.survival_rate * 100:.1f}%)"
    )


def cmd_sim_eval(
    cfg: AppConfig,
    episodes: int,
    seed: int,
    fps: float,
    noisy: bool,
    no_jitter: bool,
    scoring: bool = False,
) -> int:
    """Run closed-loop 2D simulation evaluation over procedural tracks."""
    if episodes <= 0 or not math.isfinite(fps) or fps <= 0:
        print("[错误] --episodes 和 --fps 必须为有限正数。", file=sys.stderr)
        return 2
    bot_cfg = replace(cfg.bot, enable_human_jitter=False) if no_jitter else cfg.bot
    noise_cfg = NoiseProfile(enabled=noisy)
    world_cfg = WorldConfig(sim_fps=fps)
    if scoring:
        scores = evaluate_scoring_suite(bot_cfg, cfg.vision, episodes, seed, noise_cfg, world_cfg)
        rep = scores.survival
    else:
        rep = evaluate_policy_suite(bot_cfg, cfg.vision, episodes, seed, noise_cfg, world_cfg)
    print(f"=== 闭环仿真评估 ({rep.episodes} 局 | {rep.sim_fps:.0f} FPS | noisy={rep.noisy}) ===")
    print(f"  {_format_sim_outcomes(rep)}")
    print(
        f"  整局无伤达标={rep.no_damage_hp_drained_count}/{rep.episodes} "
        f"({rep.no_damage_hp_drained_rate:.1%}) | 无伤到时限={rep.no_damage_time_limit_count} 局"
    )
    print(
        f"  距离: avg={rep.avg_distance_m:.1f}m min={rep.min_distance_m}m max={rep.max_distance_m}m | "
        f"均时长={rep.avg_duration_s:.2f}s 均受伤={rep.avg_damage_hits:.2f} 均空钩={rep.avg_grapple_whiffs:.2f}"
    )
    print(f"  终局分布: {rep.death_causes}")
    if scoring:
        _print_scoring_report(scores, seed)
    return 0


def _print_scoring_report(report: ScoringSuiteReport, seed: int) -> None:
    results = report.results
    rounds = [rush for result in results for rush in result.rush_rounds]
    gold = sum(r.gold_coins for r in results)
    silver = sum(r.silver_coins for r in results)
    rush_points = sum(r.coin_points for r in rounds)
    total_points = 2 * gold + silver
    hp_restored = sum(r.healed_hp for r in results)
    print(f"=== 收益仿真（种子 {seed}～{seed + len(results) - 1}，分数为离线估算） ===")
    print(
        f"  估算总分中位数={median(r.estimated_score for r in results):g} | "
        f"金币点中位数={median(r.coin_points for r in results):g} | "
        f"提前失败={len(results) - report.survival.survival_count}/{len(results)}"
    )
    print(
        f"  金={gold} 银={silver} | 金币点 普通={total_points - rush_points} RUSH={rush_points} | "
        f"巧克力={sum(r.chocolate_count for r in results)} 有效回血={hp_restored:.1%}（跨局合计） | "
        f"蓝图={sum(r.blueprint_count for r in results)} RUSH={len(rounds)}（完成 {sum(r.completed for r in rounds)}）"
    )
    for result in results:
        for i, rush in enumerate(result.rush_rounds, 1):
            status = "完成" if rush.completed else "截断"
            print(
                f"  种子 {result.survival.seed} 第 {i} 轮 RUSH（{status}） "
                f"{rush.start_s:.2f}～{rush.end_s:.2f}s | 距离 +{rush.distance_m}m | "
                f"金 +{rush.gold_coins} 银 +{rush.silver_coins} | 金币点 +{rush.coin_points} | "
                f"估算分 +{rush.estimated_score_delta}"
            )


def cmd_sim_tune(
    cfg: AppConfig,
    trials: int,
    train_episodes: int,
    val_episodes: int,
    seed: int,
    fps: float,
    noisy: bool,
    no_jitter: bool,
) -> int:
    """Run offline closed-loop BotConfig parameter search with held-out validation."""
    if trials <= 0 or train_episodes <= 0 or val_episodes <= 0 or not math.isfinite(fps) or fps <= 0:
        print("[错误] --trials, --train-episodes, --val-episodes 和 --fps 必须为有限正数。", file=sys.stderr)
        return 2
    bot_cfg = replace(cfg.bot, enable_human_jitter=False) if no_jitter else cfg.bot
    res = tune_bot_config(
        base_cfg=bot_cfg,
        vision_cfg=cfg.vision,
        trials=trials,
        train_episodes=train_episodes,
        val_episodes=val_episodes,
        seed=seed,
        noise_cfg=NoiseProfile(enabled=noisy),
        world_cfg=WorldConfig(sim_fps=fps),
    )
    bv = res.base_val_report
    wv = res.best_val_report
    print(
        f"=== 离线调参 ({trials} trials | train={train_episodes} val={val_episodes} | "
        f"{fps:.0f} FPS noisy={noisy}) ==="
    )
    for label, report in (("基线验证集", bv), ("推荐验证集", wv)):
        print(f"  {label} {_format_sim_outcomes(report)}")
        print(
            f"    均时长={report.avg_duration_s:.2f}s 均距={report.avg_distance_m:.1f}m "
            f"均受伤={report.avg_damage_hits:.2f} 均空钩={report.avg_grapple_whiffs:.2f}"
        )
    print(f"  adopted={res.adopted_best}")
    if res.adopted_best:
        diffs = {
            f.name: getattr(res.best_cfg, f.name)
            for f in fields(bot_cfg)
            if getattr(res.best_cfg, f.name) != getattr(bot_cfg, f.name)
        }
        print(f"  差异参数: {diffs}")
    return 0


def _print_pickup_evidence(run_id: str, evidence: dict) -> None:
    items, rush = evidence["items"], evidence["rush"]
    if items is None:
        print(f"  拾取 {run_id} | 无逐帧拾取记录")
    else:
        print(f"  拾取 {run_id} | 可见 / 估计可达 / 尝试 / 可能 / 确认 / 漏取 / 未知")
        fields = ("visible", "reachable_estimate", "attempted", "possible", "confirmed", "missed", "unknown")
        for kind, label in (("chocolate", "巧克力"), ("blueprint", "蓝图")):
            counts = items[kind]
            values = " / ".join(str(counts[key]) for key in fields)
            reasons = "、".join(f"{key}×{value}" for key, value in counts["uncollected_reasons"].items())
            print(f"    {label} {values}" + (f" | {reasons}" if reasons else ""))
        if evidence["omitted_tracks"] or evidence["dropped_detections"]:
            print(f"    达到记录上限 | 省略轨迹 {evidence['omitted_tracks']}，丢弃检测 {evidence['dropped_detections']}")

    observed = rush["observed_entry_count"]
    if observed is None and rush.get("reported_entry_count") is not None:
        count = f"历史汇总 {rush['reported_entry_count']} 次"
    else:
        count = f"观测到 {observed} 次进场" if observed is not None else "进场次数未知"
        if rush.get("reported_entry_count") not in (None, observed):
            count += f"，历史汇总 {rush['reported_entry_count']} 次"
    if rush["omitted_rounds"]:
        count += f"，省略 {rush['omitted_rounds']} 段明细"
    print(f"    RUSH {count}")

    def time_label(t: float | None) -> str:
        return "未知" if t is None else f"{t:.3f}s"

    for round_ in rush["rounds"]:
        start, end = time_label(round_["start_s"]), time_label(round_["end_s"])
        delta = round_["delta"]
        if delta is None:
            points = f"金币点未知（{round_['unknown_reason']}）"
        else:
            points = f"金币点 +{delta['coin_point']}（金 +{delta['gold']}，银 +{delta['silver']}）"
        print(f"      {start} → {end} | {points}")


def _print_pickup_report(summary: dict) -> None:
    for record in summary["records"]:
        _print_pickup_evidence(record["run_dir"] or record["timestamp"], record["pickup_evidence"])
    for observation in summary["unfinished_pickup_observations"]:
        label = f"{observation['timestamp']}（中断 {observation['ended_by']}）"
        _print_pickup_evidence(label, observation["pickup_evidence"])


def _print_release_flight(metrics: dict, *, label: str, indent: str) -> None:
    print(
        f"{indent}{label} | 有记录 {metrics['available_records']}，缺记录 {metrics['missing_records']} | "
        f"可评分 {metrics['scored_events']} 次（{metrics['scored_samples']} 帧），"
        f"样本不足 {metrics['insufficient_samples']}，拒判 {metrics['refused_events']}，"
        f"跟踪中 {metrics['pending_events']}，省略 {metrics['omitted_events']}，无效 {metrics['invalid_entries']}"
    )
    if metrics["scored_events"]:
        wins = metrics["wins"]
        print(
            f"{indent}  按次等权平均绝对误差  固定初速 {metrics['fixed_mae_px']:.1f} px，"
            f"按高度 {metrics['height_mae_px']:.1f} px | "
            f"固定初速胜 {wins['fixed']}，按高度胜 {wins['height']}，持平 {wins['tie']}"
        )
    for caption, key in (("拒判", "refusals"), ("结束原因", "stop_reasons")):
        if metrics[key]:
            counts = "、".join(f"{name} {count}" for name, count in sorted(metrics[key].items()))
            print(f"{indent}  {caption} {counts}")


def _print_lamp_evidence(run_id: str, evidence: dict | None, *, suspected_fall: bool = False) -> None:
    terminal = " | 终局疑似坠崖" if suspected_fall else ""
    planning = (evidence or {}).get("planning")
    print(f"  {run_id} | {lamp_planning_text(planning)}")
    if planning is not None:
        for example in planning["examples"]:
            print(f"    {lamp_planning_example_text(example)}")
        if planning["omitted_examples"]:
            print(f"    省略接灯样本 {planning['omitted_examples']} 条")
    print(f"    {cliff_planning_text(planning)}")
    if (cliff := (planning or {}).get("cliff")) is not None:
        for example in cliff["examples"]:
            print(f"    {cliff_planning_example_text(example)}")
        if cliff["omitted_examples"]:
            print(f"    省略接灯路线样本 {cliff['omitted_examples']} 条")
    if evidence is None:
        print(f"  吊灯 {run_id} | 遭遇未知（无有效记录）{terminal}")
        return
    if evidence.get("observer_failed"):
        print(f"  吊灯 {run_id} | 遭遇未知（观察失败）{terminal}")
        return
    encounters = evidence["encounters"]
    library_note = ""
    if evidence.get("library_status") == "missing":
        library_note = " | 本机库缺失，预测未知"
    elif evidence.get("library_status") == "unreadable":
        library_note = " | 本机库无法读取，预测未知"
    omitted = lamp_omitted_encounters(evidence)
    truncated = f"（省略 {omitted} 次）" if omitted else ""
    print(f"  吊灯 {run_id} | 记录 {len(encounters)} 次遭遇{truncated}{library_note}{terminal}")
    for kind, label in (("cliff", "断崖"), ("laser", "激光")):
        entries = [entry for entry in encounters if entry["kind"] == kind]
        if not entries:
            continue
        counts = lamp_encounter_counts(entries)
        predicted = counts["predicted_multi"]
        matched = counts["matched_multi"]
        single = counts["predicted_multi_observed_single"]
        print(
            f"    {label} {len(entries)} 次 | 多灯预测 {predicted}（核对多灯 {matched}，"
            f"观测单灯 {single}，未核实 {predicted - matched - single}）"
            f"，预测未知 {len(entries) - predicted} | "
            f"确认通过 {counts['crossed']}，未确认 {counts['unconfirmed']}（中断 {counts['interrupted']}）"
        )
    if "release_flight" in evidence:
        _print_release_flight(release_flight_metrics([evidence["release_flight"]]), label="松爪高度", indent="    ")


def _print_lamp_report(summary: dict) -> None:
    _print_release_flight(summary["lamp_release_flight"], label="结算记录松爪高度", indent="  ")
    for record in summary["records"]:
        _print_lamp_evidence(
            record["run_dir"] or record["timestamp"], record["lamp_evidence"],
            suspected_fall=record["death_cause"] in ("fell_in_cliff", "fell_in_cliff_after_grapple"),
        )
        print(f"    {rush_planning_text(record['rush_planning'])}")
    for observation in summary["unfinished_lamp_observations"]:
        label = f"{observation['timestamp']}（中断 {observation['ended_by']}）"
        _print_lamp_evidence(label, observation["lamp_evidence"])
    for observation in summary["unfinished_rush_observations"]:
        label = f"{observation['timestamp']}（中断 {observation['ended_by']}）"
        print(f"  {label} | {rush_planning_text(observation['rush_planning'])}")


def cmd_run_report(
    cfg: AppConfig,
    last_n: int | None = None,
    *,
    first_n: int | None = None,
    recordings_dir: Path | None = None,
    recheck_ocr: bool = False,
    json_output: bool = False,
    show_review: bool = False,
    show_timing: bool = False,
    show_pickups: bool = False,
    show_lamps: bool = False,
) -> int:
    """Print run quality, score statistics, and optional timing and review details."""
    for option, count in (("--last", last_n), ("--first", first_n)):
        if count is not None and count <= 0:
            print(f"[错误] {option} 必须大于 0。", file=sys.stderr)
            return 2
    root = recordings_dir if recordings_dir is not None else Path(cfg.recording.dir)
    summary = summarize_runs(
        root, last_n=last_n, first_n=first_n, recheck_ocr=recheck_ocr,
        include_pickups=show_pickups, include_lamps=show_lamps,
    )
    if json_output:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    def value(key: str, spec: str = "g") -> str:
        return format(summary[key], spec) if summary[key] is not None else "-"

    observed = summary["observed_starts_count"]
    no_damage_line = (
        f"  整局无伤达标 {summary['no_damage_hp_drained_count']}/{observed} "
        f"（{value('no_damage_hp_drained_rate', '.1%')}，分母为有开局证据的完整局） | "
        f"局内证据不足 {summary['no_damage_evidence_insufficient_count']} 局 | "
        f"未纳入 {summary['count'] - observed} 局"
    )
    if not summary["count"]:
        print(f"暂无跑局记录（{root / 'runs.csv'}）")
        print(no_damage_line)
        if show_pickups:
            _print_pickup_report(summary)
        if show_lamps:
            _print_lamp_report(summary)
        return 0

    scope = "最近" if last_n else "最早" if first_n else "全部"
    print(f"=== 跑局汇总（{scope} {summary['count']} 局）===")
    print(
        f"  完整局 {summary['complete_count']}/{summary['count']} "
        f"（{summary['observed_starts_count']} 局有开局证据） | "
        f"短局 {summary['short_count']} | 疑似中途接管 {summary['takeover_count']} | "
        f"结算待复核 {summary['score_review_count']}"
    )
    print(
        f"  可信成绩 {summary['scores_count']} 局 | "
        f"距离均值 {value('avg_distance_m', '.1f')} m、最高 {value('max_distance_m')} m | "
        f"金币点均值 {value('avg_coin_point', '.0f')} | "
        f"总分均值 {value('avg_total_score', '.0f')}、中位数 {value('median_total_score', '.1f')}、"
        f"最高 {value('max_total_score')}"
    )
    print(
        f"  金银币推算 {summary['coin_breakdown_count']} 局 | "
        f"金币均值 {value('avg_gold_coins', '.1f')} 枚 | "
        f"银币均值 {value('avg_silver_coins', '.1f')} 枚"
    )
    print(
        f"  自然耗血 {summary['hp_drained_count']}/{summary['death_count']} "
        f"（{value('hp_drained_rate', '.1%')}） | "
        f"坠崖 {summary['cliff_count']}/{summary['death_count']}（{value('cliff_rate', '.1%')}） | "
        f"零受击 {summary['zero_hit_count']}/{summary['event_runs']}（{value('zero_hit_rate', '.1%')}）"
    )
    print(no_damage_line)
    print(f"  完整局死因分布 {summary['death_causes']}")
    if summary["event_runs"] or summary["grapple_whiff_runs"] or summary["rush_runs"]:
        print(
            f"  受击 {summary['total_damage_hits']} 次（{summary['event_runs']} 局） | "
            f"空钩 {summary['total_grapple_whiffs']} 次（{summary['grapple_whiff_runs']} 局） | "
            f"进 RUSH {summary['total_rush_entries']} 次（{summary['rush_runs']} 局）"
        )
    if show_timing:
        for record in summary["records"]:
            run_id = record["run_dir"] or record["timestamp"]
            timing = record["frame_timing"]
            if timing is None:
                print(f"  帧耗时 {run_id} | 无有效样本")
                continue
            source = "终局片段" if timing["source"] == "terminal_trace" else "运行期观测"
            fps = timing["effective_fps"]
            fps_s = f"{fps:.1f}" if fps is not None else "-"
            slow = timing["slow_frame_count"]
            threshold = timing["slow_frame_threshold_ms"]
            slow_s = f"{slow} 帧（间隔 > {threshold:.1f} ms）" if slow is not None else "-"
            print(f"  帧耗时 {run_id}（{source}）| 有效 FPS {fps_s} | 慢帧 {slow_s}")
            metrics = []
            for label, key in (
                ("帧间隔", "frame_interval_ms"), ("抓图", "grab_ms"),
                ("识别", "infer_ms"), ("决策至输入", "decision_to_input_ms"),
            ):
                metric = timing[key]
                if metric is None:
                    metrics.append(f"{label} -")
                    continue
                count = metric["count"]
                sample_count = metric["sample_count"]
                samples = f"{count} 样本" if count == sample_count else f"抽样 {sample_count}/{count}"
                metrics.append(f"{label} {metric['p50_ms']:.1f}/{metric['p95_ms']:.1f} ms（{samples}）")
            print(f"    P50/P95 | {' | '.join(metrics)}")
    if show_pickups:
        _print_pickup_report(summary)
    if show_lamps:
        _print_lamp_report(summary)
    if show_review:
        for record in summary["records"]:
            selected = record["selected"]
            reasons = selected["review_reasons"] + record["completion"]["review_reasons"]
            if reasons:
                run_id = record["run_dir"] or record["timestamp"]
                original = record["csv_values"]
                print(
                    f"  复核 {run_id} | CSV {tuple(original.values())} | "
                    f"候选 {(selected['distance_m'], selected['coin_point'], selected['total_score'])} | "
                    f"{', '.join(reasons)}"
                )
    return 0


def cmd_fault_eval(
    cfg: AppConfig,
    run_dirs: list[str],
    last_n: int | None = None,
    seed: int = 42,
    no_jitter: bool = False,
    through: str | None = None,
    *,
    verbose: bool = False,
) -> int:
    """Replay recorded fault events, death tails, and RUSH clips as a regression suite."""
    if last_n is not None and last_n <= 0:
        print("[错误] --last 必须大于 0。", file=sys.stderr)
        return 2
    if through is not None:
        try:
            date_format = "%Y%m%d-%H%M%S"
            valid_through = datetime.strptime(through, date_format).strftime(date_format) == through
        except ValueError:
            valid_through = False
        if not valid_through:
            print("[错误] --through 格式必须为 YYYYMMDD-HHMMSS。", file=sys.stderr)
            return 2
        if run_dirs:
            print("[错误] --through 用于按日期筛选默认目录，请省略位置参数。", file=sys.stderr)
            return 2

    bot_cfg = replace(cfg.bot, enable_human_jitter=False) if no_jitter else cfg.bot
    runs_root = Path(cfg.recording.dir) / "runs"
    if run_dirs:
        dirs = [Path(d) for d in run_dirs]
        missing = [d for d in dirs if not d.is_dir()]
        if missing:
            print(f"[错误] 找不到跑局目录: {missing[0]}", file=sys.stderr)
            return 2
    else:
        dirs = discover_run_dirs(runs_root, last_n=last_n, through=through)

    report = evaluate_fault_bank(dirs, bot_cfg, cfg.vision, seed=seed)
    selected = f" | 截至={through}" if through is not None else ""
    print(f"=== 历史实机黑匣子错题集回归 (扫描跑局={report.runs_scanned}{selected}) ===")
    skipped = len(report.skipped_cases)
    print(
        f"  有效样本={report.total_cases - skipped}/{report.total_cases} | 跳过样本={skipped} | "
        f"有效帧={report.total_valid_frames} | 缺失或损坏帧={report.total_skipped_frames}"
    )
    print(
        f"  自检假吊灯出爪={report.total_self_chandelier_grapples} | "
        f"光效假悬崖={report.total_false_interior_cliffs} | "
        f"悬崖漏跳={report.total_missed_cliff_jumps} | "
        f"空中误起跳={report.total_midair_jump_taps} | "
        f"RUSH原地跑={report.total_rush_stuck}"
    )
    print(
        f"  待结算与结算帧={report.total_terminal_frames} | "
        f"结算有输入帧={report.total_terminal_input_frames} "
        f"(原轨迹={report.total_legacy_terminal_input_frames})"
    )
    print(
        f"  历史空钩事件={len(report.whiff_comparisons)}（录制标记） | "
        f"仅有跑局空钩计数={report.whiffs_without_event} | "
        f"有拉升证据的疑似误报={sum(item.pull is not None for item in report.whiff_comparisons)}"
    )
    counts = Counter(item.status for item in report.whiff_comparisons)
    print(
        f"  重算出爪同帧={counts['same_frame']} | 提前={counts['earlier']} | "
        f"延后={counts['later']} | 窗口内未复现={counts['not_replayed']} | 证据不足={counts['insufficient']}"
    )
    if report.whiff_comparisons:
        comparisons = sorted(report.whiff_comparisons, key=lambda item: item.event_id)
        print("  [空钩出爪时机对照] 回放比较决策时机。空钩事件保留录制标记，长崖通行需另行核对。")
        for comparison in comparisons if verbose else comparisons[-8:]:
            timing = {
                "same_frame": "同帧复现出爪",
                "not_replayed": "窗口内未复现出爪",
                "insufficient": "证据不足",
            }.get(comparison.status)
            if comparison.status in ("earlier", "later"):
                direction = "提前" if comparison.status == "earlier" else "延后"
                frames = abs(comparison.replay_idx - comparison.recorded_idx)
                timing = f"{direction} {frames} 帧（{abs(comparison.delta_ms):.1f} ms）"
            source = {"event": "事件片段", "tail": "终局尾段"}.get(comparison.source)
            positions = f" | {source}原帧={comparison.recorded_idx}" if source else ""
            if comparison.replay_idx is not None:
                positions += f" | 重算帧={comparison.replay_idx}"
            pull = comparison.pull
            pull_note = (
                f" | 疑似误报：同次持爪接近吊灯后，事件帧 {pull.event_idx}–{pull.rise_idx} 拉升 {pull.lift_px:.0f} px"
                if pull is not None else ""
            )
            print(f"    - {comparison.event_id}{positions} | {timing}{pull_note}")
        if not verbose and len(comparisons) > 8:
            print(f"    另有 {len(comparisons) - 8} 条。使用全局 --verbose 展开。")
    damage_counts = Counter(item.status for item in report.damage_comparisons)
    print(
        f"  历史受击片段={len(report.damage_comparisons)} | RUSH 回填疑似误报={damage_counts['rush_fill']} | "
        f"血条持续下降={damage_counts['sustained_drop']} | 证据不足={damage_counts['insufficient']}"
    )
    damage_labels = {"rush_fill": "RUSH 回填疑似误报", "sustained_drop": "血条持续下降，支持受击", "insufficient": "证据不足"}
    damage_items = report.damage_comparisons
    for item in damage_items if verbose else damage_items[-8:]:
        hp = f" | 帧={item.idx} 原血条={item.hp_before:.4f} → {item.hp_after:.4f}" if item.idx is not None else ""
        if item.replay_hp is not None:
            hp += f" 重读={item.replay_hp:.4f}"
        if item.rush_ms is not None:
            hp += f" | 回填谷值={item.trough:.4f} | {item.rush_ms:.1f} ms 后识别到 RUSH"
        print(f"    - {item.event_id} | {damage_labels[item.status]}{hp}")
    if not verbose and len(damage_items) > 8:
        print(f"    另有 {len(damage_items) - 8} 条受击片段。使用全局 --verbose 展开。")

    releases = report.release_comparisons
    held = sum(item.replay_space_down for item in releases)
    print(f"  原松手帧高度相差 ≥100 px={len(releases)}（去重） | 同帧重算仍按住空格={held}")
    if releases:
        print("  [松手帧对照] 固定画面仅提供观测与按键对照，策略成败需另行验证。")
        for item in releases if verbose else releases[-8:]:
            key = "按住" if item.replay_space_down else "已抬起"
            print(
                f"    - {item.clip_id} | 帧={item.idx} eff_y 原轨迹={item.recorded_y:.1f} → 重算={item.replay_y:.1f} px"
                f" | 原轨迹松手 → 重算{key}（{item.replay_reason}）"
            )
        if not verbose and len(releases) > 8:
            print(f"    另有 {len(releases) - 8} 条松手对照。使用全局 --verbose 展开。")
    skipped_data = [c for c in report.cases if not c.valid_frames or c.skipped_frames]
    if skipped_data:
        print("  [缺失或损坏样本数据]")
        for c in skipped_data:
            print(f"    - {c.case_id} ({c.valid_frames}/{c.frames}f): {c.note}")
    if not report.total_valid_frames:
        print(f"  样本集为空或全部不可用，回归未执行。默认扫描目录：{runs_root}")
        return 2
    if report.failed_cases:
        print("  [回归失败样本]")
        for c in report.failed_cases:
            print(f"    - {c.case_id} ({c.kind}, {c.valid_frames}/{c.frames}f): {c.note}")
        return 1
    print("  已评估样本的现有回归判据全部通过。")
    return 0


def cmd_lamp_eval(
    cfg: AppConfig, recordings_dir: Path | None, through: str | None,
    last_n: int | None, json_output: bool, export: Path | None,
) -> int:
    from coinrush.bot.lamp_eval import evaluate_lamps, export_library

    root = recordings_dir or Path(cfg.recording.dir)
    try:
        report, samples = evaluate_lamps(root, cfg.vision, cfg.bot, through=through, last_n=last_n)
        if not any(report["sources"].get(source) for source in ("digital", "tail")):
            print(f"[错误] 未找到可用的吊灯录制数据。目录为 {root}", file=sys.stderr)
            return 2
        if export is not None:
            export_library(export, root, samples)
    except (OSError, ValueError) as exc:
        print(f"[错误] 吊灯回测或导出失败。{exc}", file=sys.stderr)
        return 2
    if json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    print(f"共扫描 {len(report['runs'])} 局，建库 {report['training_samples']} 条"
          f"（{report['training_runs']} 个独立局）")
    for kind, name in (("cliff", "跨崖"), ("laser", "激光")):
        scene = report[kind]
        print(f"  {name} {scene['encounters']} 段，核定多灯 {scene['observed_multi']}，"
              f"单灯 {scene['observed_single']}，未知 {scene['observed_unknown']}")
        if kind == "cliff":
            print(f"  提前提示多灯 {scene['predicted_multi']}，"
                  f"后续检出 {scene['confirmed_multi']}，误报 {scene['false_multi']}，"
                  f"未核定 {scene['unverified_multi']}，漏报 {scene['missed_multi']}")
            if scene["timed_predictions"]:
                print(f"  提前量中位数 {scene['lead_median_ms']:.1f} ms，"
                      f"绝对误差中位数 {scene['error_median_ms']:.1f} ms，"
                      f"最大 {scene['error_max_ms']:.1f} ms")
    _print_release_flight(report["release_flight"], label="跨崖松爪高度", indent="  ")
    if export is not None:
        print(f"已导出吊灯库到 {export}")
    return 0


def cmd_cliff_rebuild(
    cfg: AppConfig, run_dirs: list[Path], recordings_dir: Path | None, through: str | None, json_output: bool,
) -> int:
    from coinrush.sim.cliff_rebuild import rebuild_cliffs, select_runs, summarize

    try:
        dirs = select_runs(recordings_dir or Path(cfg.recording.dir), run_dirs, through)
        report = rebuild_cliffs(dirs, cfg.vision, cfg.bot)
    except (OSError, ValueError) as exc:
        print(f"[错误] 跨崖重建失败。{exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) if json_output else summarize(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coinrush",
        description="NIKKE MADE IN RUSH 自动化与数据采集工具",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="配置文件路径（默认依次查找当前目录与仓库根目录下的 config.toml）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="输出详细调试日志",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("gui", help="打开中文跑局控制台和历史记录")
    sub.add_parser("probe", help="检测 DPI、候选游戏窗口、权限并保存一张测试截图")
    sub.add_parser("input-test", help="倒计时 3 秒后向游戏窗口发送测试用 SPACE 轻点与长按")
    sub.add_parser("record", help="使用 F8 开始/停止录制游戏画面与输入事件，F9 退出")

    replay_p = sub.add_parser("replay", help="回放已录制的会话并叠加显示按键/鼠标状态")
    replay_p.add_argument("session_dir", help="录制会话目录路径，例如 recordings\\20261212-163000")
    replay_p.add_argument("--speed", type=float, default=1.0, help="初始播放倍速（默认 1.0）")
    replay_p.add_argument("--vision", action="store_true", help="开启实时视觉识别叠加层（回放中可按 V 切换）")

    eval_p = sub.add_parser("vision-eval", help="离线批量评估视觉识别效果与耗时")
    eval_p.add_argument("session_dirs", nargs="+", help="一个或多个录制会话目录")
    eval_p.add_argument("--dump-dir", type=str, default=None, help="可选：导出带识别框的抽样 PNG 目录")
    eval_p.add_argument("--sample-every", type=int, default=40, help="抽样导出间隔帧数（默认 40）")

    beval_p = sub.add_parser("bot-eval", help="离线影子评估决策状态机与速度估算")
    beval_p.add_argument("session_dirs", nargs="+", help="一个或多个录制会话目录")
    beval_p.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    beval_p.add_argument("--no-jitter", action="store_true", help="关闭拟人随机抖动")

    run_p = sub.add_parser("run", help="启动实机自动跑图（F8 开始/暂停，F9 急停退出）")
    run_p.add_argument("--debug-window", action="store_true", help="显示实时识别与决策调试窗口（会略微降低帧率）")
    run_p.add_argument("--no-jitter", action="store_true", help="关闭拟人随机抖动")
    run_p.add_argument("--no-save-runs", action="store_true", help="关闭结算自动 OCR 汇总与复盘包保存")
    run_p.add_argument("--auto-start", action="store_true", help="识别前台结算页后直接开局，默认一局，无需按 F8")
    run_p.add_argument("--auto-restart", action="store_true", help="结算页自动点击“重新开始”连跑多局")
    run_p.add_argument("--max-runs", type=int, default=None, help="--auto-start 仅接受 1 或 2，--auto-restart 接受 0（不限）或正整数")
    run_p.add_argument("--guarded-single-run", type=int, metavar="秒", help="启用严格单局保护，等待就绪 15～300 秒")
    run_p.add_argument("--guarded-build-sha256", metavar="SHA256", help="已核验入口、源码与布局库的内容摘要")
    run_p.add_argument("--guarded-config-sha256", metavar="SHA256", help="已核验的生效配置摘要")

    rep_p = sub.add_parser("run-report", help="离线汇总完整局、可信成绩与结算复核")
    report_window = rep_p.add_mutually_exclusive_group()
    report_window.add_argument("--last", type=int, help="仅统计最近 N 局")
    report_window.add_argument("--first", type=int, help="仅统计最早 N 局，复现历史批次")
    rep_p.add_argument("--recordings-dir", type=Path, help="读取指定录制目录，默认使用配置")
    rep_p.add_argument("--recheck-ocr", action="store_true", help="只读重识别已有结算图")
    rep_p.add_argument("--timing", action="store_true", help="显示逐局帧耗时 P50/P95、有效 FPS 与慢帧")
    rep_p.add_argument("--pickups", action="store_true", help="显示巧克力、蓝图与逐轮 RUSH 收益证据")
    rep_p.add_argument("--lamps", action="store_true", help="显示吊灯证据、接灯路线建议与实际执行，以及 RUSH 起跳记录")
    detail_format = rep_p.add_mutually_exclusive_group()
    detail_format.add_argument("--review", action="store_true", help="显示待复核局及原因")
    detail_format.add_argument("--json", action="store_true", help="输出含原值、候选和来源的逐局 JSON")

    lamp_p = sub.add_parser("lamp-eval", help="按局顺序回测跨崖吊灯提示、后灯可见时间与松爪高度")
    lamp_p.add_argument("--recordings-dir", type=Path, help="录制目录，默认使用配置")
    lamp_p.add_argument("--through", help="纳入截至指定本地时间的跑局（YYYYMMDD-HHMMSS）")
    lamp_p.add_argument("--last", type=int, help="仅使用所选范围内最近 N 局")
    lamp_p.add_argument("--json", action="store_true", help="输出含逐段观察和拒判原因的 JSON")
    lamp_p.add_argument("--export", type=Path, help="导出版本化吊灯库到新的 JSON 文件")

    rebuild_p = sub.add_parser("cliff-rebuild", help="只读重建历史跨崖数值场景")
    rebuild_p.add_argument("run_dirs", nargs="*", type=Path, help="可指定一个或多个跑局目录")
    rebuild_p.add_argument("--recordings-dir", type=Path, help="录制根目录，默认使用配置")
    rebuild_p.add_argument("--through", help="纳入截至指定本地时刻的跑局（YYYYMMDD-HHMMSS，含该时刻）")
    rebuild_p.add_argument("--json", action="store_true", help="仅向标准输出写入 JSON")

    fe_p = sub.add_parser("fault-eval", help="离线回放历史实机黑匣子错题集，校验核心故障是否回归")
    fe_p.add_argument("run_dirs", nargs="*", help="可选：指定一个或多个跑局目录（默认扫描 recordings/runs）")
    fe_p.add_argument("--last", type=int, default=None, help="默认扫描全部，指定时仅评估最近 N 局")
    fe_p.add_argument("--through", help="纳入截至指定时刻的跑局（YYYYMMDD-HHMMSS，含该时刻）")
    fe_p.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    fe_p.add_argument("--no-jitter", action="store_true", help="关闭拟人随机抖动")

    se_p = sub.add_parser("sim-eval", help="在 2D 闭环物理模拟器中批量评估当前策略")
    se_p.add_argument("--episodes", type=int, default=30, help="仿真局数（默认 30）")
    se_p.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    se_p.add_argument("--fps", type=float, default=40.0, help="仿真帧率（默认 40）")
    se_p.add_argument("--noisy", action="store_true", help="开启翻滚/遮挡/帧率抖动噪声模型")
    se_p.add_argument("--no-jitter", action="store_true", help="关闭策略拟人抖动")
    se_p.add_argument("--scoring", action="store_true", help="加入道具和 Coin Rush，输出离线收益估算")

    from coinrush.sim import cliff_search, lamp_hook_study, lamp_routes

    lr_p = sub.add_parser("lamp-routes", help="在合成崖段上配对比较吊灯接力策略")
    lr_p.add_argument(
        "--case", choices=[case.name for case in lamp_hook_study.HOOK_CASES],
        help="仅运行指定场景，fast-*、unknown-*、ground-laser-* 和 long-3 用于 --hook-study",
    )
    lr_p.add_argument("--seed", type=int, action="append", help="自选随机种子，可重复指定")
    lr_p.add_argument(
        "--launch", "--la", "--l", type=int, choices=(*lamp_routes.LAUNCH_SPEEDS, lamp_routes.HEIGHT_STUDY_EXTRA_LAUNCH),
        help="仅运行指定的固定上抛速度，905 用于 --height-study、--planner-study 或 --hook-study",
    )
    lr_modes = lr_p.add_mutually_exclusive_group()
    lr_modes.add_argument("--height-study", action="store_true", help="比较固定上抛和高度相关上抛下的双次松手")
    lr_modes.add_argument("--planner-study", action="store_true", help="离线配对验证真实吊灯策略和三灯五灯同前缀")
    lr_modes.add_argument("--hook-study", action="store_true", help="配对验证实际出钩命中、接灯顺序与无伤落地")
    lr_p.add_argument(
        "--lamp-library", type=Path, help="为 --planner-study 或 --hook-study 加载指定的历史样本库",
    )
    lr_p.add_argument("--json", action="store_true", help="输出各配对的参数和结果")

    cs_p = sub.add_parser("cliff-search", help="离线搜索跨崖起跳、出钩和松手时机")
    cs_p.add_argument("--cases-json", type=Path, help="加载 cliff-rebuild 输出的场景")
    cs_p.add_argument("--case", action="append", help="按名称筛选场景，可重复指定")
    cs_p.add_argument("--lamp-count", type=int, choices=range(2, 9), action="append", help="按灯数筛选，可重复指定")
    cs_p.add_argument("--train-seed", type=int, action="append", help="训练种子，可重复指定")
    cs_p.add_argument("--val-seed", type=int, action="append", help="留出验证种子，可重复指定")
    cs_p.add_argument(
        "--launch", type=int, choices=cliff_search.LAUNCH_SPEEDS, help="统一替换仿真假定的自动脱爪上抛速度（px/s）",
    )
    cs_p.add_argument("--lamp-library", type=Path, help="为动态策略对照加载指定的历史样本库")
    cs_p.add_argument("--json", action="store_true", help="输出逐场配对、接灯和前缀核验结果")

    rr_p = sub.add_parser("rush-routes", help="在固定合成 RUSH 段配对比较三种策略模式")
    rr_p.add_argument("--seed", type=int, action="append", help="自选随机种子，可重复指定")
    rr_p.add_argument("--json", action="store_true", help="输出可复现的配对结果和操作摘要")

    st_p = sub.add_parser("sim-tune", help="在闭环模拟器中离线搜索并验证 [bot] 参数")
    st_p.add_argument("--trials", type=int, default=24, help="候选参数采样数量（默认 24）")
    st_p.add_argument("--train-episodes", type=int, default=12, help="训练局数（默认 12）")
    st_p.add_argument("--val-episodes", type=int, default=20, help="留出验证局数（默认 20）")
    st_p.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    st_p.add_argument("--fps", type=float, default=40.0, help="仿真帧率（默认 40）")
    st_p.add_argument("--noisy", action="store_true", help="开启噪声模型")
    st_p.add_argument("--no-jitter", action="store_true", help="关闭策略拟人抖动")
    return parser


def main(argv: Sequence[str] | None = None, dpi_status: str | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if dpi_status is not None:
        logging.getLogger(__name__).debug("DPI init status: %s", dpi_status)

    if args.command == "cliff-search":
        from coinrush.sim.cliff_search import show

        try:
            return show(
                args.cases_json, args.case, args.lamp_count, args.train_seed, args.val_seed, args.lamp_library, args.json,
                launch_px_s=args.launch,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    if args.command == "rush-routes":
        from coinrush.sim.rush_routes import RushPlannerUnavailableError, show_rush_routes

        try:
            return show_rush_routes(args.seed, args.json)
        except RushPlannerUnavailableError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 2

    if args.command == "lamp-routes":
        from coinrush.sim.lamp_hook_study import show_hook_study
        from coinrush.sim.lamp_routes import (
            CASES, HEIGHT_STUDY_EXTRA_LAUNCH, LONG_CASE, show_comparison, show_planner_study,
        )

        legacy_cases = {case.name for case in (*CASES, LONG_CASE)}
        if not args.hook_study and args.case is not None and args.case not in legacy_cases:
            parser.error(f"lamp-routes 的 --case {args.case} 仅用于 --hook-study")
        if args.planner_study or args.hook_study:
            library = None
            if args.lamp_library is not None:
                from coinrush.bot.lamp_layout import load_library

                try:
                    library = load_library(args.lamp_library)
                except (OSError, ValueError) as exc:
                    parser.error(f"无法加载 --lamp-library {args.lamp_library}（{exc}）")
                if library is None:
                    parser.error(f"--lamp-library 指定的文件不存在（{args.lamp_library}）")
            if args.hook_study:
                return show_hook_study(args.case, args.seed, args.launch, args.json, library=library)
            return show_planner_study(args.case, args.seed, args.launch, args.json, library=library)
        if args.lamp_library is not None:
            parser.error("lamp-routes 的 --lamp-library 仅用于 --planner-study 或 --hook-study")
        if not args.height_study and (args.case == LONG_CASE.name or args.launch == HEIGHT_STUDY_EXTRA_LAUNCH):
            parser.error("lamp-routes 的 --case long-5 和 --launch 905 仅用于 --height-study、--planner-study 或 --hook-study")
        return show_comparison(args.case, args.seed, args.launch, args.json, height_study=args.height_study)

    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, tomllib.TOMLDecodeError, ValueError) as exc:
        print(f"[错误] 配置文件加载或校验失败: {exc}", file=sys.stderr)
        return 2
    if args.command == "gui":
        from coinrush.gui import run_gui

        return run_gui(cfg)
    if args.command == "probe":
        return cmd_probe(cfg)
    if args.command == "input-test":
        return cmd_input_test(cfg)
    if args.command == "record":
        return cmd_record(cfg)
    if args.command == "replay":
        return cmd_replay(cfg, args.session_dir, args.speed, args.vision)
    if args.command == "vision-eval":
        return cmd_vision_eval(cfg, args.session_dirs, args.dump_dir, args.sample_every)
    if args.command == "bot-eval":
        return cmd_bot_eval(cfg, args.session_dirs, args.seed, args.no_jitter)
    if args.command == "run":
        return cmd_run(
            cfg,
            args.debug_window,
            args.no_jitter,
            args.no_save_runs,
            args.auto_restart,
            args.max_runs,
            auto_start=args.auto_start,
            guarded_single_run=args.guarded_single_run,
            guarded_build_sha256=args.guarded_build_sha256,
            guarded_config_sha256=args.guarded_config_sha256,
            guarded_config_path=args.config,
        )
    if args.command == "run-report":
        return cmd_run_report(
            cfg, args.last, first_n=args.first, recordings_dir=args.recordings_dir,
            recheck_ocr=args.recheck_ocr, json_output=args.json, show_review=args.review,
            show_timing=args.timing, show_pickups=args.pickups, show_lamps=args.lamps,
        )
    if args.command == "lamp-eval":
        return cmd_lamp_eval(cfg, args.recordings_dir, args.through, args.last, args.json, args.export)
    if args.command == "cliff-rebuild":
        return cmd_cliff_rebuild(cfg, args.run_dirs, args.recordings_dir, args.through, args.json)
    if args.command == "fault-eval":
        return cmd_fault_eval(
            cfg, args.run_dirs, args.last, args.seed, args.no_jitter, args.through, verbose=args.verbose,
        )
    if args.command == "sim-eval":
        return cmd_sim_eval(cfg, args.episodes, args.seed, args.fps, args.noisy, args.no_jitter, args.scoring)
    if args.command == "sim-tune":
        return cmd_sim_tune(
            cfg,
            args.trials,
            args.train_episodes,
            args.val_episodes,
            args.seed,
            args.fps,
            args.noisy,
            args.no_jitter,
        )

    parser.print_help(sys.stderr)
    return 2
