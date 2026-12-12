"""Command-line interface for coinrush."""

from __future__ import annotations

import argparse
import logging
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2

from coinrush.capture import Capture, is_near_uniform
from coinrush.config import AppConfig, load_config
from coinrush.dpi import get_thread_dpi_awareness_name
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController, SendInputKeyBackend
from coinrush.window import (
    Win32WindowBackend,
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
    sub.add_parser("probe", help="检测 DPI、候选游戏窗口、权限并保存一张测试截图")
    sub.add_parser("input-test", help="倒计时 3 秒后向游戏窗口发送测试用 SPACE 轻点与长按")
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

    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, tomllib.TOMLDecodeError, ValueError) as exc:
        print(f"[错误] 配置文件加载或校验失败: {exc}", file=sys.stderr)
        return 2
    if args.command == "probe":
        return cmd_probe(cfg)
    if args.command == "input-test":
        return cmd_input_test(cfg)

    parser.print_help(sys.stderr)
    return 2
