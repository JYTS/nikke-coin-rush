"""Windowed launcher invoked by launch-gui.cmd with the project's Python."""

from contextlib import redirect_stderr
from ctypes import windll
from io import StringIO


def launch() -> int:
    diagnostics = StringIO()
    try:
        with redirect_stderr(diagnostics):
            from run import main

            result = main(["gui"])
    except Exception as exc:
        message = f"无法启动跑局控制台。\n\n{exc}"
        result = 1
    else:
        message = "无法启动跑局控制台。"
    if result:
        detail = diagnostics.getvalue().strip()
        if detail:
            message += f"\n\n{detail[-1500:]}"
        windll.user32.MessageBoxW(None, message, "COIN RUSH", 0x10)
    return result


if __name__ == "__main__":
    raise SystemExit(launch())
