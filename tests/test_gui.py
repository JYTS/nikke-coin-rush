from concurrent.futures import CancelledError, Future
import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import runpy
import subprocess
import sys
from threading import Event
import time
import tkinter as tk
from types import SimpleNamespace

import pytest

from coinrush import cli, gui_session
from coinrush.bot.flight_log import summarize_runs
from coinrush.config import AppConfig
from coinrush.gui import Console, format_time, run_status
from coinrush.gui_session import GuiServices, RunRequest, WindowStatus
from tests.test_bot_runner import _win


def test_gui_entry_via_cli(monkeypatch):
    import coinrush.gui as gui

    calls = []
    monkeypatch.setattr(gui, "run_gui", lambda cfg: calls.append(cfg) or 0)
    assert cli.main(["gui"]) == 0
    assert len(calls) == 1


@pytest.mark.parametrize("windows,elevated,can_run", [(False, False, False), (True, True, False), (True, None, False), (True, False, True)])
def test_gui_auto_preflight(monkeypatch, windows, elevated, can_run):
    cfg = AppConfig()
    window = _win()

    class FakeBackend:
        def enum_windows(self):
            return [window] if windows else []

        def foreground_hwnd(self):
            return window.hwnd

        def process_elevated(self, _pid):
            return elevated

    class FakeBatch:
        def __init__(self, rounds, _now):
            assert rounds == 2

        def stop_reason(self, _now):
            return None

    inputs = []
    monkeypatch.setattr("coinrush.window.is_user_admin", lambda: False)
    monkeypatch.setattr(gui_session, "Win32WindowBackend", FakeBackend)
    monkeypatch.setattr(gui_session, "AutoStartBatch", FakeBatch)
    monkeypatch.setattr(gui_session, "run_live", lambda *args, **kwargs: inputs.append((args, kwargs)) or 0)
    services = GuiServices(cfg)
    request = RunRequest(True, 2, False, window)
    controls = services.create_controls(request)
    if can_run:
        services.run(request, controls, lambda _message: None)
        args, kwargs = inputs[0]
        assert args[1].max_runs == 2 and not args[1].save_run_logs
        assert args[3:5] == (window, controls)
        assert kwargs["auto_start"] and kwargs["manual_limit"] is None
    else:
        with pytest.raises(RuntimeError):
            services.run(request, controls, lambda _message: None)
        assert not inputs


def test_cutoff_blocks_auto_only(monkeypatch):
    cfg = AppConfig()
    services = GuiServices(cfg)
    window = _win()
    calls = []
    monkeypatch.setattr(gui_session, "Win32WindowBackend", object)
    monkeypatch.setattr(services, "_inspect", lambda _backend: WindowStatus(window, False, True))
    monkeypatch.setattr(gui_session.AutoStartBatch, "stop_reason", lambda *_: "已到北京时间 04:00")
    monkeypatch.setattr(gui_session, "run_live", lambda *args, **kwargs: calls.append((args, kwargs)) or 0)
    automatic = RunRequest(True, 1, True)
    manual = RunRequest(False, 2, True)
    with pytest.raises(RuntimeError, match="04:00"):
        services.run(automatic, services.create_controls(automatic), lambda _message: None)
    services.run(manual, services.create_controls(manual), lambda _message: None)
    args, kwargs = calls[0]
    assert not args[1].auto_restart and args[1].save_run_logs
    assert not args[4].is_active
    assert kwargs["manual_limit"] == 2


def test_settlement_queues_plain_refresh_and_discards_stale_recheck():
    history_job = Future()
    run_job = Future()
    run_job.set_result(None)
    requests = []
    displayed = []
    notes = []

    def submit(_history, *, recheck_ocr, cancelled):
        requests.append(recheck_ocr)
        fresh = Future()
        fresh.set_result({"records": ["old run", "new settlement"]})
        return fresh

    ui = Console.__new__(Console)
    ui.run_job = run_job
    ui.history_job = history_job
    ui.history_refresh_pending = False
    ui.rechecking = True
    ui.session_result = ""
    ui.closing = False
    ui.probe_job = None
    ui.next_probe = float("inf")
    ui.root = SimpleNamespace(after=lambda *_args: None)
    ui.services = SimpleNamespace(history=object())
    ui.io = SimpleNamespace(submit=submit)
    ui.cancel_reads = Event()
    ui._read_messages = ui._render_controls = lambda: None
    ui.session_note = SimpleNamespace(configure=lambda **_kwargs: None)
    ui.history_note = SimpleNamespace(configure=lambda **kwargs: notes.append(kwargs["text"]))
    ui.refresh_button = ui.recheck_button = SimpleNamespace(state=lambda _state: None)
    ui._show_history = lambda result: displayed.append((ui.rechecking, result["records"]))

    ui._tick()
    assert ui.history_refresh_pending
    assert not requests
    assert "已存局报" in notes[-1]
    history_job.set_result({"records": ["old OCR snapshot"]})
    ui._tick()
    assert requests == [False]
    assert not displayed
    ui._tick()
    assert displayed == [(False, ["old run", "new settlement"])]
    assert ui.history_job is None


def test_double_click_launcher_reports_cli_failure(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "launch_gui.pyw"
    messages = []

    def failed_config(args):
        assert args == ["gui"]
        print("配置文件无法读取", file=sys.stderr)
        return 2

    monkeypatch.setitem(sys.modules, "run", SimpleNamespace(main=failed_config))
    monkeypatch.setattr("ctypes.windll", SimpleNamespace(
        user32=SimpleNamespace(MessageBoxW=lambda _hwnd, message, _title, _kind: messages.append(message)),
    ))
    assert runpy.run_path(str(path))["launch"]() == 2
    assert len(messages) == 1 and "配置文件无法读取" in messages[0]


def test_iso_timestamp_is_formatted_in_local_time():
    raw = "2026-12-14T00:52:18.290543+00:00"
    expected = datetime.fromisoformat(raw).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    assert format_time(raw) == expected
    assert format_time("20261214-015218") == "2026-12-14 01:52:18"


def _history_fixture(tmp_path: Path) -> dict:
    fields = ("timestamp", "run_dir", "distance_m", "coin_point", "total_score", "death_cause")
    with (tmp_path / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
        log = csv.DictWriter(stream, fieldnames=fields)
        log.writeheader()
        for index, (dist, coins, score) in enumerate(((500, 300, 51500), (520, 310, 99999999))):
            directory = f"runs/run-fixture-{index}"
            (tmp_path / directory).mkdir(parents=True)
            (tmp_path / directory / "meta.json").write_text(
                json.dumps({
                    "settlement": {"raw_lines": [f"DIST {dist}", f"COIN {coins}", f"SCORE {score}"]},
                    "run_stats": {"duration_s": 40, "frames": 100, "start_observed": True,
                                  "frame_timing": {"effective_fps": 31.5}, "damage_hits": 2},
                }),
                encoding="utf-8",
            )
            log.writerow(dict(zip(fields, (f"20261214-01150{index}", directory, dist, coins, score, "hp_drained"))))
    return summarize_runs(tmp_path)


def test_history_excludes_bad_score_and_can_cancel(tmp_path):
    path = tmp_path / "中文局报"
    path.mkdir()
    history = _history_fixture(path)
    assert history["max_total_score"] == 51500
    assert list(map(run_status, history["records"])) == ["已确认", "待复核"]
    with pytest.raises(CancelledError):
        summarize_runs(path, recheck_ocr=True, cancelled=lambda: True)


def _until(root, predicate):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail("GUI event loop did not reach the expected state")


def _destroyed(root):
    try:
        root.winfo_exists()
    except tk.TclError:
        return True
    return False


class TkUnavailable(RuntimeError):
    pass


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5])
def test_hidden_console_uses_fake_workers_and_waits_for_stop(tmp_path, scale):
    # Give each scale its own Tcl interpreter process, as on a normal GUI launch.
    script = """
import sys
from pathlib import Path
sys.path.insert(0, 'src')
from tests.test_gui import TkUnavailable, _exercise_hidden_console
try:
    _exercise_hidden_console(Path(sys.argv[1]), float(sys.argv[2]))
except TkUnavailable as exc:
    print(exc, file=sys.stderr)
    sys.exit(77)
"""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script, str(tmp_path), str(scale)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=25,
    )
    if result.returncode == 77:
        pytest.skip(f"Tk is unavailable: {result.stderr}")
    assert result.returncode == 0, result.stdout + result.stderr


def _exercise_hidden_console(tmp_path, scale):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise TkUnavailable(str(exc)) from exc
    root.withdraw()
    root.attributes("-alpha", 0)
    root.tk.call("tk", "scaling", scale * 96 / 72)
    history = _history_fixture(tmp_path)
    cfg = AppConfig()
    stopped = Event()
    ready = Event()
    ocr_started = Event()
    ocr_cancelled = Event()
    seen = []

    class FakeServices(GuiServices):
        def inspect(self):
            return WindowStatus(_win(), True, True, auto_error="已到北京时间 04:00")

        def history(self, *, recheck_ocr, cancelled):
            if recheck_ocr:
                ocr_started.set()
                while not cancelled():
                    time.sleep(0.01)
                ocr_cancelled.set()
                raise CancelledError()
            return history

        def run(self, request, controls, report):
            seen.append(request)
            ready.set()
            report("Fake 后台已启动")
            if controls.stop_event.wait(4):
                stopped.set()

    ui = Console(root, cfg, FakeServices(cfg))
    root.geometry(f"{ui.px(1100)}x{ui.px(640)}+12000+12000")
    root.deiconify()
    try:
        _until(root, lambda: ui.history_job is None and ui.window.target is not None)
        assert ui.overview_chart.winfo_rootx() > ui.start_button.winfo_rootx()
        root.geometry(f"{ui.px(660)}x{ui.px(430)}+12000+12000")
        _until(root, lambda: ui.overview_chart.winfo_rooty() > ui.start_button.winfo_rooty())
        assert ui.control_page.canvas.yview()[1] < 1.0
        assert ui.points == [51500]
        assert ui.point_times == ["12-14 01:15"]
        assert "1 / 2" in ui.chart_note.cget("text")
        assert ui.recent_tree.item("1", "values") == ("2026-12-14 01:15:00", "500 m", "51,500")
        ui.recent_tree.focus("1")
        ui._open_recent(SimpleNamespace(type=tk.EventType.KeyPress))
        assert ui.tabs.select() == str(ui.history_page)
        assert ui.tree.selection() == ("1",)
        ui.tree.selection_set("0")
        ui._show_details()
        assert ui.tree.item("0", "values")[-1] == "待复核"
        assert "31.5" in ui.details.cget("text")
        old = history["records"][0]
        earlier = [{**old, "run_dir": f"older-{i}"} for i in range(25)]
        ui._show_history({**history, "records": earlier + history["records"]})
        assert len(ui.tree.get_children()) == 27
        ui.tree.selection_set("26")
        rescored = {**earlier[0], "damage_hits": 8}
        ui._show_history({**history, "records": [rescored] + earlier[1:] + history["records"]})
        assert ui.tree.selection() == ("26",)
        assert "受击 8" in ui.details.cget("text")
        ui.mode.set("auto")
        ui._mode_changed()
        assert ui.start_button.instate(["disabled"])
        assert "04:00" in ui.window_note.cget("text")
        ui.mode.set("manual")
        ui._mode_changed()
        assert ui.start_button.instate(["!disabled"])
        ui.tabs.select(ui.history_page)
        ui.recheck_button.invoke()
        _until(root, ocr_started.is_set)
        ui.tabs.select(ui.control_page)
        ui.rounds.set("2")
        configured_hotkeys = cfg.hotkeys
        cfg.hotkeys = replace(cfg.hotkeys, toggle="invalid-key")
        ui.start_button.invoke()
        assert ui.run_job is None
        assert "无法启用热键" in ui.session_note.cget("text")
        cfg.hotkeys = configured_hotkeys
        ui.start_button.invoke()
        _until(root, ready.is_set)
        ui.start()
        assert len(seen) == 1 and seen[0].rounds == 2
        assert not ui.controls.is_active
        ui.toggle()
        assert ui.controls.is_active
        ui.toggle()
        assert not ui.controls.is_active and ui.controls.pause_count == 1
    finally:
        ui.close()
        _until(root, lambda: _destroyed(root))
    assert stopped.is_set() and ocr_cancelled.is_set()
