"""Tk console for live sessions and read-only run history."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from queue import Empty, SimpleQueue
from threading import Event
import time
import tkinter as tk
from tkinter import ttk

from coinrush.bot.auto_start import AUTO_START_ROUNDS
from coinrush.bot.config import LAMP_PLANNING_LABELS, RUSH_PLANNING_LABELS, lamp_planning_mode, rush_planning_mode
from coinrush.bot.flight_log import (
    cliff_planning_example_text,
    cliff_planning_text,
    is_ranked_run,
    lamp_planning_example_text,
    lamp_planning_text,
    rush_planning_text,
)
from coinrush.config import AppConfig
from coinrush.gui_session import MANUAL_ROUNDS, GuiServices, RunRequest, WindowStatus


BG = "#101620"
PANEL = "#18222f"
LINE = "#344152"
TEXT = "#eef2f6"
MUTED = "#b0bdcb"
GOLD = "#ffd268"
GREEN = "#8fe0b7"
WARN = "#ffad9d"
FONT = "Microsoft YaHei UI"
MONO = "Consolas"

CAUSES = {
    "fell_in_cliff": "坠崖",
    "fell_in_cliff_after_grapple": "抓钩后坠崖",
    "hp_drained": "生命耗尽",
    "hit_laser_hp_zero": "激光命中",
    "hit_table_hp_zero": "桌台碰撞",
    "hit_obstacle_hp_zero": "障碍碰撞",
}

SOURCES = {
    "recorded_ocr": "原始结算识别",
    "historical_ocr_text": "历史识别文本",
    "historical_values": "历史表格",
    "settlement_image": "本次结算图重识别",
}

REASONS = {
    "implausible_total_score": "分数与里程及金币点不符",
    "missing_distance_m": "里程未识别",
    "missing_coin_point": "金币点未识别",
    "missing_total_score": "总分未识别",
    "missing_timing": "计时数据缺失",
    "insufficient_frames": "有效帧不足",
    "short_run": "时长过短",
    "suspected_midrun_takeover": "疑似中途接管",
    "missing_start_evidence": "开局证据不足",
    "ambiguous_field_rows": "结算栏识别有歧义",
    "conflicting_distance_or_coin": "里程或金币点读数冲突",
    "conflicting_ocr_row": "结算读数冲突",
    "missing_ocr_evidence": "结算识别证据不足",
}


def run_status(record: dict) -> str:
    if not is_ranked_run(record):
        return "待复核"
    return "已确认" if record["completion"]["status"] == "observed" else "开局推定"


def format_time(timestamp: str | None) -> str:
    if not timestamp:
        return "—"
    try:
        value = datetime.fromisoformat(timestamp)
    except ValueError:
        pass
    else:
        if value.tzinfo is not None:
            value = value.astimezone()
        return value.strftime("%Y-%m-%d %H:%M:%S")
    for pattern in ("%Y%m%d-%H%M%S", "%Y%m%d-%H%M%S-%f"):
        try:
            return datetime.strptime(timestamp, pattern).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            pass
    return timestamp


def number(value, suffix: str = "") -> str:
    return "—" if value is None else f"{value:,}{suffix}"


class AutoScrollbar(ttk.Scrollbar):
    def set(self, first, last) -> None:
        if float(first) <= 0.0 and float(last) >= 1.0:
            self.grid_remove()
        else:
            self.grid()
        super().set(first, last)


class ScrollPage(ttk.Frame):
    def __init__(self, parent, padding: int) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, background=BG, highlightthickness=0)
        scroll = AutoScrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.body = ttk.Frame(self.canvas, padding=(padding, padding // 2, padding, padding))
        self._item = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.canvas.bind("<Configure>", self._fit_width)
        self.body.bind("<Configure>", self._fit_height)

    def _fit_width(self, event) -> None:
        self.canvas.itemconfigure(self._item, width=event.width)

    def _fit_height(self, _event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox(self._item))


class Console:
    def __init__(self, root: tk.Tk, cfg: AppConfig, services: GuiServices | None = None) -> None:
        self.root = root
        self.cfg = cfg
        self.services = services if services is not None else GuiServices(cfg)
        self.io = ThreadPoolExecutor(max_workers=2, thread_name_prefix="coinrush-gui-read")
        self.live = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coinrush-gui-run")
        self.messages: SimpleQueue[str] = SimpleQueue()
        self.probe_job = self.history_job = self.run_job = None
        self.controls = None
        self.cancel_reads = Event()
        self.rechecking = False
        self.history_refresh_pending = False
        self.request = None
        self.session_window = None
        self.closing = False
        self.next_probe = 0.0
        self.window = WindowStatus(None, error="正在检查游戏窗口…")
        self.rows: list[dict] = []
        self.points: list[int] = []
        self.point_times: list[str] = []
        self.session_result = ""
        self.session_error = ""
        self.lamp_live_notes: list[str] = []
        self.rush_live_notes: list[str] = []
        self.scale = float(root.tk.call("tk", "scaling")) / (96 / 72)
        self._style()
        root.title("COIN RUSH · 跑局控制台")
        root.configure(background=BG)
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        width = min(self.px(1100), screen_w - self.px(36))
        height = min(self.px(740), screen_h - self.px(92))
        root.geometry(f"{width}x{height}")
        root.minsize(min(width, self.px(600)), min(height, self.px(390)))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<MouseWheel>", self._wheel, add="+")
        self._build()
        self.refresh()
        self._tick()

    def px(self, value: int) -> int:
        return max(1, round(value * self.scale))

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, font=(FONT, 10))
        style.configure("Card.TFrame", background=PANEL, borderwidth=0)
        style.configure("Card.TLabel", background=PANEL)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Title.TLabel", font=(FONT, 20, "bold"))
        style.configure("Brand.TLabel", foreground=GOLD, font=(MONO, 15, "bold"))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Section.TLabel", background=PANEL, font=(FONT, 13, "bold"))
        style.configure("Caption.TLabel", background=PANEL, foreground=MUTED)
        style.configure("Value.TLabel", background=PANEL, font=(FONT, 13, "bold"))
        style.configure("Score.TLabel", background=PANEL, foreground=GOLD, font=(MONO, 26, "bold"))
        style.configure("State.TLabel", background=PANEL, foreground=GOLD, font=(FONT, 13, "bold"))
        style.layout("TNotebook", [("Notebook.client", {"sticky": "nswe"})])
        style.layout("TNotebook.Tab", [])
        style.configure("TNotebook", background=BG, borderwidth=0, bordercolor=BG,
                        lightcolor=BG, darkcolor=BG, padding=0)
        style.layout("TButton", [
            ("Button.padding", {"sticky": "nswe", "children": [
                ("Button.focus", {"sticky": "nswe", "children": [("Button.label", {"sticky": "nswe"})]}),
            ]}),
        ])
        style.configure("TButton", padding=(self.px(13), self.px(7)), background=LINE, focuscolor=GOLD)
        style.map("TButton", background=[("active", "#465772")], foreground=[("disabled", "#8996a5")])
        style.configure("Nav.TButton", background=BG, foreground=MUTED)
        style.map("Nav.TButton", background=[("active", PANEL)])
        style.configure("Active.Nav.TButton", foreground=GOLD, font=(FONT, 10, "bold"))
        style.configure("Link.TButton", background=PANEL, foreground=GOLD, padding=(self.px(5), self.px(3)))
        style.map("Link.TButton", background=[("active", PANEL)], foreground=[("active", "#ffe9ae")])
        style.configure("Primary.TButton", background=GOLD, foreground=BG, focuscolor=BG, font=(FONT, 10, "bold"))
        style.map("Primary.TButton", background=[("disabled", LINE), ("active", "#ffe3a0")])
        style.layout("Options.TRadiobutton", [
            ("Radiobutton.padding", {"sticky": "nswe", "children": [
                ("Radiobutton.focus", {"sticky": "nswe", "children": [("Radiobutton.label", {"sticky": "nswe"})]}),
            ]}),
        ])
        style.configure("Options.TRadiobutton", padding=(self.px(9), self.px(5)), background=LINE, focuscolor=GOLD)
        style.map("Options.TRadiobutton", background=[("selected", "#453923"), ("active", "#465772")],
                  foreground=[("disabled", MUTED), ("selected", GOLD)])
        style.configure("Rounds.TCombobox", background=LINE, arrowcolor=TEXT,
                        selectbackground=LINE, selectforeground=TEXT)
        style.map("Rounds.TCombobox", fieldbackground=[("disabled", PANEL), ("readonly", LINE)],
                  foreground=[("disabled", MUTED), ("readonly", TEXT)])
        style.configure("Options.TCheckbutton", background=PANEL, indicatorbackground=BG, indicatorforeground=GOLD)
        style.map("Options.TCheckbutton", background=[("active", PANEL)], indicatorbackground=[("selected", BG)])
        style.configure("Treeview", fieldbackground=PANEL, background=PANEL, rowheight=self.px(30), borderwidth=0,
                        bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL)
        style.configure("Treeview.Heading", background=LINE, foreground=TEXT, padding=self.px(5), relief="flat",
                        bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
        style.map("Treeview", background=[("selected", "#415773")], foreground=[("selected", TEXT)])
        style.configure("TScrollbar", background=LINE, troughcolor=BG, bordercolor=BG, arrowcolor=MUTED,
                        lightcolor=LINE, darkcolor=LINE, arrowsize=self.px(10), gripcount=0)
        style.map("TScrollbar", background=[("active", "#465772")])

    def _build(self) -> None:
        header = ttk.Frame(self.root, padding=(self.px(22), self.px(13)))
        header.pack(fill="x")
        size = self.px(24)
        coin = tk.Canvas(header, width=size, height=size, background=BG, highlightthickness=0)
        coin.create_oval(2, 2, size - 2, size - 2, outline=GOLD, width=self.px(2))
        coin.create_line(size * .40, size * .68, size * .58, size * .32, fill=GOLD, width=self.px(2))
        coin.pack(side="left", padx=(0, self.px(10)))
        ttk.Label(header, text="COIN RUSH", style="Brand.TLabel").pack(side="left")
        nav = ttk.Frame(header)
        nav.pack(side="right")
        self.tabs = ttk.Notebook(self.root)
        divider = tk.Frame(self.root, height=self.px(1), background=LINE)
        divider.pack(fill="x")
        self.tabs.pack(fill="both", expand=True)
        self.control_page = ScrollPage(self.tabs, self.px(24))
        self.history_page = ScrollPage(self.tabs, self.px(24))
        self.tabs.add(self.control_page)
        self.tabs.add(self.history_page)
        self.nav_items = {}
        for page, title in ((self.control_page, "跑局控制"), (self.history_page, "历史记录")):
            slot = ttk.Frame(nav)
            slot.pack(side="left", padx=(self.px(8), 0))
            button = ttk.Button(slot, text=title, style="Nav.TButton", command=lambda target=page: self.tabs.select(target))
            button.pack(fill="x")
            bar = tk.Frame(slot, height=self.px(2), background=BG)
            bar.pack(fill="x")
            self.nav_items[str(page)] = (button, bar)
        self.tabs.bind("<<NotebookTabChanged>>", self._update_nav)
        self._update_nav()
        self._build_control(self.control_page.body)
        self._build_history(self.history_page.body)

    def _update_nav(self, _event=None) -> None:
        selected = self.tabs.select()
        for page, (button, bar) in self.nav_items.items():
            button.configure(style="Active.Nav.TButton" if page == selected else "Nav.TButton")
            bar.configure(background=GOLD if page == selected else BG)

    def _wrapped(self, parent, *, text: str = "", style: str = "Caption.TLabel", **pack) -> ttk.Label:
        label = ttk.Label(parent, text=text, style=style, justify="left")
        label.pack(fill="x", **pack)
        parent.bind(
            "<Configure>",
            lambda event: label.configure(wraplength=max(32, event.width - self.px(34))),
            add="+",
        )
        return label

    def _card(self, parent, *, fill="x", expand=False):
        surface = tk.Frame(parent, background=PANEL, highlightbackground=LINE, highlightthickness=1)
        surface.pack(fill=fill, expand=expand, pady=(0, self.px(14)))
        card = ttk.Frame(surface, style="Card.TFrame", padding=self.px(18))
        card.pack(fill="both", expand=True)
        return card

    def _build_control(self, page) -> None:
        ttk.Label(page, text="跑局控制", style="Title.TLabel").pack(anchor="w", pady=(self.px(4), self.px(14)))
        metrics = ttk.Frame(page)
        metrics.pack(fill="x", pady=(0, self.px(12)))
        metric_labels = []
        for index, (title, value) in enumerate((
            ("客户端大小", "—"), ("前台 · 权限", "检查中"), ("标准识别坐标", "1280 × 720"),
        )):
            metrics.columnconfigure(index, weight=1, uniform="metrics")
            surface = tk.Frame(metrics, background=PANEL, highlightthickness=1, highlightbackground=LINE)
            surface.grid(row=0, column=index, sticky="nsew", padx=(0, self.px(10)) if index < 2 else 0)
            card = ttk.Frame(surface, style="Card.TFrame", padding=self.px(16))
            card.pack(fill="both", expand=True)
            ttk.Label(card, text=title, style="Caption.TLabel").pack(anchor="w")
            metric_labels.append(self._wrapped(card, text=value, style="Value.TLabel"))
        self.size_label, self.ready_label, _standard = metric_labels

        content = ttk.Frame(page)
        content.pack(fill="x")
        actions = ttk.Frame(content)
        overview = ttk.Frame(content)
        wide_layout = None

        def arrange(event):
            nonlocal wide_layout
            wide = event.width >= self.px(820)
            if wide == wide_layout:
                return
            wide_layout = wide
            content.columnconfigure(0, weight=1, uniform="control" if wide else "")
            content.columnconfigure(1, weight=1 if wide else 0, uniform="control" if wide else "")
            actions.grid(row=0, column=0, sticky="nsew", padx=(0, self.px(14)) if wide else 0)
            overview.grid(row=0 if wide else 1, column=1 if wide else 0, sticky="nsew")

        content.bind("<Configure>", arrange)
        options = self._card(actions)
        ttk.Label(options, text="本次跑局", style="Section.TLabel").pack(anchor="w")
        self.mode = tk.StringVar(self.root, "manual")
        self.rounds = tk.StringVar(self.root, "1")
        self.save = tk.BooleanVar(self.root, self.cfg.bot.save_run_logs or self.cfg.bot.save_death_clip)
        mode_row = ttk.Frame(options, style="Panel.TFrame")
        mode_row.pack(fill="x", pady=(self.px(10), self.px(6)))
        self.option_widgets = []
        ttk.Label(mode_row, text="模式", width=6, style="Caption.TLabel").pack(side="left")
        for text, value in ((f"手动 {self.cfg.hotkeys.toggle.upper()}", "manual"), ("结算页自动启动", "auto")):
            option = ttk.Radiobutton(mode_row, text=text, variable=self.mode, value=value, style="Options.TRadiobutton", command=self._mode_changed)
            option.pack(side="left", padx=(0, self.px(15)))
            self.option_widgets.append(option)

        run_row = ttk.Frame(options, style="Panel.TFrame")
        run_row.pack(fill="x", pady=(0, self.px(8)))
        ttk.Label(run_row, text="局数", width=6, style="Caption.TLabel").pack(side="left")
        self.round_picker = ttk.Combobox(
            run_row, textvariable=self.rounds, state="readonly", width=4,
            values=tuple(map(str, MANUAL_ROUNDS)), style="Rounds.TCombobox",
        )
        self.round_picker.bind("<MouseWheel>", self._wheel_round_picker)
        self.round_picker.pack(side="left", padx=(0, self.px(12)))
        self.option_widgets.append(self.round_picker)
        save = ttk.Checkbutton(run_row, text="保存局报", variable=self.save, style="Options.TCheckbutton")
        save.pack(side="left")
        self.option_widgets.append(save)
        self.lamp_picker = self._planning_picker(
            options, "接灯", LAMP_PLANNING_LABELS, lamp_planning_mode(self.cfg.bot.lamp_planning),
        )
        self._wrapped(
            options, text="默认仅评估。动态接灯可调整断崖起跳和接灯出钩时机。停止后可切回原策略。",
            pady=(0, self.px(8)),
        )
        self.rush_picker = self._planning_picker(
            options, "RUSH预测", RUSH_PLANNING_LABELS, rush_planning_mode(self.cfg.bot.rush_planning),
        )
        self.mode_hint = self._wrapped(options)
        self._mode_hint()

        live = self._card(actions)
        self.state_label = ttk.Label(live, text="待命", style="State.TLabel")
        self.state_label.pack(anchor="w")
        self.window_note = self._wrapped(live, pady=(self.px(5), 0))
        self.session_note = self._wrapped(live, style="Card.TLabel", pady=(self.px(5), 0))
        self.lamp_live = self._wrapped(live, pady=(self.px(5), 0))
        self.rush_live = self._wrapped(live, pady=(self.px(5), 0))
        buttons = ttk.Frame(live, style="Panel.TFrame")
        buttons.pack(anchor="w", pady=(self.px(11), 0))
        self.start_button = ttk.Button(buttons, text="开始", style="Primary.TButton", command=self.start)
        self.toggle_button = ttk.Button(buttons, text="暂停 / 继续", command=self.toggle)
        self.stop_button = ttk.Button(buttons, text="停止", command=self.stop)
        for button in (self.start_button, self.toggle_button, self.stop_button):
            button.pack(side="left", padx=(0, self.px(8)))
        self._wrapped(
            actions, style="Muted.TLabel",
            text=f"{self.cfg.hotkeys.toggle.upper()} 开始 / 暂停 / 继续    ·    {self.cfg.hotkeys.stop.upper()} 停止",
        )
        self.overview_best, self.overview_chart, self.overview_chart_note = self._chart_card(overview, compact=True)
        recent = self._card(overview)
        recent_header = ttk.Frame(recent, style="Panel.TFrame")
        recent_header.pack(fill="x")
        ttk.Label(recent_header, text="最近跑局", style="Section.TLabel").pack(side="left")
        ttk.Button(recent_header, text="查看历史 ›", style="Link.TButton",
                   command=lambda: self.tabs.select(self.history_page)).pack(side="right")
        self.recent_empty = ttk.Label(recent, text="暂无已保存的局报", style="Caption.TLabel")
        self.recent_tree = ttk.Treeview(
            recent, columns=("time", "distance", "score"), show="", height=3, selectmode="browse",
            cursor="hand2",
        )
        for column, width, anchor in (("time", 148, "w"), ("distance", 67, "e"), ("score", 82, "e")):
            self.recent_tree.column(column, width=self.px(width), minwidth=self.px(width), anchor=anchor)
        self.recent_tree.tag_configure("review", foreground=WARN)
        self.recent_tree.bind("<ButtonRelease-1>", self._open_recent)
        self.recent_tree.bind("<Return>", self._open_recent)
        self._show_recent()

    def _mode_changed(self) -> None:
        allowed_rounds = AUTO_START_ROUNDS if self.mode.get() == "auto" else MANUAL_ROUNDS
        values = tuple(map(str, allowed_rounds))
        self.round_picker.configure(values=values)
        if self.rounds.get() not in values:
            self.rounds.set(values[0])
        self._mode_hint()
        self._render_controls()

    def _mode_hint(self) -> None:
        if self.mode.get() == "auto":
            text = "点击开始后切回游戏结算页，识别到可重新开始的画面后自动开局。"
        else:
            text = f"点击开始后切回游戏，按 {self.cfg.hotkeys.toggle.upper()} 启用自动操作。下一局在游戏中手动重开。"
        self.mode_hint.configure(text=text)

    def _build_history(self, page) -> None:
        header = ttk.Frame(page)
        header.pack(fill="x", pady=(0, self.px(12)))
        ttk.Label(header, text="历史记录", style="Title.TLabel").pack(side="left")
        self.refresh_button = ttk.Button(header, text="刷新", command=self.refresh)
        self.refresh_button.pack(side="right")
        self.recheck_button = ttk.Button(header, text="重识别结算图", command=lambda: self.refresh(recheck=True))
        self.recheck_button.pack(side="right", padx=(0, self.px(8)))

        self.best, self.chart, self.chart_note = self._chart_card(page)

        records = self._card(page)
        ttk.Label(records, text="全部局报", style="Section.TLabel").pack(anchor="w")
        self.history_note = self._wrapped(records, pady=(0, self.px(6)))
        table = ttk.Frame(records)
        table.pack(fill="x")
        self.tree = ttk.Treeview(table, columns=("time", "distance", "score", "coins", "end", "status"), show="headings", height=5, selectmode="browse")
        for col, label, width in (
            ("time", "时间", 173), ("distance", "里程", 86), ("score", "分数", 91),
            ("coins", "金币点", 83), ("end", "结束原因", 102), ("status", "状态", 87),
        ):
            self.tree.heading(col, text=label)
            self.tree.column(col, width=self.px(width), minwidth=self.px(width),
                             anchor="center" if col in ("end", "status") else "e" if col != "time" else "w")
        x_scroll = AutoScrollbar(table, orient="horizontal", command=self.tree.xview)
        y_scroll = AutoScrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)
        self.tree.grid(sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        table.columnconfigure(0, weight=1)
        self.tree.tag_configure("review", foreground=WARN)
        self.tree.bind("<<TreeviewSelect>>", self._show_details)
        self.details = self._wrapped(records, text="选择一局查看详情。", style="Card.TLabel", pady=(self.px(8), 0))

    def _chart_card(self, parent, *, compact=False):
        card = self._card(parent)
        chart_header = ttk.Frame(card, style="Panel.TFrame")
        chart_header.pack(fill="x")
        ttk.Label(chart_header, text="可信最高分", style="Caption.TLabel").pack(side="left")
        note = ttk.Label(chart_header, text="可信 0 / 0 局", style="Caption.TLabel")
        note.pack(side="right")
        best = ttk.Label(card, text="—", style="Score.TLabel")
        best.pack(anchor="w")
        chart = tk.Canvas(card, height=self.px(125 if compact else 143), background=PANEL, highlightthickness=0)
        chart.pack(fill="x")
        chart.bind("<Configure>", lambda _event: self._draw_chart(chart))
        return best, chart, note

    def _show_recent(self) -> None:
        self.recent_tree.delete(*self.recent_tree.get_children())
        if not self.rows:
            self.recent_tree.pack_forget()
            self.recent_empty.pack(anchor="w", pady=(self.px(8), 0))
            return
        self.recent_empty.pack_forget()
        self.recent_tree.pack(fill="x", pady=(self.px(8), 0))
        for index, row in enumerate(self.rows[:3]):
            result = row["selected"]
            ranked = is_ranked_run(row)
            self.recent_tree.insert("", "end", iid=str(index), tags=() if ranked else ("review",), values=(
                format_time(row["timestamp"]),
                number(result["distance_m"], " m"),
                number(result["total_score"]) if ranked else "待复核",
            ))

    def _open_recent(self, event) -> None:
        if event.type == tk.EventType.ButtonRelease:
            row = self.recent_tree.identify_row(event.y)
        else:
            row = self.recent_tree.focus()
        if row:
            self._select_history(int(row))

    def _select_history(self, index: int) -> None:
        self.tabs.select(self.history_page)
        self.tree.selection_set(str(index))
        self.tree.see(str(index))

    def _planning_picker(self, options, title, labels, mode) -> ttk.Combobox:
        row = ttk.Frame(options, style="Panel.TFrame")
        row.pack(fill="x", pady=(0, self.px(8)))
        ttk.Label(row, text=title, width=9, style="Caption.TLabel").pack(side="left")
        picker = ttk.Combobox(
            row, values=tuple(labels.values()), state="readonly", width=16, style="Rounds.TCombobox",
        )
        picker.set(labels[mode])
        picker.bind("<MouseWheel>", self._wheel_round_picker)
        picker.pack(side="left")
        self.option_widgets.append(picker)
        return picker

    def _wheel_round_picker(self, event) -> str:
        self._wheel(event)
        return "break"

    def _wheel(self, event) -> None:
        page = self.root.nametowidget(self.tabs.select())
        tables = (self.tree, self.recent_tree)
        if (event.widget not in tables or event.widget.yview() == (0.0, 1.0)) and str(event.widget).startswith(str(page)):
            low, high = page.canvas.yview()
            if low != 0.0 or high != 1.0:
                page.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _draw_chart(self, chart) -> None:
        chart.delete("all")
        w, h = chart.winfo_width(), chart.winfo_height()
        if not self.points:
            chart.create_text(w / 2, h / 2, text="暂无可信成绩", font=(FONT, 10), fill=MUTED)
            return
        x0, x1 = self.px(76), w - self.px(16)
        y0, y1 = self.px(12), h - self.px(19)
        if x1 <= x0 or y1 <= y0:
            return
        lower, upper = min(self.points), max(self.points)
        if upper == lower:
            lower, upper = max(0, lower - 1), upper + 1
        for y, value in ((y0, upper), ((y0 + y1) / 2, (lower + upper) / 2), (y1, lower)):
            chart.create_line(x0, y, x1, y, fill=LINE, dash=(3, 4))
            chart.create_text(x0 - self.px(8), y, text=f"{value:,.0f}", fill=MUTED, anchor="e", font=(MONO, 10))
        coords = [
            (
                (x0 + x1) / 2 if len(self.points) == 1 else x0 + (x1 - x0) * i / (len(self.points) - 1),
                y1 - (y1 - y0) * (score - lower) / (upper - lower),
            )
            for i, score in enumerate(self.points)
        ]
        if len(coords) > 1:
            chart.create_line(*coords, fill=GOLD, width=self.px(2))
        r = self.px(3)
        for x, y in coords:
            chart.create_oval(x - r, y - r, x + r, y + r, fill=GOLD, outline=PANEL)
        def label_at(x, timestamp, anchor):
            chart.create_text(x, h - self.px(2), text=timestamp, fill=MUTED, anchor=anchor, font=(MONO, 9))

        if len(coords) == 1:
            label_at(coords[0][0], self.point_times[0], "s")
        else:
            label_at(x0, self.point_times[0], "sw")
            label_at(x1, self.point_times[-1], "se")

    def refresh(self, *, recheck: bool = False) -> None:
        if self.closing or self.history_job is not None:
            return
        self.rechecking = recheck
        self.history_note.configure(text="正在只读重识别已有结算图…" if recheck else "正在读取局报…")
        self.history_job = self.io.submit(
            self.services.history, recheck_ocr=recheck, cancelled=self.cancel_reads.is_set,
        )
        self.refresh_button.state(["disabled"])
        self.recheck_button.state(["disabled"])

    def _show_history(self, history: dict) -> None:
        records = history["records"]
        best = number(history.get("max_total_score"))
        self.best.configure(text=best)
        self.overview_best.configure(text=best)
        ranked = [row for row in records if is_ranked_run(row)]
        recent = ranked[-12:]
        self.points = [row["selected"]["total_score"] for row in recent]
        self.point_times = [
            format_time(row["timestamp"])[5:16] if row["timestamp"] else "—"
            for row in recent
        ]
        chart_note = f"可信 {len(ranked)} / {len(records)} 局 · 最近 {len(recent)} 局"
        self.chart_note.configure(text=chart_note)
        self.overview_chart_note.configure(text=chart_note)
        self._draw_chart(self.chart)
        self._draw_chart(self.overview_chart)
        source = "已重识别可用结算图" if self.rechecking else "已存局报"
        self.history_note.configure(text=(
            f"{source} · 共 {len(records)} 局，待复核成绩不计入趋势。"
            if records else "暂无局报。保存一次结算后可在这里查看。"
        ))
        selected = self.tree.selection()
        previous = self.rows[int(selected[0])] if selected else None
        previous_key = (previous["timestamp"], previous["run_dir"]) if previous is not None else None
        self.rows = list(reversed(records))
        self._show_recent()
        self.tree.delete(*self.tree.get_children())
        for i, row in enumerate(self.rows):
            score = row["selected"]
            status = run_status(row)
            self.tree.insert("", "end", iid=str(i), tags=("review",) if status == "待复核" else (), values=(
                format_time(row["timestamp"]), number(score["distance_m"], " m"),
                number(score["total_score"]), number(score["coin_point"]),
                CAUSES.get(row["death_cause"], "未判定"), status,
            ))
        if self.rows:
            index = next((
                i for i, row in enumerate(self.rows) if (row["timestamp"], row["run_dir"]) == previous_key
            ), 0)
            self.tree.selection_set(str(index))
            self.tree.see(str(index))
        self._show_details()

    def _show_details(self, _event=None) -> None:
        selection = self.tree.selection()
        if not selection:
            self.details.configure(text="选择一局查看详情。")
            return
        row = self.rows[int(selection[0])]
        raw_duration = row["duration_s"]
        duration = "—" if raw_duration is None else f"{raw_duration:.1f} 秒"
        timing = row.get("frame_timing") or {}
        raw_fps = timing.get("effective_fps")
        scope = {"terminal_trace": "终局片段", "gameplay_samples": "整局采样"}.get(timing.get("source"))
        fps = f"{raw_fps:.1f}" if isinstance(raw_fps, (float, int)) else "—"
        if scope and fps != "—":
            fps += f"（{scope}）"
        reasons = dict.fromkeys(row["completion"]["review_reasons"] + row["selected"]["review_reasons"])
        review = "、".join(REASONS.get(reason, "结算读数需检查") for reason in reasons)
        detail = (
            f"时长 {duration}    受击 {number(row['damage_hits'])}    空钩 {number(row['grapple_whiffs'])}"
            f"    RUSH {number(row['rush_entries'])}    有效 FPS {fps}"
        )
        lamps = row.get("lamp_counts")
        if lamps and (lamps["encounters"] or lamps["omitted_encounters"]):
            omitted = lamps["omitted_encounters"]
            truncated = f"（省略 {omitted} 段）" if omitted else ""
            detail += (
                f"\n吊灯 {lamps['encounters']} 段{truncated}    预测多灯 {lamps['predicted_multi']} / "
                f"实测多灯 {lamps['observed_multi']}（命中 {lamps['matched_multi']}）    "
                f"确认通过 {lamps['crossed']} / 未确认 {lamps['unconfirmed']}"
            )
        planning = row.get("lamp_planning")
        detail += f"\n{lamp_planning_text(planning)}"
        if planning is not None:
            for example in planning["examples"]:
                detail += f"\n  {lamp_planning_example_text(example)}"
        detail += f"\n{cliff_planning_text(planning)}"
        if (cliff := (planning or {}).get("cliff")) is not None:
            for example in cliff["examples"]:
                detail += f"\n  {cliff_planning_example_text(example)}"
        detail += f"\n{rush_planning_text(row.get('rush_planning'))}"
        if review:
            detail += f"\n复核原因　{review}"
        source = SOURCES.get(row.get("selected_source"))
        if source:
            detail += f"\n成绩来源　{source}"
        self.details.configure(text=detail)

    def start(self) -> None:
        if self.closing or self.run_job is not None or self.window.error or self.window.target is None:
            return
        selected_label = self.lamp_picker.get()
        lamp_mode = next((mode for mode, label in LAMP_PLANNING_LABELS.items() if label == selected_label), "off")
        rush_label = self.rush_picker.get()
        rush_mode = next((mode for mode, label in RUSH_PLANNING_LABELS.items() if label == rush_label), "off")
        request = RunRequest(
            self.mode.get() == "auto", int(self.rounds.get()), self.save.get(), self.window.target,
            lamp_planning=lamp_mode, rush_planning=rush_mode,
        )
        try:
            self.controls = self.services.create_controls(request)
        except Exception as exc:
            self.session_error = f"无法启用热键。{exc}"
            self._render_controls()
            return
        self.request = request
        self.session_window = self.window.target
        self.session_error = self.session_result = ""
        self.lamp_live_notes = [f"接灯 {LAMP_PLANNING_LABELS[lamp_mode]}"]
        self.lamp_live.configure(text=self.lamp_live_notes[0])
        self.rush_live_notes = [f"RUSH预测 {RUSH_PLANNING_LABELS[rush_mode]}"]
        self.rush_live.configure(text=self.rush_live_notes[0])
        self.session_note.configure(foreground=TEXT, text=(
            "切回游戏结算页，等待识别后开局。" if request.auto_start
            else f"切回游戏后按 {self.cfg.hotkeys.toggle.upper()} 开始。"
        ))
        self.run_job = self.live.submit(self.services.run, request, self.controls, self.messages.put)
        self._render_controls()

    def toggle(self) -> None:
        if self.controls is not None and not self.closing:
            self.controls.set_active(not self.controls.is_active)
            self._render_controls()

    def stop(self) -> None:
        if self.controls is not None:
            self.controls.stop_event.set()
        self._render_controls()

    def _render_controls(self) -> None:
        active = self.run_job is not None
        target = self.window.target
        same_window = target is not None and (
            self.session_window is None
            or (target.hwnd, target.pid) == (self.session_window.hwnd, self.session_window.pid)
        )
        self.size_label.configure(text=(
            f"{target.client_rect_screen.width} × {target.client_rect_screen.height}" if target else "—"
        ))
        self.ready_label.configure(text=(
            f"{'前台' if self.window.foreground else '后台'} · {'权限就绪' if self.window.permission_ready else '权限未就绪'}"
            if target else "未连接"
        ))
        launch_error = self.window.error
        window_text = launch_error or (
            "游戏窗口已变化。请停止后重新启用。" if active and not same_window else
            "请切回游戏窗口。失焦期间已暂停输入。" if active and not self.window.foreground else
            "游戏窗口已匹配。"
        )
        self.window_note.configure(text=window_text, foreground=WARN if launch_error else MUTED)

        if self.closing:
            state = "正在退出 · 等待后台清理"
        elif self.session_error:
            state = "需要处理"
        elif self.controls is None:
            state = "已结束" if self.session_result else "待命"
        elif self.controls.stop_event.is_set():
            state = "正在停止"
        elif not self.controls.is_active:
            state = "已暂停" if self.request.auto_start or self.controls.pause_count else "等待手动启动"
        elif not same_window or not self.window.foreground:
            state = "等待游戏前台"
        else:
            state = "自动启动已启用" if self.request.auto_start else "手动跑局已启用"
        self.state_label.configure(text=state, foreground=WARN if self.session_error else GOLD)
        self.start_button.state(["disabled" if active or self.closing or launch_error or target is None else "!disabled"])
        controllable = active and not self.closing and not self.controls.stop_event.is_set()
        self.toggle_button.state(["!disabled" if controllable else "disabled"])
        self.stop_button.state(["!disabled" if controllable else "disabled"])
        self.toggle_button.configure(text=("暂停" if controllable and self.controls.is_active else "启用 / 继续"))
        for widget in self.option_widgets:
            widget.state(["disabled" if active or self.closing else "!disabled"])
        if self.session_error:
            self.session_note.configure(text=self.session_error, foreground=WARN)

    def _read_messages(self) -> None:
        while True:
            try:
                message = self.messages.get_nowait()
            except Empty:
                return
            if message.startswith(("[自动启动停止]", "[批量完成]")):
                self.session_result = message
            elif message.startswith("[保存失败]"):
                self.session_error = message
            elif message.startswith("[接灯] "):
                note = message.removeprefix("[接灯] ")
                self.lamp_live_notes[0] = f"接灯 {note}"
                self.lamp_live.configure(text="\n".join(self.lamp_live_notes))
                continue
            elif message.startswith("[接灯提示] "):
                self.lamp_live_notes.append(message.removeprefix("[接灯提示] "))
                self.lamp_live.configure(text="\n".join(self.lamp_live_notes))
                continue
            elif message.startswith("[RUSH预测] "):
                self.rush_live_notes[0] = f"RUSH预测 {message.removeprefix('[RUSH预测] ')}"
                self.rush_live.configure(text="\n".join(self.rush_live_notes))
                continue
            elif message.startswith("[RUSH预测提示] "):
                self.rush_live_notes.append(message.removeprefix("[RUSH预测提示] "))
                self.rush_live.configure(text="\n".join(self.rush_live_notes))
                continue
            if not self.session_error and not self.session_result:
                self.session_note.configure(text=message, foreground=TEXT)

    def _tick(self) -> None:
        self._read_messages()
        if self.run_job is not None and self.run_job.done():
            self._read_messages()
            try:
                self.run_job.result()
            except Exception as exc:
                self.session_error = f"跑局无法继续。{exc}"
            self.run_job = self.controls = self.request = self.session_window = None
            self.session_result = self.session_result or "本次跑局已停止。"
            self.session_note.configure(text=self.session_result, foreground=TEXT)
            if self.lamp_live_notes:
                self.lamp_live_notes[0] = f"上次{self.lamp_live_notes[0]}"
                self.lamp_live.configure(text="\n".join(self.lamp_live_notes))
            if self.rush_live_notes:
                self.rush_live_notes[0] = f"上次{self.rush_live_notes[0]}"
                self.rush_live.configure(text="\n".join(self.rush_live_notes))
            if not self.closing:
                if self.history_job is None:
                    self.refresh()
                else:
                    self.history_refresh_pending = True
                    self.history_note.configure(text="跑局已结束，当前任务完成后将刷新已存局报…")
        if self.history_job is not None and self.history_job.done():
            job = self.history_job
            self.history_job = None
            if self.history_refresh_pending:
                # The in-flight read may predate the new settlement.
                self.history_refresh_pending = False
                self.refresh(recheck=False)
            elif not self.closing:
                try:
                    self._show_history(job.result())
                except Exception as exc:
                    self.history_note.configure(text=f"历史读取失败。{exc}")
                self.refresh_button.state(["!disabled"])
                self.recheck_button.state(["!disabled"])
        if self.probe_job is not None and self.probe_job.done():
            if not self.closing:
                try:
                    self.window = self.probe_job.result()
                except Exception as exc:
                    self.window = WindowStatus(None, error=f"窗口检查失败。{exc}")
            self.probe_job = None
        now = time.monotonic()
        if not self.closing and self.probe_job is None and now >= self.next_probe:
            self.probe_job = self.io.submit(self.services.inspect)
            self.next_probe = now + 0.65
        if self.closing and self.run_job is self.history_job is self.probe_job is None:
            self.live.shutdown(wait=True)
            self.io.shutdown(wait=True)
            self.root.destroy()
            return
        self._render_controls()
        self.root.after(85, self._tick)

    def close(self) -> None:
        self.closing = True
        self.cancel_reads.set()
        self.refresh_button.state(["disabled"])
        self.recheck_button.state(["disabled"])
        self.stop()


def run_gui(cfg: AppConfig) -> int:
    root = tk.Tk()
    try:
        Console(root, cfg)
    except Exception:
        root.destroy()
        raise
    root.mainloop()
    return 0
