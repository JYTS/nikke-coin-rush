from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from coinrush.cli import build_parser, main as cli_main
from coinrush.replay import (
    FrameRecord,
    InputRecord,
    ReplaySession,
    _read_frame_image,
    compute_input_state_at,
    draw_overlay,
    load_session,
)


def test_load_session_and_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_session(tmp_path / "nope")

    sdir = tmp_path / "sess"
    sdir.mkdir()
    (sdir / "meta.json").write_text(json.dumps({"out_size": [1280, 720]}), encoding="utf-8")
    (sdir / "frames.csv").write_text(
        "idx,t,grab_ms,filename,foreground,client_w,client_h,skipped\n"
        "0,0.000000,1.20,frames/000000.jpg,1,1280,720,\n"
        "1,0.033333,1.10,frames/000001.jpg,1,1280,720,\n",
        encoding="utf-8",
    )
    (sdir / "inputs.csv").write_text(
        "t,device,key,event,injected\n"
        "0.010000,keyboard,space,down,0\n"
        "0.050000,keyboard,space,up,0\n",
        encoding="utf-8",
    )

    sess = load_session(sdir)
    assert len(sess.frames) == 2
    assert sess.frames[1].t == pytest.approx(0.033333)
    assert len(sess.inputs) == 2
    assert sess.inputs[0].device == "keyboard"


def test_compute_input_state_at_tracks_hold_and_mouse() -> None:
    inputs = [
        InputRecord(t=0.10, device="keyboard", key="space", event="down", injected=False),
        InputRecord(t=0.20, device="mouse", key="left", event="down", injected=True),
        InputRecord(t=0.35, device="keyboard", key="space", event="up", injected=False),
    ]

    s0 = compute_input_state_at(inputs, 0.05)
    assert s0.space_held is False
    assert s0.mouse_left_held is False
    assert s0.last_event == "-"

    s1 = compute_input_state_at(inputs, 0.25)
    assert s1.space_held is True
    assert s1.space_hold_s == pytest.approx(0.15)
    assert s1.mouse_left_held is True
    assert s1.mouse_left_hold_s == pytest.approx(0.05)
    assert "[inj]" in s1.last_event

    s2 = compute_input_state_at(inputs, 0.40)
    assert s2.space_held is False
    assert s2.space_hold_s == 0.0
    assert s2.mouse_left_held is True
    assert s2.mouse_left_hold_s == pytest.approx(0.20)


def test_draw_overlay_returns_copy_without_mutating_input() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rec = FrameRecord(
        idx=5,
        t=0.5,
        grab_ms=1.0,
        filename="frames/000005.jpg",
        foreground=True,
        client_w=1280,
        client_h=720,
        skipped="",
    )
    state = compute_input_state_at(
        [InputRecord(t=0.2, device="keyboard", key="space", event="down", injected=False)],
        0.5,
    )
    annotated = draw_overlay(frame, rec, state, speed=1.0, paused=False)
    assert annotated.shape == frame.shape
    assert np.all(frame == 0)
    assert np.any(annotated != 0)


def test_cli_subcommands_and_invalid_replay_speed() -> None:
    parser = build_parser()
    actions = {a.dest: a for a in parser._actions}
    sub_choices = actions["command"].choices
    assert set(sub_choices.keys()) == {
        "gui",
        "probe",
        "input-test",
        "record",
        "replay",
        "vision-eval",
        "bot-eval",
        "lamp-eval",
        "run",
        "run-report",
        "fault-eval",
        "cliff-rebuild",
        "sim-eval",
        "sim-tune",
        "lamp-routes",
        "rush-routes",
        "cliff-search",
    }
    assert cli_main(["replay", "recordings/missing", "--speed", "0"]) == 2


def test_read_frame_image_handles_missing_and_zero_byte_jpeg(tmp_path: Path) -> None:
    sdir = tmp_path / "录制回放"
    (sdir / "frames").mkdir(parents=True)
    empty_jpg = sdir / "frames" / "000000.jpg"
    empty_jpg.write_bytes(b"")

    session = ReplaySession(
        session_dir=sdir,
        meta={"out_size": [1280, 720]},
        frames=[],
        inputs=[],
    )

    rec_empty = FrameRecord(
        idx=0,
        t=0.0,
        grab_ms=1.0,
        filename="frames/000000.jpg",
        foreground=True,
        client_w=1280,
        client_h=720,
        skipped="",
    )
    img_empty = _read_frame_image(session, rec_empty)
    assert img_empty.shape == (720, 1280, 3)

    rec_missing = FrameRecord(
        idx=1,
        t=0.03,
        grab_ms=0.0,
        filename="",
        foreground=False,
        client_w=0,
        client_h=0,
        skipped="minimized_or_missing",
    )
    img_missing = _read_frame_image(session, rec_missing)
    assert img_missing.shape == (720, 1280, 3)
