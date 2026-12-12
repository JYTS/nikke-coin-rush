from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from coinrush.cli import build_parser, main as cli_main
from coinrush.replay import (
    FrameRecord,
    InputRecord,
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
    assert set(sub_choices.keys()) == {"probe", "input-test", "record", "replay"}
    assert cli_main(["replay", "recordings/missing", "--speed", "0"]) == 2
