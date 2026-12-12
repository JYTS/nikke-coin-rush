from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from coinrush.cli import main as cli_main
from coinrush.vision import VisionConfig, VisionDetector
from coinrush.vision.eval import evaluate_session
from coinrush.vision.overlay import draw_perception_overlay
from tests.test_vision import _blank_frame, _draw_floor, _draw_hud, _draw_player


def _make_synthetic_session(root: Path) -> Path:
    sdir = root / "synth_sess"
    (sdir / "frames").mkdir(parents=True)
    (sdir / "meta.json").write_text(json.dumps({"out_size": [1280, 720]}), encoding="utf-8")

    # Frame 0: background (foreground=0)
    f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
    ok0, b0 = cv2.imencode(".jpg", f0)
    assert ok0
    (sdir / "frames" / "000000.jpg").write_bytes(b0.tobytes())

    # Frame 1: foreground PLAYING
    f1 = _blank_frame()
    _draw_hud(f1, hp_frac=0.8)
    _draw_floor(f1, [(372, 908)])
    _draw_player(f1, cx=445, cy=528, with_eyes=True, shield=False)
    ok1, b1 = cv2.imencode(".jpg", f1)
    assert ok1
    (sdir / "frames" / "000001.jpg").write_bytes(b1.tobytes())

    # Frame 2: foreground SETTLEMENT
    f2 = _blank_frame()
    cv2.rectangle(f2, (480, 150), (800, 620), (245, 245, 245), -1)
    ok2, b2 = cv2.imencode(".jpg", f2)
    assert ok2
    (sdir / "frames" / "000002.jpg").write_bytes(b2.tobytes())

    (sdir / "frames.csv").write_text(
        "idx,t,grab_ms,filename,foreground,client_w,client_h,skipped\n"
        "0,0.00,1.0,frames/000000.jpg,0,1280,720,\n"
        "1,0.03,1.0,frames/000001.jpg,1,1280,720,\n"
        "2,0.06,1.0,frames/000002.jpg,1,1280,720,\n",
        encoding="utf-8",
    )
    (sdir / "inputs.csv").write_text("t,device,key,event,injected\n", encoding="utf-8")
    return sdir


def test_draw_perception_overlay_does_not_mutate_and_draws_right_sidebar() -> None:
    cfg = VisionConfig()
    det = VisionDetector(cfg)
    frame = _blank_frame()
    _draw_hud(frame, hp_frac=0.8)
    _draw_floor(frame, [(372, 908)])
    _draw_player(frame, cx=445, cy=528, with_eyes=True, shield=True)
    snap = frame.copy()

    perc = det.analyze(frame)
    out = draw_perception_overlay(frame, perc, cfg)
    assert np.array_equal(frame, snap)
    assert out.shape == (720, 1280, 3)
    # Right sidebar panel (x=916..1268) has drawn pixels, while top-left (12..360) stays untouched
    assert not np.array_equal(out[12:340, 916:1268], snap[12:340, 916:1268])
    assert np.array_equal(out[12:148, 12:360], snap[12:148, 12:360])


def test_evaluate_session_and_cli_vision_eval(tmp_path: Path) -> None:
    sdir = _make_synthetic_session(tmp_path)
    dump_dir = tmp_path / "dump"
    rep = evaluate_session(sdir, VisionDetector(), dump_dir=dump_dir, sample_every=1)
    assert rep.total_frames == 3
    assert rep.foreground_frames == 2
    assert rep.background_frames == 1
    assert rep.playing_fg_frames == 1
    assert rep.player_detected_playing_fg == 1
    assert rep.player_detect_rate == 1.0
    assert rep.settlement_detected is True
    assert rep.dumped_images == 2
    assert len(list(dump_dir.glob("*.png"))) == 2

    assert cli_main(["vision-eval", str(sdir), "--sample-every", "0"]) == 0
    assert cli_main(["vision-eval", str(sdir), "--sample-every", "-1"]) == 2


def test_evaluate_session_skips_empty_corrupt_and_wrong_shape_frames(tmp_path: Path) -> None:
    sdir = _make_synthetic_session(tmp_path)
    # Add 3 bad frames: empty, corrupt bytes, and wrong-shape (640x480)
    (sdir / "frames" / "000003.jpg").write_bytes(b"")
    (sdir / "frames" / "000004.jpg").write_bytes(b"not-a-jpeg")
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", small)
    assert ok
    (sdir / "frames" / "000005.jpg").write_bytes(buf.tobytes())

    with (sdir / "frames.csv").open("a", encoding="utf-8", newline="") as f:
        f.write(
            "3,0.09,1.0,frames/000003.jpg,1,1280,720,\n"
            "4,0.12,1.0,frames/000004.jpg,1,1280,720,\n"
            "5,0.15,1.0,frames/000005.jpg,1,640,480,\n"
        )

    rep = evaluate_session(sdir, VisionDetector(), dump_dir=None, sample_every=0)
    assert rep.total_frames == 3
    assert rep.playing_fg_frames == 1
