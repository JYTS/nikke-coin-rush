"""Synthetic checks for the timing sweep and read-only clip audit."""

import csv
import json
from dataclasses import replace
from math import nextafter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from coinrush.config import AppConfig
from coinrush.sim.timing_recordings import evaluate_recording
from coinrush.sim.physics import SimChandelier, SimCollectible, SimObstacle, SimWorld, WorldConfig
from coinrush.sim.scenarios import ScenarioTrack
from coinrush.sim.timing_study import VARIANTS, _PairedPolicy, _Transport, _run, evaluate_timing
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, GameState


def test_policy_draws_are_paired_by_frame_and_component():
    cfg = AppConfig().bot
    original = _PairedPolicy(cfg, 448, 11, 0)
    changed = _PairedPolicy(replace(cfg, hold_jitter_s=0.0), 448, 11, 0)
    for frame in range(4):
        original.begin_frame(frame)
        changed.begin_frame(frame)
        assert changed._sample_hold_jitter() == 0
        original._sample_hold_jitter()
        assert changed._sample_tap_duration() == original._sample_tap_duration()
        assert changed._sample_dist_jitter() == original._sample_dist_jitter()
        # A path that draws again in this frame must not shift future frames.
        original._sample_dist_jitter()


def test_fixed_transport_preserves_short_pulse_across_capture_ticks():
    class World:
        t = 0.0
        done = False

        def __init__(self):
            self.chunks = []

        def step(self, dt, down):
            self.chunks.append((self.t, self.t + dt, down))
            self.t += dt

    world = World()
    transport = _Transport(0.030, deadline_s=1.0)
    for desired in (True, False, False, False):
        transport.step(world, 0.020, desired)
    pressed = [(a, b) for a, b, down in world.chunks if down]
    assert pressed[0][0] == pytest.approx(0.030)
    assert pressed[-1][1] == pytest.approx(0.050)
    assert len(pressed) == 2
    assert world.t == pytest.approx(0.080)


@pytest.mark.parametrize(
    ("start_t", "edge_at", "apply_edge"),
    [(2.997, 2.999, True), (2.989, nextafter(3.0, 0.0), True), (2.997, 3.0, False), (2.997, 3.002, False)],
)
def test_transport_clips_world_step_and_ignores_edges_at_or_after_deadline(start_t, edge_at, apply_edge):
    physics = WorldConfig(start_vx_px_s=1000, max_vx_px_s=1000, vx_ramp_px_per_m=0, max_episode_s=3.0)
    world = SimWorld(
        (), (SimObstacle("laser", 20, 40, 540, 552),), (),
        (SimCollectible(1, "gold_coin", 32, 42, 536, 546),),
        world_cfg=physics,
    )
    world.t = start_t
    world.world_x = (start_t - 2.997) * physics.start_vx_px_s
    transport = _Transport(edge_at - world.t, deadline_s=physics.max_episode_s)

    transport.step(world, 0.020, True)

    assert world.t == 3.0
    assert world.death_cause == "time_limit"
    assert world.world_x == pytest.approx(3.0)
    assert world.damage_hits == world.coins == 0
    assert bool(world.jumps) is apply_edge
    assert transport.applied is apply_edge


def test_transport_keeps_edge_for_tick_after_rounding_up_near_deadline():
    physics = WorldConfig(max_episode_s=3.0)
    world = SimWorld((), (), (), world_cfg=physics)
    world.t = 2.989
    edge_at = nextafter(physics.max_episode_s, 0.0)
    tick_s = edge_at - world.t
    transport = _Transport(tick_s, deadline_s=physics.max_episode_s)

    transport.step(world, tick_s, True)

    assert world.t == edge_at
    assert not world.done
    assert world.jumps == 0
    assert tuple(transport.pending) == ((edge_at, True),)

    transport.step(world, tick_s, True)

    assert world.t == physics.max_episode_s
    assert world.done and world.death_cause == "time_limit"
    assert world.jumps == 1


def test_transport_finishes_when_world_substeps_round_below_deadline():
    physics = WorldConfig(max_episode_s=3.0)
    world = SimWorld((), (), (), world_cfg=physics)
    world.t = 2.986  # Four equal substeps would otherwise end just below 3.0.
    transport = _Transport(0, deadline_s=physics.max_episode_s)

    transport.step(world, 0.020, False)

    assert world.t == 3.0
    assert world.done and world.death_cause == "time_limit"


def test_closed_loop_pairs_are_deterministic_with_disjoint_splits():
    args = {
        "scenes": ("long_cliff",),
        "fps_values": (42,),
        "transport_values": (20,),
        "variants": (VARIANTS[0], VARIANTS[2]),
        "lamp_mode": "active",
        "rush_mode": "shadow",
    }
    results = evaluate_timing(AppConfig(), **args)
    assert results["planning"] == {"lamp": "active", "rush": "shadow", "lamp_library": "visible_only"}
    assert results == evaluate_timing(AppConfig(), **args)
    report = results["simulation"]
    assert set(report["train"]["seeds"]).isdisjoint(report["holdout"]["seeds"])
    for split in report.values():
        baseline = split["totals"]["configured"]
        candidate = split["totals"]["hold_half"]
        assert baseline["n"] == candidate["n"] == 2 * len(split["seeds"])
        for total, loss, rescue in (
            ("completed", "success_lost", "success_rescued"),
            ("safe_landing_episodes", "safe_landing_lost", "safe_landing_rescued"),
        ):
            assert baseline[loss] == baseline[rescue] == 0
            assert candidate[total] == baseline[total] - candidate[loss] + candidate[rescue]


def test_active_laser_handoff_can_lose_safe_landing_when_tap_jitter_is_disabled():
    track = ScenarioTrack(
        "laser_handoff", (), (SimObstacle("laser", 266, 1442, 539, 552),),
        (SimChandelier(1, 405, 551), SimChandelier(2, 1157, 1303)), (), 1442,
    )
    physics = WorldConfig(
        sim_fps=42, start_vx_px_s=754, max_vx_px_s=754, max_episode_s=2.6,
        grapple_lag_s=0.042, swing_detach_rel_x=-95, swing_launch_vy_px_s=-1000,
    )
    variants = {variant.name: variant for variant in VARIANTS}
    outcomes = {
        name: _run(AppConfig(), track, 1021, physics, 0.0, 0, False, variants[name], ("active", "shadow"))
        for name in ("configured", "all_off", "hold_half", "hold_off", "tap_off")
    }
    for name in ("configured", "hold_half", "hold_off"):
        assert outcomes[name].lamp_applied_frames == 1
        assert outcomes[name].safe_landing
    for name in ("all_off", "tap_off"):
        assert outcomes[name].lamp_applied_frames == 0
        assert outcomes[name].completed and outcomes[name].damage == 1


def test_clip_confirmed_response_uses_original_images_and_action_frame_clock(tmp_path, monkeypatch):
    frames = []
    trace = []
    for idx, y in enumerate((90, 90, 90, 88, 76, 66, 64)):
        t = f"{idx * 0.02:.6f}"
        name = f"{idx}.png"
        canvas = np.full((720, 1280, 3), y, np.uint8)
        ok, encoded = cv2.imencode(".png", canvas)
        assert ok
        (tmp_path / name).write_bytes(encoded.tobytes())
        frames.append((idx, t, "9", name, "1", ""))
        trace.append((idx, t, "playing", int(idx == 2), int(idx == 0 or 2 <= idx < 5), "jump_cliff" if idx == 2 else "hold"))

    tables = {
        "frames.csv": (("idx", "t", "grab_ms", "filename", "foreground", "skipped"), frames),
        "bot_trace.csv": (("idx", "t", "game_state", "grounded", "space_down", "reason"), trace),
        "inputs.csv": (
            ("t", "device", "key", "event", "injected"),
            [
                ("0.000000", "keyboard", "space", "down", "1"),
                ("0.020000", "keyboard", "space", "up", "1"),
                ("0.040000", "keyboard", "space", "down", "1"),
                ("0.100000", "keyboard", "space", "up", "1"),
            ],
        ),
    }
    (tmp_path / "meta.json").write_text(
        json.dumps({"run_stats": {"frame_timing": {"effective_fps": 49.1}}}), encoding="utf-8",
    )
    for filename, (header, body) in tables.items():
        with (tmp_path / filename).open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows([header, *body])

    def analyze(_, image):
        y = int(image[0, 0, 0])
        return SimpleNamespace(state=GameState.PLAYING, is_transition=False,
                               player=SimpleNamespace(bbox=BBox(420, y - 5, 450, y + 5)))

    monkeypatch.setattr("coinrush.sim.timing_recordings.VisionDetector.analyze", analyze)
    result = evaluate_recording(tmp_path, VisionConfig())
    assert result["run_frame_timing"]["effective_fps"] == 49.1
    assert result["clip_inputs"]["clock"] == "frame_capture_end_proxy"
    assert result["clip_inputs"]["space_edges"] == 4
    assert result["clip_inputs"]["matched_space_edges"] == 3
    response = result["image_jump_response"]
    assert response["confirmed_jumps"] == response["eligible_jumps"] == 1
    assert response["windows"][0]["first_rise_idx"] == 4
    assert response["windows"][0]["last_below_threshold_ms"] == pytest.approx(20)
    assert response["windows"][0]["first_rise_ms"] == pytest.approx(40)

    (tmp_path / "3.png").unlink()
    response = evaluate_recording(tmp_path, VisionConfig())["image_jump_response"]
    assert response["eligible_jumps"] == 1
    assert response["confirmed_jumps"] == 0
