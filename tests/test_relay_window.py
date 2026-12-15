from dataclasses import replace
import random

import pytest

from coinrush.sim.cliff_search import CliffCase, Hook, _SearchWorld
from coinrush.sim.relay_window import compare_relay_frames


_FRAME_S = 0.025
_HORIZON = (_FRAME_S,) * 10


def _free_flight(second_lag_ms: int) -> _SearchWorld:
    case = CliffCase("synthetic-relay", 300, (0, 800), 40, 760, 230)
    world = _SearchWorld(case, random.Random(0))
    world._wcfg = replace(
        world._wcfg, hand_dx_px=45.0, hand_dy_px=31.0, claw_slope=1.19,
        second_grapple_lag_s=second_lag_ms / 1000,
    )
    world.world_x = 1480.0
    world.frame = 78
    world.t = 1.95
    world.player_y = 375.0
    world.player_vy = 835.0
    world.on_ground = False
    world.grapples = 1
    world.hooks.append(Hook(world.tick(), "caught", world.tick(), 1))
    return world


@pytest.mark.parametrize(
    ("lag_ms", "expected"),
    [(14, ("whiff", "target_caught")), (44, ("target_caught", "ended"))],
)
def test_same_visible_pose_can_require_opposite_second_hook_timing(lag_ms, expected):
    world = _free_flight(lag_ms)
    original = world.tick()
    original_rng = world._noise_rng.getstate()

    now, wait = compare_relay_frames(world, 2, _HORIZON)

    assert (now.outcome, wait.outcome) == expected
    assert (now.input_frame, wait.input_frame) == (78, 79)
    caught = now if now.outcome == "target_caught" else wait
    assert caught.hook.lamp_id == 2
    assert caught.hook.pressed.frame == caught.input_frame
    if lag_ms == 44:
        assert wait.hook.pressed.frame == 79
    assert world.tick() == original
    assert world._noise_rng.getstate() == original_rng
    assert world.grapples == len(world.hooks) == 1
    assert world.grapple_phase == "IDLE"
    assert not world.prev_space_down


@pytest.mark.parametrize(
    ("cooldown", "held", "expected"),
    [(0.020, False, "too_early"), (0.0, True, "key_held")],
)
def test_now_respects_cooldown_and_rising_edge(cooldown, held, expected):
    world = _free_flight(14)
    world.prev_space_down = held

    now, wait = compare_relay_frames(world, 2, _HORIZON, cooldown_s=cooldown)

    assert now.outcome == expected
    assert now.hook is None
    assert wait.outcome == "target_caught"
    assert world.prev_space_down is held


def test_short_horizon_reports_pending_and_holding_first_lamp_is_ineligible():
    world = _free_flight(14)

    now, wait = compare_relay_frames(world, 2, (_FRAME_S, _FRAME_S))
    assert now.outcome == wait.outcome == "pending"

    world.grapple_phase = "ATTACHED"
    with pytest.raises(ValueError, match="free-flight"):
        compare_relay_frames(world, 2, _HORIZON)
