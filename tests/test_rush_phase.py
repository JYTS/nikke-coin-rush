from __future__ import annotations

import math
from dataclasses import replace

import pytest

from coinrush.bot.rush_phase import RushPhaseTracker
from coinrush.bot.tracker import TrackedState
from coinrush.vision.types import (
    BBox,
    Chandelier,
    Collectible,
    FramePerception,
    GameState,
    PlayerState,
)

_ROWS = (322, 360, 399, 437, 476)
_WORD = (31, 20, 22, 9, 0, 30, 1, 1, 30, 0, 9, 21, 21, 18, 0, 31, 4, 4, 31, 0)
_PITCH = 38.6
_PERIOD = _PITCH * 20


def _coin(x: float, y: int, kind: str = "gold_coin") -> Collectible:
    cx = round(x)
    return Collectible(kind, BBox(cx - 15, y - 15, cx + 15, y + 15))


def _word(
    h_x: float,
    *,
    letters: str = "RUSH",
    noise: int = 0,
    hide: frozenset[tuple[int, int]] = frozenset(),
    dense: frozenset[int] = frozenset(),
) -> tuple[Collectible, ...]:
    h_x = 445 + (h_x - 445) % _PERIOD
    coins = []
    for col in range(-40, 41):
        slot = col % 20
        is_letter = "RUSH"[slot // 5] in letters
        mask = 31 if slot in dense else _WORD[slot] if is_letter else 0
        x = h_x + (col - 16.5) * _PITCH
        if not 374 <= x <= 906:
            continue
        for row, y in enumerate(_ROWS):
            jitter = ((11 * col + 5 * row + noise) % 7 - 3) if noise else 0
            if mask & (16 >> row) and (slot, row) not in hide:
                coins.append(_coin(x + jitter, y))
    return tuple(coins)


def _lamp(x: float, *, width: int = 146, y: int = 252, height: int = 78) -> Chandelier:
    left = round(x - width / 2)
    box = BBox(left, y, left + width, y + height)
    return Chandelier(box, box.cx, float(box.y2), box.cx - 445)


def _tracked(
    t: float,
    coins: tuple[Collectible, ...] = (),
    lamps: tuple[Chandelier, ...] = (),
    *,
    is_rush: bool = True,
    transition: bool = False,
    ending: bool = False,
    state: GameState = GameState.PLAYING,
    valid_lamps: tuple[Chandelier, ...] | None = None,
) -> TrackedState:
    p = FramePerception(
        state=state,
        hp_ratio=1.0,
        player=PlayerState(True, BBox(425, 480, 465, 540), 540.0, True, False),
        has_ground_under_player=True,
        cliffs=(),
        next_cliff_dist_px=None,
        obstacles=(),
        chandeliers=lamps,
        collectibles=coins,
        infer_ms=0.0,
        is_rush=is_rush,
        is_transition=transition,
        rush_ending=ending,
    )
    return TrackedState(
        t=t,
        perception=p,
        vx_px_s=680.0,
        eff_feet_y=540.0,
        vy_px_s=0.0,
        grounded=True,
        valid_chandeliers=lamps if valid_lamps is None else valid_lamps,
    )


@pytest.mark.parametrize(("fps", "speed"), [(15, 720), (24, 1140), (60, 980), (60, 1030), (120, 1280)])
def test_tracks_full_cycles_at_different_frame_rates(fps: int, speed: int) -> None:
    tracker = RushPhaseTracker()
    outputs = []
    for frame in range(round(1.7 * fps)):
        t = frame / fps
        h_x = 811 - speed * t
        result = tracker.update(_tracked(t, _word(h_x, noise=frame + 1)))
        if frame < 2:
            assert result is None
        if result is None:
            continue
        outputs.append(result)
        truth = (h_x - 445) % _PERIOD
        error = (result.target_px - truth + _PERIOD / 2) % _PERIOD - _PERIOD / 2
        assert abs(error) < 9
        assert result.period_px == pytest.approx(773)
        if t >= 0.57:
            assert result.speed_px_s == pytest.approx(speed, abs=22)
        assert result.support >= 3
        assert result.visible_lamp is None
    assert len(outputs) >= 0.85 * round(1.7 * fps)
    assert sum(result.age_s == 0 for result in outputs) >= 0.80 * round(1.7 * fps)
    assert any(result.target_px > 455 for result in outputs)


@pytest.mark.parametrize("letter", ["U", "S"])
def test_isolated_clear_letter_predicts_h_outside_the_playfield(letter: str) -> None:
    tracker = RushPhaseTracker(450)
    for t in (0.0, 0.024, 0.057, 0.095):
        h_x = 1030 - 980 * t
        noise = (_coin(588, 418), _coin(722, 360, "silver_coin"), _coin(540, 501))
        result = tracker.update(_tracked(t, _word(h_x, letters=letter) + noise))
    assert result is not None
    assert result.source == f"coins:{letter}"
    assert result.target_px == pytest.approx(h_x - 450, abs=3)
    assert result.target_px > 455
    assert result.visible_lamp is None


def test_dense_neighbor_and_occluded_h_top_do_not_prevent_matching() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.018, 0.042, 0.064):
        h_x = 765 - 1020 * t
        coins = _word(
            h_x,
            hide=frozenset({(15, 0), (18, 0), (16, 2), (15, 1)}),
            dense=frozenset({7, 8, 9, 10, 11}),
        )
        lamp = _lamp(h_x)
        result = tracker.update(_tracked(t, coins, (lamp,)))
    assert result is not None
    assert result.source.startswith("coins:")
    assert result.target_px == pytest.approx(h_x - 445, abs=4)
    assert result.visible_lamp is lamp


def test_only_returns_a_current_matching_visual_lamp() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.042):
        x = 780 - 980 * t
        lamp = _lamp(x)
        result = tracker.update(_tracked(t, _word(x), (lamp,)))
    assert result is not None
    assert result.visible_lamp is lamp

    t = 0.064
    x = 780 - 980 * t
    malformed = (
        _lamp(x, width=88),
        _lamp(x, y=194),
        _lamp(x, height=44),
        replace(_lamp(x), anchor_y=258.0),
        _lamp(x + 26),
    )
    result = tracker.update(_tracked(t, _word(x), malformed))
    assert result is not None
    assert result.visible_lamp is None

    t = 0.084
    x = 780 - 980 * t
    result = tracker.update(_tracked(t, _word(x), (_lamp(x),), valid_lamps=()))
    assert result is not None
    assert result.visible_lamp is None


def test_clipped_lamp_is_not_returned_even_when_h_is_confirmed() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.042):
        x = 896 - 980 * t
        lamp = _lamp(x, width=2 * (908 - round(x)))
        result = tracker.update(_tracked(t, _word(x), (lamp,)))
    assert result is not None
    assert result.target_px == pytest.approx(x - 445, abs=3)
    assert 105 <= lamp.bbox.w <= 165
    assert result.visible_lamp is None


def test_coasts_across_a_passed_h_then_expires_and_reacquires() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.044):
        result = tracker.update(_tracked(t, _word(530 - 980 * t), (_lamp(530 - 980 * t),)))
    assert result is not None

    bridge = tracker.update(_tracked(0.108))
    assert bridge is not None
    assert bridge.source == "coast"
    assert bridge.age_s == pytest.approx(0.064)
    assert bridge.support == result.support
    assert bridge.target_px == pytest.approx((530 - 980 * 0.108 - 445) % _PERIOD, abs=5)
    assert bridge.visible_lamp is None
    assert tracker.update(_tracked(0.175)) is None
    assert tracker.update(_tracked(0.200, _word(750))) is None
    assert tracker.update(_tracked(0.220, _word(730.4))) is None
    reacquired = tracker.update(_tracked(0.242, _word(708.84)))
    assert reacquired is not None
    assert reacquired.support == 3
    assert reacquired.age_s == 0.0


def test_conflicting_phase_is_ignored_and_good_coins_resume_direct_tracking() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.04):
        result = tracker.update(_tracked(t, _word(810 - 980 * t)))
    assert result is not None
    bridged = tracker.update(_tracked(0.06, _word(810 - 980 * 0.06 + 170)))
    assert bridged is not None
    assert bridged.source == "coast"
    assert bridged.support == result.support
    assert bridged.target_px == pytest.approx(810 - 980 * 0.06 - 445, abs=4)
    direct = tracker.update(_tracked(0.085, _word(810 - 980 * 0.085)))
    assert direct is not None
    assert direct.age_s == 0.0
    assert direct.support == result.support + 1


@pytest.mark.parametrize(
    "gate",
    [
        {"is_rush": False},
        {"transition": True},
        {"ending": True},
        {"state": GameState.PAUSED},
        {"state": GameState.SETTLEMENT},
    ],
)
def test_inactive_frames_clear_phase_immediately(gate: dict[str, object]) -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.04, 0.06):
        result = tracker.update(_tracked(t, _word(780 - 980 * t)))
    assert result is not None
    for t in (0.08, 0.10, 0.12):
        assert tracker.update(_tracked(t, _word(780 - 980 * t), **gate)) is None
    assert tracker.update(_tracked(0.14, _word(620))) is None


@pytest.mark.parametrize("restart_t", [-1.0, 0.042, 0.451])
def test_timestamp_discontinuity_requires_fresh_support(restart_t: float) -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.018, 0.042):
        result = tracker.update(_tracked(t, _word(780 - 980 * t)))
    assert result is not None
    assert tracker.update(_tracked(restart_t, _word(735))) is None
    assert tracker.update(_tracked(restart_t + 0.021, _word(713))) is None
    fresh = tracker.update(_tracked(restart_t + 0.044, _word(690)))
    assert fresh is not None
    assert fresh.support == 3


def test_focus_reset_and_nonfinite_timestamp_discard_previous_round() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.045):
        result = tracker.update(_tracked(t, _word(785 - 980 * t)))
    assert result is not None
    tracker.reset()
    assert tracker.update(_tracked(3.0, _word(699))) is None
    assert tracker.update(_tracked(3.02, _word(679))) is None
    assert tracker.update(_tracked(float("nan"), _word(664))) is None
    assert tracker.update(_tracked(3.04, _word(646))) is None


@pytest.mark.parametrize("scenario", ["dense", "rows", "false_h", "stationary", "backward"])
def test_rejects_uninformative_coin_patterns_and_motion(scenario: str) -> None:
    tracker = RushPhaseTracker()
    for frame in range(25):
        t = frame / 60
        x = 800 - 980 * t
        if scenario == "dense":
            coins = _word(x, letters="", dense=frozenset(range(20)))
        elif scenario == "rows":
            coins = tuple(_coin(x + i * _PITCH, y) for i in range(-12, 12) for y in (399, 437))
        elif scenario == "false_h":
            coins = _word(x, letters="", dense=frozenset({15, 16, 17, 18}))
        elif scenario == "stationary":
            coins = _word(770)
        else:
            coins = _word(575 + 980 * t)
        assert tracker.update(_tracked(t, coins, (_lamp(x),))) is None


def test_ordinary_stretch_never_examines_collectibles() -> None:
    class UntouchableCoins(tuple):
        def __iter__(self):
            pytest.fail("normal mode accessed the coin observations")

    tracker = RushPhaseTracker()
    assert tracker.update(_tracked(0.0, UntouchableCoins(), is_rush=False)) is None


def test_acquisition_requires_consecutive_direct_matches() -> None:
    tracker = RushPhaseTracker()
    for frame in range(7):
        t = frame * 0.02
        coins = _word(800 - 980 * t) if frame % 2 == 0 else ()
        assert tracker.update(_tracked(t, coins)) is None
    assert tracker.update(_tracked(0.14, _word(800 - 980 * 0.14))) is None
    result = tracker.update(_tracked(0.16, _word(800 - 980 * 0.16)))
    assert result is not None
    assert result.support == 3


def test_speed_recalibrates_from_the_scrolling_coins() -> None:
    tracker = RushPhaseTracker()
    x = 820.0
    estimates = {}
    for frame in range(145):
        t = frame / 80
        result = tracker.update(_tracked(t, _word(x)))
        if result is not None:
            estimates[frame] = result.speed_px_s
        velocity = 980 if t < 0.5 else 1250 if t < 1.125 else 730
        x -= velocity / 80

    assert len(estimates) >= 140
    assert estimates[38] == pytest.approx(980, abs=12)
    assert estimates[72] == pytest.approx(1250, abs=45)
    assert estimates[116] == pytest.approx(730, abs=40)
    assert estimates[144] == pytest.approx(730, abs=12)


def test_dense_offset_grid_does_not_hide_a_clean_u() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.04):
        shift = 980 * t
        u_x = 686 - shift
        h_x = u_x + 11.5 * _PITCH
        dense = tuple(
            _coin(512.075 + column * _PITCH - shift, y)
            for column in range(4)
            for y in _ROWS
        )
        result = tracker.update(_tracked(t, _word(h_x, letters="U") + dense))
    assert result is not None
    assert result.source == "coins:U"
    assert result.target_px == pytest.approx(h_x - 445, abs=3)
    assert result.target_px > 600


def test_lamp_is_clipped_at_the_actual_right_limit() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.042):
        x = 847.16 - 980 * t
        result = tracker.update(replace(_tracked(t, _word(x)), obstacle_right_limit_x=856))
    assert result is not None

    t = 0.06
    x = 847.16 - 980 * t
    lamp = _lamp(x, width=2 * (856 - round(x)) + 20)
    clipped_box = replace(lamp.bbox, x2=856)
    clipped = replace(lamp, bbox=clipped_box, anchor_x=clipped_box.cx)
    tracked = _tracked(t, _word(x), (clipped,))
    result = tracker.update(replace(tracked, obstacle_right_limit_x=856))
    assert result is not None
    assert 105 <= clipped.bbox.w <= 165
    assert abs(clipped.bbox.cx - x) < 16
    assert result.visible_lamp is None


def test_lamp_behind_the_player_cannot_match_a_front_target() -> None:
    tracker = RushPhaseTracker()
    for t in (0.0, 0.02, 0.042):
        x = 491.16 - 980 * t
        behind = _lamp(440, width=120)
        result = tracker.update(_tracked(t, _word(x), (behind,)))
    assert result is not None
    assert result.target_px == pytest.approx(5, abs=2)
    assert result.visible_lamp is None


def test_render_step_jitter_does_not_drive_short_window_speed_swings() -> None:
    tracker = RushPhaseTracker()
    stable = []
    short_window = []
    for frame in range(100):
        t = frame / 50
        x = 811 - 980 * math.floor((t + 1e-9) * 30) / 30
        result = tracker.update(_tracked(t, _word(x)))
        if result is None:
            continue
        stable.append(result.speed_px_s)
        if result.age_s == 0:
            expected = (x - 445) % _PERIOD
            error = (result.target_px - expected + _PERIOD / 2) % _PERIOD - _PERIOD / 2
            assert abs(error) < 3
        if frame >= 7:
            older_t = (frame - 7) / 50
            older_x = 811 - 980 * math.floor((older_t + 1e-9) * 30) / 30
            short_window.append((older_x - x) / (t - older_t))
    assert len(stable) >= 94
    assert max(abs(speed - 980) for speed in stable) < 45
    assert max(stable) - min(stable) < 0.25 * (max(short_window) - min(short_window))


def test_identical_frames_do_not_extend_a_locked_phase() -> None:
    tracker = RushPhaseTracker()
    for frame in range(6):
        t = frame / 50
        coins = _word(780 - 980 * t)
        result = tracker.update(_tracked(t, coins))
    assert result is not None
    support = result.support

    bridged = tracker.update(_tracked(0.12, coins))
    assert bridged is not None
    assert bridged.age_s == pytest.approx(0.02)
    assert bridged.support == support
    assert tracker.update(_tracked(0.23, coins)) is None
    assert tracker.update(_tracked(0.25, coins)) is None
    assert tracker.update(_tracked(0.27, coins)) is None


@pytest.mark.parametrize("speed", [1280, 1400])
def test_fast_double_render_steps_are_kept_in_the_speed_fit(speed: int) -> None:
    tracker = RushPhaseTracker()
    output_after_lock = []
    delayed = 0
    for frame in range(96):
        t = frame / 24
        shown_at = math.floor((t + 1e-9) * 30) / 30
        x = 811 - speed * shown_at
        result = tracker.update(_tracked(t, _word(x, noise=frame + 1)))
        if t >= 1.0:
            assert result is not None
            if result.age_s:
                delayed += 1
                assert result.age_s == pytest.approx(1 / 24)
                assert result.source == "coast"
            else:
                expected = (x - 445) % _PERIOD
                error = (result.target_px - expected + _PERIOD / 2) % _PERIOD - _PERIOD / 2
                assert abs(error) < 3
            output_after_lock.append(result.speed_px_s)
    assert 0 < delayed <= 18
    assert max(abs(estimate - speed) for estimate in output_after_lock) < 35


def test_single_column_phase_error_is_not_a_confirmed_render_step() -> None:
    tracker = RushPhaseTracker()
    for frame in range(7):
        t = frame / 24
        x = 811 - 980 * t
        offset = _PITCH if frame == 4 else 0
        result = tracker.update(_tracked(t, _word(x - offset)))
        if frame >= 2:
            assert result is not None
            assert result.target_px == pytest.approx(x - 445, abs=4)
            assert result.speed_px_s == pytest.approx(980, abs=12)
            assert result.age_s == pytest.approx(1 / 24 if offset else 0.0)
