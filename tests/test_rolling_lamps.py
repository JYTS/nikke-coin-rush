from dataclasses import replace
from types import SimpleNamespace

import pytest

from coinrush.bot.cliff_actions import CliffAction, CliffActionPlan
from coinrush.bot.cliff_route import CliffPlan
from coinrush.bot.lamp_layout import LampFeature, LampSample
from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.rolling_lamp_eval import _prior_layouts, _round_cutoff
from coinrush.bot.rolling_lamps import HistoricalHooks, configure_lamp_policy
from coinrush.bot.run_stats import CliffPlanningStats
from coinrush.bot.success_routes import (
    ObservedRoute,
    RouteAction,
    RouteCheckpoint,
    RouteEvidence,
    RouteQuery,
    SuccessRouteIndex,
)
from coinrush.bot.tracker import TrackedState
from coinrush.config import load_config
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, PlayerState

VISION = VisionConfig()
CUTOFF = "20261215-220000"


def _frame(t, *, edge=505, bank=1100, target=380, speed=600, grounded=True):
    anchor = VISION.ref_player_x + target if target is not None else None
    lamps = () if anchor is None else (Chandelier(BBox(anchor - 55, 248, anchor + 55, 310), anchor, 290, target),)
    y = 552 if grounded else 430
    p = FramePerception(
        GameState.PLAYING, 1.0, PlayerState(True, BBox(405, y - 60, 480, y), y, grounded, False),
        grounded, (CliffSegment(edge, bank),), max(0, edge - VISION.ref_player_x), (), lamps, (), 0,
    )
    return TrackedState(t, p, speed, y, 0 if grounded else 230, grounded, lamps)


def _routes(ts, *, shot_distances=(225, 230, 235)):
    query = RouteQuery.from_tracked(ts, "approach", vision=VISION)
    assert query is not None
    routes = []
    for i, distance in enumerate(shot_distances):
        shot_t = round((380 - distance) / 600, 4)
        routes.append(ObservedRoute(
            f"run-20261215-21595{i}", "cliff-001", "landed", (RouteCheckpoint(0.0, query),),
            (RouteAction("jump", 0.03, 552, 0, 380), RouteAction("jump_release", 0.12, 450, 0, 330),
             RouteAction("hook", shot_t, 430, 200, distance, unique_visible_target=True),
             RouteAction("release", 0.50, 400, -300, None)),
            RouteEvidence(("tail",), True, True, 0.9, 1.1, (shot_t,), 0.9, (), "sustained_landing"),
        ))
    return tuple(routes)


def test_approach_queries_before_any_plan_and_projects_to_current_airborne_clock():
    start = _frame(10)
    old = _routes(start)
    future = replace(old[0], run_id=f"run-{CUTOFF}-2", outcome="fell")
    history = HistoricalHooks(VISION, SuccessRouteIndex((*old, future)))
    history.start_run(CUTOFF)
    history.observe(start)
    assert history.queries == {"approach": 1}
    assert history.trusted == {"approach": 1}
    assert history.confirmed(CliffAction("hook", 0.25, 0.25, 380))
    history.note_dispatch(10, ActionDecision(True, "JUMP_TAP", "jump_cliff"),
                          space_pressed=True, space_released=False)

    # A cached approach result must survive takeoff while the same currently
    # visible light moves. The switch to first_hook never reuses the old clock.
    history.observe(_frame(10.08, edge=455, bank=1050, target=330, speed=650, grounded=False))
    airborne = _frame(10.16, edge=400, bank=995, target=275, speed=700, grounded=False)
    history.observe(airborne)
    assert history.queries == {"approach": 1, "first_hook": 2}
    corrected = CliffAction("hook", 0.065, 0.065, 275)
    assert history.confirmed(corrected)
    assert not history.confirmed(CliffAction("hook", 0.25, 0.25, 275))
    assert not history.confirmed(CliffAction("hook", 0.065, 0.065, 380))
    cached = history(airborne, "first_hook", None)
    assert cached.matches(corrected)

    # Holding a cached selector across invisibility or interruption cannot
    # revive the saved target.
    history.observe(_frame(10.20, edge=372, bank=967, target=None, speed=700, grounded=False))
    assert not cached.matches(corrected)
    history.interrupt()
    assert not cached.matches(corrected)


def test_historical_hint_rejects_failed_neighbours_bad_cutoff_and_disagreement():
    start = _frame(10)
    old = _routes(start)
    for cutoff, routes in (
        ("unknown", old),
        (CUTOFF, (*old, replace(old[0], route_id="cliff-002", outcome="fell"))),
        (CUTOFF, _routes(start, shot_distances=(175, 230, 280))),
        ("20261215-215952", old),
    ):
        history = HistoricalHooks(VISION, SuccessRouteIndex(routes))
        history.start_run(cutoff)
        history.observe(start)
        assert not history.trusted
        assert not history.confirmed(CliffAction("hook", 0.25, 0.25, 380))


def test_rolling_policy_ranks_only_the_existing_physical_options():
    ts = _frame(10)
    history = HistoricalHooks(VISION, SuccessRouteIndex(_routes(ts)))
    policy = BotPolicy()
    assert configure_lamp_policy(policy, VISION, None, mode="shadow", strategy="rolling", history=history)
    history.start_run(CUTOFF)
    history.observe(ts)
    early = CliffActionPlan((CliffAction("hook", 0.10, 0.12, 380),))
    aligned = CliffActionPlan((CliffAction("hook", 0.25, 0.27, 380),))
    frame = SimpleNamespace(ts=ts, forecast=SimpleNamespace(speed_px_s=600.0))
    assert policy._cliff_actions._select(frame, [early], "approach", None) is early
    assert policy._cliff_actions._select(frame, [early, aligned], "approach", None) is aligned
    history.interrupt()
    assert policy._cliff_actions._select(frame, [early, aligned], "approach", None) is early


def test_rolling_release_counts_only_observed_space_up_and_keeps_block_examples():
    stats = CliffPlanningStats("active", 1.0)
    decision = ActionDecision(False, "AIRBORNE", "grapple_release")
    plan = CliffPlan("release", "shore", "rolling_shore_release", applied=True)
    stats.observe(1.2, plan, decision, space_down=False, space_pressed=False,
                  space_released=True, interruption=None)
    stats.observe(1.3, plan, decision, space_down=True, space_pressed=False, interruption=None)
    stats.observe(1.4, plan, decision, space_down=False, space_pressed=False, interruption="focus_lost")
    summary = stats.summary()
    assert summary["actions"]["release"] == {"suggested_frames": 3, "suggested_episodes": 1, "executed": 1}
    assert summary["actions"]["hook"]["executed"] == 0
    assert summary["blocked"]["release"] == 2
    assert summary["blocked_reasons"] == {"release_failed": 1, "focus_lost": 1}


def test_observed_rolling_shore_release_is_not_credited_for_a_later_ordinary_release():
    stats = CliffPlanningStats("active", 1.0)
    proposal = CliffPlan("release", "shore", "rolling_shore_release")
    stats.observe(1.2, proposal, ActionDecision(True, "GRAPPLING", "grapple_hold"),
                  space_down=True, space_pressed=False, interruption=None)
    stats.observe(1.3, None, ActionDecision(False, "AIRBORNE", "grapple_release"),
                  space_down=False, space_pressed=False, space_released=True, interruption=None)
    assert stats.summary()["actions"]["release"] == {
        "suggested_frames": 1, "suggested_episodes": 1, "executed": 0,
    }


@pytest.mark.parametrize(("value", "strategy"), [("", "route"), ('"rolling"', "rolling"), ('"ROLLING"', "route")])
def test_rolling_strategy_requires_explicit_config(tmp_path, value, strategy):
    config = tmp_path / "bot.toml"
    config.write_text("[bot]\n" + (f"lamp_strategy = {value}\n" if value else ""), encoding="utf-8")
    assert load_config(config).bot.lamp_strategy == strategy


def test_replay_cutoff_requires_start_evidence_and_excludes_late_or_invalid_layouts():
    cutoff = "20261215-210130"
    run = "run-20261215-210200"
    assert _round_cutoff(cutoff, run, None) is None
    assert _round_cutoff(cutoff, run, "20261215-210000") is None
    assert _round_cutoff(cutoff, run, "20261215-210201") is None
    assert _round_cutoff(cutoff, run, "20260231-210140") is None
    assert _round_cutoff(cutoff, run, "20261215-210140") == cutoff

    feature = LampFeature(90, 309, frozenset(), frozenset())
    ids = ("run-20261215-210129", "run-20261215-210130-2", "run-20261215-210131",
           "run-20260231-210129", "unknown")
    samples = tuple(LampSample(run_id, feature, "single", None, None) for run_id in ids)
    assert _prior_layouts(samples, cutoff) == samples[:1]
