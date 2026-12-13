import pytest

from coinrush.bot import BotConfig, BotPolicy
from coinrush.bot.pickup_stats import PickupStats
from coinrush.sim.physics import NoiseProfile, SimCliff, SimCollectible, WorldConfig
from coinrush.sim.scenarios import ScenarioTrack
from coinrush.sim.scoring import simulate_scoring_episode
from coinrush.vision.types import BBox, Chandelier, Collectible
from tests.test_bot_policy import _perc, _ts
from tests.test_pickup_stats import _frame


def test_pickup_jump_uses_speed_and_projected_collectible_overlap() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    blueprint = Collectible(kind="blueprint", bbox=BBox(510, 360, 535, 382))
    perception = _perc(collectibles=(blueprint,))

    assert BotPolicy(cfg).step(_ts(1.0, perception, vx=560.0)).reason == "jump_pickup"
    assert BotPolicy(cfg).step(_ts(1.0, perception, vx=850.0)).reason == "hold_none"

    # A more distant cliff still reserves time for the next jump at high speed.
    chocolate = Collectible(kind="chocolate", bbox=BBox(535, 425, 555, 450))
    ledge = _perc(next_cliff_dist_px=460.0, collectibles=(chocolate,))
    assert BotPolicy(cfg).step(_ts(1.0, ledge, vx=560.0)).reason == "jump_pickup"
    assert BotPolicy(cfg).step(_ts(1.0, ledge, vx=850.0)).reason == "hold_none"


@pytest.mark.parametrize("competing", (False, True))
def test_pickup_attempt_tracks_the_unique_ballistic_target(competing: bool) -> None:
    cfg = BotConfig(enable_human_jitter=False)
    policy = BotPolicy(cfg)
    stats = PickupStats(cfg, ref_x=445)
    blueprint = Collectible(kind="blueprint", bbox=BBox(555, 320, 590, 344))
    # This chocolate is inside the old window but the tap cannot rise in time.
    chocolate = Collectible(kind="chocolate", bbox=BBox(502, 346, 520, 360))
    if competing:
        chocolate = Collectible(kind="chocolate", bbox=BBox(525, 415, 550, 437))
    frame = _perc(collectibles=(chocolate, blueprint))
    takeoff = _ts(1.0, frame, vx=560.0)
    decision = policy.step(takeoff)
    assert decision.reason == "jump_pickup"
    assert decision.pickup_target == (None if competing else blueprint)

    stats.observe(
        1.0, takeoff, decision.reason, pressed=True, canvas=_frame(0), pickup_target=decision.pickup_target,
    )
    advanced = tuple(
        Collectible(item.kind, BBox(item.bbox.x1 - 22, item.bbox.y1, item.bbox.x2 - 22, item.bbox.y2))
        for item in frame.collectibles
    )
    stats.observe(1.04, _ts(1.04, _perc(collectibles=advanced), vx=560.0), "", False, _frame(1))
    stats.interrupt("stopped")
    items = stats.summary(None)["items"]
    assert items["blueprint"]["visible"] == items["chocolate"]["visible"] == 1
    assert items["blueprint"]["attempted"] == int(not competing)
    assert items["chocolate"]["attempted"] == 0
    assert items["blueprint"]["confirmed"] == items["chocolate"]["confirmed"] == 0


def test_normal_coin_jump_uses_net_settlement_value() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    coin = Collectible(kind="gold_coin", bbox=BBox(548, 410, 570, 432))
    elevated_silver = (
        Collectible(kind="silver_coin", bbox=coin.bbox),
        Collectible(kind="silver_coin", bbox=BBox(578, 410, 600, 432)),
    )
    ground_silver = Collectible(kind="silver_coin", bbox=BBox(560, 535, 580, 553))

    assert BotPolicy(cfg).step(_ts(1.0, _perc(collectibles=(coin,)))).reason == "jump_safe_coins"
    assert BotPolicy(cfg).step(_ts(1.0, _perc(collectibles=elevated_silver))).reason == "hold_none"
    assert BotPolicy(cfg).step(_ts(1.0, _perc(collectibles=(coin, ground_silver)))).reason == "hold_none"


def test_experimental_rush_route_compares_ground_hop_and_chandelier() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    gold = Collectible(kind="gold_coin", bbox=BBox(548, 410, 570, 432))
    elevated_silver = Collectible(kind="silver_coin", bbox=gold.bbox)
    ground_silver = Collectible(kind="silver_coin", bbox=BBox(560, 535, 580, 553))
    ch = Chandelier(bbox=BBox(680, 210, 780, 290), anchor_x=730.0, anchor_y=290.0, dist_px=285.0)
    overhead_gold = Collectible(kind="gold_coin", bbox=BBox(690, 295, 710, 315))
    policy = BotPolicy(cfg, experimental_rush_routing=True)

    run_low = _perc(collectibles=(elevated_silver, ground_silver), is_rush=True)
    assert policy.step(_ts(1.0, run_low)).reason == "hold_none"

    hop = _perc(collectibles=(gold, ground_silver), chandeliers=(ch,), is_rush=True)
    assert BotPolicy(cfg).step(_ts(1.0, hop)).reason == "jump_rush_chandelier"
    assert policy.step(_ts(1.0, hop)).reason == "jump_rush_coins"

    policy.reset()
    swing = _perc(collectibles=(gold, ground_silver, overhead_gold), chandeliers=(ch,), is_rush=True)
    assert policy.step(_ts(1.0, swing)).reason == "jump_rush_chandelier"


@pytest.mark.parametrize("fps", (30, 40))
@pytest.mark.parametrize(("cliff_x", "expected_chocolate"), ((250.0, 0), (760.0, 1)))
def test_pickup_route_preserves_the_next_cliff_jump(
    fps: int, cliff_x: float, expected_chocolate: int
) -> None:
    track = ScenarioTrack(
        name="chocolate_before_gap",
        cliffs=(SimCliff(cliff_x, cliff_x + 170.0),),
        obstacles=(),
        chandeliers=(),
        collectibles=(SimCollectible(1, "chocolate", 105.0, 132.0, 437.0, 463.0),),
        length_px=125_000.0,
    )
    result = simulate_scoring_episode(
        BotConfig(), scenario=track, seed=4,
        noise_cfg=NoiseProfile(enabled=True), world_cfg=WorldConfig(sim_fps=fps),
    )
    assert result.survival.death_cause == "hp_drained"
    assert result.chocolate_count == expected_chocolate
    assert (result.healed_hp > 0) == bool(expected_chocolate)
