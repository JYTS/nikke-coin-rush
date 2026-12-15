import random
from dataclasses import replace
from itertools import product

import pytest

from coinrush.bot import BotConfig, BotPolicy, PerceptionTracker
from coinrush.bot.pickup_stats import PickupStats
from coinrush.sim.physics import NoiseProfile, SimCliff, SimCollectible, WorldConfig
from coinrush.sim.scenarios import ScenarioTrack
from coinrush.sim.scoring import ScoringWorld, simulate_scoring_episode
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, Collectible, Obstacle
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


@pytest.mark.parametrize("limits", ({}, {"pickup_min_px": 90}, {"pickup_max_px": 80}, {"pickup_max_cy": 476}))
def test_ground_pickup_uses_calibrated_floor_within_configured_limits(limits: dict[str, float]) -> None:
    cfg = BotConfig(enable_human_jitter=False, **limits)
    vision = VisionConfig(floor_surface_y=550)
    tracker = PerceptionTracker(cfg, vision)
    tracker.update(0.0, _perc(feet_y=550.0))
    blueprint = Collectible("blueprint", BBox(519, 464, 541, 488))
    state = tracker.update(0.03, _perc(feet_y=522.0, collectibles=(blueprint,)))
    assert state.grounded and state.eff_feet_y == 522.0
    assert state.floor_y == 550.0
    assert BotPolicy(cfg).step(state).reason == ("hold_none" if limits else "jump_pickup")


def test_floor_correction_does_not_add_a_jump_towards_a_lamp_and_three_coins() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    blueprint = Collectible("blueprint", BBox(531, 464, 553, 488))
    coins = tuple(Collectible("gold_coin", BBox(x, 420, x + 24, 444)) for x in (540, 574, 608))
    lamp = Chandelier(BBox(580, 210, 720, 290), anchor_x=650.0, anchor_y=290.0, dist_px=205.0)
    p = _perc(feet_y=522.0, chandeliers=(lamp,), collectibles=(blueprint, *coins))
    assert BotPolicy(cfg).step(_ts(1.0, p)).reason == "hold_none"


def _play_flat_scene(
    items: tuple[SimCollectible, ...],
    *,
    fps: int,
    speed: int = 560,
    delay: bool,
    arch_bias: bool | None = None,
    observed_floor: bool = False,
    policy_type: type[BotPolicy] = BotPolicy,
) -> ScoringWorld:
    cfg = BotConfig(default_vx_px_s=speed)
    vision = VisionConfig()
    world = ScoringWorld(
        ScenarioTrack("flat_pickups", (), (), (), items, 3000.0),
        seed=4,
        world_cfg=WorldConfig(sim_fps=fps, start_vx_px_s=speed, max_episode_s=1.8),
        vision_cfg=vision,
    )
    tracker = PerceptionTracker(cfg, vision)
    policy = policy_type(cfg, ref_player_x=vision.ref_player_x, rng=random.Random(4))
    previous_down = False
    frame = 0
    while not world.done:
        p = world.observe()
        # Bias only vision. The game model still uses the physical floor,
        # including when a one-frame delay is applied to the Space input.
        offset = 0
        if world.on_ground:
            if arch_bias is None and 65 < world.world_x < 258:
                offset = -40
            elif arch_bias and world.world_x > 100:
                offset = (0, -22, -40, -40, -12)[frame % 5]
        if p.player.feet_y is not None and offset:
            feet_y = p.player.feet_y + offset
            p = replace(p, player=replace(p.player, feet_y=feet_y, on_ground=feet_y >= 548))
        state = tracker.update(world.t, p)
        if observed_floor and state.grounded and state.eff_feet_y is not None:
            state = replace(state, floor_y=state.eff_feet_y)
        down = policy.step(state).desired_space_down
        world.step(1 / fps, previous_down if delay else down)
        previous_down = down
        frame += 1
    return world


@pytest.mark.parametrize("fps", (30, 36, 40))
@pytest.mark.parametrize("delay", (False, True))
@pytest.mark.parametrize("kind", ("blueprint", "chocolate"))
def test_one_flat_jump_collects_item_and_gold_with_biased_feet(fps: int, delay: bool, kind: str) -> None:
    items = (
        SimCollectible(1, kind, 227.0, 249.0, 464.0, 488.0),
        SimCollectible(2, "gold_coin", 228.0, 252.0, 464.0, 488.0),
    )
    observed = _play_flat_scene(items, fps=fps, delay=delay, observed_floor=True)
    calibrated = _play_flat_scene(items, fps=fps, delay=delay)

    assert observed.distance_m == calibrated.distance_m
    assert (observed.blueprint_count, observed.chocolate_count, observed.gold_coins) == (0, 0, 0)
    assert calibrated.blueprint_count == int(kind == "blueprint")
    assert calibrated.chocolate_count == int(kind == "chocolate")
    assert (calibrated.healed_hp > 0) == (kind == "chocolate")
    assert calibrated.gold_coins == calibrated.jumps == 1
    assert calibrated.damage_hits == calibrated.grapples == 0
    assert calibrated.death_cause == "time_limit"


def _flat_arc_items(kind: str = "blueprint", *, pickup_in_center: bool = False) -> tuple[SimCollectible, ...]:
    center_x = 320 if pickup_in_center else 360
    pickup_dx = 0 if pickup_in_center else 76
    pickup_y = 475 if pickup_in_center else 476
    ground_offsets = (-154, -115, 193, 232, 271) if pickup_in_center else (-154, -115, 115, 154, 193)
    positions = (
        ("gold_coin", -76, 515), ("gold_coin", -76, 476), ("gold_coin", -38, 438),
        ("gold_coin", 0, 399), ("gold_coin", 38, 438), (kind, pickup_dx, pickup_y),
        ("gold_coin", pickup_dx, 515),
        *(("silver_coin", dx, 553) for dx in ground_offsets),
    )
    return tuple(
        SimCollectible(i, kind, center_x + dx - 15, center_x + dx + 15, y - 15, y + 15)
        for i, (kind, dx, y) in enumerate(positions)
    )


def test_flat_arc_blueprint_pickup_with_scroll_speed_and_input_delay() -> None:
    items = _flat_arc_items()
    gained = observed = 0
    for speed, fps, delay, bias in product((560, 740, 860), (30, 36, 40), (False, True), (False, True)):
        result = _play_flat_scene(items, fps=fps, speed=speed, delay=delay, arch_bias=bias)
        reference = _play_flat_scene(items, fps=fps, speed=speed, delay=delay, arch_bias=bias, observed_floor=True)
        assert result.distance_m == reference.distance_m
        assert result.damage_hits == result.grapples == 0
        gained += result.blueprint_count
        observed += reference.blueprint_count
    assert gained > observed


@pytest.mark.parametrize("kind", ("blueprint", "chocolate"))
@pytest.mark.parametrize("delay", (False, True))
@pytest.mark.parametrize("arch_bias", (False, True))
def test_coin_hop_can_wait_for_a_low_pickup_without_losing_ground_coins(
    kind: str, delay: bool, arch_bias: bool,
) -> None:
    class ImmediateCoinHop(BotPolicy):
        def _plan_flat_pickup(self, *args: object) -> None:
            return None

    items = _flat_arc_items(kind, pickup_in_center=True)
    settings = {"fps": 36, "speed": 520, "delay": delay, "arch_bias": arch_bias}
    immediate = _play_flat_scene(items, policy_type=ImmediateCoinHop, **settings)
    planned = _play_flat_scene(items, **settings)

    assert immediate.blueprint_count == immediate.chocolate_count == 0
    assert (planned.blueprint_count, planned.chocolate_count) == (int(kind == "blueprint"), int(kind == "chocolate"))
    assert (planned.healed_hp > 0) == (kind == "chocolate")
    assert immediate._collected_ids <= planned._collected_ids
    assert planned.gold_coins == immediate.gold_coins + 1
    assert planned.distance_m == immediate.distance_m
    assert planned.jumps == immediate.jumps == 1
    assert planned.damage_hits == planned.grapples == 0


def test_coin_hop_does_not_wait_through_an_obstacle_detection_gap() -> None:
    cfg = BotConfig(target_fps=36, default_vx_px_s=520, enable_human_jitter=False)
    items = tuple(
        Collectible(
            item.kind,
            BBox(
                round(item.world_x1 + 445 - 159), round(item.y1),
                round(item.world_x2 + 445 - 159), round(item.y2),
            ),
        )
        for item in _flat_arc_items(pickup_in_center=True)
        if item.world_x2 >= 140 and item.world_x1 < 610
    )
    flat = _perc(collectibles=items)
    assert BotPolicy(cfg).step(_ts(1.0, flat, vx=520.0)).reason == "hold_none"

    table = Obstacle("table", BBox(785, 515, 830, 562), 340.0)
    policy = BotPolicy(cfg)
    visible = replace(flat, obstacles=(table,))
    assert policy.step(_ts(1.0 - 1 / 36, visible, vx=520.0)).reason == "hold_none"
    assert policy.step(_ts(1.0, flat, vx=520.0)).reason == "jump_safe_coins"


@pytest.mark.parametrize(("hazard", "coin_drop", "pickup_min", "takeoff_frame", "gold_count"), (
    (False, 0, 65, 2, 2),
    (True, 0, 65, 1, 0),
    (False, 8, 50, 4, 2),
    (False, 8, 65, 2, 1),
))
def test_flat_pickup_revalidates_the_takeoff_frame(
    hazard: bool, coin_drop: int, pickup_min: int, takeoff_frame: int, gold_count: int,
) -> None:
    policy = BotPolicy(BotConfig(
        target_fps=50, default_vx_px_s=500, pickup_min_px=pickup_min, enable_human_jitter=False,
    ))
    items = (
        Collectible("blueprint", BBox(530, 462, 547, 489)),
        Collectible("gold_coin", BBox(602, 400, 625, 413)),
        Collectible("gold_coin", BBox(545, 412, 559, 426)),
    )
    world_items = tuple(
        SimCollectible(
            i, item.kind, item.bbox.x1 - 445, item.bbox.x2 - 445,
            item.bbox.y1 + (coin_drop if i == 1 else 0), item.bbox.y2 + (coin_drop if i == 1 else 0),
        )
        for i, item in enumerate(items)
    )
    world = ScoringWorld(
        ScenarioTrack("wait_for_both_coins", (), (), (), world_items, 1500),
        seed=4,
        world_cfg=WorldConfig(sim_fps=50, start_vx_px_s=500, max_vx_px_s=500, max_episode_s=1),
        vision_cfg=VisionConfig(floor_surface_y=550),
    )
    laser = Obstacle("laser", BBox(555, 538, 650, 550), 110.0)
    decisions = []
    for frame in range(max(3, takeoff_frame + 1)):
        moved = tuple(
            Collectible(item.kind, BBox(
                item.bbox.x1 - 10 * frame, item.bbox.y1 + (coin_drop if i == 1 and frame >= 2 else 0),
                item.bbox.x2 - 10 * frame, item.bbox.y2 + (coin_drop if i == 1 and frame >= 2 else 0),
            ))
            for i, item in enumerate(items)
        )
        p = _perc(
            feet_y=550, collectibles=moved,
            obstacles=(laser,) if hazard and frame == 1 else (),
        )
        state = replace(_ts(1.0 + 0.02 * frame, p, vx=500), floor_y=550)
        decisions.append(policy.step(state))
        world.step(0.02, decisions[-1].desired_space_down)

    if hazard:
        assert [d.reason for d in decisions] == ["hold_none", "jump_obstacle", "tap_hold"]
        assert policy._flat_pickup_wait is None
    else:
        # When the coin box changes at frame 2, wait only if a later tap can
        # keep both coins inside the configured blueprint pickup window.
        assert [d.reason for d in decisions] == ["hold_none"] * takeoff_frame + ["jump_pickup"]
        assert decisions[-1].pickup_target == moved[0]
        while not world.done:
            world.step(0.02, False)
        assert (world.blueprint_count, world.gold_coins, world.jumps, world.damage_hits) == (1, gold_count, 1, 0)
