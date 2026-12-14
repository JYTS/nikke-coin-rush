from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker
from coinrush.config import AppConfig, load_config, validate_config
from coinrush.vision import GameState, VisionConfig, VisionDetector


def _blank_frame() -> np.ndarray:
    return np.full((720, 1280, 3), 25, dtype=np.uint8)


def _draw_hud(frame: np.ndarray, hp_frac: float = 0.8) -> None:
    # Yellow distance banner on top-left of playfield (BGR)
    cv2.rectangle(frame, (430, 20), (540, 60), (20, 210, 240), -1)
    # Orange pause button on top-right
    cv2.rectangle(frame, (785, 20), (825, 65), (20, 140, 245), -1)
    # HP bar ROI: x=493..784, y=81..95 -> bright blue BGR (235, 130, 20)
    fill_w = int(round((784 - 493) * hp_frac))
    if fill_w > 0:
        cv2.rectangle(frame, (493, 81), (493 + fill_w, 95), (235, 130, 20), -1)


def _draw_floor(frame: np.ndarray, spans: list[tuple[int, int]]) -> None:
    for x1, x2 in spans:
        # Red carpet band y=565..576: BGR (30, 45, 155)
        cv2.rectangle(frame, (x1, 565), (x2, 576), (30, 45, 155), -1)


def _draw_player(frame: np.ndarray, cx: int, cy: int, with_eyes: bool = True, shield: bool = False) -> None:
    # Thick black outline + blonde hair + pale face
    cv2.rectangle(frame, (cx - 22, cy - 32), (cx + 22, cy + 32), (8, 8, 8), -1)
    cv2.rectangle(frame, (cx - 17, cy - 26), (cx + 17, cy - 2), (105, 205, 225), -1)  # blonde hair
    cv2.rectangle(frame, (cx - 14, cy - 2), (cx + 14, cy + 24), (210, 225, 240), -1)  # pale face/body
    if with_eyes:
        cv2.rectangle(frame, (cx - 9, cy + 2), (cx - 2, cy + 10), (70, 200, 60), -1)
        cv2.rectangle(frame, (cx + 2, cy + 2), (cx + 9, cy + 10), (70, 200, 60), -1)
    if shield:
        cv2.circle(frame, (cx, cy), 58, (240, 220, 40), 4)


def test_detector_rejects_invalid_shape_and_dtype() -> None:
    det = VisionDetector()
    with pytest.raises(ValueError):
        det.analyze(np.zeros((480, 640, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        det.analyze(np.zeros((720, 1280, 3), dtype=np.float32))


def test_detector_loading_settlement_unknown_countdown_gameover() -> None:
    det = VisionDetector()

    # LOADING (near-black)
    black = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert det.analyze(black).state == GameState.LOADING

    # UNKNOWN (textured dark playfield, no HUD)
    noise = np.full((720, 1280, 3), 45, dtype=np.uint8)
    noise[::2, ::2] = 75
    assert det.analyze(noise).state == GameState.UNKNOWN

    # SETTLEMENT (bright white panel in center)
    settle = _blank_frame()
    cv2.rectangle(settle, (480, 150), (800, 620), (245, 245, 245), -1)
    assert det.analyze(settle).state == GameState.SETTLEMENT

    # COUNTDOWN (HUD + blue/yellow film-reel box in center)
    cd = _blank_frame()
    _draw_hud(cd, hp_frac=1.0)
    cv2.rectangle(cd, (510, 240), (770, 420), (20, 200, 240), -1)
    cv2.rectangle(cd, (535, 265), (745, 395), (170, 95, 20), -1)
    res_cd = det.analyze(cd)
    assert res_cd.state == GameState.COUNTDOWN
    assert res_cd.hp_ratio == pytest.approx(1.0, abs=0.02)

    # GAME_OVER_PENDING (HUD + hp=0)
    gop = _blank_frame()
    _draw_hud(gop, hp_frac=0.0)
    assert det.analyze(gop).state == GameState.GAME_OVER_PENDING


def test_ground_cliffs_immune_to_gold_dome_and_detects_obstacles_chandeliers_coins() -> None:
    det = VisionDetector()
    frame = _blank_frame()
    _draw_hud(frame, hp_frac=0.75)
    # Solid ground x=372..640, then open cliff x=640..908
    _draw_floor(frame, [(372, 640)])
    # Bright gold dome inside the cliff (must NOT split cliff!)
    cv2.circle(frame, (780, 580), 90, (40, 190, 230), -1)

    # Player standing on ground (feet_y ~ 562)
    _draw_player(frame, cx=445, cy=528, with_eyes=True, shield=False)

    # Red table obstacle at x=530..575
    cv2.rectangle(frame, (530, 530), (575, 560), (25, 30, 210), -1)
    # Green laser at x=600..720 with red stanchion caps at ends
    cv2.rectangle(frame, (600, 540), (720, 550), (60, 235, 60), -1)
    cv2.rectangle(frame, (595, 535), (605, 560), (20, 20, 220), -1)
    cv2.rectangle(frame, (715, 535), (725, 560), (20, 20, 220), -1)

    # Chandelier in y=200..290, x=680..790: dark outline + bright cream lamps
    cv2.rectangle(frame, (680, 200), (790, 290), (10, 10, 10), -1)
    cv2.rectangle(frame, (692, 220), (778, 265), (170, 235, 250), -1)

    # Two adjacent gold coins (separated by 4px black border) -> must stay 2 separate coins!
    for cx in (510, 548):
        cv2.circle(frame, (cx, 440), 17, (10, 10, 10), -1)
        cv2.circle(frame, (cx, 440), 14, (30, 205, 240), -1)

    # Silver coin
    cv2.circle(frame, (590, 440), 17, (10, 10, 10), -1)
    cv2.circle(frame, (590, 440), 14, (195, 190, 185), -1)

    # Shield & magnet pickups
    cv2.rectangle(frame, (640, 420), (675, 455), (220, 40, 180), -1)
    cv2.rectangle(frame, (710, 420), (728, 452), (20, 20, 230), -1)
    cv2.rectangle(frame, (728, 420), (746, 452), (235, 110, 20), -1)

    p = det.analyze(frame)
    assert p.state == GameState.PLAYING
    assert p.hp_ratio == pytest.approx(0.75, abs=0.02)
    assert p.has_ground_under_player is True
    assert len(p.cliffs) == 1
    assert p.cliffs[0].x1 == pytest.approx(641, abs=3)
    assert p.next_cliff_dist_px == pytest.approx(641 - 445, abs=3)

    assert p.player.detected is True
    assert p.player.on_ground is True
    assert p.player.shielded is False

    kinds = [o.kind for o in p.obstacles]
    assert kinds == ["table", "laser"]
    assert p.obstacles[0].dist_px < p.obstacles[1].dist_px

    assert len(p.chandeliers) == 1
    assert 680 <= p.chandeliers[0].anchor_x <= 790

    c_kinds = [c.kind for c in p.collectibles]
    assert c_kinds.count("gold_coin") == 2
    assert c_kinds.count("silver_coin") == 1
    assert "shield" in c_kinds
    assert "magnet" in c_kinds


def _draw_grouped_tables(frame: np.ndarray, x: int) -> None:
    red = (25, 30, 210)
    # The tabletops touch after closing. Each has its own red drape below the top.
    for offset, width in ((0, 38), (39, 38), (78, 44)):
        left = x + offset
        cv2.rectangle(frame, (left, 533), (left + width - 1, 542), red, -1)
        drape = np.array(
            [(left + 19, 542), (left + 30, 542), (left + 30, 560), (left + 22, 555)],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(frame, drape, red)


@pytest.mark.parametrize("x", [585, 347, 810])
def test_detects_grouped_tables_including_playfield_edge_crops(x: int) -> None:
    frame = _blank_frame()
    _draw_hud(frame)
    _draw_floor(frame, [(372, 908)])
    _draw_grouped_tables(frame, x)

    det = VisionDetector()
    table, = det.analyze(frame).obstacles
    assert table.kind == "table"
    assert (table.bbox.x1, table.bbox.x2) == (max(372, x), min(908, x + 122))
    assert table.dist_px == table.bbox.x1 - det.config.ref_player_x


def test_grouped_table_detection_triggers_existing_obstacle_jump() -> None:
    frame = _blank_frame()
    _draw_hud(frame)
    _draw_floor(frame, [(372, 908)])
    _draw_player(frame, 445, 528)
    det = VisionDetector()
    bot_cfg = BotConfig(enable_human_jitter=False)
    tracker = PerceptionTracker(bot_cfg, det.config)
    policy = BotPolicy(bot_cfg, ref_player_x=det.config.ref_player_x)
    clear = det.analyze(frame)
    for t in (0.0, 0.02, 0.04):
        assert not policy.step(tracker.update(t, clear)).desired_space_down

    _draw_grouped_tables(frame, 585)
    decision = policy.step(tracker.update(0.06, det.analyze(frame)))
    assert decision.reason == "jump_obstacle"
    assert decision.desired_space_down


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("carpet", []), ("background_band", []), ("laser_stanchions", ["laser"])],
)
def test_wide_red_non_tables_do_not_create_table_obstacles(kind: str, expected: list[str]) -> None:
    frame = _blank_frame()
    _draw_hud(frame)
    _draw_floor(frame, [(372, 908)])
    red = (25, 30, 210)
    if kind == "carpet":
        cv2.rectangle(frame, (520, 565), (680, 582), red, -1)
    elif kind == "background_band":
        cv2.rectangle(frame, (530, 528), (655, 557), red, -1)
    else:
        _draw_grouped_tables(frame, 530)
        cv2.rectangle(frame, (528, 525), (653, 531), (60, 235, 60), -1)

    assert [o.kind for o in VisionDetector().analyze(frame).obstacles] == expected


def test_player_somersault_without_eyes_and_shield_ring_vs_partial_cyan() -> None:
    det = VisionDetector()

    # Somersaulting player (no green eyes) + single-side cyan popup (NOT shield!)
    f1 = _blank_frame()
    _draw_hud(f1, hp_frac=0.9)
    _draw_floor(f1, [(372, 908)])
    _draw_player(f1, cx=445, cy=320, with_eyes=False, shield=False)
    # Cyan blob only on right side (simulating HOLD popup)
    cv2.circle(f1, (505, 320), 22, (240, 220, 40), 4)
    p1 = det.analyze(f1)
    assert p1.player.detected is True
    assert p1.player.on_ground is False
    assert p1.player.shielded is False

    # Full 4-quadrant shield ring around player
    f2 = _blank_frame()
    _draw_hud(f2, hp_frac=0.9)
    _draw_floor(f2, [(372, 908)])
    _draw_player(f2, cx=445, cy=320, with_eyes=False, shield=True)
    p2 = det.analyze(f2)
    assert p2.player.detected is True
    assert p2.player.shielded is True


@pytest.mark.parametrize("jpeg", [False, True], ids=["capture", "jpeg"])
def test_shield_center_from_a_partial_upper_arc_above_a_pit(jpeg: bool) -> None:
    frame = _blank_frame()
    _draw_hud(frame)
    _draw_floor(frame, [(830, 908)])
    _draw_player(frame, cx=445, cy=389)
    cv2.rectangle(frame, (735, 245), (880, 338), (10, 10, 10), -1)
    cv2.rectangle(frame, (742, 254), (873, 326), (170, 235, 250), -1)
    # A cyan effect on one side provides no independent aim observation.
    cv2.circle(frame, (495, 375), 17, (240, 220, 40), 3)
    detector = VisionDetector()
    assert detector.analyze(frame).player.shield_center_y is None

    cv2.ellipse(frame, (446, 410), (62, 62), 0, 190, 340, (240, 220, 110), 3)
    if jpeg:
        ok, encoded = cv2.imencode(".jpg", frame, (cv2.IMWRITE_JPEG_QUALITY, 85))
        assert ok
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    result = detector.analyze(frame)
    assert result.state == GameState.PLAYING
    assert not result.has_ground_under_player
    assert result.chandeliers
    assert result.player.shield_center_y == pytest.approx(410.0, abs=2.0)


@pytest.mark.parametrize("body_y", [None, 330], ids=["hidden-body", "displaced-box"])
def test_shield_center_survives_a_missing_or_displaced_body(body_y: int | None) -> None:
    frame = _blank_frame()
    _draw_hud(frame)
    _draw_floor(frame, [(372, 429), (830, 908)])
    cv2.rectangle(frame, (735, 245), (880, 338), (10, 10, 10), -1)
    cv2.rectangle(frame, (742, 254), (873, 326), (170, 235, 250), -1)
    if body_y is not None:
        _draw_player(frame, cx=445, cy=body_y)
    cv2.circle(frame, (494, 375), 17, (240, 220, 40), 3)
    detector = VisionDetector()
    before = detector.analyze(frame)
    assert before.player.detected == (body_y is not None)
    assert not before.has_ground_under_player and before.chandeliers
    assert before.player.unboxed_shield_center_y is None

    cv2.ellipse(frame, (447, 410), (62, 62), 0, 190, 340, (240, 220, 110), 3)
    result = detector.analyze(frame)
    assert result.player.detected == before.player.detected
    assert result.player.unboxed_shield_center_y == pytest.approx(410.0, abs=2.0)

    _draw_floor(frame, [(372, 908)])
    assert detector.analyze(frame).player.unboxed_shield_center_y is None


def test_vision_config_toml_load_and_validation(tmp_path: Path) -> None:
    cfg_path = tmp_path / "vis.toml"
    cfg_path.write_text("[vision]\nref_player_x = 450\nenable_provisional_pickups = true\n", encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg.vision.ref_player_x == 450
    assert cfg.vision.enable_provisional_pickups is True

    bad = AppConfig()
    bad.vision.playfield_x1 = 920
    with pytest.raises(ValueError, match="playfield"):
        validate_config(bad)

    bad_hp = AppConfig()
    bad_hp.vision.hp_x1 = 100
    with pytest.raises(ValueError, match="hp ROI"):
        validate_config(bad_hp)

    bad_frac = AppConfig()
    bad_frac.vision.settlement_white_frac = 1.5
    with pytest.raises(ValueError, match="settlement_white_frac"):
        validate_config(bad_frac)


def test_non_default_narrow_rois_do_not_crash_and_provisional_pickups() -> None:
    frame = _blank_frame()
    _draw_hud(frame, hp_frac=0.8)
    _draw_floor(frame, [(372, 908)])

    # Shifted/narrow ROIs (floor_y1 <= 515, playfield_x1 >= 560, playfield_x2 <= 780)
    for pf1, pf2, fl1, fl2 in [
        (580, 900, 500, 512),
        (368, 760, 565, 576),
        (810, 910, 565, 576),
    ]:
        cfg = VisionConfig(
            playfield_x1=pf1,
            playfield_x2=pf2,
            floor_y1=fl1,
            floor_y2=fl2,
            hp_x1=pf1,
            hp_x2=min(pf2, pf1 + 20),
            player_x1=pf1,
            player_x2=min(pf2, pf1 + 20),
            ref_player_x=pf1 + 5,
        )
        res = VisionDetector(cfg).analyze(frame)
        assert res.state is not None

    # Calibrated royal-blue blueprint + calibrated chocolate (always enabled) + decoys
    f_pick = _blank_frame()
    _draw_hud(f_pick, hp_frac=0.8)
    _draw_floor(f_pick, [(372, 908)])
    # Calibrated chocolate: green glow outline + red wrapper core in y < 525
    cv2.rectangle(f_pick, (600, 350), (636, 386), (60, 235, 60), 3)
    cv2.rectangle(f_pick, (606, 356), (630, 380), (30, 30, 230), -1)
    # Green-only decoy without red wrapper core (must NOT trigger chocolate)
    cv2.rectangle(f_pick, (540, 350), (576, 386), (10, 10, 10), -1)
    cv2.rectangle(f_pick, (544, 354), (572, 382), (60, 235, 60), -1)
    # Royal-blue blueprint (20x25, BGR ~(220, 80, 20) -> H~110, dark outline)
    cv2.rectangle(f_pick, (677, 347), (703, 378), (10, 10, 10), -1)
    cv2.rectangle(f_pick, (680, 350), (700, 375), (220, 80, 20), -1)
    # Wide hollow blue neon sign (38x25, hollow interior -> fill < 0.42, must NOT trigger blueprint!)
    cv2.rectangle(f_pick, (740, 350), (778, 375), (220, 80, 20), 2)

    off_items = [c.kind for c in VisionDetector(VisionConfig(enable_provisional_pickups=False)).analyze(f_pick).collectibles]
    assert off_items.count("chocolate") == 1
    assert off_items.count("blueprint") == 1

    on_items = [c.kind for c in VisionDetector(VisionConfig(enable_provisional_pickups=True)).analyze(f_pick).collectibles]
    assert on_items.count("chocolate") == 1
    assert on_items.count("blueprint") == 1


def test_orange_red_low_hp_and_non_black_settlement_banner_rejection() -> None:
    det = VisionDetector()

    # Orange (~40%) and red (~20%) low-HP bars must be detected as PLAYING, NOT GAME_OVER_PENDING
    for bgr_color, frac in [((10, 125, 245), 0.40), ((20, 20, 230), 0.20)]:
        frame = _blank_frame()
        _draw_hud(frame, hp_frac=0.0)
        fill_w = int(round((784 - 493) * frac))
        cv2.rectangle(frame, (493, 81), (493 + fill_w, 95), bgr_color, -1)
        _draw_floor(frame, [(372, 908)])
        res = det.analyze(frame)
        assert res.state == GameState.PLAYING
        assert res.hp_ratio == pytest.approx(frac, abs=0.02)

    # Moderate white panel (~0.35) WITHOUT black '训练结果' banner must NOT trigger SETTLEMENT
    non_settle = _blank_frame()
    cv2.rectangle(non_settle, (480, 150), (800, 315), (245, 245, 245), -1)
    cv2.rectangle(non_settle, (545, 68), (735, 108), (200, 200, 200), -1)
    assert det.analyze(non_settle).state != GameState.SETTLEMENT

    # High pure-white panel (>= 0.45) WITHOUT black banner (sliding-in settlement card) MUST trigger SETTLEMENT
    sliding_settle = _blank_frame()
    cv2.rectangle(sliding_settle, (480, 150), (800, 480), (245, 245, 245), -1)
    cv2.rectangle(sliding_settle, (545, 68), (735, 108), (200, 200, 200), -1)
    assert det.analyze(sliding_settle).state == GameState.SETTLEMENT


def test_rush_mode_and_golden_transition_flash() -> None:
    det = VisionDetector()

    # Golden RUSH speed-line flash: HUD + bright golden playfield -> PLAYING + is_transition=True, not SETTLEMENT
    flash = _blank_frame()
    _draw_hud(flash, hp_frac=0.7)
    cv2.rectangle(flash, (480, 150), (800, 620), (30, 185, 250), -1)
    res_flash = det.analyze(flash)
    assert res_flash.state == GameState.PLAYING
    assert res_flash.is_transition is True
    assert res_flash.cliffs == ()
    assert res_flash.obstacles == ()

    # RUSH bonus stage: HUD + cyan blueprint icon + red neon floor reflection + timer bar=0 -> PLAYING + is_rush=True
    rush = _blank_frame()
    _draw_hud(rush, hp_frac=0.0)
    cv2.rectangle(rush, (445, 62), (500, 118), (240, 200, 40), -1)  # cyan blueprint badge
    cv2.rectangle(rush, (520, 535), (580, 560), (25, 30, 210), -1)  # pink/red floor reflection
    res_rush = det.analyze(rush)
    assert res_rush.state == GameState.PLAYING
    assert res_rush.is_rush is True
    assert res_rush.is_transition is False
    assert res_rush.obstacles == ()
    assert res_rush.cliffs == ()
    assert res_rush.has_ground_under_player is True


def test_vision_bridges_narrow_interior_heal_aura_dropouts_preserving_edge_cliffs() -> None:
    det = VisionDetector()
    frame = _blank_frame()
    _draw_hud(frame, hp_frac=0.8)
    # Carpet x=372..874, leaving a 34px real edge cliff at the right border (874..908)
    _draw_floor(frame, [(372, 874)])
    # Translucent green heal aura occluding 46px directly over floor under player (422..468)
    cv2.rectangle(frame, (422, 560), (468, 580), (145, 208, 162), -1)
    _draw_player(frame, cx=445, cy=528, with_eyes=True, shield=False)

    res = det.analyze(frame)
    assert res.has_ground_under_player is True
    assert len(res.cliffs) == 1
    assert res.cliffs[0].x1 >= 870

    # Real wide interior cliff (>= 75px) must still be detected cleanly
    wide = _blank_frame()
    _draw_hud(wide, hp_frac=0.8)
    _draw_floor(wide, [(372, 600), (750, 908)])
    _draw_player(wide, cx=445, cy=528, with_eyes=True, shield=False)
    res_wide = det.analyze(wide)
    assert res_wide.has_ground_under_player is True
    assert any(c.x1 >= 595 and c.x2 <= 755 for c in res_wide.cliffs)


def test_split_core_laser_and_blinking_player_soft_outline_fallback() -> None:
    det = VisionDetector()

    # 1. Horizontal laser whose bright white-green core splits green bands by 3px must still merge into one laser
    split_laser = _blank_frame()
    _draw_hud(split_laser, hp_frac=0.8)
    _draw_floor(split_laser, [(372, 908)])
    cv2.rectangle(split_laser, (372, 540), (908, 541), (60, 240, 60), -1)  # 2px top green strip
    cv2.rectangle(split_laser, (372, 545), (908, 546), (60, 240, 60), -1)  # 2px bottom green strip
    res_laser = det.analyze(split_laser)
    assert any(o.kind == "laser" and (o.bbox.x2 - o.bbox.x1) >= 400 for o in res_laser.obstacles)

    # 2. Blinking/glowing player whose outline faded to gray (V=80, >32 and <=120) without eyes is recovered
    blink = _blank_frame()
    _draw_hud(blink, hp_frac=0.8)
    _draw_floor(blink, [(372, 908)])
    cx, cy = 445, 420
    cv2.rectangle(blink, (cx - 22, cy - 32), (cx + 22, cy + 32), (80, 80, 80), -1)
    cv2.rectangle(blink, (cx - 17, cy - 26), (cx + 17, cy - 2), (105, 205, 225), -1)
    cv2.rectangle(blink, (cx - 14, cy - 2), (cx + 14, cy + 24), (210, 225, 240), -1)
    res_blink = det.analyze(blink)
    assert res_blink.player.detected is True
    assert res_blink.player.feet_y == pytest.approx(445.0, abs=4.0)

    # 3. Empty/gold-dome-only playfield with no dark/soft-outlined character must NOT hallucinate player
    empty = _blank_frame()
    _draw_hud(empty, hp_frac=0.8)
    _draw_floor(empty, [(372, 908)])
    cv2.ellipse(empty, (640, 560), (220, 120), 0, 180, 360, (60, 190, 235), -1)
    assert det.analyze(empty).player.detected is False
