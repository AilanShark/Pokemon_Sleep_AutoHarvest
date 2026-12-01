"""POCO F6 camp recognition. Coordinates returned to callers are native pixels.

The recognizer only accepts the calibrated canyon ground and camp HUD. All
inputs are proposed from the supplied frame, and the caller owns revalidation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np


NATIVE = (1220, 2712)
WORK = (488, 1085)
# The red ink's inner edges on PMS圖片1.png, registered to the native
# 14:57:07 screenshot (2,315 SIFT inliers). Bounds are half-open.
ACTION_RECT = (8, 590, 1212, 1936)
# v17i: virtual area where balloons, helper bodies and drops may be tapped
# (user rule 2026-11-30 15:19; the native red line no longer applies to them).
TAP_RECT = (0, 590, 1220, 1944)
# The virtual rows below 1937 are not continuous with the world band (they show
# native 2630+), so vision points there are not used; drops below are tapped
# natively (hidden_band_drops) and bodies at the bottom edge at their visible
# upper part. With margin 8 this admits x 8..1211 and y 598..1935.
LEFT, TOP, RIGHT, BOTTOM = (4, 237, 485, 775)
VECTORS = {'up': (0, 1), 'right': (-1, 0), 'down': (0, -1), 'left': (1, 0)}
# Largest reverse displacement (working px, ~40 native) accepted as a camera
# limit rebound after a boundary drag; observed 2.2-14.0 (see edge_rebound).
EDGE_REBOUND_MAX = 16.0
# Balloon symbol match against the calibrated references (_find_bubbles):
# dark-ink overlap must exceed, and mean colour error stay below, these values.
# Kept per kind so help and candy are tuned and tested separately.
BUBBLE_INK_OVERLAP = {'help': 0.68, 'candy': 0.68}
# v11 (2026-11-25): candy 48 -> 50. All 20 genuine candy balloons in 2,474
# saved frames scored 38.1-46.1 (1.9 below the old limit); no other in-band
# contour with overlap > 0.68 exists. Help unchanged (its true balloons sit
# well inside the gate; relaxing it adds no balloon, only HUD icons).
BUBBLE_INK_ERROR = {'help': 48.0, 'candy': 50.0}
# v11: balloons cut by the left/right screen edge (previously rejected by a
# 3 px margin: 26 genuine help balloons in 2,474 frames) become camera reframe
# hints only. Taps still need the whole balloon in a later frame.
BUBBLE_EDGE_REFRAME = True
# v17i: candy balloons of any colour (species candy colours differ): accept a
# near-identical candy ink outline with a larger colour error.
CANDY_SHAPE_OVERLAP = 0.85
CANDY_ANY_COLOUR_ERROR = 75.0
CANDY_SHAPE_PENALTY = 20.0
# v16 (2026-11-28): icon-anchored help balloons (see Vision._icon_help_bubbles).
# Balloon box from the orange help icon size s, measured on 109 MuMu 4 balloons:
# width 1.667 s (IQR 1.632-1.714), height 1.789 s, centre offset (-0.053, +0.071) s.
HELP_ICON_W, HELP_ICON_H, HELP_ICON_DX, HELP_ICON_DY = 1.667, 1.789, -0.053, 0.071
# v16c: Lapis grass under warm evening light (2026-11-28 17:43 MuMu 4).
WARM_GRASS_RANGE = ((58, 90, 140), (76, 215, 255))
HELP_ICON_REFERENCE = 'patrol_data/datasets/bubbles/mumu_help_20261128/help_reference_22x22.png'
HELP_ICON_REFERENCE_SHA256 = '8099988f06337fc5e03d5b3569aa6eb17e1f817c6dfd1da5c474d32c88022639'
# Ground drop sprite match (_drops): masked SQDIFF peak, interior colour error
# after a bounded lighting offset, and centred colour correlation.
# v11 (2026-11-25), smallest step per gate that recovered genuine drops in a
# candidate review of 1,237 saved frames with no doubtful match:
#   SQDIFF 0.052 -> 0.054 (tasty mushroom, fiery herb, glossy avocado),
#   error  20    -> 21    (fancy egg, pure oil),
#   corr   0.66  -> 0.64  (lumberries, mostly in piles).
# One more step (corr 0.62) began to admit spiky green clusters, so it was not used.
# v12 (2026-11-26): pale lakeshore meadow on Lapis Lakeside counts as floor
# when it touches confirmed grass (see Vision._join_meadow).
CYAN_MEADOW_FLOOR = True
CYAN_MEADOW_RANGE = ((64, 55, 215), (78, 104, 255))
CYAN_MEADOW_MIN_AREA = 300
# v12: drop search uses unknown-actor pixels (dilated 4 work px) instead of
# their padded boxes; taps and drags keep the boxes.
DROP_ACTOR_PIXEL_MASK = True
DROP_SQDIFF_MAX = 0.054
DROP_ERROR_MAX = 21.0
DROP_CORR_MIN = 0.64
# v17p (user rule 2026-11-30): background lighting periods by local time.
# The game has no 「凌晨」 filter: 06:00-15:59 白天, 16:00-17:59 黃昏, 18:00-05:59 夜晚.
TIME_PERIODS = ((6, 16, '白天'), (16, 18, '黃昏'))
NIGHT_PERIOD = '夜晚'


def time_period(hour):
    """Background period (白天／黃昏／夜晚) for a local hour (0-23)."""
    for start, end, name in TIME_PERIODS:
        if start <= hour < end:
            return name
    return NIGHT_PERIOD


# v17 (2026-11-30): island recognition from the user's panorama database
# (images/Research Area/<島嶼>/, built by tools/build_island_db.py). Each camp
# frame's world band HSV histogram is compared with every panorama (all three
# lightings of every island); lighting never changes the island key.
# Offline (24 panoramas leave-one-out 24/24; 119/120 live Lapis frames; live
# Taupe night 0.39 vs next island 0.88).
ISLAND_DB = 'patrol_data/datasets/island_db'
# v17: dim-light balloon pass (Vision._dim_light_bubbles).
DIM_LIGHT_BUBBLES = True
DIM_WHITE_LEVEL = 232.0
DIM_MAX_GAIN = 1.45
# v17: native emulator rows hidden by the virtual screen (MuMu 4 bands
# [[143,590,78],[590,1937,663],[1937,2712,2228]]): (native y0, y1, virtual
# edge row used for the reframe hint).
HIDDEN_NATIVE_BANDS = ((620, 782, 592), (2372, 2630, 1934))
# v17i: native rows scanned for drops (the bottom also covers native 2630-2850,
# shown in virtual rows 1937+ but outside the recognised world band).
HIDDEN_DROP_BANDS = ((620, 782), (2372, 2850))
# v17d: world band mapping virtual = width-scaled native - 73 (band [590,1937,663]);
# hidden-band drops keep this continuous geometry. Context rows above each band.
WORLD_BAND_SHIFT = 590 - 663
HIDDEN_DROP_PAD = 40
HIDDEN_DROP_INTERVAL = 4.0
# v17s: virtual rows below 1937 show native 2630+ beside HUD overlays (event
# banners, the 任務 badge). Native boxes never used for blind sweep taps there.
NATIVE_HUD_TOP = 2630
NATIVE_HUD_BOXES = ((0, 2630, 700, 3440),)
# v17s (2026-11-30 17:33 user screenshot MuMu-20261130-173331-001): drops behind
# rocks are drawn with a screen-door dither (a checkerboard with a ~5 native px
# period); templates never match them. Dither score = mean neighbour difference
# at 2-3 px minus that at 5 px (natural textures grow with the distance).
DITHERED_DROPS = True
DITHER_ROWS = (600, 2850)
DITHER_STRIDE = 4
DITHER_MIN_SCORE = 20.0
DITHER_MIN_NEAR = 40.0
DITHER_MIN_AREA = 900          # native px^2
DITHER_TAP_SPACING = 55        # native px between taps on one dithered pile
DITHER_TAPS_PER_BLOB = 12
DITHER_INTERVAL = 4.0
# v17d (user 2026-11-30 13:37): drops are tappable anywhere except facilities,
# Snorlax/mat and the HUD (helper boxes and scenery do not exclude them).
DROP_ANYWHERE_SAFE = True
# Extra gate (corr, error, rim share) for brown drops that resemble canyon sand
# (soft potato, bean sausage, warming ginger). v17h: on adaptive-floor islands
# (grey floor, no sand) a potato in a pile next to a crystal scored corr 0.754,
# error 10.0, rim 0.69 and was never collected (15:33 live, 土台龜).
STRICT_DROP_GATE = (.90, 10.0, .74)
# v17j: outline groups larger than DROP_LARGE_GROUP work px^2 are searched only
# when dense like a pile (piles 0.42-0.55; a helper body ~0.21).
DROP_LARGE_GROUP = 90 * 90
DROP_LARGE_MIN_DENSITY = 0.30
# 15:08 live (user screenshot): three overlapping potatoes beside a crystal
# scored corr 0.673, error 13.0, rim 0.58.
STRICT_DROP_GATE_RELAXED = (.65, 14.0, .55)
ISLAND_MAX_DIST = 0.65
ISLAND_MIN_MARGIN = 0.12   # 黃金舊發電廠 night crops: 0.13-0.16 margin
# Islands that use the adaptive floor model (no hand-tuned floor detector).
ADAPTIVE_FLOOR_SCENES = {'taupe_hollow', 'old_gold_plant', 'greengrass_isle', 'cyan_beach', 'snowdrop_tundra'}
# Islands whose floor is a mask (every non-floor pixel is an obstacle).
FLOOR_SCENES = {'cyan_grass'} | ADAPTIVE_FLOOR_SCENES
# Panorama-only calibration, not yet verified on the live emulator.
# v17b: 萌綠之島 (greengrass_isle) and 天青沙灘 (cyan_beach) added 2026-11-30.
# v17p: 白花雪原 (snowdrop_tundra) added 2026-11-30, 未實機驗證.
LIVE_UNVERIFIED_SCENES = {'old_gold_plant', 'greengrass_isle', 'cyan_beach', 'snowdrop_tundra'}
# Adaptive floor: Lab chroma within this distance of the segment joining the
# two dominant floor chroma peaks (lit pool and shaded floor under the filter).
FLOOR_CHROMA_RADIUS = 8.0
FLOOR_PEAK_SEED_DISTANCE = 30
# v17b: 天青沙灘 daytime sand is L 237-252; other islands keep the white cap.
FLOOR_LIGHT_MAX = {'cyan_beach': 254, 'snowdrop_tundra': 254}
# v17p: 白花雪原 snow floor is L 230-253 (day p50 248, dusk 253, night 240);
# with the 235 cap only 4-29 % of the panorama floor was found, with 254 50-77 %.
# Modal panel test (Vision._modal_white): neutral and mostly pure white.
MODAL_NEUTRAL_MAX = 4.0
# v17p: minimum grey-level spread of the adaptive floor (flat-frame guard). Night
# snow on 白花雪原 is very even (panorama centre crops 3.6-4.7, other islands
# >= 6 except 天青沙灘 night); Taupe live frames >= 16.
FLOOR_MIN_STD = {'snowdrop_tundra': 3.0}
# v17p: islands whose floor is near white (balloon outline needs a strict mask).
WHITE_FLOOR_SCENES = {'snowdrop_tundra'}
BALLOON_STRICT_S = 6
BALLOON_STRICT_V = 236
MAT_MIN_S_WHITE = 55
# v17q (user rule 2026-11-30 16:48): drops partly hidden behind a helper or
# another object are matched on their visible part (Vision._occluded_drop).
# Calibrated on MuMu-20261130-164142-081 (蘋野果 41 % visible behind
# 赫拉克羅斯: corr 0.974, error 7.8, visible rim 14 px all matching).
OCCLUDED_DROPS = True
# v17q: balloons and drops come first; another helper's body never vetoes a
# balloon-owner tap or a post-help sweep point (basket/cooking guards stay).
HELPERS_NEVER_VETO = True
OCCLUDED_SQDIFF_MAX = 0.25
OCCLUDED_FRACTION = (0.35, 0.95)
OCCLUDED_MIN_PIXELS = 90
OCCLUDED_CORR_MIN = 0.93
OCCLUDED_ERROR_MAX = 11.0
OCCLUDED_MIN_RIM = 12
OCCLUDED_RIM_MATCH = 0.80
OCCLUDED_NONFLOOR = 0.85
OCCLUDED_PENALTY = 0.10
OCCLUDED_TAN_RANGE = ((10, 80, 150), (24, 200, 255))
OCCLUDED_TAN_MAX = 0.40
# v17q (2026-11-30 23:42 live): a helper standing behind the berry basket at
# night had its body point computed on the basket face; the basket (template
# score 0.65-0.80 in that light) was not protected and the tap opened the
# basket. Template-free detector: a solid tan wooden face (fill >= 0.90; 108/108
# survey hits were baskets in every island and lighting, stumps/paws <= 0.88).
BERRY_BOX_TAN = ((8, 70, 120), (24, 200, 255))
BERRY_BOX_FILL = 0.90
BERRY_BOX_MIN_FILL = 0.78
BERRY_BOX_FACE_ROWS = 0.97
BERRY_BOX_SIZE = ((35, 150), (28, 150))
# Brown items resemble floor, rocks and signs; the honey jar has its own rim test.
OCCLUDED_EXCLUDE = {'softpotato', 'beansausage', 'warmingginger', 'honey'}
MODAL_PURE_MIN = 0.5
# v17c: facility templates of adaptive-floor islands.
ISLAND_FACILITIES = 'patrol_data/datasets/cmd_vision/island_facilities'
FACILITY_SCALES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.45, 1.6, 1.8)
FACILITY_MIN_SCORE = 0.72
FACILITY_LABEL_DEPTH = 80   # work px protected under a facility name tag
# per template (live scores: true 0.90-1.00; best false match 0.70-0.84)
FACILITY_LABEL_SCORE = {'pot': 0.80, 'treasure_box': 0.86, 'nap_sign': 0.85, 'incense': 0.88}
Point = tuple[int, int]
Rect = tuple[int, int, int, int]


def native(x, y):
    return (round(x * NATIVE[0] / WORK[0]), round(y * NATIVE[1] / WORK[1]))


def reduced(point):
    return (round(point[0] * WORK[0] / NATIVE[0]), round(point[1] * WORK[1] / NATIVE[1]))


# v12f post-help horizontal sweep (2026-11-26 user instruction). Offsets are
# native px from the body tap point, measured on 106 historical HELP_WITH_DROPS
# before/after pairs (new drops within ±450 px; median / IQR of dy):
#   shuckle 153 (132-160), heracross 190 (164-202), salamence 203 (187-210),
#   mew 294 (275-305, dx median +34), dragonite 332 (310-357),
#   bubble-segmented "helper" (several species incl. Sceptile) 217 (175-250).
# Rows: list of dy; half width and dx shift in native px.
SWEEP_PROFILES = {
    "shuckle": {"rows": (150,), "half": 110, "shift": 20},
    "heracross": {"rows": (190,), "half": 120, "shift": 0},
    "salamence": {"rows": (200,), "half": 110, "shift": -50},
    "mew": {"rows": (290,), "half": 100, "shift": 35},
    "dragonite": {"rows": (330,), "half": 110, "shift": 0},
    # Unknown/segmented helpers: wide observed spread -> two rows (evidence above).
    "_default": {"rows": (185, 250), "half": 110, "shift": 0},
}
SWEEP_SPACING = 55          # native px between taps (a berry sprite is ~60 px wide)
SWEEP_TAP_INTERVAL = 0.15   # seconds between consecutive sweep taps
SWEEP_MAX_POINTS = 10       # cap for the profile path alone
# v13h (2026-11-26 user correction): a help bubble after a first start, a long
# pause, a stop/Reset, or a dropping main skill can release a large pile. The
# profile rows always run; recognised drops around the helper only WIDEN the
# path (extra rows / wider rows) so a spread-out pile is covered. Bounded.
SWEEP_EXTRA_DY = (60, 450)  # rows added only for drops this far below the body
SWEEP_EXTRA_ROWS = 2
SWEEP_HALF_MAX = 260
SWEEP_MAX_POINTS_LARGE = 32  # 4 rows x up to 11 taps, nearest rows kept first


def _sweep_grid(view, label, body, extra=()):
    """Candidate sweep points (virtual px, nearest rows first) and the cap."""
    profile = SWEEP_PROFILES.get(label, SWEEP_PROFILES["_default"])
    x0, y0 = body
    rows = list(profile["rows"])
    half = profile["half"]
    below = [(x - x0, y - y0) for x, y in extra if SWEEP_EXTRA_DY[0] <= y - y0 <= SWEEP_EXTRA_DY[1]]
    added = []
    for dx, dy in sorted(below, key=lambda d: d[1]):
        if all(abs(dy - r) > 35 for r in rows + added) and len(added) < SWEEP_EXTRA_ROWS:
            added.append(int(round(dy / 10.0) * 10))
    if below:
        half = min(SWEEP_HALF_MAX, max(half, max(abs(dx - profile["shift"]) + 30 for dx, _ in below)))
    cap = SWEEP_MAX_POINTS_LARGE if below else SWEEP_MAX_POINTS
    steps = max(1, -(-2 * half // SWEEP_SPACING))  # spacing never exceeds SWEEP_SPACING
    ordered = rows + added
    if below:
        # Rows nearest the recognised pile first, so the cap never drops them.
        ordered.sort(key=lambda r: -sum(1 for _, dy in below if abs(dy - r) <= 35))
    grid = []
    for dy in ordered:
        for i in range(steps + 1):
            grid.append((round(x0 + profile["shift"] - half + i * 2 * half / steps), round(y0 + dy)))
    return grid, cap


def sweep_points(view, label, body, owner_box=None, extra=()):
    """Native tap points for the post-help sweep, filtered for safety.

    Every point must lie inside the action rectangle (8 px margin) and outside
    ``view.sweep_block`` (facilities, Snorlax, its mat, the basket, HUD;
    v17q: no longer helper bodies). The profile path never depends on a
    recognised drop; ``extra`` (recognised drop points) can only widen it.
    Points below the virtual screen are handled by sweep_points_native()."""
    block = getattr(view, "sweep_block", None)
    grid, cap = _sweep_grid(view, label, body, extra)
    points = []
    for x, y in grid:
        if not in_action((x, y), 8):
            continue
        if block is not None:
            wx, wy = reduced((x, y))
            if not (0 <= wy < block.shape[0] and 0 <= wx < block.shape[1]) or block[max(0, wy-2):wy+3, max(0, wx-2):wx+3].any():
                continue
        points.append((x, y))
    return points[:cap]


def world_native(point, native_width):
    """v17s: native pixel of a virtual point continued along the world band
    (virtual = width-scaled native + WORLD_BAND_SHIFT), also below the virtual
    screen where the real native rows are hidden (2372-2630) or shown in the
    HUD part of the virtual screen (2630+)."""
    scale = native_width / NATIVE[0]
    return (int(round(point[0] * scale)), int(round((point[1] - WORLD_BAND_SHIFT) * scale)))


def sweep_points_native(view, label, body, extra, native, veto_fn, zone):
    """v17s (user rule 2026-11-30 17:43, 圖片1.png「資訊欄以內」): sweep points
    that fall outside the virtual action rectangle (a helper standing at the
    bottom edge, 17:30 live: 「幫手身下沒有可安全點擊的位置」) are continued in
    native pixels when they stay inside the info-bar boundary ``zone`` and
    off every hard exclusion (facility, Snorlax, its mat, the basket, name
    tags, balloons, HUD). Returns native points."""
    if native is None or veto_fn is None or not zone:
        return []
    grid, cap = _sweep_grid(view, label, body, extra)
    width = native.shape[1]
    candidates = []
    for point in grid:
        if in_action(point, 8):
            continue
        nx, ny = world_native(point, width)
        if not (zone["x0"] <= nx <= zone["x1"] and zone["y0"] <= ny <= zone["y1"]):
            continue
        if NATIVE_HUD_TOP <= ny and any(l <= nx <= r and t <= ny <= b for l, t, r, b in NATIVE_HUD_BOXES):
            continue
        candidates.append((nx, ny))
    if not candidates:
        return []
    top = max(0, min(y for _, y in candidates) - 60)
    bottom = min(native.shape[0], max(y for _, y in candidates) + 60)
    scale = WORK[0] / width
    strip = cv2.resize(native[top:bottom], (WORK[0], max(8, round((bottom - top) * scale))), interpolation=cv2.INTER_AREA)
    veto = veto_fn(strip, panels=True)
    points = []
    for nx, ny in candidates:
        wx, wy = round(nx * scale), round((ny - top) * scale)
        if veto[max(0, wy - 3):wy + 4, max(0, wx - 3):wx + 4].any():
            continue
        points.append((nx, ny))
    return points[:cap]


def tappable(point, margin=8):
    """v17i (user rule 2026-11-30 15:19, overrides the red line): a balloon,
    helper body or drop may be tapped anywhere in the visible world, including
    below the action rectangle down to TAP_RECT's bottom (world rows above the
    bottom buttons); HUD panels, facilities and Snorlax stay excluded by the
    protected masks."""
    x, y = point
    l, t, r, b = TAP_RECT
    return l + margin <= x < r - margin and t + margin <= y < b - margin


def in_action(point, margin=0):
    x, y = point
    l, t, r, b = ACTION_RECT
    return l+margin <= x < r-margin and t+margin <= y < b-margin


def read_image(path, flags=cv2.IMREAD_COLOR):
    img = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    if img is None:
        raise ValueError(f'無法解碼 {path}')
    return img


def rectangle(mask, box, value):
    x, y, r, b = box
    cv2.rectangle(mask, (x, y), (r, b), value, cv2.FILLED)


@dataclass(frozen=True)
class Target:
    kind: str
    label: str
    point: Point
    bubble: Point | None = None
    alternate: Point | None = field(default=None,compare=False)
    # v17f: native emulator pixel of a drop outside the virtual screen (tap point)
    native: Point | None = field(default=None,compare=False)


@dataclass
class View:
    camp: bool
    targets: tuple[Target, ...] = ()
    home: bool = False
    image: np.ndarray | None = field(default=None, repr=False)
    ground_mask: np.ndarray | None = field(default=None, repr=False)
    motion_mask: np.ndarray | None = field(default=None, repr=False)
    helpers: tuple[tuple[str, Point], ...] = ()
    unresolved_bubbles: tuple[str, ...] = ()
    feet_checks: tuple[str, str] = ('UNKNOWN', 'UNKNOWN')
    reframe_bubbles: tuple[tuple[str,Point,Point | None], ...] = ()
    observed_drops: tuple[Target, ...] = ()
    visible_floor: np.ndarray | None = field(default=None, repr=False)
    # Computations belong to these exact pixels and masks, never to the next
    # observation. The signature also detects callers replacing/mutating arrays.
    background_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    feet_regions: tuple[tuple[str, Point, Rect], ...] = ()
    sweep_block: object = field(default=None, repr=False, compare=False)
    scene_status: str = 'UNKNOWN'
    hud_verified: bool = False
    illumination: tuple = ()
    scene_key: str | None = None
    # A system heads-up banner covered the top HUD title only (not a page change).
    top_overlay: bool = False
    # Snorlax itself was identified (home needs Snorlax AND a helper). Only
    # lets the camp return wait for a helper; it never completes a cycle.
    home_snorlax: bool = False
    # v17: (island, lighting, distance, next-island distance) from the panorama DB.
    island_match: tuple | None = None
    # v17k: drops in native rows outside the virtual screen (native tap points);
    # tapped directly, never entered in the drop ledger.
    offscreen_drops: tuple = ()
    _verified_by: object = field(default=None,init=False,repr=False,compare=False)


@dataclass(frozen=True)
class Object:
    label: str
    point: Point
    box: Rect
    score: float
    role: str


def separated(candidates, radius):
    """Keep separate instances, removing only near-identical template hits."""
    selected = []
    for obj in sorted(candidates, key=lambda item: item.score, reverse=True):
        if any(np.hypot(obj.point[0] - item.point[0], obj.point[1] - item.point[1]) < radius
               for item in selected):
            continue
        selected.append(obj)
    return selected


class Vision:
    def __init__(self, root: Path):
        base = Path(root) / 'patrol_data/datasets/cmd_vision'
        records = json.loads((base / 'calibration.json').read_text(encoding='utf-8'))['records']
        self.anchors, self.templates, self.bubbles = ([], [], [])
        self.anchor_ids, self.lower_anchors = [], []
        # One long-lived pool per Vision (no per-frame thread creation).
        self._pool = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1))
        self._last_top_overlay = False
        # v16: help-balloon reference measured on MuMu 4 (median of 109 balloons,
        # 2026-11-28); used by the icon-anchored recovery path only.
        self.icon_help_refs = []
        mumu_ref = Path(root) / HELP_ICON_REFERENCE
        if mumu_ref.is_file():
            data = mumu_ref.read_bytes()
            if hashlib.sha256(data).hexdigest() == HELP_ICON_REFERENCE_SHA256:
                ref = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if ref is not None and ref.shape == (22, 22, 3):
                    self.icon_help_refs.append(ref)
        self.scene_references = {}
        self.island_db = self._load_island_db(Path(root))
        self.island_facilities = self._load_island_facilities(Path(root))
        self.home_templates = {'snorlax': [], 'helper': []}
        icons = list(self._load_icons(Path(root)))
        for spec in records:
            file = base / (spec['asset_id'] + '.png')
            if hashlib.sha256(file.read_bytes()).hexdigest() != spec['sha256']:
                raise ValueError(f'辨識樣本已變更 {file}')
            bgr = read_image(file)
            if spec['role'] == 'hud':
                self.anchors.append((spec['roi'], bgr))
                self.anchor_ids.append(spec['asset_id'])
            elif spec['role'] == 'hud_lower':
                # Not a camp requirement on its own. It only confirms that the
                # HUD below a system heads-up banner is intact (see _hud_check).
                self.lower_anchors.append((spec['roi'], bgr))
            elif spec['role'] == 'scene_reference':
                rgba=read_image(file,cv2.IMREAD_UNCHANGED)
                self.scene_references.setdefault(spec['label'],[]).append(
                    View(True,image=rgba[:,:,:3].copy(),motion_mask=rgba[:,:,3].copy(),scene_key=spec['label']))
            elif spec['role'] == 'drop':
                icons.append(self._icon(spec.get('kind','berry'), spec['label'], file))
            elif spec['role'] == 'empty_background' and spec['label']=='flowering_cactus':
                self.cactus = bgr
            elif spec['role'] == 'body_mask':
                rgba = read_image(file, cv2.IMREAD_UNCHANGED)
                mask=cv2.resize(rgba[:, :, 3], (64, 64), interpolation=cv2.INTER_AREA) > 127
                if spec['label']=='heracross_lapis':
                    self.heracross_lapis=mask
                else:
                    self.heracross_mask=mask
            elif spec['role'] == 'shell_mask':
                rgba = read_image(file, cv2.IMREAD_UNCHANGED)
                self.shuckle_shell = cv2.resize(rgba[:,:,3], (40,40), interpolation=cv2.INTER_AREA) > 127
            elif spec['role'] == 'bubble':
                self.bubbles.append((spec['label'], self._bubble_feature(bgr)))
            elif spec['role'] == 'home_evidence':
                for scale in (.62, .75, .90, 1., 1.11, 1.25, 1.4):
                    patch = cv2.resize(bgr, None, fx=scale/2, fy=scale/2, interpolation=cv2.INTER_AREA)
                    self.home_templates[spec['label']].append(patch)
            else:
                variants=[(bgr,spec)]
                if spec.get('mirror'):
                    width=bgr.shape[1]
                    reflected=dict(spec)
                    reflected['point']=[width-1-spec['point'][0],spec['point'][1]]
                    l,t,r,b=spec['box']
                    reflected['box']=[width-1-r,t,width-1-l,b]
                    variants.append((cv2.flip(bgr,1),reflected))
                for pixels,variant in variants:
                    for scale in (0.69, 0.8, 0.91, 1.0, 1.1, 1.22, 1.38, 1.59, 1.85):
                        patch = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                        small = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY),
                                           None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
                        self.templates.append((small, patch, scale, variant))
        self.drop_templates = self._catalog_scales(icons)
        # Real light/shade observations of the same solid berry (8e01fcdd and
        # a4acf1b8). Normalize observed camera pixels to compare both lighting
        # conditions with the unmodified catalogue image.
        self.shade_lut = np.minimum(255, np.arange(256)[:,None,None] /
                                    np.float32((.68,.82,.85))).astype(np.uint8)
        self.last_shift = None
        self.sift = cv2.SIFT_create(nfeatures=650, contrastThreshold=0.018)
        self._inspection_key = None
        self._inspection_view = None
        self._pair_cache = {}
        self._lighting_reference = None
        self._scene_reference = None
        self._view_owner = object()

    def _load_icons(self, root):
        for folder, kind in (('Berries', 'berry'), ('Ingredients', 'ingredient')):
            with (root / 'data' / (folder + '.csv')).open(encoding='utf-8-sig', newline='') as f:
                for row in csv.DictReader(f):
                    path = root / 'images' / folder / row['image']
                    yield self._icon(kind, path.stem, path)

    @staticmethod
    def _load_island_db(root):
        """v17: island histograms + floor chroma seeds; None if not built."""
        base = Path(root) / ISLAND_DB
        try:
            meta = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))['images']
            data = np.load(base / 'island_features.npz')
            hist, seeds = data['hist'].astype(np.float32), data['floor_lab'].astype(np.float32)
        except (OSError, KeyError, ValueError):
            return None
        if len(meta) != len(hist) or len(meta) != len(seeds) or not len(meta):
            return None
        return {'meta': meta, 'hist': hist, 'seeds': seeds}

    def island_of(self, img):
        """(island, lighting, distance, next island distance) of a working-size
        camp frame, or None when the database is missing or the match is not
        clear. Uses only the world band (HUD excluded)."""
        db = self.island_db
        if db is None:
            return None
        hsv = cv2.cvtColor(img[TOP:BOTTOM], cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [18, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
        h = (h / max(1.0, float(h.sum()))).astype(np.float32)
        ranked = sorted((cv2.compareHist(h, ref, cv2.HISTCMP_BHATTACHARYYA), i) for i, ref in enumerate(db['hist']))
        best, index = ranked[0]
        island = db['meta'][index]['island']
        other = next((d for d, i in ranked if db['meta'][i]['island'] != island), 1.0)
        if best > ISLAND_MAX_DIST or other - best < ISLAND_MIN_MARGIN:
            return None
        return island, db['meta'][index]['time_of_day'], float(best), float(other)

    def _adaptive_floor(self, img, island):
        """v17 adaptive floor for islands without a tuned detector (灰褐洞窟,
        黃金舊發電廠). The time-of-day filter shifts the floor colour as a whole
        and the camp light adds a warm pool around Snorlax, so the floor is
        modelled per frame: the dominant chroma peak near the island's panorama
        seeds (all lightings) plus a second peak within 28 (lit pool vs shade);
        floor = Lab chroma within FLOOR_CHROMA_RADIUS of the segment joining
        them, with very dark and white pixels excluded. Returns a 0/255 mask."""
        db = self.island_db
        seeds = [db['seeds'][i][1:] for i, m in enumerate(db['meta']) if m['island'] == island]
        if not seeds:
            return None
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        light, chroma = lab[..., 0], lab[..., 1:].astype(np.float32)
        band = lab[TOP:BOTTOM].reshape(-1, 3)
        top = FLOOR_LIGHT_MAX.get(island, 235)
        usable = band[(band[:, 0] > 30) & (band[:, 0] < top)][:, 1:].astype(np.intp)
        if len(usable) < 3000:
            return None
        histogram = np.zeros((256, 256), np.float32)
        np.add.at(histogram, (usable[:, 0], usable[:, 1]), 1)
        histogram = cv2.GaussianBlur(histogram, (0, 0), 2)
        rows, cols = np.mgrid[0:256, 0:256]
        near = np.min([np.hypot(rows - s[0], cols - s[1]) for s in seeds], axis=0) <= FLOOR_PEAK_SEED_DISTANCE
        seeded = np.where(near, histogram, 0)
        if seeded.max() <= 0:
            return None
        main = np.unravel_index(int(np.argmax(seeded)), histogram.shape)
        ring = np.hypot(rows - main[0], cols - main[1])
        second = np.where((ring > 8) & (ring <= 28), histogram, 0)
        other = np.unravel_index(int(np.argmax(second)), histogram.shape)
        if second[other] < .25 * histogram[main]:
            other = main
        p, q = np.float32(main), np.float32(other)
        self._last_floor_model = (island, p, q)
        v = q - p
        if float(v @ v) < 1e-6:
            distance = np.linalg.norm(chroma - p, axis=-1)
        else:
            t = np.clip(((chroma - p) @ v) / float(v @ v), 0, 1)
            distance = np.linalg.norm(chroma - (p + t[..., None] * v), axis=-1)
        floor = ((distance <= FLOOR_CHROMA_RADIUS) & (light > 30) & (light < top)).astype(np.uint8) * 255
        floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(floor)
        keep = np.zeros(count, np.uint8)
        keep[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] > 500, 255, 0)
        floor = keep[labels]
        floor[:TOP] = floor[BOTTOM:] = 0
        return floor

    def floor_fraction(self, patch_bgr, scene):
        """v17: share of a native patch (e.g. the strip above Snorlax) that is
        plain floor of the current island. Facilities (tent, pot, incense,
        box), helpers and Snorlax are not floor. Used before any zoom touch
        outside the virtual screen; unknown scene -> 0."""
        if patch_bgr is None or not patch_bgr.size:
            return 0.0
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        if scene in ADAPTIVE_FLOOR_SCENES:
            model = getattr(self, '_last_floor_model', None)
            if not model or model[0] != scene:
                return 0.0
            _, p, q = model
            lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)
            chroma, light = lab[..., 1:].astype(np.float32), lab[..., 0]
            v = q - p
            if float(v @ v) < 1e-6:
                distance = np.linalg.norm(chroma - p, axis=-1)
            else:
                t = np.clip(((chroma - p) @ v) / float(v @ v), 0, 1)
                distance = np.linalg.norm(chroma - (p + t[..., None] * v), axis=-1)
            mask = (distance <= FLOOR_CHROMA_RADIUS) & (light > 30) & (light < FLOOR_LIGHT_MAX.get(scene, 235))
        elif scene == 'cyan_grass':
            mask = ((cv2.inRange(hsv, (74, 105, 140), (108, 215, 255)) > 0)
                    | (cv2.inRange(hsv, *self.CLOUD_SHADE_RANGE) > 0)
                    | (cv2.inRange(hsv, WARM_GRASS_RANGE[0], WARM_GRASS_RANGE[1]) > 0)
                    | (cv2.inRange(hsv, (74, 45, 45), (126, 235, 255)) > 0))
        else:   # canyon (POCO-era calibration only) and unknown: never outside the screen
            return 0.0
        return float(np.mean(mask))

    def _inspect_adaptive_floor(self, img, island):
        floor = self._adaptive_floor(img, island)
        if floor is None or np.count_nonzero(floor[TOP:BOTTOM]) < 3000:
            return None
        gray = cv2.cvtColor(img[TOP:BOTTOM], cv2.COLOR_BGR2GRAY)
        if float(np.std(gray[floor[TOP:BOTTOM] != 0])) < FLOOR_MIN_STD.get(island, 4.0):
            return None
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        snorlax = self._cyan_snorlax(hsv) or self._mumu_snorlax(hsv)
        if snorlax is not None:
            rectangle(floor, snorlax.box, 0)
        motion = cv2.erode(floor, np.ones((3, 3), np.uint8))
        motion[:TOP] = motion[BOTTOM:] = 0
        return View(True, image=img, motion_mask=motion, visible_floor=floor,
                    scene_status='CAMP_READY', hud_verified=True, scene_key=island)

    def _load_island_facilities(self, root):
        """v17c: facility templates per adaptive-floor island (pot, treasure box,
        nap-island sign, incense), cropped from live 2026-11-30 frames."""
        out = {}
        base = Path(root) / ISLAND_FACILITIES
        for manifest in base.glob('*/manifest.json'):
            try:
                spec = json.loads(manifest.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            bank = []
            for item in spec.get('templates', ()):
                file = manifest.parent / item['file']
                data = file.read_bytes() if file.is_file() else b''
                if hashlib.sha256(data).hexdigest() != item.get('sha256'):
                    continue
                gray = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, None, fx=WORK[0] / NATIVE[0] / 2, fy=WORK[1] / NATIVE[1] / 2,
                                   interpolation=cv2.INTER_AREA)
                bank.append((item['label'], small))
            if bank:
                out[spec.get('island', manifest.parent.name)] = bank
        return out

    def _island_facilities(self, img, island):
        """Facility boxes (work px) on adaptive-floor islands: templates at
        half working resolution over 0.5-1.6 scales, plus the yellow tent and
        the blue bed mat around Snorlax (touching it counts as Snorlax)."""
        found = []
        bank = getattr(self, 'island_facilities', {}).get(island, ())
        if bank:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            half = cv2.resize(gray, (WORK[0] // 2, WORK[1] // 2), interpolation=cv2.INTER_AREA)
            # world band only (HUD panels gave spurious matches)
            row0 = (TOP - 30) // 2
            half = half[row0:(BOTTOM + 10) // 2]
            for label, template in bank:
                best = None
                for scale in FACILITY_SCALES:
                    t = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    if t.shape[0] < 8 or t.shape[1] < 8 or t.shape[0] >= half.shape[0] or t.shape[1] >= half.shape[1]:
                        continue
                    result = cv2.matchTemplate(half, t, cv2.TM_CCOEFF_NORMED)
                    _, score, _, (x, y) = cv2.minMaxLoc(result)
                    if (score >= FACILITY_LABEL_SCORE.get(label, FACILITY_MIN_SCORE)
                            and (best is None or score > best[0])):
                        best = (score, x, y, t.shape[1], t.shape[0])
                if best:
                    _, x, y, w, h = best
                    y += row0
                    box = (2 * x, 2 * y, 2 * (x + w), 2 * (y + h))
                    found.append(Object(label, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), box, 1., 'protected'))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        found += self._facility_labels(hsv)
        tent = cv2.inRange(hsv, (20, 150, 150), (32, 255, 255))
        tent[:TOP - 60] = 0
        _, _, stats, _ = cv2.connectedComponentsWithStats(tent)
        for x, y, w, h, area in stats[1:]:
            if area >= 900 and w >= 40 and h >= 30:
                found.append(Object('tent', (int(x + w // 2), int(y + h // 2)), (int(x), int(y), int(x + w), int(y + h)),
                                    1., 'protected'))
        return found

    @staticmethod
    def _facility_labels(hsv):
        """v17m (18:46 live: the 午睡島 sign was tapped as a 'bean sausage' at
        night and the generic notice answered 「要移動到午睡島嗎？」 with OK).
        Every camp facility (午睡島 sign, 鍋子, 薰香, 露營組合) shows a white,
        wide, rounded name tag with a coloured icon at its left, at any
        lighting. The area right under such a tag is protected. Help / candy
        balloons are about as wide as tall, so they never qualify."""
        white = cv2.inRange(hsv, (0, 0, 215), (179, 40, 255))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(white)
        found = []
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if not (34 <= w <= 110 and 9 <= h <= 26 and w >= 2.2 * h and area >= .55 * w * h):
                continue
            icon = hsv[y:y + h, x:x + max(6, w // 3)]
            colour = cv2.inRange(icon, (0, 120, 90), (179, 255, 255))
            if cv2.countNonZero(colour) < 6:
                continue
            # the facility itself hangs right under its tag (sign board ~63 work px
            # below the tag top; a helper's balloon 136 px below the pot tag is not it)
            box = (x - 14, y, x + w + 14, y + h + FACILITY_LABEL_DEPTH)
            found.append(Object('facility_label', ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), box, 1., 'protected'))
        return found

    @staticmethod
    def _berry_boxes(img, top=None, bottom=None):
        """Boxes (work px) of the berry basket's tan wooden face, padded up for
        the lid and the fruits it shows. Protected like a facility."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        tan = cv2.inRange(hsv, *BERRY_BOX_TAN)
        if top is not None:
            tan[:max(0, top)] = 0
        if bottom is not None:
            tan[bottom:] = 0
        tan = cv2.morphologyEx(tan, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(tan)
        (wmin, wmax), (hmin, hmax) = BERRY_BOX_SIZE
        found = []
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if not (wmin <= w <= wmax and hmin <= h <= hmax and .6 <= w / h <= 2.2):
                continue
            if area < BERRY_BOX_FILL * w * h:
                # A full basket shows fruits above its face (fill 0.84 on the
                # 2026-11-28 Lapis frame): its lower part is still a solid
                # rectangle, unlike stumps (<= 0.78) and Snorlax's paws (<= 0.96).
                if area < BERRY_BOX_MIN_FILL * w * h:
                    continue
                lower = labels[y + int(h * .45):y + h, x:x + w] == index
                if (lower.sum(axis=1) >= .9 * w).mean() < BERRY_BOX_FACE_ROWS:
                    continue
            box = (int(x) - 8, int(y - .5 * h), int(x + w) + 8, int(y + h) + 8)
            found.append(Object('berry_box', (int(x + w // 2), int(y + h // 2)), box, 1., 'protected'))
        return found

    @staticmethod
    def _snorlax_mat(img, snorlax, floor=None, min_saturation=25):
        """Box of the pale-blue bed mat touching Snorlax's box, or None.
        v17p: pixels of the island floor are never the mat (白花雪原 night snow
        is pale blue too and made the mat box cover the whole world band; on
        灰褐洞窟 74 frames the box is unchanged). On white-floor islands the
        bluish snow shade (S 33-48) joins the mat, so the mat needs S >= 55."""
        if snorlax is None:
            return None
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mat = cv2.inRange(hsv, (88, min_saturation, 150), (112, 170, 255))
        if floor is not None:
            mat[floor > 0] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mat)
        l, t, r, b = snorlax.box
        boxes = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if area < 400 or x > r or x + w < l or y > b or y + h < t:
                continue
            boxes.append((x, y, x + w, y + h))
        if not boxes:
            return None
        return (int(min(x for x, _, _, _ in boxes)), int(min(y for _, y, _, _ in boxes)),
                int(max(x for _, _, x, _ in boxes)), int(max(y for _, _, _, y in boxes)))

    @staticmethod
    def _floor_unknown_obstacles(floor, known, pixels=None):
        """v17: on adaptive-floor islands every sizeable non-floor blob inside
        the world band that is not already a known object is a protected
        unknown actor (exclusion only, never a touch point)."""
        blocked = cv2.bitwise_not(floor)
        blocked[:TOP] = blocked[BOTTOM:] = 0
        blocked = cv2.morphologyEx(blocked, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(blocked)
        obstacles = []
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if w < 26 or h < 26 or area < 200:
                continue
            if w * h > .20 * (BOTTOM - TOP) * WORK[0] or area < .35 * w * h:
                # Sprawling scenery (cliff edges, rock bands): already outside the
                # floor; a padded box would erase the walkable ground around it.
                continue
            cx, cy = x + w // 2, y + h // 2
            if any(o.box[0] - 5 <= cx <= o.box[2] + 5 and o.box[1] - 5 <= cy <= o.box[3] + 5 for o in known):
                continue
            if pixels is not None:
                pixels[labels == index] = 255
            obstacles.append(Object('unknown_actor', (int(cx), int(cy)),
                                    (int(x) - 12, int(y) - 12, int(x + w) + 12, int(y + h) + 12), 1., 'dynamic_protected'))
        return obstacles

    @staticmethod
    def _icon(kind, label, path):
        icon = read_image(path, cv2.IMREAD_UNCHANGED)
        if icon.ndim != 3 or icon.shape[2] != 4:
            raise ValueError(f'掉落物圖示缺少 alpha {path}')
        x, y, w, h = cv2.boundingRect((icon[:, :, 3] > 90).astype(np.uint8))
        rgba = cv2.resize(icon[y:y + h, x:x + w], (32, 32), interpolation=cv2.INTER_AREA)
        alpha = (rgba[:, :, 3] > 150).astype(np.uint8)
        interior = cv2.erode(alpha, np.ones((3, 3), np.uint8)).astype(bool)
        depth = cv2.distanceTransform(np.pad(alpha, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        sy, sx = np.unravel_index(np.argmax(depth), alpha.shape)
        hsv = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2HSV)
        rim = (alpha.astype(bool) & ~cv2.erode(alpha,np.ones((7,7),np.uint8)).astype(bool)
               & (hsv[:,:,2]<180) & (hsv[:,:,1]>78) & (hsv[:,:,0]<26))
        return (kind, label, w / h, rgba[:, :, :3].astype(np.float32), interior, rim, (int(sx), int(sy)))

    @staticmethod
    def _bubble_feature(bgr):
        # Normalize the visible white balloon, then compare the coloured symbol
        # and its spatial outline. Ignore scenery at the four corners.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 224), (179, 34, 255))
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError('氣泡樣本缺少白色外框')
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        patch = cv2.resize(bgr[y:y + h, x:x + w], (32, 36), interpolation=cv2.INTER_AREA)
        return patch[4:26, 5:27]

    def _find_bubbles(self, image, edges=None):
        """Whole balloons. With an `edges` list, balloons cut by the left or
        right screen edge inside the action band are appended there instead;
        callers may use those only as camera reframe hints, never as taps."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 224), (179, 34, 255))
        contours, _ = cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        island = getattr(self, '_last_island', None)
        if island and island[0] in WHITE_FLOOR_SCENES:
            # v17p: on 白花雪原 the snow (day S ~11, dusk S ~14) joins the white
            # mask and swallows the balloon outline. Balloons are neutral pure
            # white in every lighting (live S median 0), so a strict mask
            # separates them; the same shape and ink tests follow.
            strict = cv2.inRange(hsv, (0, 0, BALLOON_STRICT_V), (179, BALLOON_STRICT_S, 255))
            contours = list(contours) + list(cv2.findContours(strict, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0])
        result = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = (x + w // 2, y + h // 2)
            if not (15 <= w <= 61 and 16 <= h <= 70 and .70 <= w/h <= 1.20
                    and 2 < y and y+h < WORK[1]-2):
                continue
            edge = not (3 < x and x+w < WORK[0]-3)
            if edge and (edges is None or not BUBBLE_EDGE_REFRAME or not TOP <= cy < BOTTOM):
                continue
            if not 0.54 < cv2.contourArea(contour) / (w * h) < 0.9:
                continue
            patch = cv2.resize(image[y:y + h, x:x + w], (32, 36), interpolation=cv2.INTER_AREA)[4:26, 5:27]
            ink = np.min(patch, axis=2) < 192
            choices = []
            for kind, ref in self.bubbles:
                ref_ink = np.min(ref, axis=2) < 192
                overlap = np.sum(ink & ref_ink) / max(1, np.sum(ink | ref_ink))
                error = np.mean(cv2.absdiff(patch, ref)[ink | ref_ink]) if ink.any() else 255
                if overlap > BUBBLE_INK_OVERLAP[kind] and error < BUBBLE_INK_ERROR[kind]:
                    choices.append((error - 18 * overlap, kind))
                elif kind == 'candy' and overlap >= CANDY_SHAPE_OVERLAP and error < CANDY_ANY_COLOUR_ERROR:
                    # v17i: each species' candy has its own colour (怪顎龍:
                    # brown, overlap 0.93 but colour error 57.5 > 50, never
                    # tapped 15:11 live). A near-identical candy outline is
                    # enough; it is ranked after colour-matched choices.
                    choices.append((error - 18 * overlap + CANDY_SHAPE_PENALTY, kind))
            target = edges if edge else result
            if choices and (not any((np.hypot(cx - p[0], cy - p[1]) < 7 for _, p, _, _ in target))):
                target.append((min(choices)[1], (cx, cy), y + h, w))
        result.extend(self._icon_help_bubbles(image, hsv, white, result, edges))
        return result

    def hidden_band_bubbles(self, native_frame):
        """v17 (2026-11-30): balloons inside the native emulator rows that the
        virtual screen does not show (above and below the world band). They
        were simply invisible to the patrol. Returned as reframe hints only
        (kind, virtual point on the band edge, None): the existing bounded
        reframe pans the camera so the balloon enters the visible band, and
        only a later, fully visible balloon can be tapped."""
        if not isinstance(native_frame, np.ndarray) or native_frame.ndim != 3 or native_frame.shape[1] < 100:
            return ()
        height, width = native_frame.shape[:2]
        scale = WORK[0] / width
        hints = []
        for y0, y1, virtual_y in HIDDEN_NATIVE_BANDS:
            if y1 > height:
                continue
            strip = cv2.resize(native_frame[y0:y1], (WORK[0], max(8, round((y1 - y0) * scale))),
                               interpolation=cv2.INTER_AREA)
            for kind, (cx, _), _, _ in self._find_bubbles(strip):
                vx = int(round(cx * NATIVE[0] / WORK[0]))
                vx = min(max(vx, ACTION_RECT[0] + 1), ACTION_RECT[2] - 2)
                hints.append((kind, (vx, virtual_y), None))
        return tuple(hints)

    def hidden_band_drops(self, native_frame, force=False):
        """v17d (2026-11-30 13:16 土台龜): drops that fall into the native rows
        hidden by the virtual screen (large-bodied helpers drop below the
        visible band). Template-confirmed drops there are returned as observed
        drops with the virtual coordinate continued from the world band (the
        same geometry the patrol tracks use). v17f (user rule 2026-11-30
        14:18, overrides the red line): each also carries its native tap point,
        unless that point is on Snorlax, its mat or the berry box; the engine
        taps them directly. Body size and species do not matter: only where a
        drop actually lies."""
        if not isinstance(native_frame, np.ndarray) or native_frame.ndim != 3 or native_frame.shape[1] < 100:
            return ()
        if force:
            self._hidden_drop_scan_at = -1e9
            self._hidden_drop_cache = None
        height, width = native_frame.shape[:2]
        scale = WORK[0] / width                    # native -> work
        to_virtual = NATIVE[0] / width             # native -> virtual (width-scaled)
        # Speed: the template search costs ~0.3 s with a pile in view. When the
        # hidden rows did not change since the last scan, reuse its result.
        rows = np.concatenate([native_frame[y0:y1:8, ::8] for y0, y1 in HIDDEN_DROP_BANDS if y1 <= height])
        cached = getattr(self, '_hidden_drop_cache', None)
        if cached is not None and cached[0].shape == rows.shape and float(np.mean(cv2.absdiff(cached[0], rows))) < 2.0:
            return cached[1]
        # A changed view is re-scanned at most every HIDDEN_DROP_INTERVAL s; the
        # drop ledger keeps what was seen, so recovery does not need every frame.
        import time as _time
        now = _time.monotonic()
        if now - getattr(self, '_hidden_drop_scan_at', -1e9) < HIDDEN_DROP_INTERVAL:
            return ()
        self._hidden_drop_scan_at = now
        found = []
        for y0, y1 in HIDDEN_DROP_BANDS:
            if y1 > height:
                continue
            top = max(0, y0 - HIDDEN_DROP_PAD)
            strip = cv2.resize(native_frame[top:y1], (WORK[0], max(8, round((y1 - top) * scale))),
                               interpolation=cv2.INTER_AREA)
            terrain = np.full(strip.shape[:2], 255, np.uint8)
            veto = self._native_tap_veto(strip)
            island = getattr(self, '_last_island', None)
            for obj in self._drops(strip, terrain, veto,
                                   relaxed=bool(island and island[0] in ADAPTIVE_FLOOR_SCENES)):
                nx, ny = obj.point[0] / scale, top + obj.point[1] / scale
                if not y0 <= ny < y1:
                    continue                      # visible rows are handled by inspect()
                vx = int(round(nx * to_virtual))
                vy = int(round(ny * to_virtual)) + WORLD_BAND_SHIFT
                found.append(Target(obj.role, obj.label, (vx, vy), native=(int(round(nx)), int(round(ny)))))
        self._hidden_drop_cache = (rows, tuple(found))
        return self._hidden_drop_cache[1]

    def _native_tap_veto(self, strip, panels=False):
        """Hard exclusions in a work-scale strip of native rows: Snorlax's teal
        body, its pale-blue bed mat and the berry box (treasure box template /
        wood panel). The user's floor: never Snorlax (cooking) or the basket."""
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        veto = cv2.inRange(hsv, (84, 200, 60), (101, 255, 190))             # Snorlax body
        veto |= cv2.inRange(hsv, (88, 25, 150), (112, 170, 255))            # bed mat
        veto = cv2.morphologyEx(veto, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(veto)
        keep = np.zeros(count, np.uint8)
        keep[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] >= 60, 255, 0)      # not a drop's blue fleck
        veto = cv2.dilate(keep[labels], np.ones((9, 9), np.uint8))
        # v17l (17:41 live): a 'cacao' match on the yellow tent in the top
        # hidden rows opened 好露營組合 twice. The tent (yellow) and every
        # facility template are vetoed too.
        tent = cv2.inRange(hsv, (20, 150, 150), (32, 255, 255))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(tent)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if area >= 250:
                rectangle(veto, (x - 20, y - 20, x + w + 20, y + h + 20), 255)
        # v17o: facility / cooking name tags (「晚餐」 over Snorlax, 鍋子, 午睡島 …)
        for tag in self._facility_labels(hsv):
            rectangle(veto, (tag.box[0] - 6, tag.box[1] - 6, tag.box[2] + 6, tag.box[3]), 255)
        for basket in self._berry_boxes(strip):                              # v17q
            rectangle(veto, (basket.box[0] - 12, basket.box[1] - 12, basket.box[2] + 12, basket.box[3] + 12), 255)
        if panels:
            # v17o (zoom strip only): any sizeable white panel — Snorlax's meal
            # bubble 「晚餐／午餐／早餐」 opens cooking, balloons, name tags.
            white = cv2.inRange(hsv, (0, 0, 215), (179, 40, 255))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(white)
            for i in range(1, count):
                x, y, w, h, area = stats[i]
                if area >= 120:
                    rectangle(veto, (x - 8, y - 8, x + w + 8, y + h + 8), 255)
        for island, bank in getattr(self, 'island_facilities', {}).items():
            for label, template in bank:
                gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
                for scale in FACILITY_SCALES:
                    t = cv2.resize(template, None, fx=2 * scale, fy=2 * scale, interpolation=cv2.INTER_AREA)
                    if t.shape[0] >= gray.shape[0] or t.shape[1] >= gray.shape[1]:
                        continue
                    result = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
                    _, score, _, (x, y) = cv2.minMaxLoc(result)
                    if score >= FACILITY_LABEL_SCORE.get(label, FACILITY_MIN_SCORE):
                        rectangle(veto, (x - 12, y - 30, x + t.shape[1] + 12, y + t.shape[0] + 12), 255)
        return veto

    def _dim_light_bubbles(self, image, found, edges):
        """v17 (2026-11-30): under the dusk / night filters the white balloon
        drops below the V >= 224 white gate and the orange help icon below its
        V gate, so whole balloons were missed. When the brightest neutral
        pixels of the world band are dimmer than DIM_WHITE_LEVEL, rescale each
        channel so they read white again and run the same balloon detectors
        (same shape, ink-overlap and colour-error gates). Only balloons not
        already found are added; edge-cut ones stay reframe hints."""
        band = image[TOP:BOTTOM]
        levels = np.percentile(band.reshape(-1, 3), 99.7, axis=0)
        if float(levels.min()) >= DIM_WHITE_LEVEL:
            return []
        gain = np.clip(250.0 / np.maximum(levels, 1.0), 1.0, DIM_MAX_GAIN)
        if float(gain.max()) <= 1.02:
            return []
        lifted = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        extra_edges = []
        new = []
        for item in self._find_bubbles(lifted, extra_edges):
            if not any(np.hypot(item[1][0] - p[0], item[1][1] - p[1]) < 12 for _, p, _, _ in [*found, *new]):
                new.append(item)
        for item in extra_edges:
            if not any(np.hypot(item[1][0] - p[0], item[1][1] - p[1]) < 12 for _, p, _, _ in [*edges, *found, *new]):
                edges.append(item)
        return new

    def _icon_help_bubbles(self, image, hsv, white, found, edges=None):
        """v16 (2026-11-28): help balloons whose white outline merged with a
        neighbouring white object (mostly white flowers) fail the contour
        shape test above. Anchor on the orange help icon (a ring with a hole),
        rebuild the balloon box from the measured icon-to-balloon ratio and
        verify it with the same ink overlap / colour thresholds as above."""
        refs = [ref for kind, ref in self.bubbles if kind == 'help'] + self.icon_help_refs
        if not self.icon_help_refs:
            return []
        orange = cv2.inRange(hsv, (6, 110, 140), (26, 255, 255))
        contours, hierarchy = cv2.findContours(orange, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return []
        out = []
        for i, contour in enumerate(contours):
            if hierarchy[0][i][3] != -1 or hierarchy[0][i][2] == -1:
                continue                      # outer contour with a hole only (the ring)
            ix, iy, iw, ih = cv2.boundingRect(contour)
            s = max(iw, ih)
            if not 9 <= s <= 34 or cv2.contourArea(contour) < 25:
                continue
            cx, cy = ix + iw / 2 + HELP_ICON_DX * s, iy + ih / 2 + HELP_ICON_DY * s
            bw, bh = HELP_ICON_W * s, HELP_ICON_H * s
            x0, y0 = int(round(cx - bw / 2)), int(round(cy - bh / 2))
            x1, y1 = int(round(cx + bw / 2)), int(round(cy + bh / 2))
            if x0 < 4 or y0 < 3 or x1 > WORK[0] - 4 or y1 > WORK[1] - 3:
                # v16h: a help icon whose balloon is cut by the left/right screen
                # edge is only a camera-reframe hint (same as cut contour
                # balloons), never a tap. The icon itself must be fully visible.
                if (edges is not None and BUBBLE_EDGE_REFRAME and (x0 < 4 or x1 > WORK[0] - 4)
                        and 2 <= ix and ix + iw <= WORK[0] - 2 and TOP <= cy < BOTTOM
                        and not any(np.hypot(cx - p[0], cy - p[1]) < 12 for _, p, _, _ in [*edges, *found])):
                    ring = white[max(0, int(cy - s)):int(cy + s), max(0, int(cx - s)):int(cx + s)]
                    if ring.size and (ring > 0).mean() >= .35:
                        edges.append(('help', (int(round(cx)), int(round(cy))), min(y1, WORK[1] - 1),
                                      max(1, min(x1, WORK[0]) - max(x0, 0))))
                continue
            if not (15 <= x1 - x0 <= 61 and 16 <= y1 - y0 <= 70):
                continue
            if any(np.hypot(cx - p[0], cy - p[1]) < 12 for _, p, _, _ in [*found, *out]):
                continue
            box_white = (white[y0:y1, x0:x1] > 0).mean() + (orange[y0:y1, x0:x1] > 0).mean()
            if box_white < 0.60:
                continue
            patch = cv2.resize(image[y0:y1, x0:x1], (32, 36), interpolation=cv2.INTER_AREA)[4:26, 5:27]
            ink = np.min(patch, axis=2) < 192
            if not ink.any():
                continue
            for ref in refs:
                ref_ink = np.min(ref, axis=2) < 192
                overlap = np.sum(ink & ref_ink) / max(1, np.sum(ink | ref_ink))
                error = np.mean(cv2.absdiff(patch, ref)[ink | ref_ink])
                if overlap > BUBBLE_INK_OVERLAP['help'] and error < BUBBLE_INK_ERROR['help']:
                    out.append(('help', (int(round(cx)), int(round(cy))), y1, x1 - x0))
                    break
        return out

    def _objects(self, image, scene='canyon'):
        # Locate in half-size grayscale, verify the full colour patch. Only
        # annotated object interiors can produce a helper point.
        offset = 0
        gray = cv2.cvtColor(image[offset:952], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        result = []
        selected = [entry for entry in self.templates if entry[3].get('scene','canyon')==scene]
        # Coarse score maps are independent; OpenCV releases the GIL, so a
        # small pool computes them concurrently. Verification below stays
        # sequential and in the original template order (identical output).
        coarse = list(self._pool.map(
            lambda entry: cv2.matchTemplate(small, entry[0], cv2.TM_CCOEFF_NORMED), selected))
        for (template, patch, scale, spec), scores in zip(selected, coarse):
            peaks = (scores >= 0.81) & (scores == cv2.dilate(scores, np.ones((9, 9), np.uint8)))
            for sy, sx in zip(*np.nonzero(peaks)):
                x, y = (2 * int(sx), offset + 2 * int(sy))
                h, w = patch.shape[:2]
                x0, y0 = (max(x - 2, 0), max(y - 2, 0))
                roi = image[y0:y + h + 3, x0:x + w + 3]
                if roi.shape[0] < h or roi.shape[1] < w:
                    continue
                refined = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
                _, score, _, (ox, oy) = cv2.minMaxLoc(refined)
                if score < 0.86:
                    continue
                x, y = (x0 + ox, y0 + oy)
                observed = image[y:y + h, x:x + w]
                if observed.shape != patch.shape:
                    continue
                err = float(np.mean(cv2.absdiff(observed, patch)))
                if err > 31:
                    continue
                if spec['role'] == 'helper' and (score < 0.895 or err > 23):
                    continue
                if spec['asset_id'] == 'incense' and (score < 0.93 or err > 14):
                    continue
                if spec['asset_id'] == 'snorlax_partial' and (score < 0.93 or err > 14):
                    continue
                point = (round(x + spec['point'][0] * scale), round(y + spec['point'][1] * scale))
                # Recheck the colour in the actual proposed touch core as well
                # as the overall pose, allowing local lighting variation.
                if spec['role'] == 'helper':
                    u, v = (round(spec['point'][0] * scale), round(spec['point'][1] * scale))
                    core = cv2.absdiff(patch[v - 2:v + 3, u - 2:u + 3], observed[v - 2:v + 3, u - 2:u + 3])
                    if np.mean(core) > 35:
                        continue
                    if spec['label']=='mew':
                        # Reflection proposes a core; current connected pink
                        # pixels must prove a thick body interior, not a tail.
                        pink=cv2.inRange(cv2.cvtColor(observed,cv2.COLOR_BGR2HSV),
                                         (135,15,180),(179,90,255))
                        depth=cv2.distanceTransform(np.pad(pink,1),cv2.DIST_L2,5)[1:-1,1:-1]
                        if depth[v,u]<4:
                            continue
                l, t, r, b = spec['box']
                box = (round(x + l * scale), round(y + t * scale), round(x + r * scale), round(y + b * scale))
                result.append(Object(spec['label'], point, box, score - 0.001 * err, spec['role']))
        # Salamence moves its head and wings through several poses. Its two red
        # wings, red head marking and large connected blue body remain visible.
        # Use the same-frame silhouette if none of its pose crops matched.
        if not any((obj.label == 'salamence' for obj in result)):
            result.extend(self._salamence(image))
        if not any(o.label == 'shuckle' for o in result):
            result.extend(self._shuckle(image))
        for obj in self._heracross(image,scene):
            # Multiple Heracross can share a team; deduplicate each individual.
            if not any(o.label == obj.label and o.box[0] <= obj.point[0] <= o.box[2]
                       and o.box[1] <= obj.point[1] <= o.box[3] for o in result):
                result.append(obj)
        giant = self._giant_snorlax(image)
        if giant is not None:
            result = [o for o in result if o.role != 'snorlax']
            result.append(giant)
        return separated(result, 20)

    def _shuckle(self, image):
        # Its yellow head and narrow neck can swivel while the red shell and
        # white rings stay in place. Touch inside the actual visible shell.
        hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv,(0,106,108),(9,255,255))
        yellow = cv2.inRange(hsv,(18,92,145),(36,232,255))
        _, labels, shells, _ = cv2.connectedComponentsWithStats(red)
        _, head_labels, heads, _ = cv2.connectedComponentsWithStats(yellow)
        found = []
        for idx,(x,y,w,h,area) in enumerate(shells[1:],1):
            if not (222 < y < 880 and 25 <= w <= 100 and 20 <= h <= 77
                    and .89 < w/h < 1.75 and .24 < area/(w*h) < .58):
                continue
            shell = (labels[y:y+h,x:x+w]==idx).astype(np.uint8)
            norm = cv2.resize(shell*255,(40,40),interpolation=cv2.INTER_AREA)>127
            match = max(np.count_nonzero(norm&m)/np.count_nonzero(norm|m)
                        for m in (self.shuckle_shell,np.fliplr(self.shuckle_shell)))
            if match < .59:
                continue
            for j,(hx,hy,hw,hh,ha) in enumerate(heads[1:],1):
                if not (.27*w<hw<.60*w and .65*h<hh<1.32*h and .52<ha/(hw*hh)<.87
                        and x+.12*w<hx+hw/2<x+.89*w and y+.04*h<hy+hh<y+.44*h):
                    continue
                head = head_labels[hy:hy+hh,hx:hx+hw] == j
                middle = head[hh//5:hh//2].sum(axis=1).mean()
                neck = head[hh*3//4:].sum(axis=1).mean()
                if middle < .76*hw or not .25*hw < neck < .72*hw:
                    continue
                depth = cv2.distanceTransform(np.pad(shell,1),cv2.DIST_L2,5)[1:-1,1:-1]
                depth[:round(.20*h)] = depth[round(.74*h):] = 0
                depth[:,:round(.15*w)] = depth[:,round(.88*w):] = 0
                sy,sx = np.unravel_index(np.argmax(depth),depth.shape)
                if depth[sy,sx] > 2.8:
                    box=(round(x-.52*w),int(hy),round(x+1.50*w),round(y+1.28*h))
                    found.append(Object('shuckle',(int(x+sx),int(y+sy)),box,match,'helper'))
                break
        return found

    @staticmethod
    def _giant_snorlax(image):
        # A moving cloud or a sleeping face can defeat the face crop. The
        # connected teal outer body still surrounds a large pale belly. This
        # observation is used only to exclude the entire near-field body.
        hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        dark = cv2.inRange(hsv,(84,85,34),(117,255,174))
        _,_,stats,_ = cv2.connectedComponentsWithStats(dark)
        for x,y,w,h,area in stats[1:]:
            if not (w >= WORK[0]*.90 and 345 <= h < 690 and 160 <= y < 385
                    and .17 < area/(w*h) < .60):
                continue
            belly = hsv[y+round(.38*h):y+round(.65*h), x+round(.36*w):x+round(.64*w)]
            pale = cv2.inRange(belly,(8,0,151),(42,115,255))
            if np.count_nonzero(pale) < pale.size*.80:
                continue
            cx = int(x+w//2)
            half = round(h*.66)
            box = (cx-half,int(y)-8,cx+half,round(y+h*1.13))
            return Object('snorlax',(cx,round(y+h*.5)),box,1.,'snorlax')
        return None

    def _heracross(self, image, scene='canyon'):
        """Match the horn, shell and limb silhouette independently of eye pose."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        carapace = (cv2.inRange(hsv,(108,65,60),(118,200,220)) if scene=='cyan_grass'
                    else cv2.inRange(hsv, (95, 55, 55), (116, 185, 211)))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(carapace)
        objects = []
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if not (60 < w < 255 and 54 < h < 210 and .95 < w/h < 1.58
                    and .26 < area/(w*h) < .56 and y+h < 947 and y > 218):
                continue
            current = (labels[y:y+h, x:x+w] == index).astype(np.uint8)
            silhouette = cv2.resize(current * 255, (64,64), interpolation=cv2.INTER_AREA) > 127
            shape=self.heracross_lapis if scene=='cyan_grass' else self.heracross_mask
            poses = (shape, np.fliplr(shape))
            template = max(poses, key=lambda pose: np.count_nonzero(silhouette & pose))
            iou = np.count_nonzero(silhouette & template) / np.count_nonzero(silhouette | template)
            # Require the narrow fork above a much wider carapace and both
            # arms. This rejects blue signs, water and the other blue helpers.
            if iou < .73 or np.count_nonzero(silhouette[:12] & template[:12]) < 35:
                continue
            clearance = cv2.distanceTransform(np.pad(current, 1), cv2.DIST_L2, 5)[1:-1,1:-1]
            clearance[:round(.38*h)] = 0
            clearance[round(.72*h):] = 0
            clearance[:,:round(.32*w)] = 0
            clearance[:,round(.67*w):] = 0
            sy, sx = np.unravel_index(np.argmax(clearance), clearance.shape)
            if clearance[sy,sx] < 7:
                continue
            bounds = (int(x-3), int(y-3), int(x+w+3), int(y+h+4))
            objects.append(Object('heracross', (int(x+sx), int(y+sy)), bounds, float(iou), 'helper'))
        return objects

    @staticmethod
    def _salamence(image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, (87, 104, 118), (101, 255, 255))
        red = cv2.inRange(hsv, (168, 105, 125), (179, 255, 255))
        _, blue_labels, bodies, _ = cv2.connectedComponentsWithStats(blue)
        _, _, parts, _ = cv2.connectedComponentsWithStats(red)
        candidates = []
        for index, (x, y, w, h, area) in enumerate(bodies[1:], 1):
            if not (72 < w < 285 and 52 < h < 205 and (600 < area < 29500) and (236 < y < 822)):
                continue
            parts_near=[(px,py,pw,ph,sz) for px,py,pw,ph,sz in parts[1:]
                        if x-.42*w<px+pw/2<x+1.22*w and y-.96*h<py<y+.6*h]
            wings = [p for p in parts_near if p[2] > 0.26 * w and p[3] > 0.22 * h and (p[4] > area * 0.033)]
            head=[p for p in parts_near if .025*w<p[2]<.25*w and .10*h<p[3]<.64*h
                  and p[4]>area*.008 and y-.10*h<p[1]<y+.56*h]
            if len(wings) != 2 or not head or abs(wings[0][0] - wings[1][0]) < 0.33 * w:
                continue
            mask = (blue_labels[y:y + h, x:x + w] == index).astype(np.uint8)
            depth = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            # Select an interior pixel in the visible trunk, away from narrow
            # antennae and wings. The floor may lie inside the animal's bbox.
            depth[:round(h * 0.29)] = 0
            depth[round(h * 0.78):] = 0
            depth[:, :round(w * 0.19)] = 0
            depth[:, round(w * 0.78):] = 0
            sy, sx = np.unravel_index(np.argmax(depth), depth.shape)
            if depth[sy, sx] < 7:
                continue
            left = min(x, min((p[0] for p in wings)))
            top = min(y, min((p[1] for p in wings)))
            right = max(x + w, max((p[0] + p[2] for p in wings)))
            candidates.append(Object('salamence',(int(x+sx),int(y+sy)),
                                     (int(left),int(top),int(right),int(y+h+5)),.90,'helper'))
        return candidates

    @staticmethod
    def _terrain(image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        sand = cv2.inRange(hsv, (17, 36, 238), (32, 79, 255))
        dusk = cv2.inRange(hsv, (95, 52, 164), (110, 122, 252))
        floor = sand if np.count_nonzero(sand[TOP:BOTTOM]) > np.count_nonzero(dusk[TOP:BOTTOM]) else dusk
        # Take only connected expanses of known floor. An isolated similarly
        # coloured interior (Snorlax belly, signboard, tent) is not terrain.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(floor, 8)
        keep = np.zeros(count, np.uint8)
        keep[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] > 1400, 255, 0)
        return keep[labels]

    @staticmethod
    def _floor_below_snorlax(image, floor, box):
        """Locate a continuous strip of actual sand below both visible giant paws."""
        l, t, r, b = box
        width, height = r-l, b-t
        if width < 425 or height < 350:
            return None
        first = max(TOP,round(t+.67*height))
        # A pad may cross the red lower edge; the visible part outside it may
        # help identify the foot. Gesture clipping is applied independently.
        search_bottom = min(WORK[1],BOTTOM+28)
        last = min(search_bottom,b)
        if last-first < 50:
            return None
        hsv = cv2.cvtColor(image[first:last],cv2.COLOR_BGR2HSV)
        pads = cv2.inRange(hsv,(10,55,175),(18,114,225))
        _,_,components,_ = cv2.connectedComponentsWithStats(pads)
        paws = [(x,y+first,w,h) for x,y,w,h,area in components[1:]
                if .075*width < w < .19*width and 1.45 < w/h < 2.3
                and .65 < area/(w*h) < .91 and b-.22*height < first+y+h < b]
        if len(paws) != 2:
            return None
        (x,y,w,h),(rx,ry,rw,rh) = sorted(paws)
        if (not .30*width < rx-x < .52*width or abs((y+h)-(ry+rh))>7 or abs(w-rw)>8 or abs(h-rh)>10
                or not x+w <= (l+r)/2 <= rx):
            return None
        # At maximum magnification both paws can extend below the SQ. The
        # narrow gap between them still shows sand below the body shadow.
        strips = [(x,rx+rw,max(y+h,ry+rh)),
                  (x+w+round(.5*w),rx-round(.5*rw),max(y+h//2,ry+rh//2))]
        for left,right,start in strips:
            if right-left < 82:
                continue
            full_rows = np.all(floor[start:search_bottom,left:right] != 0,axis=1)
            runs = np.flatnonzero(np.diff(np.r_[False,full_rows,False])).reshape(-1,2)
            for a,z in runs:
                if z-a >= 16 and start+a+3 < BOTTOM-3:
                    return (int(left),int(start+a)+3,int(right)-1,int(start+z)-1)
        return None

    @staticmethod
    def _catalog_scales(icons):
        prepared = []
        for kind, label, ratio, icon, interior, rim, center in icons:
            # Game drops use the same illustrations as the catalogue, with a
            # brown outline, alpha antialiasing and a small contact shadow.
            colour = np.median(icon[interior], axis=0)
            anchor_idx = np.argmin(np.sum((icon[interior] - colour) ** 2, axis=1))
            anchor = icon[interior][anchor_idx].astype(np.int16)
            bank = []
            for side in (17, 19, 21, 23, 25, 28, 31, 34, 38, 43, 48, 54, 61):
                size = (max(10, round(side * min(1, ratio))), max(10, round(side * min(1, 1 / ratio))))
                target = cv2.resize(icon.astype(np.uint8), size, interpolation=cv2.INTER_AREA)
                mask = cv2.resize(interior.astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST)
                edge = cv2.resize(rim.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
                bank.append((target, mask, edge))
            prepared.append((kind, label, anchor, center, bank, False))
            if label == 'yacheberry':
                prepared.append((kind, label, anchor, center, bank, True))
        return prepared

    def dithered_drops(self, native_frame, force=False):
        """v17s: drops (and anything else) drawn dithered behind rocks or other
        scenery, as native tap targets: a grid of points (DITHER_TAP_SPACING)
        over each dithered blob, minus hard exclusions. Scenery does not react
        to taps; the user rule (2026-11-30) says where a drop is, it is safe.
        Throttled like hidden_band_drops; the latest blob boxes are kept in
        ``self.last_dither_boxes`` for the pre-tap re-check."""
        if not DITHERED_DROPS or not isinstance(native_frame, np.ndarray) or native_frame.ndim != 3:
            return ()
        height, width = native_frame.shape[:2]
        if height < DITHER_ROWS[1] or width < 400:
            return ()
        import time as _time
        if force:
            self._dither_scan_at = -1e9
        now = _time.monotonic()
        if now - getattr(self, '_dither_scan_at', -1e9) < DITHER_INTERVAL:
            return getattr(self, '_dither_cache', ())
        self._dither_scan_at = now
        y0, y1 = DITHER_ROWS
        img = native_frame[y0:y1].astype(np.int16)
        H, W = img.shape[:2]
        S = DITHER_STRIDE
        rows, cols = img[::S], img[:, ::S]

        def hd(a, d):
            return np.abs(a[:, d:] - a[:, :-d]).max(2).astype(np.float32)

        def vd(a, d):
            return np.abs(a[d:] - a[:-d]).max(2).astype(np.float32)
        near_h = ((hd(rows, 2)[:, :W - 5] + hd(rows, 3)[:, :W - 5]) / 2)[:, ::S]
        far_h = hd(rows, 5)[:, ::S]
        near_v = ((vd(cols, 2)[:H - 5] + vd(cols, 3)[:H - 5]) / 2)[::S]
        far_v = vd(cols, 5)[::S]
        h = min(near_h.shape[0], near_v.shape[0], far_h.shape[0], far_v.shape[0])
        w = min(near_h.shape[1], near_v.shape[1], far_h.shape[1], far_v.shape[1])
        near = cv2.blur((near_h[:h, :w] + near_v[:h, :w]) / 2, (5, 5))
        far = cv2.blur((far_h[:h, :w] + far_v[:h, :w]) / 2, (5, 5))
        mask = ((near - far > DITHER_MIN_SCORE) & (near > DITHER_MIN_NEAR)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        scale = WORK[0] / width
        to_virtual = NATIVE[0] / width
        found, boxes = [], []
        for index in range(1, count):
            bx, by, bw, bh, area = stats[index]
            if area * S * S < DITHER_MIN_AREA:
                continue
            nx0, ny0, nx1, ny1 = bx * S, by * S + y0, (bx + bw) * S, (by + bh) * S + y0
            boxes.append((nx0, ny0, nx1, ny1))
            points = []
            for ty in range(ny0 + DITHER_TAP_SPACING // 2, max(ny0 + DITHER_TAP_SPACING // 2 + 1, ny1), DITHER_TAP_SPACING):
                for tx in range(nx0 + DITHER_TAP_SPACING // 2, max(nx0 + DITHER_TAP_SPACING // 2 + 1, nx1), DITHER_TAP_SPACING):
                    gy, gx = (ty - y0) // S, tx // S
                    if 0 <= gy < labels.shape[0] and 0 <= gx < labels.shape[1] and labels[gy, gx] == index:
                        points.append((tx, ty))
            if not points:
                points = [((nx0 + nx1) // 2, (ny0 + ny1) // 2)]
            top, bottom = max(0, ny0 - 60), min(height, ny1 + 60)
            left, right = max(0, nx0 - 60), min(width, nx1 + 60)
            crop = native_frame[top:bottom]
            strip = cv2.resize(crop, (WORK[0], max(8, round(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            veto = self._native_tap_veto(strip, panels=True)
            for tx, ty in points[:DITHER_TAPS_PER_BLOB]:
                if not (8 <= tx <= width - 8):
                    continue
                wx, wy = round(tx * scale), round((ty - top) * scale)
                if veto[max(0, wy - 3):wy + 4, max(0, wx - 3):wx + 4].any():
                    continue
                found.append(Target('berry', 'dithered', (int(round(tx * to_virtual)),
                                                          int(round(ty * to_virtual)) + WORLD_BAND_SHIFT),
                                    native=(int(tx), int(ty))))
        self.last_dither_boxes = tuple(boxes)
        self._dither_cache = tuple(found)
        return self._dither_cache

    def _drops(self, image, terrain, blocked, relaxed=False, floor_outlines=False):
        # Adjacent items in a pile have touching outlines. Find the whole
        # group, then search its interior for separate alpha-masked sprites.
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        outlines = cv2.inRange(hsv, (1, 115, 38), (20, 255, 171))
        outlines[blocked != 0] = 0
        if floor_outlines:
            # v17j (16:40 live, 灰褐洞窟 at dusk): the warm dusk filter puts the
            # floor shading into the outline colour range (8,600 px); 2,780
            # template matches took 3 s per frame and doubled the step time.
            # A drop's dark outline is never floor, so floor pixels are no seeds.
            outlines[terrain != 0] = 0
        _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(outlines, np.ones((3, 3), np.uint8)))
        objects = []
        partly_hidden = []
        # v17j: a large, sparse outline group is a helper body, not a pile
        # (怪顎龍's red body at dusk: 158x135, outline density 0.21, 2,780
        # template matches = 3 s per frame). Piles are dense (0.42-0.55).
        for x, y, w, h, area in stats[1:]:
            if not (12 <= w <= 220 and 12 <= h <= 206 and (area >= 35)):
                continue
            if w * h > DROP_LARGE_GROUP and area < DROP_LARGE_MIN_DENSITY * w * h:
                continue
            x0 = max(0, x - 15)
            y0 = max(0, y - 15)
            band = terrain[y0:y + h + 15, x0:x + w + 15]
            if np.count_nonzero(band) < band.size * 0.09:
                continue
            raw_patch = image[y0:y + h + 15, x0:x + w + 15]
            group_start = len(objects)
            near_misses = []
            for kind, label, anchor, (sx, sy), bank, under_cloud in self.drop_templates:
                patch = cv2.LUT(raw_patch,self.shade_lut) if under_cloud else raw_patch
                lo = np.maximum(0, anchor - 47).astype(np.uint8)
                hi = np.minimum(255, anchor + 47).astype(np.uint8)
                if cv2.countNonZero(cv2.inRange(patch, lo, hi)) < 8:
                    continue
                for target, mask, edge in bank:
                    th, tw = target.shape[:2]
                    if th > h + 8 or tw > w + 8 or th > patch.shape[0] or (tw > patch.shape[1]):
                        continue
                    diff = cv2.matchTemplate(patch, target, cv2.TM_SQDIFF_NORMED, mask=mask)
                    if OCCLUDED_DROPS and label not in OCCLUDED_EXCLUDE:
                        lowest, _, (mx, my), _ = cv2.minMaxLoc(diff)
                        if lowest < OCCLUDED_SQDIFF_MAX:
                            near_misses.append((lowest, kind, label, patch, target, mask, edge, sx, sy, mx, my))
                    peaks = (diff < DROP_SQDIFF_MAX) & (diff == cv2.erode(diff, np.ones((7, 7), np.uint8)))
                    for oy, ox in zip(*np.nonzero(peaks)):
                        l = int(x0 + ox)
                        t = int(y0 + oy)
                        point = (l + int((sx + 0.5) * tw / 32), t + int((sy + 0.5) * th / 32))
                        inside = mask != 0
                        # A rectangular sprite crop includes transparent
                        # corners. A neighbour there must not hide an exposed
                        # fruit, but every verified body/rim pixel and the tap
                        # core must remain clear of the actual exclusion mask.
                        obscured = blocked[t:t + th, l:l + tw] != 0
                        px, py = point
                        # v17d: only the tap core must be clear of the hard
                        # exclusions; a sprite partly overlapping one is still
                        # a drop (it was rejected on any overlapping pixel).
                        overlap = (np.mean(obscured[inside | edge]) if DROP_ANYWHERE_SAFE
                                   else float(np.any(obscured & (inside | edge))))
                        if (overlap > (.5 if DROP_ANYWHERE_SAFE else 0) or
                                np.any(blocked[max(0,py-3):py+4,max(0,px-3):px+4])):
                            continue
                        candidate = patch[oy:oy + th, ox:ox + tw]
                        if edge.sum() < 5:
                            continue
                        actual_rim = candidate[edge].astype(np.int16)
                        reference_rim = target[edge].astype(np.int16)
                        rim_match = np.max(np.abs(actual_rim - reference_rim), axis=1) < 56
                        faint_jar_rim = rim_match.mean() < .54
                        if faint_jar_rim and (label != 'honey' or rim_match.mean() < .46 or diff[oy, ox] > .033):
                            continue
                        observed = candidate[inside].astype(np.float32)
                        expected = target[inside].astype(np.float32)
                        delta = observed - expected
                        lighting = np.clip(np.median(delta, axis=0), -30, 30)
                        error = float(np.mean(np.abs(delta - lighting)))
                        if error > DROP_ERROR_MAX or np.mean(np.abs(delta)) > 31:
                            continue
                        scene = observed - observed.mean(axis=0)
                        centered = expected - expected.mean(axis=0)
                        corr = float(np.sum(centered * scene) / max(1.0, np.linalg.norm(centered) * np.linalg.norm(scene)))
                        if faint_jar_rim and (corr < .89 or error > 18 or not self._honey_colours(candidate, target, inside)):
                            continue
                        if corr < DROP_CORR_MIN:
                            if label == 'lumberry' and corr > .54 and error < 16:
                                obj = Object(label, point, (l, t, l + tw, t + th), corr, kind)
                                partly_hidden.append((obj, candidate, target, inside, edge))
                            continue
                        strict = STRICT_DROP_GATE_RELAXED if relaxed else STRICT_DROP_GATE
                        if label == 'beansausage':
                            # v17m (18:46 live): the wooden 午睡島 sign at night
                            # matched a bean sausage; this one keeps the strict gate.
                            strict = STRICT_DROP_GATE
                        if label in ('softpotato', 'beansausage', 'warmingginger') and (
                            corr<strict[0] or error>strict[1] or rim_match.mean()<strict[2]
                        ):
                            continue
                        score = corr - 0.012 * error - 2 * diff[oy, ox]
                        objects.append(Object(label, point, (l, t, l + tw, t + th), score, kind))
            if len(objects) == group_start and near_misses:
                hidden = self._occluded_drop(near_misses, x0, y0, terrain, blocked, image)
                if hidden is not None:
                    objects.append(hidden)
        confirmed = separated(objects, 9)
        neighbours = [obj for obj in confirmed if obj.label == 'lumberry']
        for obj, candidate, target, inside, edge in partly_hidden:
            if self._berry_behind_neighbour(obj, candidate, target, inside, edge, neighbours):
                confirmed.append(obj)
        return separated(confirmed, 9)

    @staticmethod
    def _occluded_drop(near_misses, x0, y0, terrain, blocked, image=None):
        """v17q (user rule 2026-11-30 16:48, MuMu-20261130-164142-081): a drop
        partly hidden behind a helper (九尾's 蘋野果 behind 赫拉克羅斯's horn,
        41 % visible) never passed the whole-sprite gate. For an outline group
        with no regular match, the best near miss is re-scored on its visible
        pixels only: the hidden part must be one non-floor occluder entering
        from the sprite edge, and the visible part must match the catalogue
        sprite closely (colour, shape and outline). The tap goes to the
        deepest visible pixel; helpers never veto it (facilities, Snorlax,
        its mat and the HUD still do through ``blocked``)."""
        best = None
        for lowest, kind, label, patch, target, mask, edge, sx, sy, ox, oy in sorted(near_misses, key=lambda m: m[0])[:24]:
            th, tw = target.shape[:2]
            candidate = patch[oy:oy + th, ox:ox + tw]
            if candidate.shape[:2] != (th, tw):
                continue
            inside = mask != 0
            delta = candidate.astype(np.float32) - target.astype(np.float32)
            lighting = np.clip(np.median(delta[inside], axis=0), -30, 30)
            visible = inside
            for limit in (40, 30, 30):
                error_map = np.max(np.abs(delta - lighting), axis=2)
                visible = inside & (error_map < limit)
                if np.count_nonzero(visible) < 10:
                    break
                lighting = np.clip(np.median(delta[visible], axis=0), -30, 30)
            shown = np.count_nonzero(visible)
            fraction = shown / max(1, np.count_nonzero(inside))
            if shown < OCCLUDED_MIN_PIXELS or not OCCLUDED_FRACTION[0] <= fraction <= OCCLUDED_FRACTION[1]:
                continue
            hidden = inside & ~visible
            l, t = x0 + ox, y0 + oy
            floor = terrain[t:t + th, l:l + tw]
            if floor.shape != hidden.shape or np.mean(floor[hidden] == 0) < OCCLUDED_NONFLOOR:
                continue
            count, labels, stats, _ = cv2.connectedComponentsWithStats(hidden.astype(np.uint8), connectivity=8)
            if count < 2:
                continue
            main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            bx, by, bw, bh, barea = stats[main]
            if barea < .80 * np.count_nonzero(hidden):
                continue
            ring = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) & ~cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8))
            if not np.any((labels == main) & (ring != 0)):
                continue                     # an occluder comes in from outside the sprite
            seen = candidate[visible].astype(np.float32) - lighting
            expected = target[visible].astype(np.float32)
            error = float(np.mean(np.abs(seen - expected)))
            seen -= seen.mean(axis=0)
            expected -= expected.mean(axis=0)
            corr = float(np.sum(seen * expected) / max(1.0, np.linalg.norm(seen) * np.linalg.norm(expected)))
            rim = edge & visible
            if corr < OCCLUDED_CORR_MIN or error > OCCLUDED_ERROR_MAX or np.count_nonzero(rim) < OCCLUDED_MIN_RIM:
                continue
            rim_match = (np.max(np.abs(candidate[rim].astype(np.int16) - target[rim].astype(np.int16)), axis=1) < 56).mean()
            if rim_match < OCCLUDED_RIM_MATCH:
                continue
            depth = cv2.distanceTransform(np.pad(visible.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            vy, vx = np.unravel_index(int(np.argmax(depth)), depth.shape)
            if depth[vy, vx] < 2:
                continue
            px, py = l + int(vx), t + int(vy)
            if np.any(blocked[max(0, py - 3):py + 4, max(0, px - 3):px + 4]):
                continue
            if image is not None:
                # Basket guard (P0): the berry basket's tan wooden face (2026-11-28
                # Lapis frame, full basket not template-detected) gave a 'coffee'
                # on its counter digits. Real occluded drops: tan share <= 0.25.
                half = int(1.5 * max(tw, th))
                cx, cy = l + tw // 2, t + th // 2
                around = image[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
                if around.size and np.mean(cv2.inRange(cv2.cvtColor(around, cv2.COLOR_BGR2HSV),
                                                       *OCCLUDED_TAN_RANGE) > 0) > OCCLUDED_TAN_MAX:
                    continue
            score = corr - 0.012 * error - 2 * lowest - OCCLUDED_PENALTY
            if best is None or score > best.score:
                best = Object(label, (px, py), (l, t, l + tw, t + th), score, kind)
        return best

    def _opaque_berry_point(self, frame, obj):
        """Choose intact blue flesh. Checkerboard pixels over a cactus have no solid core."""
        cx,cy = native(*obj.point)
        l,t,r,b = obj.box
        x,y = native(l,t)
        x2,y2 = native(r,b)
        patch = frame[y:y2,x:x2]
        depths = []
        for variant in (patch,cv2.LUT(patch,self.shade_lut)):
            hsv = cv2.cvtColor(variant,cv2.COLOR_BGR2HSV)
            blue = cv2.inRange(hsv,(81,65,68),(105,255,255))
            depths.append(cv2.distanceTransform(np.pad(blue,1),cv2.DIST_L2,5)[1:-1,1:-1])
        depth = np.maximum(*depths)
        required = max(3,min(6,round(min(patch.shape[:2])*.09)))
        yy,xx = np.nonzero(depth>=required)
        if not len(xx):
            return None
        distance = np.hypot(xx+x-cx,yy+y-cy)
        i = int(np.argmin(distance))
        if distance[i] > min(patch.shape[:2])*.21:
            return None
        primary = int(xx[i]+x),int(yy[i]+y)
        offsets=np.hypot(xx+x-primary[0],yy+y-primary[1])
        eligible=(offsets>=8)&(offsets<=min(17,min(patch.shape[:2])*.28))&(distance<=min(patch.shape[:2])*.29)
        if not eligible.any():
            return primary,None
        # Maximise the solid disk around the second point while keeping it
        # genuinely apart from the first point and on the same berry.
        choice=int(np.argmax(np.where(eligible,depth[yy,xx]+offsets*.10,-1.)))
        alternate=int(xx[choice]+x),int(yy[choice]+y)
        return primary,alternate if in_action(alternate,8) else None

    @staticmethod
    def _honey_colours(candidate, target, inside):
        # The small jar has a teal lid over amber honey. At a width of 20 px
        # its antialiased brown rim can be less than one pixel wide.
        reference, observed = (cv2.cvtColor(a,cv2.COLOR_BGR2HSV) for a in (target,candidate))
        lid = (cv2.inRange(reference, (75,70,80), (104,255,255)) > 0) & inside
        jar = (cv2.inRange(reference, (5,145,130), (26,255,255)) > 0) & inside
        jar[:len(jar)//2] = False
        if np.count_nonzero(lid) < 10 or np.count_nonzero(jar) < 18:
            return False
        teal = cv2.inRange(observed, (70,45,120), (104,255,255)) > 0
        amber = cv2.inRange(observed, (6,95,115), (27,255,255)) > 0
        return teal[lid].mean() >= .84 and amber[jar].mean() >= .88

    @staticmethod
    def _berry_behind_neighbour(obj, image, target, inside, edge, neighbours):
        """Check the exposed body of a berry partly covered by an independently matched berry."""
        l, t, r, b = obj.box
        x, y = obj.point
        for neighbour in neighbours:
            a, c, d, e = neighbour.box
            if min(r,d) <= max(l,a) or min(b,e) <= max(t,c):
                continue
            # Keep the actual tap and a small interior around it clear.
            if a-3 <= x <= d+3 and c-3 <= y <= e+3:
                continue
            visible = np.ones_like(inside)
            visible[max(0,c-t):min(b,e)-t, max(0,a-l):min(r,d)-l] = False
            body = inside & visible
            rim = edge & visible
            fraction = np.count_nonzero(body) / np.count_nonzero(inside)
            if not .68 <= fraction <= .95 or np.count_nonzero(rim) < 14:
                continue
            outline = np.abs(image[rim].astype(np.int16) - target[rim].astype(np.int16))
            if (outline.max(axis=1) < 56).mean() < .73:
                continue
            actual, expected = image[body].astype(float), target[body].astype(float)
            delta = actual - expected
            if np.mean(np.abs(delta - np.clip(np.median(delta, axis=0), -30, 30))) > 10:
                continue
            actual -= actual.mean(axis=0)
            expected -= expected.mean(axis=0)
            corr = np.sum(actual * expected) / max(1., np.linalg.norm(actual) * np.linalg.norm(expected))
            if corr >= .80:
                return True
        return False

    @staticmethod
    def harvest_hud_evidence(before_frame, after_frame):
        """Verify actual harvest via Snorlax strength digits or ingredient bag counter pill."""
        result = {'energy_changed': False, 'bag_changed': False, 'collected': False}
        if (before_frame is None or after_frame is None
                or before_frame.shape != (NATIVE[1], NATIVE[0], 3)
                or after_frame.shape != (NATIVE[1], NATIVE[0], 3)):
            return result
        # 1. Top-right Snorlax strength bar (white background + dark brown digits)
        ea_bgr, eb_bgr = before_frame[200:275, 835:1125], after_frame[200:275, 835:1125]
        if (float(np.mean(np.all(ea_bgr > 225, axis=2))) > 0.50
                and float(np.mean(np.all(eb_bgr > 225, axis=2))) > 0.50):
            da = (cv2.cvtColor(ea_bgr, cv2.COLOR_BGR2GRAY) < 140).astype(np.uint8)
            db = (cv2.cvtColor(eb_bgr, cv2.COLOR_BGR2GRAY) < 140).astype(np.uint8)
            if int(np.count_nonzero(da ^ db)) >= 250:
                result['energy_changed'] = True
        # 2. Top-left ingredient bag counter pill (orange knife/fork badge + white xxx/800 pill)
        def _has_bag_pill(frame):
            icon = cv2.cvtColor(frame[415:490, 55:155], cv2.COLOR_BGR2HSV)
            orange = float(np.mean(cv2.inRange(icon, (10, 140, 200), (26, 255, 255)) > 0))
            pill = frame[415:490, 185:475]
            white = float(np.mean(np.all(pill > 230, axis=2)))
            return orange > 0.30 and white > 0.55

        pill_a, pill_b = _has_bag_pill(before_frame), _has_bag_pill(after_frame)
        if pill_b and not pill_a:
            result['bag_changed'] = True
        elif pill_a and pill_b:
            ba = (cv2.cvtColor(before_frame[415:490, 230:465], cv2.COLOR_BGR2GRAY) < 140).astype(np.uint8)
            bb = (cv2.cvtColor(after_frame[415:490, 230:465], cv2.COLOR_BGR2GRAY) < 140).astype(np.uint8)
            if int(np.count_nonzero(ba ^ bb)) >= 180:
                result['bag_changed'] = True
        result['collected'] = bool(result['energy_changed'] or result['bag_changed'])
        return result

    def inspect(self, image_bgr):
        if image_bgr is None or image_bgr.shape != (NATIVE[1], NATIVE[0], 3) or image_bgr.dtype != np.uint8:
            return View(False)
        # One exact-frame entry only. Hash bytes, not ndarray identity: camera
        # adapters can reuse and overwrite a buffer between observations.
        key = hashlib.blake2b(memoryview(np.ascontiguousarray(image_bgr)), digest_size=16).digest()
        if key == self._inspection_key and self._inspection_view is not None:
            view = replace(self._inspection_view)
            view.background_cache = self._inspection_view.background_cache
            view._verified_by=self._view_owner
            return view
        prepared, exposure = self._normalise_illumination(image_bgr)
        view = self._inspect_frame(prepared)
        view.top_overlay = bool(view.camp and self._last_top_overlay)
        if view.camp:
            # The reference contains current, fully re-detected objects and
            # exclusions. It never supplies old click coordinates to a frame.
            self._lighting_reference = replace(view)
        if exposure:
            # Geometry and evidence consumers always see the actual camera
            # pixels. Only recognition uses the validated exposure correction.
            view.image = cv2.resize(image_bgr,WORK,interpolation=cv2.INTER_AREA)
            view.illumination = exposure
        for name in ('image','ground_mask','motion_mask','visible_floor'):
            array = getattr(view,name)
            if array is not None:
                array.setflags(write=False)
        self._inspection_key, self._inspection_view = key, view
        result = replace(view)
        result.background_cache = view.background_cache
        result._verified_by=self._view_owner
        return result

    def remember_scene(self,view):
        """Retain one verified live observation, never a historical bank.

        Callers invoke this after capturing a current frame. Historical
        inspect() calls cannot silently replace the live continuity anchor.
        """
        if (not isinstance(view,View) or view._verified_by is not self._view_owner
                or not view.camp or view.scene_key!='cyan_grass'
                or view.image is None or view.motion_mask is None):
            return False
        self._scene_reference=replace(view)
        self._scene_reference.background_cache=view.background_cache
        if self._inspection_view is not None and not self._inspection_view.camp:
            self._inspection_key,self._inspection_view=None,None
        return True

    def _normalise_illumination(self, frame):
        """Recover a bounded camera filter from distributed static background.

        Uses the previous fully recognised camp when available, or a calibrated
        scene reference (such as cyan_grass) on cold start after HUD anchors
        confirm a camp frame. Unmatched islands or flat scenes are rejected.
        Each channel is fitted on unsaturated pixels, then checked on separate
        spatial patches; the entire detector reruns on the current pixels.
        """
        current = cv2.resize(frame,WORK,interpolation=cv2.INTER_AREA)
        if self._lighting_reference is not None and self._lighting_reference.motion_mask is not None:
            return self._fit_illumination(frame, current, self._lighting_reference)
        if not self.scene_references or any(
                np.mean(cv2.absdiff(current[y:b, x:r], anchor)) > 20
                for (x, y, r, b), anchor in self.anchors):
            return frame, ()
        for reference in self.scene_references.get('cyan_grass', ()):
            if reference.motion_mask is None:
                continue
            corrected, exposure = self._fit_illumination(frame, current, reference)
            if exposure:
                return corrected, exposure
        return frame, ()

    def _fit_illumination(self, frame, current, reference):
        mask = reference.motion_mask.copy()
        mask[:TOP] = mask[BOTTOM:] = 0
        candidate = View(False,image=current,motion_mask=mask)
        model = self._sift_model(reference,candidate)
        # A local filter can change feature ranking at its edge. Identity is
        # only a hypothesis here; the distributed texture tests below must
        # independently prove it before any correction is returned.
        matrix = np.float64([[1,0,0],[0,1,0]]) if model is None else model[0]
        if model is not None and np.max(np.abs(matrix[:,:2]-np.eye(2)))<.002 and np.max(np.abs(matrix[:,2]))<1.5:
            matrix=np.float64([[1,0,0],[0,1,0]])
        scale = float(np.hypot(matrix[0,0],matrix[0,1]))
        if not .8 <= scale <= 1.25 or abs(matrix[0,1]) > .04:
            return frame, ()
        aligned = cv2.warpAffine(current,matrix,WORK,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        available = cv2.warpAffine(mask,matrix,WORK,
                                  flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        valid = (reference.motion_mask!=0)&(available!=0)
        patches = []
        for y in range(TOP+15,BOTTOM-15,30):
            for x in range(18,WORK[0]-18,30):
                box = np.s_[y-12:y+13,x-12:x+13]
                selected = valid[box]
                if selected.mean()<.94:
                    continue
                a,b = reference.image[box][selected],aligned[box][selected]
                a,b = a.astype(np.float32),b.astype(np.float32)
                correlations=[]
                for channel in range(3):
                    good=(a[:,channel]>8)&(a[:,channel]<248)&(b[:,channel]>8)&(b[:,channel]<248)
                    if good.sum()<100 or a[good,channel].std()<9:
                        continue
                    ac,bc=a[good,channel]-a[good,channel].mean(),b[good,channel]-b[good,channel].mean()
                    correlations.append(float(np.sum(ac*bc)/max(1,np.linalg.norm(ac)*np.linalg.norm(bc))))
                if correlations and min(correlations)>.985:
                    patches.append((x,y,a,b))
        if len(patches)<12 or np.min(np.ptp(np.float32([(x,y) for x,y,_,_ in patches]),axis=0))<100:
            return frame, ()
        # Even/odd patches make fitting and validation spatially disjoint.
        a = np.concatenate([a for _,_,a,_ in patches[::2]])
        b = np.concatenate([b for _,_,_,b in patches[::2]])
        gain,offset=np.zeros(3,np.float32),np.zeros(3,np.float32)
        for channel in range(3):
            good=(a[:,channel]>8)&(a[:,channel]<248)&(b[:,channel]>8)&(b[:,channel]<248)
            if good.sum()<600 or np.ptp(a[good,channel])<55:
                return frame, ()
            ac,bc=a[good,channel]-a[good,channel].mean(),b[good,channel]-b[good,channel].mean()
            gain[channel]=np.sum(ac*bc)/max(1,np.sum(ac*ac))
            offset[channel]=np.median(b[good,channel]-gain[channel]*a[good,channel])
        if (gain.min()<.20 or gain.max()>1.5 or np.max(np.abs(offset))>65
                or np.max(np.abs(gain-1))<.035 and np.max(np.abs(offset))<4):
            return frame, ()
        hits = []
        for x,y,a,b in patches[1::2]:
            good=(a>8)&(a<248)&(b>8)&(b<248)
            if np.mean(np.abs(b-(gain*a+offset))[good])<3.5:
                hits.append((x,y))
        if len(hits)<4 or len(hits)<len(patches[1::2])*.85 or np.min(np.ptp(hits,axis=0))<80:
            return frame, ()
        # Irrecoverably clipped highlights/darkness cannot become authorised
        # targets. Such pixels remain untouched and fail ordinary templates.
        corrected = frame.copy()
        band = corrected[ACTION_RECT[1]:ACTION_RECT[3]]
        raw = band.copy()
        recovered = np.clip((raw.astype(np.float32)-offset)/gain,0,255).astype(np.uint8)
        saturated = (raw<=3)|(raw>=253)
        recovered[saturated] = raw[saturated]
        band[:] = recovered
        return corrected, (tuple(float(v) for v in gain),tuple(float(v) for v in offset),len(patches))

    def _hud_check(self, img):
        """Return (camp_hud_ok, top_overlay) for a working-size frame.

        An Android heads-up notification (Telegram, SMS, X, Pinterest ...)
        slides over working rows ~55-128 and hides only the camp_title anchor.
        It is not a game page and not a camera change. Accept the HUD only if
        every other anchor (menu, next goal) and the research capsule directly
        below the banner still match exactly; any other failure stays non-camp.
        """
        failed = [self.anchor_ids[i] if i < len(self.anchor_ids) else i
                  for i, ((x, y, r, b), anchor) in enumerate(self.anchors)
                  if np.mean(cv2.absdiff(img[y:b, x:r], anchor)) > 20]
        if not failed:
            return True, False
        if failed != ['camp_title'] or not self.lower_anchors:
            return False, False
        for (x, y, r, b), anchor in self.lower_anchors:
            if np.mean(cv2.absdiff(img[y:b, x:r], anchor)) > 20:
                return False, False
        return True, True

    @staticmethod
    def _modal_white(region, mask):
        """v17p: a game panel is neutral, nearly pure white (all real dialogs:
        |B-R| <= 0.1, 66-99 % of pixels >= 250 in every channel). 白花雪原 snow
        is tinted (day B-R ~ +11, dusk ~ -14) with < 2 % pure pixels and is
        floor, not a modal."""
        pixels = region[mask > 0].astype(np.float32)
        if not len(pixels):
            return False
        neutral = abs(float(np.mean(pixels[:, 0] - pixels[:, 2]))) <= MODAL_NEUTRAL_MAX
        return neutral and float(np.mean((pixels >= 250).all(axis=1))) >= MODAL_PURE_MIN

    def _inspect_frame(self, image_bgr):
        img = cv2.resize(image_bgr, WORK, interpolation=cv2.INTER_AREA)
        hud_ok, self._last_top_overlay = self._hud_check(img)
        if not hud_ok:
            return View(False)
        # A modal can retain the underlying HUD. Reject a large bright panel in
        # the camp (e.g., a dialog or menu) even if the corners remain visible.
        white = cv2.inRange(img[TOP:BOTTOM], (239, 239, 239), (255, 255, 255))
        for c in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if w > 215 and h > 86 and (cv2.contourArea(c) > w * h * 0.75) and \
                    self._modal_white(img[TOP + y:TOP + y + h, x:x + w], white[y:y + h, x:x + w]):
                return View(False)
        # The dusk canyon hue overlaps cloud-shaded Lapis pixels. Geometric
        # identity of a calibrated Lapis scene takes precedence over that
        # broad historical colour-only floor fallback.
        # v17: islands without a tuned floor detector (灰褐洞窟, 黃金舊發電廠) are
        # recognised from the panorama database first; Lapis and the canyon keep
        # their original detectors and order (no change for those islands).
        island = self.island_of(img)
        self._last_island = island
        if island is not None and island[0] in ADAPTIVE_FLOOR_SCENES:
            adaptive = self._inspect_adaptive_floor(img, island[0])
            if adaptive is None:
                return View(False,image=img,scene_status='UNSUPPORTED_CAMP_SCENE',hud_verified=True)
            floor,scene=adaptive.visible_floor,island[0]
        else:
            cyan=self._inspect_cyan_grass(img)
            if cyan is not None:
                if not cyan.camp:
                    return cyan
                floor,scene=cyan.visible_floor,'cyan_grass'
            else:
                floor,scene=self._terrain(img),'canyon'
                if np.count_nonzero(floor[TOP:BOTTOM]) < 3000:
                    return View(False,image=img,scene_status='UNSUPPORTED_CAMP_SCENE',hud_verified=True)
        objects = self._objects(img,scene)
        # v17q: the berry basket is protected on every island and in every light.
        objects += self._berry_boxes(img, TOP - 20, BOTTOM + 5)
        if scene in FLOOR_SCENES:
            hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
            snorlax=self._cyan_snorlax(hsv) or self._mumu_snorlax(hsv)
            if snorlax is not None:
                objects=[o for o in objects if o.role!='snorlax']+[snorlax]
            actor_pixels = np.zeros(floor.shape, np.uint8)
            if scene in ADAPTIVE_FLOOR_SCENES:
                # v17c: facilities and Snorlax's bed mat are protected boxes
                # (they also block post-help sweeps and drop taps); other
                # non-floor blobs stay unknown actors for drags/body taps only.
                objects+=self._island_facilities(img,scene)
                mat=self._snorlax_mat(img,snorlax,floor,MAT_MIN_S_WHITE if scene in WHITE_FLOOR_SCENES else 25)
                if mat is not None:
                    objects.append(Object('snorlax_mat',((mat[0]+mat[2])//2,(mat[1]+mat[3])//2),mat,1.,'protected'))
                objects+=self._floor_unknown_obstacles(floor,objects,actor_pixels)
            else:
                objects+=self._cyan_unknown_obstacles(hsv,objects,floor,actor_pixels)
        else:
            actor_pixels = None
        protected = np.zeros(floor.shape, np.uint8)
        facility_protected = np.zeros(floor.shape, np.uint8)
        # v12: drops are searched against the actual pixels of unidentified
        # "unknown_actor" blobs (mostly static grass tufts on Lapis), not their
        # padded boxes, so a berry lying beside a tuft is no longer hidden.
        # Taps/drags still use the full padded boxes in ``protected``.
        drop_protected = np.zeros(floor.shape, np.uint8)
        for obj in objects:
            if obj.role != 'helper':
                l, t, r, b = obj.box
                box = (l-6,t-6,r+6,b+6)
                strip = self._floor_below_snorlax(img,floor,obj.box) if obj.role == 'snorlax' and scene=='canyon' else None
                if not (DROP_ACTOR_PIXEL_MASK and actor_pixels is not None and obj.label == 'unknown_actor'):
                    if strip is None:
                        rectangle(drop_protected,box,255)
                    else:
                        body = np.zeros_like(drop_protected)
                        rectangle(body,box,255)
                        rectangle(body,strip,0)
                        drop_protected |= body
                if strip is None:
                    rectangle(protected,box,255)
                    if obj.role != 'dynamic_protected':
                        rectangle(facility_protected,box,255)
                else:
                    body = np.zeros_like(protected)
                    rectangle(body,box,255)
                    rectangle(body,strip,0)
                    protected |= body
                    if obj.role != 'dynamic_protected':
                        facility_protected |= body
        # Scenery outside the red rectangle is still visible. Ignore fixed HUD
        # panels in that outer ring, including catalogue icons on the controls.
        for box in ((17,58,467,157),(18,165,228,233),(402,158,481,233),
                    (12,782,232,842),(0,841,243,950),(270,850,483,932),
                    (235,919,336,951),(0,950,487,1084)):
            rectangle(protected,box,255)
            rectangle(facility_protected,box,255)
            rectangle(drop_protected,box,255)
        protected[:, :4] = protected[:, -4:] = 255
        facility_protected[:, :4] = facility_protected[:, -4:] = 255
        drop_protected[:, :4] = drop_protected[:, -4:] = 255
        # Collected-item counters can occupy almost the entire left edge.
        # They display the same item illustrations as the actual drops.
        overlay = cv2.inRange(img[:, :146], (224, 224, 224), (255, 255, 255))
        badges = []
        for contour in cv2.findContours(overlay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if 14 < x < 42 and 78 < w < 125 and (18 < h < 48) and (cv2.contourArea(contour) > w * h * 0.62):
                badges.append((x, y, w, h))
        for x, y, w, h in badges:
            rectangle(protected, (x - 5, y - 5, x + w + 5, y + h + 5), 255)
            rectangle(facility_protected, (x - 5, y - 5, x + w + 5, y + h + 5), 255)
            rectangle(drop_protected, (x - 5, y - 5, x + w + 5, y + h + 5), 255)
        if DROP_ACTOR_PIXEL_MASK and actor_pixels is not None and scene in ADAPTIVE_FLOOR_SCENES:
            # v17c (2026-11-30 08:31 灰褐洞窟): on adaptive-floor islands every
            # non-floor blob is an "unknown actor", including a pile of drops
            # and the rock scenery that drops lie behind. Masking those pixels
            # hid every drop of the pile (live: honey/corn/egg pile, 0 found).
            # Drops are searched everywhere except facilities, Snorlax, HUD and
            # template-identified helpers; taps and drags keep the boxes.
            pass
        elif DROP_ACTOR_PIXEL_MASK and actor_pixels is not None:
            drop_protected |= cv2.dilate(actor_pixels, np.ones((9, 9), np.uint8))
        else:
            drop_protected = protected
        helpers = [o for o in objects if o.role == 'helper']
        # v17q: a balloon drawn over the berry basket still belongs to the helper
        # in front of it; only the body tap point must avoid the basket.
        balloon_block = facility_protected.copy()
        for obj in objects:
            if obj.label == 'berry_box':
                rectangle(balloon_block, (obj.box[0] - 6, obj.box[1] - 6, obj.box[2] + 6, obj.box[3] + 6), 0)
        for obj in objects:
            if obj.role != 'helper' and obj.label != 'berry_box' and obj.role != 'dynamic_protected':
                l, t, r, b = obj.box
                rectangle(balloon_block, (l - 6, t - 6, r + 6, b + 6), 255)
        # A balloon just above the square can identify a helper for camera
        # repositioning. Both points must be in the SQ before a body tap.
        targets = []
        reframe = []
        edge_bubbles = []
        bubbles = self._find_bubbles(img, edge_bubbles)
        if DIM_LIGHT_BUBBLES:
            bubbles += self._dim_light_bubbles(img, bubbles, edge_bubbles)
        for kind, center, _, _ in edge_bubbles:
            # Part of the balloon is off screen: never a tap. A bounded camera
            # reframe (_reframe_bubble) may bring the whole balloon into view.
            if not balloon_block[center[1], center[0]]:
                reframe.append((kind, native(*center), None))
        for kind, center, tip, width in bubbles:
            if balloon_block[center[1], center[0]]:
                continue
            owners = []
            for obj in helpers:
                l, t, r, b = obj.box
                aligned = abs(center[0]-(l+r)/2) < max(width*.7,(r-l)*.24)
                if l < 5 or r > WORK[0]-5:
                    aligned |= abs(center[0]-obj.point[0]) < width*.65
                if aligned and -1.9*width < t-tip < 2.3*width and max(t,tip)<obj.point[1]<b:
                    owners.append(obj)
            # Mew: one stable head core whether a pose crop matched or not.
            # A matched crop stays the owner identity (and is still excluded
            # from the overlap test below); only its touch core is refined.
            template = None
            segmented = False
            if scene == 'cyan_grass' and (not owners or (len(owners) == 1 and owners[0].label == 'mew')):
                # Mew segmentation stays Lapis-only (calibrated on Lapis grass).
                mew = self._segment_mew(img, floor, facility_protected, center, tip, width)
                if mew is not None and (not owners or (mew.box[0]-6 <= owners[0].point[0] <= mew.box[2]+6
                                                       and mew.box[1]-6 <= owners[0].point[1] <= mew.box[3]+6)):
                    template = owners[0] if owners else None
                    segmented = template is None
                    owners = [mew]
            if len(owners) == 0 and scene in FLOOR_SCENES:
                seg = self._segment_bubble_body(img, floor, facility_protected, center, tip, width, scene)
                if seg is not None:
                    owners = [seg]
            if len(owners) != 1:
                # Less than a balloon width of usable space below the tail.
                # Moving the camera may expose a body; the hint never claims
                # a species, a body coordinate, or permission to tap one.
                if not owners and (not in_action(native(*center),8) or BOTTOM-tip < width):
                    reframe.append((kind,native(*center),None))
                continue
            owner = owners[0]
            px, py = owner.point
            if not (4 <= px < WORK[0]-4 and 4 <= py < WORK[1]-4):
                reframe.append((kind,native(*center),None))
                continue
            # Segmented bodies (generic or Mew) carry their own unmatched-pose
            # exclusion box; only facilities and Snorlax may veto them.
            lenient = owner.label == 'helper' or segmented or HELPERS_NEVER_VETO
            if (facility_protected if lenient else protected)[py - 4:py + 5, px - 4:px + 5].any():
                continue
            # v17q (user rule 2026-11-30 16:48): another helper overlapping the
            # owner's body no longer cancels the balloon tap.
            if not HELPERS_NEVER_VETO and any(o is not owner and o is not template and o.box[0]<=px<=o.box[2]
                                              and o.box[1]<=py<=o.box[3] for o in helpers): continue
            if not all(tappable(p,8) for p in (native(*center),native(px,py))):
                reframe.append((kind, native(*center), native(px,py)))
                continue
            targets.append(Target(kind, owner.label, native(px, py), native(*center)))
        solid = protected.copy()
        drop_solid = drop_protected.copy()
        for obj in helpers:
            rectangle(solid, obj.box, 255)
            rectangle(drop_solid, obj.box, 255)
        # v17d (user rule 2026-11-30 13:37): a template-confirmed drop may be
        # tapped wherever it lies, except on a facility, Snorlax or its mat
        # (and the HUD); helper boxes and scenery no longer hide drops. Sweeps
        # keep drop_solid (helper bodies included).
        drops = self._drops(img, floor, drop_protected if DROP_ANYWHERE_SAFE else drop_solid,
                            relaxed=scene in ADAPTIVE_FLOOR_SCENES,
                            floor_outlines=scene in ADAPTIVE_FLOOR_SCENES)
        observed = []
        for obj in drops:
            rectangle(solid, obj.box, 255)
            points = self._opaque_berry_point(image_bgr,obj) if obj.label=='yacheberry' else (native(*obj.point),None)
            if points is None:
                continue
            item = Target(obj.role, obj.label, points[0],alternate=points[1])
            if tappable(item.point,8):
                targets.append(item)
            else:
                observed.append(item)
        # Falling leaves and other tiny particle specks punch transient holes
        # in the floor; after erosion each speck blocks a 13 px square and a
        # drag corridor flips between clear and blocked with no camera change.
        # Fill only tiny holes fully enclosed by floor. Recognised drops,
        # helpers, Snorlax and facilities are carved back through ``solid``.
        visible_floor = cv2.bitwise_and(self._fill_specks(floor), cv2.bitwise_not(solid))
        # Erode around actual obstacles even if they lie outside the red ink.
        # The red rectangle limits the gesture itself; its border is not a rock.
        ground = cv2.erode(visible_floor, np.ones((13, 13), np.uint8))
        ground[:TOP+2,:] = ground[BOTTOM-2:,:] = 0
        ground[:,:LEFT+2] = ground[:,RIGHT-2:] = 0
        # Background edges near visible terrain give feature points. Disallow
        # recognised movable subjects, HUD and protected facilities below.
        landmarks = cv2.dilate(floor, np.ones((61, 61), np.uint8))
        # The cliffs, flowers and trees above the canyon floor move with the
        # camera. This strip remains available when a large Snorlax covers
        # most of the ground. Exclude the fixed HUD completely.
        landmarks[230:TOP] = 255
        landmarks[:230] = landmarks[780:] = 0
        for obj in objects:
            if obj.role in ('helper', 'snorlax','dynamic_protected'):
                rectangle(landmarks, obj.box, 0)
        for _, centre, tip, width in bubbles + edge_bubbles:
            # Balloon edges and their symbols animate independently of the
            # ground, including balloons with no recognised body owner.
            cx,cy = centre
            rectangle(landmarks,(cx-width//2-8,cy-width-8,cx+width//2+8,tip+8),0)
        for target in targets:
            cv2.circle(landmarks, reduced(target.point), 16, 0, -1)
        home, home_snorlax = self._home_parts(img, objects, scene, targets, reframe, floor)
        assigned = {t.bubble for t in targets if t.bubble is not None}
        assigned.update(centre for _,centre,_ in reframe)
        unresolved = tuple(kind for kind, centre, _, _ in bubbles
                           if TOP <= centre[1] < BOTTOM and native(*centre) not in assigned)
        feet = self._feet_checks(helpers, drops, floor, protected)
        view = View(True,tuple(targets),home,img,ground,landmarks,
                    tuple((o.label,native(*o.point)) for o in helpers), unresolved, feet, tuple(reframe),
                    tuple(observed),visible_floor)
        # v12f: work-px mask of everything a post-help sweep tap must avoid
        # (facilities, Snorlax, HUD, unknown-actor pixels, helper bodies).
        # v17q (user rule 2026-11-30 16:48): sweeps may cross other helpers'
        # bodies; facilities, Snorlax, its mat and the HUD stay excluded.
        view.sweep_block = drop_protected if HELPERS_NEVER_VETO else drop_solid
        view.feet_regions = tuple((o.label,native(*o.point),
                                   (*native(box[0],box[1]),*native(box[2],box[3])))
                                  for o in helpers for box in [self._feet_region(o)]
                                  if box is not None)
        view.scene_status,view.hud_verified = 'CAMP_READY',True
        view.scene_key=scene
        view.island_match = island
        view.home_snorlax = home_snorlax
        return view

    def _inspect_cyan_grass(self,img):
        """Recognise Lapis Lakeside anywhere on the map without central reference alignment.

        HUD anchors and modal rejection in _inspect_frame() already prove this
        is an unobstructed camp screen. Require contiguous cyan grass terrain
        with real background texture (rejecting flat synthetic frames) and
        exclude genuine daylight canyon sand.
        """
        hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        sand_raw=cv2.inRange(hsv,(17,36,238),(32,79,255))
        # v16c: Snorlax's cream belly at the closest zoom is sand-coloured and
        # filled the screen (2026-11-28 17:31: 89k "sand" px). Never count it.
        warm_belly=self._warm_snorlax_belly(hsv)
        if warm_belly is not None:
            rectangle(sand_raw,warm_belly,0)
        sc,sl,ss,_=cv2.connectedComponentsWithStats(sand_raw,8)
        sk=np.zeros(sc,np.uint8)
        sk[1:]=np.where(ss[1:,cv2.CC_STAT_AREA]>1400,255,0)
        sand_px=np.count_nonzero(sk[sl][TOP:BOTTOM])
        # At map edges (lakefront, forest, tent, Snorlax) grass is split into
        # smaller patches. Use 500 px components and a lower total threshold
        # once live Lapis continuity is already established.
        min_px=800 if self._scene_reference is not None else 2000
        # Clear / high-saturation Lapis grass (observed live H=97-100, S=138-165, V=232-250).
        raw=cv2.inRange(hsv,(74,105,140),(108,215,255))
        raw=self._grow_cloud_shade(hsv,raw)
        count,labels,stats,_=cv2.connectedComponentsWithStats(raw)
        keep=np.zeros(count,np.uint8)
        keep[1:]=np.where(stats[1:,cv2.CC_STAT_AREA]>500,255,0)
        floor=keep[labels]
        cyan_px=np.count_nonzero(floor[TOP:BOTTOM])
        # v16c: warm evening light shifts Lapis grass to H 60-74 (measured
        # 2026-11-28 17:43-18:15: median H 67-73, S 104-182, V 154-253). Use it
        # when there is too little regular grass, or when warm grass clearly
        # dominates (a few cool-tinted patches must not hide the real floor).
        warm_only=cv2.inRange(hsv,WARM_GRASS_RANGE[0],WARM_GRASS_RANGE[1])
        warm_px=np.count_nonzero(warm_only[TOP:BOTTOM])
        if cyan_px<min_px or warm_px>2*cyan_px:
            warm=cv2.bitwise_or(raw,warm_only)
            count,labels,stats,_=cv2.connectedComponentsWithStats(warm)
            keep=np.zeros(count,np.uint8)
            keep[1:]=np.where(stats[1:,cv2.CC_STAT_AREA]>500,255,0)
            if np.count_nonzero(keep[labels][TOP:BOTTOM])>=max(min_px,cyan_px):
                floor=keep[labels]
                cyan_px=np.count_nonzero(floor[TOP:BOTTOM])
        if cyan_px<min_px:
            # Dusk / deep-night Lapis fallback: reject canyon dusk overlap unless
            # a broad textured blue-green expanse is present.
            dusk=cv2.inRange(hsv,(95,52,164),(110,122,252))
            if np.count_nonzero(dusk[TOP:BOTTOM])>=3000 and self._scene_reference is None:
                return None
            raw=cv2.inRange(hsv,(74,45,45),(126,235,255))
            count,labels,stats,_=cv2.connectedComponentsWithStats(raw)
            keep=np.zeros(count,np.uint8)
            keep[1:]=np.where(stats[1:,cv2.CC_STAT_AREA]>500,255,0)
            floor=keep[labels]
            cyan_px=np.count_nonzero(floor[TOP:BOTTOM])
            if cyan_px<min_px:
                return None
        # Only defer to canyon when connected sand genuinely outweighs cyan grass
        # (Snorlax belly or light patches on Lapis can exceed 3000 sand-like px).
        if sand_px>cyan_px:
            return None
        # Reject flat / uniform tinted scenes that have no real map texture.
        roi_mask=floor[TOP:BOTTOM]!=0
        gray_roi=cv2.cvtColor(img[TOP:BOTTOM],cv2.COLOR_BGR2GRAY)
        if float(np.std(gray_roi[roi_mask]))<4.0:
            return None
        if CYAN_MEADOW_FLOOR:
            floor=self._join_meadow(hsv,floor)
        snorlax=self._cyan_snorlax(hsv) or self._mumu_snorlax(hsv)
        if snorlax is not None:
            rectangle(floor,snorlax.box,0)
        # Every non-floor pixel is an obstacle, including unfamiliar helper
        # limbs, translucent shadows, signs, balloons and animated leaves.
        # Separate large components cannot make an actor interior into floor.
        ground=cv2.erode(floor,np.ones((19,19),np.uint8))
        ground[:TOP+2]=ground[BOTTOM-2:]=0
        ground[:,:LEFT+2]=ground[:,RIGHT-2:]=0
        # Static comparison uses only the confirmed floor/nearby texture;
        # eroding the complement protects moving silhouettes at its boundary.
        motion=cv2.erode(floor,np.ones((3,3),np.uint8))
        motion[:TOP]=motion[BOTTOM:]=0
        return View(True,image=img,ground_mask=ground,motion_mask=motion,
                    visible_floor=floor,scene_status='CAMP_READY',hud_verified=True,
                    scene_key='cyan_grass')

    @staticmethod
    def _segment_bubble_body(img, floor, protected, center, tip, width, scene='cyan_grass'):
        """Segment a visible non-grass helper body directly under a bubble tip.

        Uses actual foreground contour and distance transform (never a fixed
        blind offset), strictly excluding floor, shadows, grass blades, and
        all protected regions.
        """
        cx, cy = center
        x0, x1 = max(0, cx - round(width * 2.6)), min(WORK[0], cx + round(width * 2.6))
        # v17i: never below the world band. The virtual rows under it come from
        # another native band (native 2630+), so a body "found" there was the
        # ground under a helper standing at the bottom edge (15:11 live,
        # 赫拉克羅斯: point (800,1982) = native ground, not its body). The
        # visible upper body is a valid touch point.
        y0, y1 = max(0, tip + 4), min(BOTTOM, tip + round(width * 5.2))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        roi_img = img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
        # Connected grass is already excluded by floor!=0; only drop neutral
        # ground shadows (low saturation & dark) so green Sceptile and dark-blue
        # Heracross bodies remain intact.
        non_floor = (floor[y0:y1, x0:x1] == 0).astype(np.uint8) * 255
        neutral_shadow = cv2.inRange(hsv, (0, 0, 0), (180, 55, 95))
        cyan_tint = cv2.inRange(hsv, (78, 105, 145), (106, 215, 255))
        if scene in ADAPTIVE_FLOOR_SCENES:
            # v17i: the Lapis cyan-grass tint exclusion erased 赫拉克羅斯's blue
            # body on 灰褐洞窟 (H 99-104, S 98-108): no owner, help never tapped.
            cyan_tint[:] = 0
        fg = cv2.bitwise_and(non_floor, cv2.bitwise_not(cv2.bitwise_or(neutral_shadow, cyan_tint)))
        fg[protected[y0:y1, x0:x1] != 0] = 0
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nc, nl, ns, _ = cv2.connectedComponentsWithStats(fg)
        best = None
        for idx in range(1, nc):
            bx, by, bw, bh, area = ns[idx]
            if area < 180 or area > 14000 or bw < 14 or bh < 14:
                continue
            bcx = x0 + bx + bw / 2
            if abs(bcx - cx) > max(width * 1.4, bw * 0.7):
                continue
            mask = (nl[by:by+bh, bx:bx+bw] == idx).astype(np.uint8)
            dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            sy, sx = np.unravel_index(np.argmax(dist), dist.shape)
            depth = float(dist[sy, sx])
            if depth < 5.0:
                continue
            px, py = int(x0 + bx + sx), int(y0 + by + sy)
            score = depth * 10.0 - (y0 + by - tip) * 0.5
            if best is None or score > best[0]:
                best = (score, px, py, (int(x0+bx), int(y0+by), int(x0+bx+bw), int(y0+by+bh)))
        if best is None:
            return None
        _, px, py, box = best
        return Object('helper', (px, py), box, 0.85, 'helper')

    # Mew (Lapis). Live POCO F6 observation 2026-11-25 plus 9 earlier Mew taps:
    # body pixels are H 145-152 / S 33-60 at night and H 159-178 / S 7-43 by
    # day (V >= 236). The blue eyes punch holes in the head; with holes the
    # generic deepest point flips between chest and forehead whenever Mew
    # blinks (65-73 native px). Filling only small enclosed holes keeps the
    # large round head as the deepest, stable core. The green ground shadow
    # is never pink, so it no longer extends the body box.
    MEW_PINK = ((125, 6, 170), (179, 100, 255))
    MEW_HOLE_MAX = 60      # work px; an eye is ~25, a tail loop over grass is larger
    MEW_MIN_AREA = 600     # filled body at farthest zoom: 1260-2450 work px
    MEW_MAX_AREA = 7000
    MEW_MIN_DEPTH = 8.0    # head core 12-16; Snorlax claws / item icons <= 5

    @classmethod
    def _mew_parts(cls, img, floor, protected, box):
        """Pale-pink components (eye holes filled) inside ``box`` (work px)."""
        x0, y0, x1, y1 = box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(WORK[0], x1), min(WORK[1], y1)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return []
        hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        pink = cv2.inRange(hsv, *cls.MEW_PINK)
        if floor is not None:
            pink[floor[y0:y1, x0:x1] != 0] = 0
        if protected is not None:
            pink[protected[y0:y1, x0:x1] != 0] = 0
        pink = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        holes = cv2.bitwise_not(pink)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
        h, w = pink.shape
        for i in range(1, count):
            x, y, bw, bh, area = stats[i]
            if area <= cls.MEW_HOLE_MAX and x > 0 and y > 0 and x + bw < w and y + bh < h:
                pink[labels == i] = 255
        count, labels, stats, _ = cv2.connectedComponentsWithStats(pink)
        parts = []
        for i in range(1, count):
            x, y, bw, bh, area = stats[i]
            if not cls.MEW_MIN_AREA <= area <= cls.MEW_MAX_AREA:
                continue
            mask = (labels[y:y+bh, x:x+bw] == i).astype(np.uint8)
            depth = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            sy, sx = np.unravel_index(np.argmax(depth), depth.shape)
            if depth[sy, sx] < cls.MEW_MIN_DEPTH:
                continue
            parts.append(((int(x0+x+sx), int(y0+y+sy)), (int(x0+x), int(y0+y), int(x0+x+bw), int(y0+y+bh)),
                          float(depth[sy, sx])))
        return parts

    def _segment_mew(self, img, floor, protected, center, tip, width):
        """Mew body whose head sits directly under this verified help bubble.

        The balloon is the anchor; the pink body only confirms the owner and
        gives the touch core. Observed core offset from the balloon centre:
        dx -2..+1, dy 42-52 work px (1.4-1.6 balloon widths), 13 samples.
        """
        cx, cy = center
        parts = self._mew_parts(img, floor, protected,
                                (cx - round(width * 2.6), tip - 2, cx + round(width * 2.6), tip + round(width * 5.2)))
        found = [(depth, point, box) for point, box, depth in parts
                 if abs(point[0] - cx) <= width * .8 and width * .8 <= point[1] - cy <= width * 2.6
                 and tip - 4 <= box[1] <= tip + width * 1.6]
        if not found:
            return None
        depth, point, box = max(found)
        return Object('mew', point, box, min(1., depth / 16), 'helper')

    def mew_near(self, view, point, radius=60):
        """True if a Mew body core is visible within ``radius`` native px of ``point``.

        Result verification only (owner still present after its balloon
        cleared); it never proposes an input coordinate.
        """
        image = getattr(view, 'image', None)
        if not getattr(view, 'camp', False) or image is None or image.shape[:2] != (WORK[1], WORK[0]):
            return False
        x, y = reduced(point)
        reach = round(radius * WORK[0] / NATIVE[0]) + 40
        for core, _, _ in self._mew_parts(image, getattr(view, 'visible_floor', None), None,
                                          (x - reach, y - reach, x + reach, y + reach)):
            if np.hypot(*(a - b for a, b in zip(native(*core), point))) <= radius:
                return True
        return False

    @staticmethod
    def _cyan_unknown_obstacles(hsv,known,floor=None,pixels=None):
        """Unmatched poses only create exclusions, never body touch points.

        ``pixels`` (optional) receives the actual component pixels (v12)."""
        obstacles=[]
        for lo,hi in [((135,18,160),(179,90,255)),((108,60,60),(120,200,230)),
                      ((45,55,80),(82,200,245))]:
            mask=cv2.inRange(hsv,lo,hi)
            if floor is not None:
                mask[floor!=0]=0
            mask[:TOP]=mask[BOTTOM:]=0
            _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
            for index,(x,y,w,h,area) in enumerate(stats[1:],1):
                if w<26 or h<26 or area<200:
                    continue
                cx,cy=x+w//2,y+h//2
                if any(o.box[0]-5<=cx<=o.box[2]+5 and o.box[1]-5<=cy<=o.box[3]+5 for o in known):
                    continue
                if pixels is not None:
                    pixels[labels==index]=255
                obstacles.append(Object('unknown_actor',(int(cx),int(cy)),
                                        (int(x)-12,int(y)-12,int(x+w)+12,int(y+h)+12),1.,'dynamic_protected'))
        return obstacles

    # Live POCO F6 burst 2026-11-24 (30 still frames, camera fixed): drifting
    # cloud shadows darken Lapis grass to H 72-88, S 103-146, V 112-234; the
    # strict floor range rejected 16.5 % of those pixels, which punched holes
    # in the walkable ground and turned shaded grass into "unknown_actor"
    # exclusions, so drag corridors flipped with no camera change.
    CLOUD_SHADE_RANGE = ((70, 100, 105), (90, 215, 255))
    CLOUD_SHADE_GROW = 6  # work px of geodesic growth from confirmed grass

    @staticmethod
    def _grow_cloud_shade(hsv, strict):
        """Accept shaded grass only where it is contiguous with confirmed grass.

        Geodesic growth is bounded so a dark actor touching the floor can gain
        at most a few pixels at its rim; the later erosion removes those.
        """
        lo, hi = Vision.CLOUD_SHADE_RANGE
        relaxed = cv2.bitwise_or(cv2.inRange(hsv, lo, hi), strict)
        grown = strict
        kernel = np.ones((3, 3), np.uint8)
        for _ in range(Vision.CLOUD_SHADE_GROW):
            nxt = cv2.bitwise_and(cv2.dilate(grown, kernel), relaxed)
            if np.array_equal(nxt, grown):
                break
            grown = nxt
        return grown

    @staticmethod
    def _join_meadow(hsv, floor):
        """Add the pale lakeshore meadow to the Lapis floor where it touches it.

        v12 (2026-11-26): the light-green strip along the lake (H 68-75,
        S 80-97, V ~250) was neither strict grass (S >= 105) nor cloud shade,
        so Shuckle's usual spot had no floor: Lum/Durin berries there were
        skipped by _drops (terrain band) and the strip itself was split into
        "unknown_actor" exclusions. Only large meadow components that touch
        confirmed grass are added; berries (H ~43, S ~140), helpers, Snorlax
        and leaves stay outside this narrow pale range.
        """
        meadow = cv2.inRange(hsv, *CYAN_MEADOW_RANGE)
        meadow[:TOP] = meadow[BOTTOM:] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(meadow)
        if count <= 1:
            return floor
        near = cv2.dilate(floor, np.ones((5, 5), np.uint8))
        touching = np.zeros(count, bool)
        touching[np.unique(labels[(near != 0) & (meadow != 0)])] = True
        keep = touching & (stats[:, cv2.CC_STAT_AREA] >= CYAN_MEADOW_MIN_AREA)
        keep[0] = False
        if not keep.any():
            return floor
        return cv2.bitwise_or(floor, np.where(keep[labels], 255, 0).astype(np.uint8))

    SPECK_MAX_AREA = 40  # work pixels (~250 native px); a berry or ingredient is far larger

    @staticmethod
    def _fill_specks(floor):
        holes = cv2.bitwise_not(floor)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
        if count <= 1:
            return floor
        h, w = floor.shape[:2]
        x, y, bw, bh, area = (stats[:, i] for i in range(5))
        enclosed = (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
        small = enclosed & (area <= Vision.SPECK_MAX_AREA)
        small[0] = False
        if not small.any():
            return floor
        filled = floor.copy()
        filled[small[labels]] = 255
        return filled

    @staticmethod
    def _cyan_snorlax(hsv):
        dark=cv2.inRange(hsv,(84,85,40),(101,200,175))
        _,_,stats,_=cv2.connectedComponentsWithStats(dark)
        for x,y,w,h,area in stats[1:]:
            if (x==0 or x+w>=WORK[0]-1) and w>=35 and h>100 and .16<area/(w*h)<.80:
                # A dark edge component wholly above TOP or below BOTTOM leaves an empty slice.
                region=hsv[max(TOP,y-h//2):min(BOTTOM,y+3*h//2),max(0,x-6):min(WORK[0],x+w+6)]
                pink=cv2.inRange(region,(135,10,175),(179,75,255)) if region.size else None
                if pink is not None and cv2.countNonZero(pink)>max(200,pink.size*.035):
                    return Object('snorlax',(int(x+w//2),int(y+h//2)),
                                  (int(x)-10,int(y-h//2)-10,int(x+w)+15,int(y+h+round(h*.40))),1.,'protected')
            if not (w>170 and h>160 and .16<area/(w*h)<.70 and y>TOP):
                continue
            centre=hsv[y+round(.25*h):y+round(.7*h),x+round(.36*w):x+round(.64*w)]
            pink=cv2.inRange(centre,(135,10,175),(179,75,255))
            if cv2.countNonZero(pink)<pink.size*.55:
                continue
            # Include pale feet, pillow, claws and the full current arm span;
            # none of those may be treated as exposed walkable floor.
            return Object('snorlax',(int(x+w//2),int(y+h//2)),
                          (int(x)-10,int(y)-10,int(x+w)+10,int(y+h+round(h*.18))),1.,'snorlax')
        return None

    @staticmethod
    def _mumu_snorlax(hsv):
        """v16h (2026-11-29 12:31 cooking incident): on MuMu 4 Snorlax's teal body
        is fully saturated (S 240-255) and its belly reads cream, so
        _cyan_snorlax (S <= 200, pink belly) never fired (0 of 1997 frames) and
        helper sweeps could tap Snorlax, opening the cooking dialog. Fallback:
        a large saturated teal body with a cream/pink belly in its middle. The
        box covers arms, feet and the pillow, like _cyan_snorlax."""
        body=cv2.inRange(hsv,(84,200,60),(101,255,190))
        _,_,stats,_=cv2.connectedComponentsWithStats(body)
        best=None
        for x,y,w,h,area in stats[1:]:
            if (x<=1 or x+w>=WORK[0]-1) and w>=60 and h>=120 and .12<area/(w*h)<.80:
                # Snorlax cut by the left/right screen edge: its cream belly or
                # feet show inside the visible body's box.
                inside=hsv[y:y+h,x:x+w]
                belly=cv2.bitwise_or(cv2.inRange(inside,(15,20,190),(40,140,255)),
                                     cv2.inRange(inside,(135,10,175),(179,75,255)))
                if cv2.countNonZero(belly)>=belly.size*.08 and (best is None or w*h>best[2]*best[3]):
                    best=(int(x),int(y),int(w),int(h))
                continue
            if w<90 or h<70 or not .10<area/(w*h)<.80:
                continue
            centre=hsv[y+round(.2*h):y+round(.8*h),x+round(.3*w):x+round(.7*w)]
            if not centre.size:
                continue
            belly=cv2.bitwise_or(cv2.inRange(centre,(15,20,190),(40,140,255)),
                                 cv2.inRange(centre,(135,10,175),(179,75,255)))
            if cv2.countNonZero(belly)<belly.size*.35:
                continue
            if best is None or w*h>best[2]*best[3]:
                best=(int(x),int(y),int(w),int(h))
        if best is None:
            return None
        x,y,w,h=best
        return Object('snorlax',(x+w//2,y+h//2),(x-12,y-12,x+w+12,y+h+round(h*.22)),1.,'snorlax')

    @staticmethod
    def _warm_snorlax_belly(hsv):
        """v16c: box of a close-up Snorlax under warm evening light: a large,
        fully saturated teal body (H 84-101, S >= 200, measured S 255) around a
        cream belly (H 15-32). Only used to keep the belly out of the sand count."""
        body=cv2.inRange(hsv,(84,200,60),(101,255,190))
        _,_,stats,_=cv2.connectedComponentsWithStats(body)
        for x,y,w,h,area in stats[1:]:
            if w<200 or h<160 or not .10<area/(w*h)<.75:
                continue
            centre=hsv[y+round(.2*h):y+round(.8*h),x+round(.3*w):x+round(.7*w)]
            cream=cv2.inRange(centre,(15,25,200),(32,120,255))
            if centre.size and cv2.countNonZero(cream)>=cream.size*.45:
                return (int(x),int(y),int(x+w),int(y+h))
        return None

    @staticmethod
    def _feet_region(helper):
        left,top,right,bottom = helper.box
        cx = helper.point[0]
        half = min(95,max(34,round((right-left)*.48)))
        x1,x2 = cx-half,cx+half+1
        y1,y2 = bottom-6,bottom+max(46,min(84,round((bottom-top)*.46)))
        if y2<=TOP or y1>=BOTTOM:
            return None
        # Preserve the complete region, including unavailable pixels. A
        # caller must not interpret a clipped ROI as evidence of clear feet.
        return x1,y1,x2,y2

    @staticmethod
    def _feet_checks(helpers, drops, floor, protected):
        # A compact patch below each real body is the inspection area. Check
        # all of them even when other helpers already yielded a drop.
        verdicts = ['CLEAR', 'CLEAR']
        for helper in helpers:
            left, top, right, bottom = helper.box
            cx = helper.point[0]
            half = min(95, max(34, round((right-left)*.48)))
            x1, x2 = cx-half, cx+half+1
            y1, y2 = bottom-6, bottom+max(46,min(84,round((bottom-top)*.46)))
            if y2 <= TOP or y1 >= BOTTOM:
                continue
            clipped = x1 < 5 or x2 > WORK[0]-5 or y1 < TOP or y2 > BOTTOM
            x1, x2, y1, y2 = max(5,x1), min(WORK[0]-5,x2), max(TOP,y1), min(BOTTOM,y2)
            region = np.s_[y1:y2,x1:x2]
            seen = [o for o in drops if x1 <= o.point[0] < x2 and y1 <= o.point[1] < y2]
            for index in (0, 1):
                if any(o.role == 'berry' or index == 0 for o in seen):
                    verdicts[index] = 'DROPS'
                    continue
                if verdicts[index] == 'DROPS':
                    continue
                if clipped or protected[region].any():
                    verdicts[index] = 'UNKNOWN'
                    continue
                visible = floor[region].copy()
                for other in helpers:
                    if other is not helper:
                        a,c,d,e = other.box
                        rectangle(visible,(a-x1,c-y1,d-x1,e-y1),0)
                if index == 1:
                    # Only recognised blocked ingredients can be excluded in
                    # this mode. The rest of the feet area still needs proof.
                    for ingredient in seen:
                        a,c,d,e = ingredient.box
                        rectangle(visible,(a-x1,c-y1,d-x1,e-y1),255)
                unseen = cv2.bitwise_not(visible)
                depth = cv2.distanceTransform(np.pad(unseen,1),cv2.DIST_L2,5)
                if np.count_nonzero(visible) < visible.size*.72 or depth.max() >= 6:
                    verdicts[index] = 'UNKNOWN'
        return tuple(verdicts)

    @staticmethod
    def feet_status(view, skip_ingredients=False):
        return view.feet_checks[int(bool(skip_ingredients))] if view.camp else 'UNKNOWN'

    def _home_roles(self, image, objects):
        """Which of Snorlax / a helper is identified. These matches cannot produce taps."""
        seen = {obj.role for obj in objects}
        found = {}
        search = None
        for role in ('snorlax', 'helper'):
            found[role] = role in seen
            if found[role]:
                continue
            # The camp HUD is independently required by inspect(). Identify visible
            # parts even when the meal animation changes posture or a body is clipped.
            if search is None:
                search = cv2.resize(image[220:949], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            for patch in self.home_templates[role]:
                scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < .86:
                    continue
                h, w = patch.shape[:2]
                observed = search[y:y+h, x:x+w]
                if np.mean(cv2.absdiff(patch, observed)) < 21:
                    found[role] = True
                    break
        return found

    def _home(self, image, objects):
        """Only confirm the end-of-cycle view. These matches cannot produce taps."""
        found = self._home_roles(image, objects)
        return found['snorlax'] and found['helper']

    def _home_parts(self, image, objects, scene='canyon', targets=(), reframe=(), floor=None):
        """(home, snorlax_seen). Lapis team members are mostly identified through
        their own balloon (segmented body), not a pose template. A template-only
        helper requirement rejected the real camp centre for 4 minutes while
        Snorlax, Mew and Heracross were on screen (2026-11-25 cycle 16). In
        Lapis also accept a balloon whose owner body was identified in this
        frame, or a clearly visible Mew body. Snorlax evidence is unchanged."""
        found = self._home_roles(image, objects)
        snorlax, helper = found['snorlax'], found['helper']
        if snorlax and not helper and scene in FLOOR_SCENES:
            helper = (any(t.bubble is not None for t in targets)
                      or any(owner is not None for _, _, owner in reframe)
                      or bool(self._lapis_mew_bodies(image, floor, objects)))
        return bool(snorlax and helper), bool(snorlax)

    # Upright standing / hovering Mew at farthest zoom: 62-74 x 70-85 work px
    # (tail included). The night filter turns Snorlax's belly and paws, the
    # incense and lupins pink, so those regions and dim/saturated pink are
    # excluded; Mew stays very bright (V 236-255) and pale (S <= 60).
    MEW_HOME_SIZE = ((40, 110), (50, 120))
    MEW_HOME_ASPECT = (.85, 1.9)
    MEW_HOME_MIN_V = 228
    MEW_HOME_MAX_S = 70

    def _lapis_mew_bodies(self, image, floor, objects=()):
        """Whole pale-pink Mew bodies in the action band (home evidence only, never a tap)."""
        (wmin, wmax), (hmin, hmax) = self.MEW_HOME_SIZE
        blocked = [o.box for o in objects if o.label == 'snorlax' or o.role in ('snorlax', 'protected')]
        hsv = None
        found = []
        for _, (l, t, r, b), _ in self._mew_parts(image, floor, None, (LEFT, TOP, RIGHT, BOTTOM)):
            w, h = r - l, b - t
            if not (wmin <= w <= wmax and hmin <= h <= hmax and self.MEW_HOME_ASPECT[0] <= h / w <= self.MEW_HOME_ASPECT[1]):
                continue
            if any(l < x1 and x0 < r and t < y1 and y0 < b for x0, y0, x1, y1 in blocked):
                continue
            if hsv is None:
                hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            pink = cv2.inRange(hsv[t:b, l:r], *self.MEW_PINK) > 0
            if not pink.any():
                continue
            s, v = np.median(hsv[t:b, l:r][pink][:, 1]), np.median(hsv[t:b, l:r][pink][:, 2])
            if v >= self.MEW_HOME_MIN_V and s <= self.MEW_HOME_MAX_S:
                found.append((l, t, r, b))
        return found

    @staticmethod
    def ground(view, point):
        if not view.camp:
            return False
        x, y = reduced(point)
        return in_action(point) and bool(view.ground_mask[y, x])

    def vacated(self, view, point, label):
        """Read-only post-tap evidence. Recognising a bare cactus never permits a gesture."""
        if not view.camp or not in_action(point,8):
            return False
        x,y = reduced(point)
        if any(o.kind in ('berry','ingredient') and np.hypot(o.point[0]-point[0],o.point[1]-point[1])<25
               for o in view.targets):
            return False
        if (label=='yacheberry' and not self.ground(view,point) and view.image is not None
                and self._empty_cactus(view.image,(x,y))):
            return True
        return view.visible_floor is not None and bool(np.all(view.visible_floor[y-3:y+4,x-3:x+4]))

    def _empty_cactus(self,image,point):
        x,y = point
        # Align a clean independently observed flowering cactus on the lower
        # plant/rock, outside the original fruit. The old fruit site must then
        # reproduce the clean reference patch, including its colour and edges.
        for s in (1.,.8,1.25,.65,1.55):
            ref = cv2.resize(self.cactus,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
            h,w = ref.shape[:2]
            y0 = max(0,y-h)
            x0 = max(0,x-w)
            search = image[y0:y+h,x0:x+w]
            start = round(h*.55)
            anchor = ref[start:,:]
            if search.shape[0]<h or search.shape[1]<w:
                continue
            _,score,_,(left,base) = cv2.minMaxLoc(cv2.matchTemplate(search,anchor,cv2.TM_CCOEFF_NORMED))
            rx,ry = x-x0-left, y-y0-base+start
            radius=max(5,round(7*s))
            if score<.94 or not (radius<=rx<w-radius and radius<=ry<start-radius):
                continue
            clean=ref[ry-radius:ry+radius+1,rx-radius:rx+radius+1]
            actual=image[y-radius:y+radius+1,x-radius:x+radius+1]
            # Broadly uniform sand and changing shadows alone do not identify a plant.
            hsv=cv2.cvtColor(clean,cv2.COLOR_BGR2HSV)
            plant=cv2.inRange(hsv,(19,93,75),(76,255,255))
            if np.mean(plant!=0)<.10:
                continue
            for observed in (actual,cv2.LUT(actual,self.shade_lut)):
                err=cv2.absdiff(clean,observed)
                if np.mean(err)<9 and np.quantile(err.max(axis=2),.90)<27:
                    return True
        return False

    @staticmethod
    def drag(view, direction, alternate=0):
        if not view.camp or direction not in VECTORS:
            return None
        dx, dy = VECTORS[direction]
        mask = view.ground_mask
        limit = 175
        if view.motion_mask is not None and view.image is not None:
            retained = view.motion_mask.copy()
            if dx>0: retained[:,WORK[0]-300:]=0
            elif dx<0: retained[:,:300]=0
            elif dy>0: retained[780-300:]=0
            else: retained[:248+300]=0
            gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
            landmarks = cv2.goodFeaturesToTrack(gray, 40, 0.02, 8, mask=retained)
            if landmarks is not None and len(landmarks) >= 16 and (np.min(np.ptp(landmarks[:, 0, :], axis=0)) > 72):
                limit = 300
        # Search straight, fully checked floor corridors. Longer runs are more
        # useful, and an alternate start must be spatially distinct.
        rows = mask if dx else mask.T
        candidates = []
        for axis in range(8, len(rows) - 8, 2):
            indices = np.flatnonzero(np.diff(np.r_[False, rows[axis] != 0, False])).reshape(-1, 2)
            for a, b in indices:
                length = min(limit, int(b - a - 8))
                if length < 40:
                    continue
                mid = (a + b) // 2
                start, end = (int(mid - length // 2), int(mid + (length + 1) // 2))
                if dx + dy < 0:
                    start, end = (end, start)
                p, q = ((start, axis), (end, axis)) if dx else ((axis, start), (axis, end))
                candidates.append((length, p, q))
        if not candidates:
            return None
        candidates.sort(key=lambda entry: entry[0], reverse=True)
        starts = []
        for _, p, q in candidates:
            if any((np.hypot(p[0] - x, p[1] - y) < 30 for x, y in starts)):
                continue
            if len(starts) == alternate:
                return (native(*p), native(*q))
            starts.append(p)
        return None

    def _background_features(self, view):
        if view.image is None or view.motion_mask is None:
            return None
        signature = tuple(hashlib.blake2b(memoryview(np.ascontiguousarray(a)),digest_size=12).digest()
                          for a in (view.image,view.motion_mask))
        cache = view.background_cache
        if cache.get('signature') != signature:
            gray = cv2.cvtColor(view.image,cv2.COLOR_BGR2GRAY)
            # CLAHE keeps local edge contrast useful under day/night exposure
            # changes. It is not used for click colour/identity verification.
            normal = cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
            # SIFT's feature cap is applied before its mask. Cropping first
            # prevents detailed fixed HUD/menus consuming the entire budget
            # and leaving only 1--11 usable Lapis background features.
            x,y,w,h=cv2.boundingRect(view.motion_mask)
            if not w or not h:
                points,desc=[],None
            else:
                points,desc=self.sift.detectAndCompute(normal[y:y+h,x:x+w],view.motion_mask[y:y+h,x:x+w])
                for point in points:
                    point.pt=(point.pt[0]+x,point.pt[1]+y)
            cache.clear()
            cache.update(signature=signature,gray=gray,normal=normal,features=(points,desc))
        return cache

    @staticmethod
    def _lighting_error(first, second):
        """Residual after a bounded exposure change; no geometry is discarded."""
        a,b = first.astype(np.float32),second.astype(np.float32)
        ac,bc = a-a.mean(),b-b.mean()
        gain = float(np.sum(ac*bc)/max(1.,np.sum(ac*ac)))
        if not .30 <= gain <= 3.2:
            return float('inf')
        offset = float(np.median(b-gain*a))
        return float(np.mean(np.abs(b-(gain*a+offset))))

    def _sift_model(self, before, after):
        caches = [self._background_features(v) for v in (before,after)]
        if any(c is None for c in caches):
            return None
        cache = self._pair_entry(caches)
        if 'model' in cache:
            return cache['model']
        model = self._fit_sift_model(caches)
        cache['model'] = model
        return model

    def _pair_entry(self,caches):
        key = tuple(c['signature'] for c in caches)
        if self._pair_cache.get('key')!=key:
            self._pair_cache = {'key':key}
        return self._pair_cache

    @staticmethod
    def _fit_sift_model(caches):
        key = [c['features'] for c in caches]
        if any(desc is None or len(points)<12 for points,desc in key):
            return None
        matches = cv2.BFMatcher().knnMatch(key[0][1], key[1][1], k=2)
        good = [pair[0] for pair in matches if len(pair)==2 and pair[0].distance < 0.72 * pair[1].distance]
        if len(good) < 10:
            return None
        p = np.float32([key[0][0][m.queryIdx].pt for m in good])
        q = np.float32([key[1][0][m.trainIdx].pt for m in good])
        mat, valid = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if mat is None:
            return None
        valid = valid.ravel().astype(bool)
        if (valid.sum() < 9 or valid.mean() < 0.48 or np.min(np.ptp(p[valid], axis=0)) < 66
                or np.min(np.ptp(q[valid],axis=0)) < 66
                or len(np.unique((p[valid]//55).astype(int),axis=0)) < 4):
            return None
        return mat,p[valid],q[valid]

    def _sift_shift(self, before, after, gs):
        model = self._sift_model(before,after)
        if model is None:
            return None
        mat,p,q = model
        if abs(mat[0, 0] - 1) > 0.04 or abs(mat[0, 1]) > 0.035:
            return None
        return np.median(q-p,axis=0)

    @staticmethod
    def _landmark_shift(before, after, gs, direction):
        # Large camera moves in nearly uniform sand may leave too few SIFT
        # descriptors. Register independent textured background patches along
        # the swipe axis and require broad spatial agreement.
        vertical = direction in ('up', 'down')
        first, last = (g.T if vertical else g for g in gs)
        m1, m2 = (v.motion_mask.T if vertical else v.motion_mask for v in (before, after))
        observations = []
        for y in range(19, first.shape[0] - 19, 23):
            for x in range(15, first.shape[1] - 15, 23):
                if not m1[y, x]:
                    continue
                sample = first[y - 12:y + 13, x - 12:x + 13]
                if np.std(sample) < 7:
                    continue
                scores = cv2.matchTemplate(last[y - 17:y + 18], sample, cv2.TM_CCOEFF_NORMED)
                _, score, _, (rx, ry) = cv2.minMaxLoc(scores)
                cx, cy = (rx + 12, y + ry - 5)
                if score < 0.88 or not m2[cy, cx]:
                    continue
                scores[:, max(0, rx - 6):rx + 7] = -1
                if scores.max() > score - 0.035:
                    continue
                observed = last[cy - 12:cy + 13, cx - 12:cx + 13]
                if Vision._lighting_error(sample,observed) > 16:
                    continue
                observations.append((x, y, cx - x, cy - y))
        if len(observations) < 5:
            return None
        rows = np.asarray(observations)
        shift = np.median(rows[:, 2:], axis=0)
        agreed = np.all(np.abs(rows[:, 2:] - shift) < 2.5, axis=1)
        if agreed.sum() < 5 or agreed.mean() < 0.6:
            return None
        locations = rows[agreed, :2]
        if np.min(np.ptp(locations, axis=0)) < 66 or len(np.unique(locations // 55, axis=0)) < 3:
            return None
        dx, dy = np.median(rows[agreed, 2:], axis=0)
        return (dy, dx) if vertical else (dx, dy)

    def register(self, before, after):
        """Locate an earlier view in the current view, in native pixels.

        Static frames can be registered. This method does not establish a
        successful drag or change the last measured patrol displacement.
        """
        if not before.camp or not after.camp:
            return None
        cache = self._pair_entry([self._background_features(v) for v in (before,after)])
        if 'registration' not in cache:
            cache['registration'] = self._register_uncached(before,after)
        return cache['registration']

    def _register_uncached(self,before,after):
        grays = [self._background_features(view)['gray'] for view in (before, after)]
        shift = self._sift_shift(before, after, grays)
        if shift is not None:
            dx, dy = (round(float(component)) for component in shift)
            # SIFT crops near pets or repeated stones can be visually alike.
            # Check textured patches at the predicted positions throughout
            # the actual overlap, allowing diagonal camera displacements.
            locations = []
            tested = 0
            for y in range(242, 764, 29):
                for x in range(14, WORK[0]-14, 29):
                    nx, ny = x + dx, y + dy
                    if not (14 <= nx < WORK[0]-14 and 230 <= ny < 780):
                        continue
                    if not before.motion_mask[y,x] or not after.motion_mask[ny,nx]:
                        continue
                    patch = grays[0][y-12:y+13,x-12:x+13]
                    if np.std(patch) < 8:
                        continue
                    tested += 1
                    other = grays[1][ny-12:ny+13,nx-12:nx+13]
                    score = cv2.matchTemplate(other, patch, cv2.TM_CCOEFF_NORMED)[0,0]
                    if score > .83 and self._lighting_error(patch,other) < 17:
                        locations.append((x,y))
            if len(locations) >= max(5, .45*tested) and np.min(np.ptp(locations,axis=0)) >= 66:
                return native(*map(float,shift))
        for direction in ('left', 'up'):
            shift = self._landmark_shift(before, after, grays, direction)
            if shift is not None:
                return native(*map(float,shift))
        return None

    def background_change(self, before, after):
        """Geometry-only comparison; UNKNOWN never establishes human input.

        STABLE includes identical frames (valid coordinates, not proof of
        liveness). motion() retains the separate boundary/liveness checks.
        This method never changes last_shift or grants permission to touch.
        """
        result = {'kind':'UNKNOWN','shift':None,'scale':None}
        if not before.camp or not after.camp:
            return result
        cache = self._pair_entry([self._background_features(v) for v in (before,after)])
        if 'change' not in cache:
            cache['change'] = self._background_change_uncached(before,after)
        return dict(cache['change'])

    def _background_change_uncached(self,before,after):
        result = {'kind':'UNKNOWN','shift':None,'scale':None}
        model = self._sift_model(before,after)
        if model is not None:
            mat,p,q = model
            scale = float(np.hypot(mat[0,0],mat[0,1]))
            if .65 <= scale <= 1.55 and abs(mat[0,1])/max(scale,.01) < .06:
                gray = [self._background_features(v)['gray'] for v in (before,after)]
                warped = cv2.warpAffine(gray[1],mat,WORK,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                mask = cv2.warpAffine(after.motion_mask,mat,WORK,flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
                eligible = cv2.bitwise_and(before.motion_mask,mask)
                # Verify the model on independent textured patches; a dense
                # collection of features on one moving pet is insufficient.
                locations,tested = [],0
                for y in range(242,764,29):
                    for x in range(14,WORK[0]-14,29):
                        region = np.s_[y-12:y+13,x-12:x+13]
                        if np.count_nonzero(eligible[region]) < 575:
                            continue
                        patch,other = gray[0][region],warped[region]
                        if np.std(patch)<8:
                            continue
                        tested += 1
                        corr = cv2.matchTemplate(other,patch,cv2.TM_CCOEFF_NORMED)[0,0]
                        if corr>.83 and self._lighting_error(patch,other)<17:
                            locations.append((x,y))
                if len(locations)>=max(5,.45*tested) and min(np.ptp(locations,axis=0))>=66:
                    shift = native(*map(float,np.median(q-p,axis=0)))
                    result.update(shift=shift,scale=scale,inliers=len(p),patches=len(locations))
                    if abs(scale-1.)>.035:
                        result['kind']='SCALE_CHANGED'
                    elif abs(mat[0,1])>.015:
                        # A rotation is a coordinate change, but is not an
                        # expected supported camp camera gesture.
                        result['kind']='UNKNOWN'
                    else:
                        result['kind']='STABLE' if np.hypot(*shift)<=5 else 'TRANSLATED'
                    return result
        shift = self.register(before,after)
        if shift is not None:
            result.update(kind='STABLE' if np.hypot(*shift)<=5 else 'TRANSLATED',shift=shift,scale=1.)
        return result

    def same_drop_site(self, before, old_point, after, new_point):
        """Compare textured terrain around two observations of a possible drop."""
        if not before.camp or not after.camp:
            return None
        views = (before, after)
        centres = (reduced(old_point), reduced(new_point))
        near_ground = [cv2.dilate(view.ground_mask,np.ones((19,19),np.uint8)) for view in views]
        hits, misses = [], []
        for oy in range(-168, 169, 28):
            for ox in range(-168, 169, 28):
                if ox*ox + oy*oy < 42**2:
                    continue
                patches = []
                for view, (cx, cy), adjacent in zip(views, centres, near_ground):
                    x, y = cx + ox, cy + oy
                    if not (13 <= x < WORK[0]-13 and TOP+13 <= y < BOTTOM-13):
                        break
                    region = np.s_[y-12:y+13, x-12:x+13]
                    if not view.motion_mask[region].all() or np.count_nonzero(adjacent[region]) < 125:
                        break
                    patch = view.image[region]
                    if np.max(patch.std(axis=(0,1))) < 7:
                        break
                    patches.append(patch)
                if len(patches) != 2:
                    continue
                first = patches[0][3:-3,3:-3]
                score = cv2.matchTemplate(patches[1], first, cv2.TM_CCOEFF_NORMED)
                _, correlation, _, (x, y) = cv2.minMaxLoc(score)
                error = Vision._lighting_error(first,patches[1][y:y+19,x:x+19])
                if correlation >= .91 and error <= 12:
                    hits.append((ox, oy))
                elif correlation < .45 and error >= 18:
                    misses.append((ox, oy))
        # Widely separated features must vote together. A helper changing
        # pose, a newly exposed item, or featureless sand gives no verdict.
        if len(hits) >= 5 and len(hits) >= 3*len(misses) and min(np.ptp(hits,axis=0)) >= 56:
            return True
        # Masking animated balloons may remove one formerly counted patch.
        # Four independent local patches need corroboration from the stricter
        # whole-background registration, never a lower standalone threshold.
        if len(hits)>=4 and not misses and min(np.ptp(hits,axis=0))>=56:
            shift = self.register(before,after)
            if shift is not None and np.hypot(new_point[0]-old_point[0]-shift[0],
                                             new_point[1]-old_point[1]-shift[1])<=8:
                return True
        if len(misses) >= 7 and len(misses) >= 5*max(1,len(hits)) and min(np.ptp(misses,axis=0)) >= 84:
            return False
        return None

    def motion(self, before, after, direction):
        self.last_shift = None
        if not before.camp or not after.camp or direction not in VECTORS:
            return 'UNKNOWN'
        gs = [cv2.cvtColor(v.image, cv2.COLOR_BGR2GRAY) for v in (before, after)]
        feature_shift = self._sift_shift(before, after, gs)
        shift = feature_shift
        if shift is None:
            shift = self._landmark_shift(before, after, gs, direction)
        if shift is None:
            return 'UNKNOWN'
        dx, dy = shift
        if np.hypot(dx, dy) < 2.1:
            # Require actual animation elsewhere in the camp. Identical / frozen
            # frame pairs can never establish a boundary.
            changed = cv2.absdiff(gs[0][TOP:BOTTOM], gs[1][TOP:BOTTOM])
            if np.count_nonzero(changed > 10) < 45:
                return 'UNKNOWN'
            self.last_shift = (0, 0)
            return 'NO_MOVEMENT_CONFIRMED'
        vx, vy = VECTORS[direction]
        along = dx * vx + dy * vy
        across = abs(dx * vy - dy * vx)
        if feature_shift is not None and 2.1 <= along < 4 and across < 1.2:
            # Near the canyon edge the final legal drag may still move the
            # background by 3 working pixels. Confirm the small residual with
            # separately registered landmarks before counting it as movement.
            other = self._landmark_shift(before, after, gs, direction)
            if other is not None and np.hypot(other[0]-dx, other[1]-dy) < 1.5:
                self.last_shift = native(float(dx), float(dy))
                return 'MOVED'
        if along < 4 or across > max(5, along * 0.32):
            return 'UNKNOWN'
        self.last_shift = native(float(dx), float(dy))
        return 'MOVED'

    def edge_rebound(self, before, after, direction):
        """Native shift of a verified small rebound opposite to a drag, else None.

        At a camp camera limit the game clamps the drag and the view springs
        back a few pixels AGAINST the requested direction (2026-11-25 06:37:
        two left drags at the left edge, -3.4 and -2.9 working px; 19 of 30
        stored UNKNOWN drags show the same signature). That is positive
        evidence that the camera did not advance, but motion() reports it as
        UNKNOWN because it is neither still nor forward.

        Only used by the patrol boundary logic (_move). motion() itself and
        every stability check that relies on it are unchanged. Requirements:
        SIFT model and independent landmark patches agree within 1.5 working
        px, displacement purely on the drag axis, and a bounded magnitude far
        below any real forward pan (a 750 px drag moves ~180 working px).
        """
        if not before.camp or not after.camp or direction not in VECTORS:
            return None
        gs = [cv2.cvtColor(v.image, cv2.COLOR_BGR2GRAY) for v in (before, after)]
        feature = self._sift_shift(before, after, gs)
        if feature is None:
            return None
        landmark = self._landmark_shift(before, after, gs, direction)
        if landmark is None or np.hypot(landmark[0]-feature[0], landmark[1]-feature[1]) >= 1.5:
            return None
        dx, dy = (float(feature[0]), float(feature[1]))
        vx, vy = VECTORS[direction]
        along = dx * vx + dy * vy
        across = abs(dx * vy - dy * vx)
        if not (-EDGE_REBOUND_MAX <= along <= -2.1) or across > min(1.2, 0.15 * abs(along)):
            return None
        return native(dx, dy)
