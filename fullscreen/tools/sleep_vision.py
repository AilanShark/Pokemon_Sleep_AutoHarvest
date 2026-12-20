"""POCO F6 camp recognition. Coordinates returned to callers are native pixels.

The recognizer only accepts the calibrated canyon ground and camp HUD. All
inputs are proposed from the supplied frame, and the caller owns revalidation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from collections import OrderedDict
import hashlib
import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np


import sleep_geometry as geo
import patrol_guard as guard

# FullScreen (2026-12-03): the recognition canvas is the landscape native frame
# enlarged x1.2151 (sleep_geometry), so world objects keep the POCO-calibrated
# pixel size. "NATIVE" in this module means that virtual canvas (historic name).
NATIVE = geo.VIRTUAL                 # (4666, 2916)
WORK = geo.WORK                      # (1866, 1166)
# Drag / sweep rectangle (virtual), from sleep_geometry.ACTION_NATIVE.
ACTION_RECT = geo.virtual_box(geo.ACTION_NATIVE)
# v17i: virtual area where balloons, helper bodies and drops may be tapped
# (user rule 2026-11-30 15:19). Landscape: the whole world above the bottom
# bar; the HUD panels inside it are excluded by the protected masks and by the
# HUD check before every input.
TAP_RECT = (0, 0, NATIVE[0], geo.to_virtual((0, geo.BOTTOM_BAR_TOP))[1])
# World band in work px: the whole width, from the top edge to the bottom bar.
LEFT, TOP, RIGHT, BOTTOM = (4, 4, WORK[0] - 4, geo.work_box((0, 0, 1, geo.BOTTOM_BAR_TOP))[3])
# Landscape HUD panels in work px (protected; excluded from world statistics).
# Event slots always veto touches. Keep the original world feature mask for
# historical scenes without notices, suppress actual banners in motion below.
HUD_WORK = tuple(geo.work_box(box) for box in geo.HUD_NATIVE[2:])
TOUCH_HUD_WORK = tuple(geo.work_box(box) for box in geo.HUD_NATIVE)
# Drag corridors stay inside the action rectangle (work px).
ACTION_WORK = geo.work_box(geo.ACTION_NATIVE)


def hud_mask(shape=None):
    """uint8 work-size mask, 255 on the landscape HUD panels."""
    h, w = shape if shape is not None else (WORK[1], WORK[0])
    mask = np.zeros((h, w), np.uint8)
    for l, t, r, b in HUD_WORK:
        mask[max(0, t):min(h, b), max(0, l):min(w, r)] = 255
    return mask


def world_mask():
    """uint8 work-size mask of the world band without the HUD panels."""
    mask = np.zeros((WORK[1], WORK[0]), np.uint8)
    mask[TOP:BOTTOM, :] = 255
    mask[hud_mask() > 0] = 0
    return mask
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
# FullScreen: every native row is inside the virtual canvas, so there are no
# hidden rows (the portrait-only hidden-band scans return nothing).
HIDDEN_NATIVE_BANDS = ()
HIDDEN_DROP_BANDS = ()
# Landscape mapping is a uniform scale (virtual = native x 1.2151), no shift.
WORLD_BAND_SHIFT = 0
HIDDEN_DROP_PAD = 40
HIDDEN_DROP_INTERVAL = 4.0
# Native HUD boxes (landscape) never used for blind sweep taps.
NATIVE_HUD_TOP = 0
NATIVE_HUD_BOXES = geo.HUD_NATIVE
# v17s (2026-11-30 17:33 user screenshot MuMu-20261130-173331-001): drops behind
# rocks are drawn with a screen-door dither (a checkerboard with a ~5 native px
# period); templates never match them. Dither score = mean neighbour difference
# at 2-3 px minus that at 5 px (natural textures grow with the distance).
DITHERED_DROPS = True
# Landscape native rows scanned for dithered piles (above the bottom bar).
DITHER_ROWS = (8, geo.BOTTOM_BAR_TOP - 10)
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
OCCLUDED_SHORTLIST = 24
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


def clear_drop_point(mask, point):
    """Check a final virtual drop point, including any shifted or alternate point."""
    if mask is None or point is None:
        return False
    x, y = reduced(point)
    return (3 <= x < mask.shape[1] - 3 and 3 <= y < mask.shape[0] - 3
            and not mask[y-3:y+4, x-3:x+4].any())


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
        if geo.in_hud_native((nx, ny), margin=12):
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
    return as_canvas(img)


def as_canvas(img):
    """FullScreen: evidence screenshots are stored as the native 3840x2400
    landscape screen; rebuild the 4666x2916 recognition canvas from them
    (identical to what the live capture produced). Other images unchanged."""
    if isinstance(img, np.ndarray) and img.ndim == 3 and geo.landscape_size(img.shape[1::-1]):
        return cv2.resize(geo.reference_frame(img), geo.VIRTUAL, interpolation=cv2.INTER_LINEAR)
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
    # FullScreen: actual pose or segmented owner bounds in virtual pixels.
    # Geometry may change slightly without creating a new tracking identity.
    owner_box: Rect | None = field(default=None, compare=False)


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
    # v24f (2026-12-05): 未歸屬氣泡之精確虛擬座標清單 (kind, (x, y))，避免橫向遠處單一未歸屬氣泡誤阻斷其他幫手。
    unresolved_bubble_points: tuple[tuple[str, Point], ...] = ()
    _verified_by: object = field(default=None,init=False,repr=False,compare=False)
    _preflight_static: object = field(default=None, init=False, repr=False, compare=False)
    _stationary_ref_id: int | None = field(default=None, init=False, repr=False, compare=False)
    # Diagnostic only. Masked candidates must never enter targets, sweep points or a sale.
    blocked_sightings: tuple[Target, ...] = field(default=(), init=False, repr=False, compare=False)
    _drop_group_cache: dict | None = field(default=None, init=False, repr=False, compare=False)
    stage_timing: dict = field(default_factory=dict, init=False, repr=False, compare=False)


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


def helper_profiles(root):
    """Opt-in native-resolution pose crops. Fail closed on malformed packs."""
    base = Path(root) / "patrol_data/datasets/helper_profiles"
    for path in sorted(base.glob("*/profile.json")):
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"Invalid helper pack: {path}")
        pack = json.loads(path.read_text(encoding="utf-8-sig"))
        if pack.get("version") != 1 or not pack.get("poses"):
            raise ValueError(f"Invalid helper profile: {path}")
        scene = pack["scene"]
        if scene not in FLOOR_SCENES | {"canyon"}:
            raise ValueError(f"Unknown scene: {scene}")
        for pose in pack["poses"]:
            png = (path.parent / pose["file"]).resolve()
            if png.parent != path.parent.resolve() or png.suffix.lower() != ".png":
                raise ValueError(f"Invalid helper image: {png}")
            if hashlib.sha256(png.read_bytes()).hexdigest() != pose["sha256"]:
                raise ValueError(f"Helper image changed: {png}")
            img = read_image(png, cv2.IMREAD_UNCHANGED)
            h, w = img.shape[:2]
            x, y = pose["point"]
            score = float(pose.get("min_score", .92))
            if (img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8
                    or not (40 <= w <= 1000 and 40 <= h <= 1000)
                    or not (10 <= x < w-10 and 10 <= y < h-10)
                    or not (.895 <= score <= 1) or cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std() < 10):
                raise ValueError(f"Invalid helper crop/point/score: {png}")
            scale = WORK[0] / geo.NATIVE_SCREEN[0]
            spec = dict(role="helper", label=path.parent.name, asset_id="profile:" + png.stem,
                        scene=scene, point=(x,y), box=(0,0,w-1,h-1), min_score=score)
            patch = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            small = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY),
                               None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            yield small, patch, scale, spec


def balloon_owners(helpers, center, tip, width):
    """Only expand the association corridor for large, verified poses."""
    owners = []
    for obj in helpers:
        l, t, r, b = obj.box
        large = (r-l)*(b-t) >= 8*width**2 and b-t >= 2.5*width
        aligned = abs(center[0]-(l+r)/2) < max(width*.7,(r-l)*.24)
        if l < 5 or r > WORK[0]-5:
            aligned |= abs(center[0]-obj.point[0]) < width*.65
        if large:
            aligned |= (l < center[0] < r and abs(center[0]-(l+r)/2) < (r-l)*.40)
        if (aligned and -1.9*width < t-tip < (3.2 if large else 2.3)*width
                and max(t,tip) < obj.point[1] < b):
            owners.append(obj)
    return owners


class Vision:
    def __init__(self, root: Path):
        base = Path(root) / 'patrol_data/datasets/cmd_vision'
        records = json.loads((base / 'calibration.json').read_text(encoding='utf-8'))['records']
        self.anchors, self.templates, self.bubbles = ([], [], [])
        self.anchor_ids, self.lower_anchors = [], []
        # One long-lived pool per Vision (no per-frame thread creation).
        self._pool = ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1))
        self._last_top_overlay = False
        # v16: help-balloon reference measured on MuMu 4 (median of 109 balloons,
        # 2026-11-28); used by the icon-anchored recovery path only.
        # FullScreen v24p: alternate goal layout has a centred dark label.
        # Keep both crops independently verified, including the camera glyph.
        self.dark_goal = []
        for part, roi, digest in (
                ('text', (1083, 941, 1203, 967), '7e8de926e1c4eadee51e729c0345798543090ccb4bd2cdcb67d6903d8f0fdd86'),
                ('camera', (993, 936, 1043, 974), '24238a031233e9a621eb10b2db3fec09cfac43424231693e0ddaab8c11c83a22')):
            path = Path(root) / 'patrol_data/datasets/fullscreen_20261203' / f'goal_dark_{part}.png'
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f'辨識樣本已變更 {path}')
            self.dark_goal.append((roi, read_image(path)))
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
            # FullScreen: portrait HUD anchors and portrait-size scene
            # references are kept on disk but not used; landscape anchors are
            # the records marked layout "landscape".
            if spec['role'] in ('hud', 'hud_lower') and spec.get('layout') != 'landscape':
                continue
            file = base / spec.get('file', spec['asset_id'] + '.png')
            if hashlib.sha256(file.read_bytes()).hexdigest() != spec['sha256']:
                raise ValueError(f'辨識樣本已變更 {file}')
            bgr = read_image(file)
            if spec['role'] == 'scene_reference':
                probe = read_image(file, cv2.IMREAD_UNCHANGED)
                if probe.shape[:2] != (WORK[1], WORK[0]):
                    continue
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
                # FullScreen: the landscape patrol always runs at the farthest
                # camera, where world objects have the calibrated size; the
                # near-zoom scales only cost time on the 5x larger search area.
                for scale in (.90, 1., 1.11):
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
        self.templates.extend(helper_profiles(root))
        self.drop_templates = self._catalog_scales(icons)
        # v24h (運行流暢性 O2): 預先計算各掉落物色塊篩選上下界，並快取多尺度設施模板。
        self._drop_ranges = tuple(
            (np.maximum(0, anchor - 47).astype(np.uint8), np.minimum(255, anchor + 47).astype(np.uint8))
            for _, _, anchor, _, _, _ in self.drop_templates
        )
        self._island_facilities_scaled = {
            isl: [
                (label, tuple(
                    (sc, cv2.resize(tpl, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))
                    for sc in FACILITY_SCALES
                ))
                for label, tpl in bank
            ]
            for isl, bank in self.island_facilities.items()
        }
        # Real light/shade observations of the same solid berry (8e01fcdd and
        # a4acf1b8). Normalize observed camera pixels to compare both lighting
        # conditions with the unmodified catalogue image.
        self.shade_lut = np.minimum(255, np.arange(256)[:,None,None] /
                                    np.float32((.68,.82,.85))).astype(np.uint8)
        self.last_shift = None
        self.sift = cv2.SIFT_create(nfeatures=650, contrastThreshold=0.018)
        self._inspection_key = None
        self._inspection_view = None
        self._pair_cache = OrderedDict()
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

    def bind_scene_profile(self, profile):
        """Bind scene evidence to the device and game already checked at startup."""
        from sleep_camera import environment, target_environment
        self._scene_env = target_environment(environment("taupe_hollow", profile))
        self._scene_camera = None
        self._history_environment = None
        self._inspection_key = None

    def history_view(self, source):
        import sleep_history
        return sleep_history.observe(self, source, guard.DATA / 'cache' / 'history_v30')

    def remember_history(self, source, view):
        import sleep_history
        sleep_history.remember(self, source, view, guard.DATA / 'cache' / 'history_v30')

    def _night_cave_match(self, img):
        # The histogram alone is insufficient at the default zoom after dark.
        # The v26 reference is environment- and hash-checked. Wide registration
        # needs inliers on both flanks outside HUD and central actors. It only
        # identifies terrain; camera alignment and edge checks remain separate.
        from sleep_camera import Camera, features, register
        if self._scene_camera is None:
            self._scene_camera = Camera(self._scene_env)
        ref = self._scene_camera.wide_reference
        return ref is not None and register(ref, features(img, wide=True), wide=True) is not None

    def island_of(self, img):
        """(island, lighting, distance, next island distance) of a working-size
        camp frame, or None when the database is missing or the match is not
        clear. Uses only the world band (HUD excluded)."""
        db = self.island_db
        if db is None:
            return None
        hsv = cv2.cvtColor(img[TOP:BOTTOM], cv2.COLOR_BGR2HSV)
        # FullScreen: the HUD panels lie inside the world band; leave them out.
        mask = world_mask()[TOP:BOTTOM] if img.shape[:2] == (WORK[1], WORK[0]) else None
        h = cv2.calcHist([hsv], [0, 1, 2], mask, [18, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
        h = (h / max(1.0, float(h.sum()))).astype(np.float32)
        ranked = sorted((cv2.compareHist(h, ref, cv2.HISTCMP_BHATTACHARYYA), i) for i, ref in enumerate(db['hist']))
        best, index = ranked[0]
        island = db['meta'][index]['island']
        other = next((d for d, i in ranked if db['meta'][i]['island'] != island), 1.0)
        if best > ISLAND_MAX_DIST or other - best < ISLAND_MIN_MARGIN:
            if (island != 'taupe_hollow' or db['meta'][index]['time_of_day'] != '夜晚'
                    or not getattr(self, '_scene_env', None)):
                return None
            if not self._night_cave_match(img):
                # Never reinterpret blue crystals or Snorlax as Lapis grass.
                self._night_cave_unresolved = True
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
        world = world_mask()[TOP:BOTTOM] > 0 if img.shape[:2] == (WORK[1], WORK[0]) else None
        band = lab[TOP:BOTTOM][world] if world is not None else lab[TOP:BOTTOM].reshape(-1, 3)
        top = FLOOR_LIGHT_MAX.get(island, 235)
        usable = band[(band[:, 0] > 30) & (band[:, 0] < top)][:, 1:].astype(np.intp)
        if len(usable) < 3000:
            return None
        histogram = np.bincount(usable[:, 0] * 256 + usable[:, 1], minlength=65536).reshape(256, 256).astype(np.float32)
        histogram = cv2.GaussianBlur(histogram, (0, 0), 2)
        # v24e (工作三效能優化): 快取固定 256×256 色度網格與島嶼種子距離遮罩，並以 256×256 查表取代逐像素 float32 投影（與原公式逐像素完全等價）。
        grid_cache = getattr(self, '_chroma_grid', None)
        if grid_cache is None:
            rows, cols = np.mgrid[0:256, 0:256]
            self._chroma_grid = (rows, cols, rows.astype(np.float32), cols.astype(np.float32))
        rows, cols, rows_f, cols_f = self._chroma_grid
        seed_masks = getattr(self, '_floor_seed_masks', None)
        if seed_masks is None:
            seed_masks = {}
            self._floor_seed_masks = seed_masks
        near = seed_masks.get(island)
        if near is None:
            near = np.min([np.hypot(rows - s[0], cols - s[1]) for s in seeds], axis=0) <= FLOOR_PEAK_SEED_DISTANCE
            seed_masks[island] = near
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
        da, db_c = rows_f - p[0], cols_f - p[1]
        if float(v @ v) < 1e-6:
            lut_dist = np.hypot(da, db_c)
        else:
            t = np.clip((da * v[0] + db_c * v[1]) / float(v @ v), 0.0, 1.0)
            lut_dist = np.hypot(da - t * v[0], db_c - t * v[1])
        chroma_ok = lut_dist <= FLOOR_CHROMA_RADIUS
        floor = (chroma_ok[lab[..., 1], lab[..., 2]] & (light > 30) & (light < top)).astype(np.uint8) * 255
        floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(floor)
        keep = np.zeros(count, np.uint8)
        keep[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] > 500, 255, 0)
        floor = keep[labels]
        floor[:TOP] = floor[BOTTOM:] = 0
        if floor.shape == (WORK[1], WORK[0]):
            floor[hud_mask() > 0] = 0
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
        view = View(True, image=img, motion_mask=motion, visible_floor=floor,
                    scene_status='CAMP_READY', hud_verified=True, scene_key=island)
        view._cached_hsv_snorlax = (hsv, snorlax)
        return view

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
            row0 = max(0, (TOP - 30) // 2)
            half = half[row0:(BOTTOM + 10) // 2].copy()
            for l, t, r, b in HUD_WORK:            # FullScreen: HUD inside the band
                half[max(0, t // 2 - row0):max(0, b // 2 - row0), l // 2:r // 2] = 0
            scaled_bank = getattr(self, '_island_facilities_scaled', {}).get(island)
            if scaled_bank is None or len(scaled_bank) != len(bank):
                scaled_bank = [
                    (label, tuple((sc, cv2.resize(tpl, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))
                                  for sc in FACILITY_SCALES))
                    for label, tpl in bank
                ]
            def best_match(entry):
                label, scaled_list = entry
                best = None
                threshold = FACILITY_LABEL_SCORE.get(label, FACILITY_MIN_SCORE)
                hh, hw = half.shape[:2]
                for _, t in scaled_list:
                    th, tw = t.shape[:2]
                    if th < 8 or tw < 8 or th >= hh or tw >= hw:
                        continue
                    result = cv2.matchTemplate(half, t, cv2.TM_CCOEFF_NORMED)
                    _, score, _, (x, y) = cv2.minMaxLoc(result)
                    if score >= threshold and (best is None or score > best[0]):
                        best = (score, x, y, tw, th)
                return best
            # FullScreen: templates evaluated concurrently (identical results).
            for (label, _), best in zip(scaled_bank, list(self._pool.map(best_match, scaled_bank))):
                if best:
                    _, x, y, w, h = best
                    y += row0
                    box = (2 * x, 2 * y, 2 * (x + w), 2 * (y + h))
                    found.append(Object(label, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), box, 1., 'protected'))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        found += self._facility_labels(hsv)
        tent = cv2.inRange(hsv, (20, 150, 150), (32, 255, 255))
        tent[:max(0, TOP - 60)] = 0
        tent[hud_mask(tent.shape) > 0] = 0            # FullScreen: yellow pokeball ring is HUD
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
            # v33: landscape labels are taller than the old portrait gate.
            # Actual 0.870 / default pot tags measure 84x34 / 97x39 work px.
            # The meal panel is taller still and has its cutlery near centre.
            legacy = 34 <= w <= 110 and 9 <= h <= 26 and w >= 2.2 * h
            tag = 55 <= w <= 170 and 27 <= h <= 45 and 2.15 <= w / h <= 4.4
            meal = 98 <= w <= 180 and 46 <= h <= 80 and 1.75 <= w / h <= 2.25
            if not (legacy or tag or meal) or area < .55 * w * h:
                continue
            if not legacy:
                panel = hsv[y:y + h, x:x + w]
                if cv2.countNonZero(cv2.inRange(panel, (0, 0, 245), (179, 10, 255))) < .56 * w * h:
                    continue
            icon = hsv[y:y + h, x:x + max(6, w // (3 if legacy else 2))]
            colour = cv2.inRange(icon, (0, 120, 90), (179, 255, 255))
            if cv2.countNonZero(colour) < 6:
                continue
            # the facility itself hangs right under its tag (sign board ~63 work px
            # below the tag top; a helper's balloon 136 px below the pot tag is not it)
            depth = max(FACILITY_LABEL_DEPTH, 3 * h) if tag else FACILITY_LABEL_DEPTH
            box = (x - 14, y, x + w + 14, y + h + depth)
            label = 'landscape_facility_tag' if tag else 'facility_label'
            found.append(Object(label, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), box, 1., 'protected'))
        return found

    @staticmethod
    def _snorlax_guards(hsv):
        """Veto only. A pale torso between teal flanks can never prove home.

        Night cream (H=11) defeated both old detectors. An arm can fold
        inward between two frames even when the camera is stationary. Anchor
        the envelope to the torso width and bottom, not the current arm tips,
        the screen centre, a helper species, or the camera position.
        """
        pale = (cv2.inRange(hsv, (0, 15, 175), (40, 145, 255)) |
                cv2.inRange(hsv, (135, 10, 175), (179, 75, 255)))
        # Break thin bridges to the banner, falling leaves and other sprites.
        pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
        teal = cv2.inRange(hsv, (84, 180, 60), (108, 255, 205))
        found = []
        for x, y, w, h, area in cv2.connectedComponentsWithStats(pale)[2][1:].tolist():
            if w < 100 or h < 70 or area < max(10000, .4 * w * h) or not .5 <= h / w <= 1.4:
                continue
            left = teal[y:y+h, max(0, x-w//2):x]
            right = teal[y:y+h, x+w:x+w+w//2]
            if any(not side.size or cv2.countNonZero(side) < .1 * side.size for side in (left, right)):
                continue
            cx, bottom = x + w // 2, y + h
            # Separate narrow head/feet and wider arms. The right-hand basket
            # can be hidden behind the HUD or a helper. All bounds are vetoes.
            for label, l, t, r, b in (
                ('snorlax_body', -.72, -1.2, .72, .47),
                ('snorlax_arms', -.945, -.90, .945, -.08),
                ('berry_box', .74, .20, 1.19, .74),
            ):
                box = (cx + round(l*w), bottom + round(t*w), cx + round(r*w), bottom + round(b*w))
                found.append(Object(label, ((box[0]+box[2])//2, (box[1]+box[3])//2), box, 1., 'protected'))
            # Small Snorlax exposes a wide blue (warm at dusk) mat. Require
            # both side strips and reject uniform snow. Bound the footprint
            # by torso size, never by the extent of a connected floor.
            edge = round(1.2*w)
            sides = (hsv[y:bottom, max(0, cx-edge):max(0, cx-w)],
                     hsv[y:bottom, cx+w:cx+edge])
            for side in sides:
                if not side.size:
                    break
                mat = (cv2.inRange(side, (86, 25, 145), (120, 170, 255)) |
                       cv2.inRange(side, (29, 25, 155), (52, 100, 225)))
                if not .35 <= cv2.countNonZero(mat) / mat.size <= .95:
                    break
            else:
                pad = round(1.26*w)
                box = (cx-pad, bottom-round(1.34*w), cx+pad, bottom+round(.81*w))
                found.append(Object('snorlax_mat', (cx, bottom), box, 1., 'protected'))
                continue
            # v33a: as Snorlax grows the visible mat may end INSIDE the
            # two sample strips. Only accept an exposed rim spanning both
            # flanks and curving below this belly. Keep snow and scenery
            # touching the outer boundary out of the protective rectangle.
            radius = round(1.45*w)
            left, top = max(0, cx-radius), max(0, bottom-radius)
            crop = hsv[top:bottom+w, left:cx+radius]
            rim = (cv2.inRange(crop, (86, 25, 145), (125, 170, 255)) |
                   cv2.inRange(crop, (29, 25, 155), (52, 100, 225)))
            parts = cv2.connectedComponentsWithStats(rim)[2][1:].tolist()
            # An extended paw can separate the two arcs. Accept a pair only
            # with substantial vertically overlapping arcs at opposite edges
            # and a narrow interruption. Check the union like a single rim.
            arcs = [(u, v, u+rw, v+rh, n) for u, v, rw, rh, n in parts
                    if rh >= .75*w and rw >= .2*w and n >= .08*w*w]
            for x1, y1, x2, y2, n in arcs:
                if not .75*w <= cx-left-x1 <= 1.35*w:
                    continue
                for x3, y3, x4, y4, m in arcs:
                    if (0 <= x3-x2 <= .28*w and .75*w <= x4+left-cx <= 1.35*w
                            and min(y2, y4)-max(y1, y3) >= .65*w):
                        parts.append((x1, min(y1, y3), x4-x1, max(y2, y4)-min(y1, y3), n+m))
            for u, v, rw, rh, pixels in parts:
                if rw < 1.5*w or not .12 <= pixels / (rw*rh) <= .55:
                    continue
                l, t = left+u, top+v
                r, b = l+rw, t+rh
                if (.75*w <= cx-l <= 1.35*w and .75*w <= r-cx <= 1.35*w
                        and abs(l+r-2*cx) <= .22*w and .65*w <= bottom-t <= 1.4*w
                        and .36*w <= b-bottom <= .9*w):
                    found.append(Object('snorlax_mat', (cx, bottom), (l, t, r, b), 1., 'protected'))
                    break
        return found

    @staticmethod
    def _add_vetoes(objects, masks):
        for obj in objects:
            l, t, r, b = obj.box
            for mask in masks:
                rectangle(mask, (l - 6, t - 6, r + 6, b + 6), 255)

    @classmethod
    def _nap_sign_guard(cls, img, scene, targets, protected, drops, ground=None):
        """Add a touch veto AFTER owner segmentation. Never offer a point.

        The Greengrass sign's interactive base extends below the wooden
        post. Its 95x35 work-pixel nameplate was correctly found even on
        the incident frame, but four label heights ended above the base.
        Follow its width and vertical motion, including during stationary
        reuse. Keep the existing cue, template and facility masks intact.
        """
        if scene != 'greengrass_isle':
            return protected, drops, ground
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        middle = img.shape[1] // 2
        anchors = []
        for tag in cls._facility_labels(hsv):
            l, top, r, bottom = tag.box
            cx = (l+r)//2
            if tag.label != 'landscape_facility_tag' or cx <= middle:
                continue
            width = r-l-28  # remove the existing tag's two 14 px margins
            height = (bottom-top)//4
            if 2.15*height <= width <= 3.2*height:
                anchors.append((cx, top, width))
        # The white tag may be hidden by an animation. Confirm a broad
        # wooden arrow above a narrow central post independently. A helper
        # hiding the board must never cancel a valid nameplate veto.
        wood = cv2.inRange(hsv[:, middle:], (6, 42, 135), (24, 185, 255))
        _, components, stats, _ = cv2.connectedComponentsWithStats(wood)
        for index, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
            if not (65 <= w <= 135 and .85*w <= h <= 1.35*w and .26*w*h <= area <= .69*w*h):
                continue
            part = components[y:y+h, x:x+w] == index
            board = part[:h//2].sum(axis=1)
            stem = part[2*h//3:, w//3:2*w//3]
            if np.count_nonzero(board > .75*w) >= .17*h and stem.mean() >= .22:
                anchors.append((middle+x+w//2, y-round(.56*w), w))
        if not anchors:
            return protected, drops, ground
        protected, drops = protected.copy(), drops.copy()
        if ground is not None:
            ground = ground.copy()
        for cx, top, width in anchors:
            # Allow for the sign's hit area beyond both visible edges and
            # below its foot. Every older veto remains in the mask.
            half = round(1.03*width) + 6
            l, t, r, b = cx-half, top-6, cx+half, top+round(2.30*width)+6
            rectangle(protected, (l, t, r, b), 255)
            rectangle(drops, (l, t, r, b), 255)
            if ground is not None:
                rectangle(ground, (l-6, t-6, r+6, b+6), 0)
            targets[:] = [target for target in targets
                          if not (l-4 <= reduced(target.point)[0] <= r+4
                                  and t-4 <= reduced(target.point)[1] <= b+4)]
        for mask in (protected, drops, ground):
            if mask is not None:
                mask.setflags(write=False)
        return protected, drops, ground

    @classmethod
    def _refresh_guards(cls, img, protected, facilities, drops):
        """Stationary terrain still allows pose and label changes. Only add vetoes."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        masks = (protected.copy(), facilities.copy(), drops.copy())
        cls._add_vetoes(cls._snorlax_guards(hsv) + cls._facility_labels(hsv) + cls._berry_boxes(img), masks)
        for mask in masks:
            mask.setflags(write=False)
        return masks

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
    def _snorlax_mat(img, snorlax, floor=None, min_saturation=25, *, collection=None):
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
            boxes.append((int(x),int(y),int(x+w),int(y+h),int(area)))
        if not boxes:
            return None
        def union(parts):
            return (min(p[0] for p in parts), min(p[1] for p in parts),
                    max(p[2] for p in parts), max(p[3] for p in parts))
        if collection is not None and floor is not None and min_saturation==25:
            task=Vision._task_tile(hsv,boxes)
            if task is not None:
                # Preserve *all* non-icon parts together. HUD and the actual
                # mat still have their own independent vetoes. No subtraction.
                collection["world"]=union([p for i,p in enumerate(boxes) if i!=task])
        return union(boxes)

    @staticmethod
    def _task_tile(hsv, components):
        """Separate the fixed Tasks glyph from the world on the work grid.

        Require a detached component entirely *inside* a separately protected
        HUD panel, plus independent full-colour glyph evidence. Retain every
        other component, including the joined box of split or occluded rims.
        """
        if hsv.shape != (WORK[1],WORK[0],3) or hsv.dtype!=np.uint8 or len(components)<2:
            return None
        # Colour layout measured on the two #523 sides, reference ROI
        # (1340,1919,1438,1999). It confers no screen or input authority.
        l,t,r,b=geo.work_box((1340,1919,1438,1999))
        panel=geo.work_box((1290,1862,1890,2080))
        if panel not in TOUCH_HUD_WORK or (r-l,b-t)!=(48,39):
            return None
        matches=[n for n,(x,y,u,v,a) in enumerate(components)
                 if l+5<=x<=l+9 and t+6<=y<=t+10 and r-7<=u<=r-2 and b-9<=v<=b-4
                 and 33<=u-x<=39 and 22<=v-y<=27 and 560<=a<=760
                 and panel[0]<=x-6 and panel[1]<=y-6 and u+6<=panel[2] and v+6<=panel[3]]
        if len(matches)!=1 or any(c[3]+24>t for n,c in enumerate(components) if n!=matches[0]):
            return None
        tile=cv2.cvtColor(hsv[t:b,l:r],cv2.COLOR_HSV2BGR)
        sample=cv2.resize(tile,(12,13),interpolation=cv2.INTER_AREA)
        pattern=np.frombuffer(bytes.fromhex(
            "50d7fd9bcef5eceef7f2f3f8f2f3f8f2f3f8f2f3f8f2f3f8f2f3f8dce0ee5b6db8cbd0e6"
            "9ccbf5aac8f45769c0344cb5344cb5344cb5344cb5344cb5354db52e47b2435de03d53b2"
            "c4cde9dee6f5ccd5e7c9d3e7c9d3e7c9d3e7c9d3e7c9d3e7cad3e7c9d3e4c7d2dc5268d4"
            "6877c3d2daeffdfee3fdfee4fdfee4fdfee4fdfee4fdfee4fdfee1fdfed6fafdc76879d3"
            "6776c2d1d9effefee5fcfbd5fcfbd3faf7c2faf7c2f8f4b8f6f0a8fdfdd3fafdc9687ad2"
            "6676c2d0d8effefee4fcfbd7fdfcd8fbf9ccf8f6c0f7f5b6f8f5b6fcfdd4f8fbc46b7bbe"
            "6676c2cfd4eefbfadcfcfcd6fcfbd7f9f8c5f6f6b9f6f6b8f6f6bafbfdd2e9edb97c87b1"
            "6676c2ced3edfcfcdffafacff6f6bff0ed9ff0ed9ff0ed9ff1eda2f8fbce9ea6aa8690b8"
            "6676c2ccd4e9fafddcf3f3b7f2f2b4edeb9bedeb9bedeb9beeeb9eedf0c97a85ac4e5e9f"
            "6676c2cad2e4f6f9cef6f9cef6f9cef6f9cef6f9cef6f9cef6f9cea7b0b4848eb62c43a8"
            "6675c2c4cce5edf2c8edf2caedf2caedf2caedf2caedf2caedf1ca7682a7717cac576acb"
            "7786c53e56ca4a5fcb4a5fcb4a5fcb4a5fcb4a5fcb4a5fcb4a5fca3648963147ab2942b5"
            "ebecf59da8d498a3d298a3d298a3d298a3d298a3d298a3d298a4d29ba5d199a4d2b9c1df"
        ),np.uint8).reshape(13,12,3)
        diff=cv2.absdiff(sample,pattern)
        if float(diff.mean())>6 or int(diff.max())>42:
            return None
        return matches[0]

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
        if not HIDDEN_DROP_BANDS:
            return ()                            # FullScreen: no hidden native rows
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
        if image.shape[:2] == (WORK[1], WORK[0]):
            # FullScreen: the white HUD panels are inside the band; measure the
            # world only, otherwise night balloons would never be lifted.
            pixels = band[world_mask()[TOP:BOTTOM] > 0]
        else:
            pixels = band.reshape(-1, 3)
        levels = np.percentile(pixels, 99.7, axis=0)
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
                # Additional sensitivity is restricted to an orange ring with
                # a hole, a bright surround and a calibrated help symbol.
                if ((overlap > BUBBLE_INK_OVERLAP['help'] and error < BUBBLE_INK_ERROR['help'])
                        or (overlap > .64 and error < 51 and box_white >= .70
                            and (white[y0:y1, x0:x1] > 0).mean() >= .35)):
                    out.append(('help', (int(round(cx)), int(round(cy))), y1, x1 - x0))
                    break
        return out

    def _objects(self, image, scene='canyon', *, roles=None):
        # Locate in half-size grayscale, verify the full colour patch. Only
        # annotated object interiors can produce a helper point.
        offset = 0
        gray = cv2.cvtColor(image[offset:min(image.shape[0], BOTTOM + 20)], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        result = []
        selected = [entry for entry in self.templates
                    if entry[3].get('scene','canyon')==scene and (roles is None or entry[3].get('role') in roles)]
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
                if spec['role'] == 'helper' and (score < spec.get('min_score', .895) or err > 23):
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
            if not (0 <= y < BOTTOM and 25 <= w <= 100 and 20 <= h <= 77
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
                    and .26 < area/(w*h) < .56 and y+h < BOTTOM + 40 and y >= 0):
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
            if not (72 < w < 285 and 52 < h < 205 and (600 < area < 29500) and (0 <= y < BOTTOM)):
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
                if not (8 <= tx <= width - 8) or geo.in_hud_native((tx, ty), margin=20):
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

    @staticmethod
    def _ingredient_band(component):
        """A bent chain can be dense within each sprite-sized strip.

        This only admits an extra template search. A single hit, a helper
        outline, or a weak partial match cannot validate the chain.
        """
        h, w = component.shape
        if not (112 <= w <= 220 and 36 <= h <= 100 and w >= 1.75*h):
            return False
        strips = np.array_split(component, round(w/35), axis=1)
        area = envelope = dense = 0
        mids = []
        for part in strips:
            x, y, width, height = cv2.boundingRect(part)
            n = cv2.countNonZero(part)
            if (x or width != part.shape[1] or not 22 <= height <= 80
                    or n < .24*width*height):
                return False
            mids.append(y + height/2)
            area += n
            envelope += width*height
            dense += int(n >= DROP_LARGE_MIN_DENSITY*width*height)
        return (dense >= 3 and area >= DROP_LARGE_MIN_DENSITY*envelope
                and max(mids)-min(mids) >= 10
                and all(abs(a-b) <= 36 for a,b in zip(mids,mids[1:])))

    @staticmethod
    def _band_items(objects, bounds, blocked):
        x, y, w, h = bounds
        strong = []
        for obj in objects:
            a,b = obj.point
            if (obj.role == "ingredient" and obj.score >= .70
                    and x <= a < x+w and y <= b < y+h
                    and not np.any(blocked[max(0,b-3):b+4,max(0,a-3):a+4])):
                strong.append(obj)
        if not any(q.label != o.label and abs(q.point[0]-o.point[0]) >= 32
                   for i,q in enumerate(strong) for o in strong[:i]):
            return []
        return strong

    def _drops(self, image, terrain, blocked, relaxed=False, floor_outlines=False,
               ref_image=None, ref_cache=None, out_cache=None, *, scene_key=None):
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
        _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(outlines, np.ones((3, 3), np.uint8)))
        objects = []
        partly_hidden = []
        # v17j: a large, sparse outline group is a helper body, not a pile
        # (怪顎龍's red body at dusk: 158x135, outline density 0.21, 2,780
        # template matches = 3 s per frame). Piles are dense (0.42-0.55).
        # v24h (運行流暢性 O2): 移出重複 cv2.LUT、預快取錨點色階上下界，並以既有執行緒池平行處理
        # 各獨立候選輪廓塊（OpenCV matchTemplate 釋放 GIL，合併順序固定、輸出與單執行緒逐位元等價）。
        groups = []
        band_keys = {}
        for number, (x, y, w, h, area) in enumerate(stats[1:],1):
            if not (12 <= w <= 220 and 12 <= h <= 206 and (area >= 35)):
                continue
            sparse = w * h > DROP_LARGE_GROUP and area < DROP_LARGE_MIN_DENSITY * w * h
            if sparse and (scene_key != "greengrass_isle" or not DROP_ANYWHERE_SAFE
                           or not self._ingredient_band((labels[y:y+h,x:x+w] == number).astype(np.uint8))):
                continue
            x0 = max(0, x - 15)
            y0 = max(0, y - 15)
            band = terrain[y0:y + h + 15, x0:x + w + 15]
            if np.count_nonzero(band) < band.size * 0.09:
                continue
            if sparse:
                band_keys[(int(x0),int(y0),int(w),int(h))] = (int(x),int(y),int(w),int(h))
            groups.append((int(x0), int(y0), int(w), int(h), image[y0:y + h + 15, x0:x + w + 15]))
        del labels

        drop_templates = self.drop_templates
        drop_ranges = getattr(self, '_drop_ranges', None)
        if drop_ranges is None or len(drop_ranges) != len(drop_templates):
            drop_ranges = tuple(
                (np.maximum(0, anchor - 47).astype(np.uint8), np.minimum(255, anchor + 47).astype(np.uint8))
                for _, _, anchor, _, _, _ in drop_templates
            )
            self._drop_ranges = drop_ranges
        erode_kernel = np.ones((7, 7), np.uint8)

        can_reuse_groups = (
            DROP_ANYWHERE_SAFE
            and ref_image is not None
            and isinstance(ref_cache, dict)
            and ref_image.shape == image.shape
        )

        def scan_group(group, first=0, end=None):
            x0, y0, w, h, raw_patch = group
            key = (x0, y0, w, h)
            if can_reuse_groups and key not in band_keys and key in ref_cache:
                ref_patch = ref_image[y0:y0 + raw_patch.shape[0], x0:x0 + raw_patch.shape[1]]
                if ref_patch.shape == raw_patch.shape and int(cv2.absdiff(raw_patch, ref_patch).max()) <= 2:
                    cached_objs, cached_partly = ref_cache[key]
                    return key, list(cached_objs), list(cached_partly), [], True
            shaded_patch = None
            g_objects = []
            g_partly = []
            near_misses = []
            for (kind, label, anchor, (sx, sy), bank, under_cloud), (lo, hi) in zip(drop_templates[first:end], drop_ranges[first:end]):
                if under_cloud:
                    if shaded_patch is None:
                        shaded_patch = cv2.LUT(raw_patch, self.shade_lut)
                    patch = shaded_patch
                else:
                    patch = raw_patch
                in_range = cv2.inRange(patch, lo, hi)
                if cv2.countNonZero(in_range) < 8:
                    continue
                ax, ay, aw, ah = cv2.boundingRect(in_range)
                ph, pw = patch.shape[:2]
                for target, mask, edge in bank:
                    th, tw = target.shape[:2]
                    if th > h + 8 or tw > w + 8 or th > ph or (tw > pw):
                        continue
                    # 僅於與錨點像素外接框重疊（外擴模板尺寸與 7x7 局部極值鄰域 3 px）的子區塊執行模板比對，輸出逐像素等價。
                    sx0 = max(0, ax - tw - 2)
                    sy0 = max(0, ay - th - 2)
                    sx1 = min(pw, ax + aw + tw + 2)
                    sy1 = min(ph, ay + ah + th + 2)
                    if sx1 - sx0 < tw or sy1 - sy0 < th:
                        continue
                    sub_patch = patch[sy0:sy1, sx0:sx1]
                    diff = cv2.matchTemplate(sub_patch, target, cv2.TM_SQDIFF_NORMED, mask=mask)
                    if OCCLUDED_DROPS and label not in OCCLUDED_EXCLUDE:
                        lowest, _, (mx, my), _ = cv2.minMaxLoc(diff)
                        if lowest < OCCLUDED_SQDIFF_MAX:
                            near_misses.append((lowest, kind, label, patch, target, mask, edge, sx, sy, mx + sx0, my + sy0))
                    peaks = (diff < DROP_SQDIFF_MAX) & (diff == cv2.erode(diff, erode_kernel))
                    for sub_oy, sub_ox in zip(*np.nonzero(peaks)):
                        oy = sub_oy + sy0
                        ox = sub_ox + sx0
                        l = int(x0 + ox)
                        t = int(y0 + oy)
                        point = (l + int((sx + 0.5) * tw / 32), t + int((sy + 0.5) * th / 32))
                        inside = mask != 0
                        obscured = blocked[t:t + th, l:l + tw] != 0
                        px, py = point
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
                        if faint_jar_rim and (label != 'honey' or rim_match.mean() < .46 or diff[sub_oy, sub_ox] > .033):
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
                                g_partly.append((obj, candidate, target, inside, edge))
                            continue
                        strict = STRICT_DROP_GATE_RELAXED if relaxed else STRICT_DROP_GATE
                        if label == 'beansausage':
                            strict = STRICT_DROP_GATE
                        if label in ('softpotato', 'beansausage', 'warmingginger') and (
                            corr<strict[0] or error>strict[1] or rim_match.mean()<strict[2]
                        ):
                            continue
                        score = corr - 0.012 * error - 2 * diff[sub_oy, sub_ox]
                        g_objects.append(Object(label, point, (l, t, l + tw, t + th), score, kind))
            return key, g_objects, g_partly, near_misses, False

        def merge_group(parts):
            # Preserve catalogue order and rank occlusion candidates across
            # the entire component. A foreground match in any slice prevents
            # all hidden-item fallbacks, exactly as in the unsplit search.
            key, g_objects, g_partly, near_misses, cached = parts[0]
            if cached:
                return key, g_objects, g_partly, None
            x0, y0, w, h = key
            for _, objects_part, partial_part, misses_part, _ in parts[1:]:
                g_objects.extend(objects_part)
                g_partly.extend(partial_part)
                near_misses.extend(misses_part)
            if key in band_keys:
                return key, self._band_items(g_objects,band_keys[key],blocked), [], None
            durin = None
            if not g_objects and near_misses:
                hidden = self._occluded_drop(near_misses, x0, y0, terrain, blocked, image)
                if hidden is not None:
                    g_objects.append(hidden)
                elif scene_key == 'greengrass_isle' and len(near_misses) > OCCLUDED_SHORTLIST:
                    # ISS39: a foreground flower can outrank the entire Durin
                    # sprite. Only recheck a unique, outline-sized candidate
                    # through the original visibility, rim and safety gates.
                    tail = sorted(near_misses, key=lambda m: m[0])[OCCLUDED_SHORTLIST:]
                    reserve = [m for m in tail if self._durin_outline_match(m, w, h)]
                    if not reserve:
                        bounds = self._flower_seed(outlines, hsv, x0, y0, w, h)
                        if bounds is not None:
                            reserve = [m for m in tail if self._durin_seed_match(m, w, h, bounds)]
                    if len(reserve) == 1:
                        durin = self._occluded_drop(reserve, x0, y0, terrain, blocked, image)
            return key, g_objects, g_partly, durin

        pool = getattr(self, '_pool', None)
        # A single dense pile otherwise occupies one worker for the entire
        # bank. Split only the catalogue, never the image or the score map.
        # Reuse the existing bounded pool. No nested submissions.
        tasks, spans = [], []
        for group in groups:
            begin = len(tasks)
            _, _, w, h, _ = group
            if pool is not None and w*h >= 1600 and len(drop_templates) >= 20:
                for i in range(0, len(drop_templates), 7):
                    tasks.append((group, i, i+7))
            else:
                tasks.append((group,))
            spans.append((begin, len(tasks)))
        if pool is not None and len(tasks) >= 2:
            parts = list(pool.map(lambda args: scan_group(*args), tasks))
        else:
            parts = [scan_group(*args) for args in tasks]
        results = [merge_group(parts[i:j]) for i,j in spans]
        extra_durins = []
        for key, g_objects, g_partly, durin in results:
            if durin is not None:
                # Recheck the current pixels and vetoes on the next frame.
                extra_durins.append(durin)
            elif out_cache is not None and key not in band_keys:
                out_cache[key] = (tuple(g_objects), tuple(g_partly))
            objects.extend(g_objects)
            partly_hidden.extend(g_partly)
        confirmed = separated(objects, 9)
        neighbours = [obj for obj in confirmed if obj.label == 'lumberry']
        for obj, candidate, target, inside, edge in partly_hidden:
            if self._berry_behind_neighbour(obj, candidate, target, inside, edge, neighbours):
                confirmed.append(obj)
        confirmed = separated(confirmed, 9)
        for obj in extra_durins:
            # Never displace an existing hit, including a neighbouring Lum.
            if not any(hit.box[0] <= obj.point[0] < hit.box[2] and hit.box[1] <= obj.point[1] < hit.box[3]
                       or np.hypot(hit.point[0]-obj.point[0], hit.point[1]-obj.point[1]) < 9
                       for hit in confirmed):
                confirmed.append(obj)
        if scene_key == "greengrass_isle" and OCCLUDED_DROPS:
            for key, hits, partial, durin in results:
                if key in band_keys or hits or partial or durin is not None:
                    continue
                obj = self._flower_apple(key,image,hsv,terrain,blocked) if key[2]==33 else None
                if obj is None:
                    obj = self._pink_occluded_lum(key,image,hsv,terrain,blocked)
                if obj is not None and not any(
                        max(hit.box[0], obj.box[0]) < min(hit.box[2], obj.box[2]) and
                        max(hit.box[1], obj.box[1]) < min(hit.box[3], obj.box[3])
                        for hit in confirmed):
                    confirmed.append(obj)
        return confirmed

    def _pink_occluded_lum(self,key,image,hsv,terrain,blocked):
        """A small visible green arc with a pale pink lower-left occluder.

        The least whole-sprite error can select a half-size patch *inside*
        the green flesh. Recover only the location hypotheses at the actual
        rim, then pass them through the original occlusion and safety tests.
        """
        x0,y0,w,h=key
        if (not (30<=w<=45 and 28<=h<=45 and .99<=w/h<=1.13)
                or min(x0,y0)<=5 or x0+w+30>=image.shape[1] or y0+h+36>=image.shape[0]):
            return None
        x,y=x0+15,y0+15
        patch=image[y0:y+h+15,x0:x+w+15]
        hue,sat,val=cv2.split(hsv[y:y+h,x:x+w])
        green=(hue>=26)&(hue<=54)&(sat>125)&(val>=90)&(val<244)
        if not (.40<=green.mean()<=.70 and green[:h//2,w//2:].mean()>=.50):
            return None
        # Distinguish a single connected foreground occlusion from grass,
        # the intact berry and an arbitrary bright neighbour.
        side=image[y+h//2:y+h+15,x-15:x+w//2]
        blue,leaf,red=cv2.split(side.astype(np.int16))
        pale=((red>=200)&(red>leaf+8)&(blue>leaf+1)&(leaf>=151))
        if (pale.mean()<.45 or pale[:h-h//2,15:].mean()<.32
                or np.count_nonzero(pale[:,12:18])<54):
            return None
        trials=[]
        for kind,label,_,(sx,sy),bank,shade in self.drop_templates:
            if kind!="berry" or label!="lumberry" or shade or label in OCCLUDED_EXCLUDE:
                continue
            for target,mask,edge in bank:
                th,tw=target.shape[:2]
                if abs(tw-w)>3 or abs(th-h)>3:
                    continue
                dx,dy=15+(w-tw)//2,15+(h-th)//2
                # A bounded 3 by 3 search. Catalogue offsets are never taps.
                local=patch[dy-1:dy+th+1,dx-1:dx+tw+1]
                score=cv2.matchTemplate(local,target,cv2.TM_SQDIFF_NORMED,mask=mask)
                for j,i in zip(*np.where((score>=0)&(score<=min(.205,OCCLUDED_SQDIFF_MAX)))):
                    trials.append((float(score[j,i]),kind,label,patch,target,mask,edge,sx,sy,
                                   dx+int(i)-1,dy+int(j)-1))
        if not trials:
            return None
        obj=self._occluded_drop(trials,x0,y0,terrain,blocked,image)
        if obj is None or obj.label!="lumberry":
            return None
        u,v=obj.point
        i,j=u-x,v-y
        if (not 3<=i<w-3 or not 3<=j<h-3 or not green[j,i]
                or not green[j-2:j+3,i-2:i+3].all()
                or np.any(blocked[v-3:v+4,u-3:u+4])):
            return None
        return obj

    def _flower_apple(self, key, image, hsv, terrain, blocked):
        """A foreground blossom can push the correct whole-apple score out
        of the shortlist. Verify an independent interior, then require *all*
        original occlusion gates on the unmodified pixels and full mask.
        This path is a current-frame fallback and is never put in the cache.
        """
        import math
        x0, y0, w, h = key
        if (not OCCLUDED_DROPS or "fancyapple" in OCCLUDED_EXCLUDE
                or image.shape[1::-1] != geo.WORK or w != 33 or not 28 <= h <= 33
                or x0 <= 0 or y0 <= 0):
            return None
        candidates = [(kind,sx,sy,im,m,e) for kind,name,_,(sx,sy),bank,cloud in self.drop_templates
                      if not cloud and name=="fancyapple" and kind=="ingredient"
                      for im,m,e in bank if im.shape[:2]==(34,31)]
        if len(candidates)!=1:
            return None
        kind,sx,sy,target,mask,edge = candidates[0]
        th,tw = target.shape[:2]
        # The original outlined component has one dilated pixel on both
        # sides. Check only the two possible bottom alignments, no search.
        left = x0 + 16
        trials = []
        for gap in (0,1):
            top = y0 + 15 + h - th - gap
            if top <= 0 or left+tw >= image.shape[1] or top+th >= image.shape[0]:
                continue
            raw = image[top:top+th,left:left+tw]
            colour = hsv[top:top+th,left:left+tw]
            pink = cv2.inRange(colour,(132,38,140),(175,163,255))
            stem = cv2.inRange(colour,(28,50,55),(85,255,255))
            red = (cv2.inRange(colour,(0,170,100),(9,255,255))
                   | cv2.inRange(colour,(173,164,100),(179,255,255)))
            if (cv2.countNonZero(pink[:13,:22]) < 100 or cv2.countNonZero(stem[13:28,4:22]) < 100
                    or np.count_nonzero((red[:,19:]!=0) & (mask[:,19:]!=0)) < 130):
                continue
            exposed = (mask != 0) & (pink == 0) & (stem == 0)
            core = cv2.erode(exposed.astype(np.uint8),np.ones((3,3),np.uint8)) != 0
            if (np.count_nonzero(core)<170 or np.any(blocked[top:top+th,left:left+tw][mask!=0])):
                continue
            a,b = raw[core].astype(np.float32),target[core].astype(np.float32)
            cost = float(np.sum((a-b)**2)/max(1.,np.linalg.norm(a)*np.linalg.norm(b)))
            if not math.isfinite(cost) or cost >= .020:
                continue
            # Keep the full-sprite residual as the score penalty. The core
            # test above is for admission, not for ranking other drops.
            full = float(cv2.matchTemplate(raw,target,cv2.TM_SQDIFF_NORMED,mask=mask)[0,0])
            if not math.isfinite(full) or full >= .48:
                continue
            miss = (full,kind,"fancyapple",raw,target,mask,edge,sx,sy,0,0)
            hit = self._occluded_drop([miss],left,top,terrain,blocked,image)
            if hit is None:
                continue
            px,py = hit.point
            if not (core[py-top,px-left] and red[py-top,px-left]):
                continue
            trials.append((cost,hit))
        if not trials:
            return None
        if len(trials)>1 and math.dist(trials[0][1].point,trials[1][1].point)>2:
            return None
        return min(trials,key=lambda it:it[0])[1]

    @staticmethod
    def _durin_seed_match(miss, width, height, seed_bounds):
        """A 3x3 dilation can add one pixel on each opposing side.

        Check the template size against the original outline as well as the
        bounds of the dilated component. No outward edge may be extrapolated.
        This additional check is for the otherwise empty Greengrass reserve.
        """
        _, kind, label, _, template, _, _, _, _, x, y = miss
        if (kind, label) != ("berry", "durinberry"):
            return False
        h, w = template.shape[:2]
        if seed_bounds != (1,1,width-2,height-2):
            return False
        margins = (x-15, y-15, 15+width-x-w, 15+height-y-h)
        return (all(value in (0,1) for value in margins)
                and max(width-w,height-h)==2
                and max(abs(w-seed_bounds[2]),abs(h-seed_bounds[3]))<=1)

    @staticmethod
    def _flower_seed(outlines, hsv, x0, y0, w, h):
        x, y = x0+15, y0+15
        seed = outlines[y:y+h,x:x+w]
        if seed.shape!=(h,w) or min(w,h)<12:
            return None
        core = hsv[y+h//4:y+h-h//4,x+w//4:x+w-w//4]
        # Restrict the supplemental branch to a yellow foreground centre.
        # The hue is never evidence of a berry or permission to tap.
        if cv2.countNonZero(cv2.inRange(core,(20,90,145),(35,210,255))) * 2 < core.shape[0]*core.shape[1]:
            return None
        return cv2.boundingRect(seed)

    @staticmethod
    def _durin_outline_match(miss, width, height):
        _, kind, label, _, template, _, _, _, _, x, y = miss
        if kind != 'berry' or label != 'durinberry':
            return False
        h, w = template.shape[:2]
        # The scan window pads the 3x3-dilated outline by 15 work pixels.
        # Require size and all four sides to agree to one dilation pixel.
        return max(abs(w-width), abs(h-height), abs(x-15), abs(y-15),
                   abs(x+w-15-width), abs(y+h-15-height)) <= 1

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
        for lowest, kind, label, patch, target, mask, edge, sx, sy, ox, oy in sorted(near_misses, key=lambda m: m[0])[:OCCLUDED_SHORTLIST]:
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
        # 1. Snorlax total strength digits on the landscape top panel (native
        # x 2150-2500, y 80-165 -> virtual), white background + dark digits.
        l, t, r, b = geo.virtual_box((2150, 80, 2500, 165))
        ea_bgr, eb_bgr = before_frame[t:b, l:r], after_frame[t:b, l:r]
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

        # FullScreen: the portrait bag-counter pill position is not valid in
        # landscape and its landscape position is not sampled yet -> energy only.
        result['collected'] = bool(result['energy_changed'])
        return result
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
            view._preflight_static = self._inspection_view._preflight_static
            view.station_ground = getattr(self._inspection_view,"station_ground",None)
            view._drop_group_cache = self._inspection_view._drop_group_cache
            view.stage_timing = dict(self._inspection_view.stage_timing)
            view._verified_by=self._view_owner
            return view
        # Reuse only within this observation. Exposure correction creates a
        # distinct canvas, whose work pixels must be sampled independently.
        t_start = time.perf_counter()
        original_work = cv2.resize(image_bgr, WORK, interpolation=cv2.INTER_AREA)
        prepared, exposure = self._normalise_illumination(image_bgr, original_work)
        view = self._inspect_frame(prepared, original_work if prepared is image_bgr else None)
        view.top_overlay = bool(view.camp and self._last_top_overlay)
        if view.camp:
            # The reference contains current, fully re-detected objects and
            # exclusions. It never supplies old click coordinates to a frame.
            self._lighting_reference = replace(view)
            # replace() resets init=False fields. Preserve the very same
            # immutable pixels + motion mask cache, never the exposure-
            # corrected view once the caller gets the original pixels back.
            if not exposure:
                self._lighting_reference.background_cache = view.background_cache
        if exposure:
            # Geometry and evidence consumers always see the actual camera
            # pixels. Only recognition uses the validated exposure correction.
            view.image = original_work
            view.illumination = exposure
            view._drop_group_cache = None
        for name in ('image','ground_mask','motion_mask','visible_floor'):
            array = getattr(view,name)
            if array is not None:
                array.setflags(write=False)
        view.stage_timing = dict(view.stage_timing, total_s=round(time.perf_counter() - t_start, 4), fast_preflight=False)
        self._inspection_key, self._inspection_view = key, view
        result = replace(view)
        result.background_cache = view.background_cache
        result._preflight_static = view._preflight_static
        result.station_ground = getattr(view,"station_ground",None)
        result._drop_group_cache = view._drop_group_cache
        result.stage_timing = dict(view.stage_timing)
        result._verified_by=self._view_owner
        if not exposure and getattr(view,"_oil_inspection",None):
            result._oil_inspection=view._oil_inspection
        return result

    def inspect_body_preflight(self, image_bgr, reference_view):
        """v24e (工作三加速前檢): 專供幫手身體點擊送出前核對使用的快速重辨識路徑。

        僅在確認 HUD 正常、無彈窗且背景相對於 reference_view 嚴格靜止時，重用靜態地形與設施禁區，
        針對最新畫面完整重新辨識所有氣泡、幫手模板與通用身體輪廓（約 0.2～0.3 秒，較完整 inspect 快約 8～10 倍）。
        一旦偵測到鏡頭移動、倍率變化、光線改變或非營地畫面，立即回退完整 inspect() 處理，絕不削弱任何安全防護。
        """
        if (image_bgr is None or image_bgr.shape != (NATIVE[1], NATIVE[0], 3) or image_bgr.dtype != np.uint8):
            return View(False)
        static = getattr(reference_view, '_preflight_static', None)
        if (not getattr(reference_view, 'camp', False) or static is None
                or getattr(reference_view, 'image', None) is None
                or getattr(reference_view, 'motion_mask', None) is None
                or getattr(reference_view, 'scene_key', None) not in FLOOR_SCENES):
            return self.inspect(image_bgr)
        t_start = time.perf_counter()
        original_work = cv2.resize(image_bgr, WORK, interpolation=cv2.INTER_AREA)
        prepared, exposure = self._normalise_illumination(image_bgr, original_work)
        if tuple(exposure or ()) != tuple(getattr(reference_view, 'illumination', ()) or ()):
            return self.inspect(image_bgr)
        img = original_work if prepared is image_bgr else cv2.resize(prepared, WORK, interpolation=cv2.INTER_AREA)
        hud_ok, top_overlay = self._hud_check(img)
        if not hud_ok:
            return View(False)
        white = cv2.inRange(img[TOP:BOTTOM], (239, 239, 239), (255, 255, 255))
        white[hud_mask()[TOP:BOTTOM] > 0] = 0
        for c in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if w > 215 and h > 86 and (cv2.contourArea(c) > w * h * 0.75) and \
                    self._modal_white(img[TOP + y:TOP + y + h, x:x + w], white[y:y + h, x:x + w]):
                return View(False)
        scene, island, floor, protected, facility_protected, drop_protected, balloon_block, ground, landmarks, floor_model = static
        # 先以靜態背景特徵區（1/2 降採樣，約 20ms）驗證鏡頭是否嚴格靜止；
        # 即使僅位移 6 work px 或縮放 2%，p80 均會飆升至 >=14，無法通過此嚴格門檻並會自動回退完整對位／inspect。
        bg_mask = landmarks[::2, ::2] > 0
        pixel_stationary = False
        stationary = False
        if reference_view.image.shape == original_work.shape and int(np.count_nonzero(bg_mask)) >= 1000:
            diff = np.max(cv2.absdiff(reference_view.image[::2, ::2], original_work[::2, ::2]), axis=2)[bg_mask]
            if float(np.median(diff)) <= 1.0 and float(np.percentile(diff, 80)) <= 6.0 and float(np.mean(diff <= 6)) >= 0.78:
                stationary = True
                pixel_stationary = True
        if not stationary:
            probe = View(True, (), False, original_work, ground, landmarks, scene_key=scene)
            probe._verified_by = self._view_owner
            change = self.background_change(reference_view, probe)
            if change.get('kind') != 'STABLE':
                return self.inspect(image_bgr)
            stationary = True
        self._last_island = island
        protected, facility_protected, drop_protected = self._refresh_guards(
            img, protected, facility_protected, drop_protected)
        t_bub0 = time.perf_counter()
        edge_bubbles = []
        bubbles = self._find_bubbles(img, edge_bubbles)
        if DIM_LIGHT_BUBBLES:
            bubbles += self._dim_light_bubbles(img, bubbles, edge_bubbles)
        t_bub1 = time.perf_counter()
        helpers = [o for o in self._objects(img, scene, roles={'helper'}) if o.role == 'helper']
        # 針對最新畫面中每顆氣泡下方的局部區域重新計算地面遮罩（<2ms），
        # 確保幫手剛走入原本空地時不會被前幀靜態地面遮罩裁切身體輪廓。
        fresh_floor = floor
        if bubbles and scene in FLOOR_SCENES:
            fresh_floor = floor.copy()
            for _, (cx, _), tip, width in bubbles:
                rx0 = max(0, cx - round(width * 2.8))
                rx1 = min(WORK[0], cx + round(width * 2.8) + 1)
                ry0 = max(TOP, tip)
                ry1 = min(BOTTOM, tip + round(width * 9.2))
                if rx1 - rx0 < 16 or ry1 - ry0 < 16:
                    continue
                roi_floor = self._fresh_floor_roi(img[ry0:ry1, rx0:rx1], scene, floor_model)
                if roi_floor is not None:
                    roi_floor[hud_mask()[ry0:ry1, rx0:rx1] > 0] = 0
                    fresh_floor[ry0:ry1, rx0:rx1] = roi_floor
        targets = []
        reframe = []
        for kind, center, _, _ in edge_bubbles:
            if not balloon_block[center[1], center[0]]:
                reframe.append((kind, native(*center), None))
        for kind, center, tip, width in bubbles:
            if balloon_block[center[1], center[0]]:
                continue
            owners = balloon_owners(helpers, center, tip, width)
            template = None
            segmented = False
            if scene == 'cyan_grass' and (not owners or (len(owners) == 1 and owners[0].label == 'mew')):
                mew = self._segment_mew(img, fresh_floor, facility_protected, center, tip, width)
                if mew is not None and (not owners or (mew.box[0]-6 <= owners[0].point[0] <= mew.box[2]+6
                                                       and mew.box[1]-6 <= owners[0].point[1] <= mew.box[3]+6)):
                    template = owners[0] if owners else None
                    segmented = template is None
                    owners = [mew]
            if len(owners) == 0 and scene in FLOOR_SCENES:
                seg = self._segment_bubble_body(img, fresh_floor, facility_protected, center, tip, width, scene)
                if seg is not None:
                    owners = [seg]
            if len(owners) != 1:
                if not owners and (not in_action(native(*center), 8) or BOTTOM - tip < width):
                    reframe.append((kind, native(*center), None))
                continue
            owner = owners[0]
            px, py = owner.point
            if not (4 <= px < WORK[0] - 4 and 4 <= py < WORK[1] - 4):
                reframe.append((kind, native(*center), None))
                continue
            lenient = owner.label == 'helper' or segmented or HELPERS_NEVER_VETO
            if (facility_protected if lenient else protected)[py - 4:py + 5, px - 4:px + 5].any():
                continue
            if not HELPERS_NEVER_VETO and any(o is not owner and o is not template and o.box[0] <= px <= o.box[2]
                                              and o.box[1] <= py <= o.box[3] for o in helpers):
                continue
            if not all(tappable(p, 8) for p in (native(*center), native(px, py))):
                reframe.append((kind, native(*center), native(px, py)))
                continue
            left, top, right, bottom = owner.box
            if kind == "help" and owner.label == "helper":
                left, top, right, bottom = self._sweep_owner_box(
                    owner, fresh_floor, facility_protected, center, tip, width)
            targets.append(Target(kind, owner.label, native(px, py), native(*center),
                                  owner_box=(*native(left, top), *native(right, bottom))))
        protected, drop_protected, ground = self._nap_sign_guard(
            img, scene, targets, protected, drop_protected, ground)
        t_body1 = time.perf_counter()
        assigned = {t.bubble for t in targets if t.bubble is not None}
        assigned.update(centre for _, centre, _ in reframe)
        unresolved_pts = tuple((kind, native(*centre)) for kind, centre, _, _ in bubbles
                               if TOP <= centre[1] < BOTTOM and native(*centre) not in assigned)
        unresolved = tuple(kind for kind, _ in unresolved_pts)
        original_work.setflags(write=False)
        if fresh_floor is not floor:
            fresh_floor.setflags(write=False)
        view = View(True, tuple(targets), reference_view.home, original_work, ground, landmarks,
                    tuple((o.label, native(*o.point)) for o in helpers), unresolved,
                    reference_view.feet_checks, tuple(reframe), (), fresh_floor)
        view.unresolved_bubble_points = unresolved_pts
        view.sweep_block = cv2.bitwise_or(drop_protected, reference_view.sweep_block)
        view.sweep_block.setflags(write=False)
        view.feet_regions = tuple((o.label, native(*o.point),
                                   (*native(box[0], box[1]), *native(box[2], box[3])))
                                  for o in helpers for box in [self._feet_region(o)]
                                  if box is not None)
        view.scene_status, view.hud_verified = 'CAMP_READY', True
        view.scene_key = scene
        view.island_match = island
        view.home_snorlax = reference_view.home_snorlax
        view.top_overlay = bool(top_overlay)
        if exposure:
            view.illumination = exposure
        view._preflight_static = static
        view._stationary_ref_id = id(reference_view) if stationary else None
        view.stage_timing = {
            "bubble_s": round(t_bub1 - t_bub0, 4),
            "body_s": round(t_body1 - t_bub1, 4),
            "total_s": round(t_body1 - t_start, 4),
            "fast_preflight": True,
            "pixel_stationary": pixel_stationary,
        }
        view._verified_by = self._view_owner
        return view

    def inspect_stationary_reuse(self, image_bgr, reference_view):
        """v24h (運行流暢性 O4): 供背景嚴格靜止之複查／拖曳前檢／縮放前檢／連點確認幀使用的全目標重用路徑。

        僅在確認曝光一致、HUD 正常、無彈窗且背景像素嚴格靜止時，重用靜態地形、島嶼設施與卡比獸保護區，
        並針對最新畫面完整重新辨識所有氣泡、幫手、全圖掉落物（含部分遮擋）、腳邊檢查與最新拖曳走廊遮罩。
        一旦偵測到任何位移、縮放、換光線或非營地畫面，立即回退完整 inspect()，絕不削弱任何安全性與準確率。
        """
        if (image_bgr is None or image_bgr.shape != (NATIVE[1], NATIVE[0], 3) or image_bgr.dtype != np.uint8):
            return View(False)
        static = getattr(reference_view, '_preflight_static', None)
        if (not getattr(reference_view, 'camp', False) or static is None
                or getattr(reference_view, 'image', None) is None
                or getattr(reference_view, 'motion_mask', None) is None
                or getattr(reference_view, 'scene_key', None) not in FLOOR_SCENES):
            return self.inspect(image_bgr)
        t_start = time.perf_counter()
        original_work = cv2.resize(image_bgr, WORK, interpolation=cv2.INTER_AREA)
        prepared, exposure = self._normalise_illumination(image_bgr, original_work)
        if tuple(exposure or ()) != tuple(getattr(reference_view, 'illumination', ()) or ()):
            return self.inspect(image_bgr)
        img = original_work if prepared is image_bgr else cv2.resize(prepared, WORK, interpolation=cv2.INTER_AREA)
        hud_ok, top_overlay = self._hud_check(img)
        if not hud_ok:
            return View(False)
        white = cv2.inRange(img[TOP:BOTTOM], (239, 239, 239), (255, 255, 255))
        white[hud_mask()[TOP:BOTTOM] > 0] = 0
        for c in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if w > 215 and h > 86 and (cv2.contourArea(c) > w * h * 0.75) and \
                    self._modal_white(img[TOP + y:TOP + y + h, x:x + w], white[y:y + h, x:x + w]):
                return View(False)
        scene, island, floor, protected, facility_protected, drop_protected, balloon_block, _, landmarks, floor_model = static
        bg_mask = landmarks[::2, ::2] > 0
        if not (reference_view.image.shape == original_work.shape and int(np.count_nonzero(bg_mask)) >= 1000):
            return self.inspect(image_bgr)
        diff = np.max(cv2.absdiff(reference_view.image[::2, ::2], original_work[::2, ::2]), axis=2)[bg_mask]
        if not (float(np.median(diff)) <= 1.0 and float(np.percentile(diff, 80)) <= 6.0 and float(np.mean(diff <= 6)) >= 0.78):
            return self.inspect(image_bgr)
        self._last_island = island
        protected, facility_protected, drop_protected = self._refresh_guards(
            img, protected, facility_protected, drop_protected)
        t_bub0 = time.perf_counter()
        edge_bubbles = []
        bubbles = self._find_bubbles(img, edge_bubbles)
        if DIM_LIGHT_BUBBLES:
            bubbles += self._dim_light_bubbles(img, bubbles, edge_bubbles)
        t_bub1 = time.perf_counter()
        helpers = [o for o in self._objects(img, scene, roles={'helper'}) if o.role == 'helper']
        fresh_floor = floor
        if bubbles and scene in FLOOR_SCENES:
            fresh_floor = floor.copy()
            for _, (cx, _), tip, width in bubbles:
                rx0 = max(0, cx - round(width * 2.8))
                rx1 = min(WORK[0], cx + round(width * 2.8) + 1)
                ry0 = max(TOP, tip)
                ry1 = min(BOTTOM, tip + round(width * 9.2))
                if rx1 - rx0 < 16 or ry1 - ry0 < 16:
                    continue
                roi_floor = self._fresh_floor_roi(img[ry0:ry1, rx0:rx1], scene, floor_model)
                if roi_floor is not None:
                    roi_floor[hud_mask()[ry0:ry1, rx0:rx1] > 0] = 0
                    fresh_floor[ry0:ry1, rx0:rx1] = roi_floor
        targets = []
        reframe = []
        for kind, center, _, _ in edge_bubbles:
            if not balloon_block[center[1], center[0]]:
                reframe.append((kind, native(*center), None))
        for kind, center, tip, width in bubbles:
            if balloon_block[center[1], center[0]]:
                continue
            owners = balloon_owners(helpers, center, tip, width)
            template = None
            segmented = False
            if scene == 'cyan_grass' and (not owners or (len(owners) == 1 and owners[0].label == 'mew')):
                mew = self._segment_mew(img, fresh_floor, facility_protected, center, tip, width)
                if mew is not None and (not owners or (mew.box[0]-6 <= owners[0].point[0] <= mew.box[2]+6
                                                       and mew.box[1]-6 <= owners[0].point[1] <= mew.box[3]+6)):
                    template = owners[0] if owners else None
                    segmented = template is None
                    owners = [mew]
            if len(owners) == 0 and scene in FLOOR_SCENES:
                seg = self._segment_bubble_body(img, fresh_floor, facility_protected, center, tip, width, scene)
                if seg is not None:
                    owners = [seg]
            if len(owners) != 1:
                if not owners and (not in_action(native(*center), 8) or BOTTOM - tip < width):
                    reframe.append((kind, native(*center), None))
                continue
            owner = owners[0]
            px, py = owner.point
            if not (4 <= px < WORK[0] - 4 and 4 <= py < WORK[1] - 4):
                reframe.append((kind, native(*center), None))
                continue
            lenient = owner.label == 'helper' or segmented or HELPERS_NEVER_VETO
            if (facility_protected if lenient else protected)[py - 4:py + 5, px - 4:px + 5].any():
                continue
            if not HELPERS_NEVER_VETO and any(o is not owner and o is not template and o.box[0] <= px <= o.box[2]
                                              and o.box[1] <= py <= o.box[3] for o in helpers):
                continue
            if not all(tappable(p, 8) for p in (native(*center), native(px, py))):
                reframe.append((kind, native(*center), native(px, py)))
                continue
            left, top, right, bottom = owner.box
            if kind == "help" and owner.label == "helper":
                left, top, right, bottom = self._sweep_owner_box(
                    owner, fresh_floor, facility_protected, center, tip, width)
            targets.append(Target(kind, owner.label, native(px, py), native(*center),
                                  owner_box=(*native(left, top), *native(right, bottom))))
        protected, drop_protected, _ = self._nap_sign_guard(img, scene, targets, protected, drop_protected)
        t_body1 = time.perf_counter()
        solid = protected.copy()
        drop_solid = drop_protected.copy()
        for obj in helpers:
            rectangle(solid, obj.box, 255)
            rectangle(drop_solid, obj.box, 255)
        drop_cache = {}
        drops = self._drops(img, floor, drop_protected if DROP_ANYWHERE_SAFE else drop_solid,
                            relaxed=scene in ADAPTIVE_FLOOR_SCENES,
                            floor_outlines=scene in ADAPTIVE_FLOOR_SCENES,
                            ref_image=reference_view.image,
                            ref_cache=getattr(reference_view, '_drop_group_cache', None),
                            out_cache=drop_cache, scene_key=scene)
        observed, blocked_sightings = [], []
        for obj in drops:
            rectangle(solid, obj.box, 255)
            points = self._opaque_berry_point(prepared, obj) if obj.label == 'yacheberry' else (native(*obj.point), None)
            if points is None or not clear_drop_point(drop_protected, points[0]):
                if points is not None:
                    blocked_sightings.append(Target(obj.role,obj.label,points[0]))
                continue
            alternate = points[1] if clear_drop_point(drop_protected, points[1]) else None
            item = Target(obj.role, obj.label, points[0], alternate=alternate)
            if tappable(item.point, 8):
                targets.append(item)
            else:
                observed.append(item)
        visible_floor = cv2.bitwise_and(self._fill_specks(floor), cv2.bitwise_not(solid))
        ground = cv2.erode(visible_floor, np.ones((13, 13), np.uint8))
        # A newly segmented helper need not occur in the template list.
        # Only narrow the current drag corridor, never the harvest masks.
        for cue in targets:
            if cue.bubble is not None and cue.owner_box is not None:
                x, y = reduced(cue.owner_box[:2])
                r, b = reduced(cue.owner_box[2:])
                rectangle(ground, (x-6, y-6, r+6, b+6), 0)
        if fresh_floor is not floor:
            ground &= cv2.erode(self._fill_specks(fresh_floor), np.ones((13,13),np.uint8))
        ground[:TOP + 2, :] = ground[BOTTOM - 2:, :] = 0
        ground[:, :LEFT + 2] = ground[:, RIGHT - 2:] = 0
        from sleep_station_route import ground_buffer
        station_ground=ground_buffer(ground)
        al, at, ar, ab = ACTION_WORK
        ground[:at + 2, :] = ground[ab - 2:, :] = 0
        ground[:, :al + 2] = ground[:, ar - 2:] = 0
        assigned = {t.bubble for t in targets if t.bubble is not None}
        assigned.update(centre for _, centre, _ in reframe)
        unresolved_pts = tuple((kind, native(*centre)) for kind, centre, _, _ in bubbles
                               if TOP <= centre[1] < BOTTOM and native(*centre) not in assigned)
        unresolved = tuple(kind for kind, _ in unresolved_pts)
        feet = self._feet_checks(helpers, drops, floor, protected)
        # v24j (閉環修復 15:24:28 誤判 TRANSLATED): 重用靜態 landmarks 時須複製並摳除最新移動之
        # 幫手、氣泡與掉落物，避免後續 SIFT 在未摳除的移動幫手身上誤算出背景平移。
        view_landmarks = landmarks.copy()
        for obj in helpers:
            rectangle(view_landmarks, obj.box, 0)
        for _, centre, tip, width in bubbles + edge_bubbles:
            cx, cy = centre
            rectangle(view_landmarks, (cx - width // 2 - 8, cy - width - 8, cx + width // 2 + 8, tip + 8), 0)
        for target in targets:
            cv2.circle(view_landmarks, reduced(target.point), 16, 0, -1)
        for arr in (original_work, ground, visible_floor, view_landmarks):
            arr.setflags(write=False)
        if not HELPERS_NEVER_VETO:
            drop_solid.setflags(write=False)
        view = View(True, tuple(targets), reference_view.home, original_work, ground, view_landmarks,
                    tuple((o.label, native(*o.point)) for o in helpers), unresolved,
                    feet, tuple(reframe), tuple(observed), visible_floor)
        view.station_ground=station_ground
        view.unresolved_bubble_points = unresolved_pts
        view.sweep_block = drop_protected if HELPERS_NEVER_VETO else drop_solid
        view.feet_regions = tuple((o.label, native(*o.point),
                                   (*native(box[0], box[1]), *native(box[2], box[3])))
                                  for o in helpers for box in [self._feet_region(o)]
                                  if box is not None)
        view.scene_status, view.hud_verified = 'CAMP_READY', True
        view.scene_key = scene
        view.island_match = island
        view.home_snorlax = reference_view.home_snorlax
        view.top_overlay = bool(top_overlay)
        if exposure:
            view.illumination = exposure
        view._preflight_static = static
        view._stationary_ref_id = id(reference_view)
        view.blocked_sightings = tuple(blocked_sightings)
        view._drop_group_cache = drop_cache
        view.stage_timing = {
            "bubble_s": round(t_bub1 - t_bub0, 4),
            "body_s": round(t_body1 - t_bub1, 4),
            "total_s": round(time.perf_counter() - t_start, 4),
            "stationary_reuse": True,
            "pixel_stationary": True,
        }
        view._verified_by = self._view_owner
        return view

    def _fresh_floor_roi(self, roi_bgr, scene, floor_model):
        """依最新畫面局部重算地面遮罩，避免移動中幫手踏入前幀空地時遭靜態地面裁切。"""
        if roi_bgr is None or not roi_bgr.size:
            return None
        if scene in ADAPTIVE_FLOOR_SCENES:
            if not floor_model or floor_model[0] != scene:
                return None
            _, p, q = floor_model
            grid_cache = getattr(self, '_chroma_grid', None)
            if grid_cache is None:
                rows, cols = np.mgrid[0:256, 0:256]
                self._chroma_grid = (rows, cols, rows.astype(np.float32), cols.astype(np.float32))
            _, _, rows_f, cols_f = self._chroma_grid
            lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
            light = lab[..., 0]
            top = FLOOR_LIGHT_MAX.get(scene, 235)
            v = q - p
            da, db_c = rows_f - p[0], cols_f - p[1]
            if float(v @ v) < 1e-6:
                lut_dist = np.hypot(da, db_c)
            else:
                t = np.clip((da * v[0] + db_c * v[1]) / float(v @ v), 0.0, 1.0)
                lut_dist = np.hypot(da - t * v[0], db_c - t * v[1])
            chroma_ok = lut_dist <= FLOOR_CHROMA_RADIUS
            roi_floor = (chroma_ok[lab[..., 1], lab[..., 2]] & (light > 30) & (light < top)).astype(np.uint8) * 255
            return cv2.morphologyEx(roi_floor, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if scene == 'cyan_grass':
            hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            mask = ((cv2.inRange(hsv, (74, 105, 140), (108, 215, 255)) > 0)
                    | (cv2.inRange(hsv, *self.CLOUD_SHADE_RANGE) > 0)
                    | (cv2.inRange(hsv, WARM_GRASS_RANGE[0], WARM_GRASS_RANGE[1]) > 0)
                    | (cv2.inRange(hsv, (74, 45, 45), (126, 235, 255)) > 0))
            return mask.astype(np.uint8) * 255
        return None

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

    def _normalise_illumination(self, frame, current=None):
        """Recover a bounded camera filter from distributed static background.

        Uses the previous fully recognised camp when available, or a calibrated
        scene reference (such as cyan_grass) on cold start after HUD anchors
        confirm a camp frame. Unmatched islands or flat scenes are rejected.
        Each channel is fitted on unsaturated pixels, then checked on separate
        spatial patches; the entire detector reruns on the current pixels.
        """
        if current is None:
            current = cv2.resize(frame, WORK, interpolation=cv2.INTER_AREA)
        if self._lighting_reference is not None and self._lighting_reference.motion_mask is not None:
            return self._fit_illumination(frame, current, self._lighting_reference)
        if not self.scene_references or self._failed_anchors(current):
            return frame, ()
        for reference in self.scene_references.get('cyan_grass', ()):
            if reference.motion_mask is None:
                continue
            corrected, exposure = self._fit_illumination(frame, current, reference)
            if exposure:
                return corrected, exposure
        return frame, ()

    def _fit_illumination(self, frame, current, reference):
        if (reference.image is not None and reference.image.shape == current.shape
                and current.shape[:2] == (WORK[1], WORK[0])):
            # FullScreen: same lighting as the previous camp (the usual case):
            # the per-channel world means agree within 1.5 levels, so the fit
            # below would return the identity anyway; skip its SIFT and patches.
            world = world_mask()[::4, ::4] > 0
            a = current[::4, ::4][world].reshape(-1, 3).mean(axis=0)
            b = reference.image[::4, ::4][world].reshape(-1, 3).mean(axis=0)
            if float(np.max(np.abs(a - b))) < 1.5:
                return frame, ()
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
        step = 42 if WORK[0] > 1000 else 30          # FullScreen sampling density
        world = world_mask() if mask.shape == (WORK[1], WORK[0]) else None
        for y in range(TOP+15,BOTTOM-15,step):
            for x in range(18,WORK[0]-18,step):
                if world is not None and not world[y, x]:
                    continue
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

    def _failed_anchors(self, img):
        failed = [self.anchor_ids[i] if i < len(self.anchor_ids) else i
                  for i, ((x, y, r, b), anchor) in enumerate(self.anchors)
                  if np.mean(cv2.absdiff(img[y:b, x:r], anchor)) > 20]
        if failed == ['fs_camp_goal'] and len(self.dark_goal) == 2:
            for (x, y, r, b), anchor in self.dark_goal:
                crop = img[y:b, x:r]
                if (np.mean(cv2.absdiff(crop, anchor)) > 12 or
                        not cv2.matchTemplate(crop, anchor, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.95):
                    return failed
            return []
        return failed

    def _hud_check(self, img):
        """Return (camp_hud_ok, top_overlay) for a working-size frame.

        An Android heads-up notification (Telegram, SMS, X, Pinterest ...)
        slides over working rows ~55-128 and hides only the camp_title anchor.
        It is not a game page and not a camera change. Accept the HUD only if
        every other anchor (menu, next goal) and the research capsule directly
        below the banner still match exactly; any other failure stays non-camp.
        """
        failed = self._failed_anchors(img)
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

    def _inspect_frame(self, image_bgr, img=None):
        if img is None:
            img = cv2.resize(image_bgr, WORK, interpolation=cv2.INTER_AREA)
        hud_ok, self._last_top_overlay = self._hud_check(img)
        if not hud_ok:
            return View(False)
        # A modal can retain the underlying HUD. Reject a large bright panel in
        # the camp (e.g., a dialog or menu) even if the corners remain visible.
        white = cv2.inRange(img[TOP:BOTTOM], (239, 239, 239), (255, 255, 255))
        # FullScreen: the fixed white HUD panels are inside the band; a modal
        # is a white panel elsewhere (dialogs cover the HUD and the world).
        white[hud_mask()[TOP:BOTTOM] > 0] = 0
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
        self._night_cave_unresolved = False
        island = self.island_of(img)
        self._last_island = island
        if self._night_cave_unresolved:
            return View(False, image=img, scene_status='UNSUPPORTED_CAMP_SCENE', hud_verified=True)
        cached_hsv_snorlax = None
        if island is not None and island[0] in ADAPTIVE_FLOOR_SCENES:
            adaptive = self._inspect_adaptive_floor(img, island[0])
            if adaptive is None:
                return View(False,image=img,scene_status='UNSUPPORTED_CAMP_SCENE',hud_verified=True)
            floor,scene=adaptive.visible_floor,island[0]
            cached_hsv_snorlax = getattr(adaptive, '_cached_hsv_snorlax', None)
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
        mat_for_collection={}
        mat_object=None
        # v17q: the berry basket is protected on every island and in every light.
        objects += self._berry_boxes(img, TOP - 20, BOTTOM + 5)
        if scene in FLOOR_SCENES:
            if cached_hsv_snorlax is not None:
                hsv, snorlax = cached_hsv_snorlax
            else:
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
                mat=self._snorlax_mat(img,snorlax,floor,MAT_MIN_S_WHITE if scene in WHITE_FLOOR_SCENES else 25,
                                      collection=mat_for_collection if scene=="greengrass_isle" else None)
                if mat is not None:
                    mat_object=Object('snorlax_mat',((mat[0]+mat[2])//2,(mat[1]+mat[3])//2),mat,1.,'protected')
                    objects.append(mat_object)
                objects+=self._floor_unknown_obstacles(floor,objects,actor_pixels)
            else:
                objects+=self._cyan_unknown_obstacles(hsv,objects,floor,actor_pixels)
        else:
            actor_pixels = None
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        if scene not in ADAPTIVE_FLOOR_SCENES:
            objects += self._facility_labels(hsv)
        # Only v33's additional tall landscape labels can overlap a real
        # help cue drawn above a nearby helper. Leave v32's cue vetoes
        # intact and apply these extra boxes to EVERY actual touch below.
        extra_tags = [o for o in objects if o.label == 'landscape_facility_tag']
        protected = np.zeros(floor.shape, np.uint8)
        facility_protected = np.zeros(floor.shape, np.uint8)
        # v12: drops are searched against the actual pixels of unidentified
        # "unknown_actor" blobs (mostly static grass tufts on Lapis), not their
        # padded boxes, so a berry lying beside a tuft is no longer hidden.
        # Taps/drags still use the full padded boxes in ``protected``.
        drop_protected = np.zeros(floor.shape, np.uint8)
        for obj in objects:
            if obj.role != 'helper' and obj.label != 'landscape_facility_tag':
                l, t, r, b = obj.box
                box = (l-6,t-6,r+6,b+6)
                strip = self._floor_below_snorlax(img,floor,obj.box) if obj.role == 'snorlax' and scene=='canyon' else None
                if not (DROP_ACTOR_PIXEL_MASK and actor_pixels is not None and obj.label == 'unknown_actor'):
                    if strip is None:
                        # Keep the original drag, preflight and body exclusions.
                        # Both static HUD masks are added unconditionally below.
                        drop_box=box
                        if obj is mat_object and "world" in mat_for_collection:
                            a,c,u,v=mat_for_collection["world"]
                            drop_box=(a-6,c-6,u+6,v+6)
                        rectangle(drop_protected,drop_box,255)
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
        for box in TOUCH_HUD_WORK:                   # FullScreen landscape HUD panels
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
                if obj.label == 'landscape_facility_tag':
                    # Tall tags include 3 tag heights of touch-only padding.
                    # The white panel itself remains a blocked cue.
                    b = t + (b-t)//4
                rectangle(balloon_block, (l - 6, t - 6, r + 6, b + 6), 255)
        # A helper's balloon can be drawn over the safety margin around
        # Snorlax's feet. Only the body is tapped. Keep this extra envelope
        # out of the cue mask but in every actual tap and drag veto.
        self._add_vetoes(self._snorlax_guards(hsv) + extra_tags, (protected, facility_protected, drop_protected))
        # A balloon just above the square can identify a helper for camera
        # repositioning. Both points must be in the SQ before a body tap.
        targets = []
        reframe = []
        edge_bubbles = []
        t_bub0 = time.perf_counter()
        bubbles = self._find_bubbles(img, edge_bubbles)
        if DIM_LIGHT_BUBBLES:
            bubbles += self._dim_light_bubbles(img, bubbles, edge_bubbles)
        t_bub1 = time.perf_counter()
        for kind, center, _, _ in edge_bubbles:
            # Part of the balloon is off screen: never a tap. A bounded camera
            # reframe (_reframe_bubble) may bring the whole balloon into view.
            if not balloon_block[center[1], center[0]]:
                reframe.append((kind, native(*center), None))
        for kind, center, tip, width in bubbles:
            if balloon_block[center[1], center[0]]:
                continue
            owners = balloon_owners(helpers, center, tip, width)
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
            left, top, right, bottom = owner.box
            if kind == "help" and owner.label == "helper":
                left, top, right, bottom = self._sweep_owner_box(
                    owner, floor, facility_protected, center, tip, width)
            targets.append(Target(kind, owner.label, native(px, py), native(*center),
                                  owner_box=(*native(left, top), *native(right, bottom))))
        protected, drop_protected, _ = self._nap_sign_guard(img, scene, targets, protected, drop_protected)
        t_body1 = time.perf_counter()
        solid = protected.copy()
        drop_solid = drop_protected.copy()
        for obj in helpers:
            rectangle(solid, obj.box, 255)
            rectangle(drop_solid, obj.box, 255)
        # v17d (user rule 2026-11-30 13:37): a template-confirmed drop may be
        # tapped wherever it lies, except on a facility, Snorlax or its mat
        # (and the HUD); helper boxes and scenery no longer hide drops. Sweeps
        # keep drop_solid (helper bodies included).
        drop_cache = {}
        drops = self._drops(img, floor, drop_protected if DROP_ANYWHERE_SAFE else drop_solid,
                            relaxed=scene in ADAPTIVE_FLOOR_SCENES,
                            floor_outlines=scene in ADAPTIVE_FLOOR_SCENES,
                            out_cache=drop_cache, scene_key=scene)
        observed, blocked_sightings = [], []
        for obj in drops:
            rectangle(solid, obj.box, 255)
            points = self._opaque_berry_point(image_bgr,obj) if obj.label=='yacheberry' else (native(*obj.point),None)
            if points is None or not clear_drop_point(drop_protected, points[0]):
                if points is not None:
                    blocked_sightings.append(Target(obj.role,obj.label,points[0]))
                continue
            alternate = points[1] if clear_drop_point(drop_protected, points[1]) else None
            item = Target(obj.role, obj.label, points[0], alternate=alternate)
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
        # A newly segmented helper need not occur in the template list.
        # Only narrow the current drag corridor, never the harvest masks.
        for cue in targets:
            if cue.bubble is not None and cue.owner_box is not None:
                x, y = reduced(cue.owner_box[:2])
                r, b = reduced(cue.owner_box[2:])
                rectangle(ground, (x-6, y-6, r+6, b+6), 0)
        ground[:TOP+2,:] = ground[BOTTOM-2:,:] = 0
        ground[:,:LEFT+2] = ground[:,RIGHT-2:] = 0
        # FullScreen: drag corridors stay inside the action rectangle.
        from sleep_station_route import ground_buffer
        station_ground=ground_buffer(ground)
        al, at, ar, ab = ACTION_WORK
        ground[:at+2,:] = ground[ab-2:,:] = 0
        ground[:,:al+2] = ground[:,ar-2:] = 0
        # Background edges near visible terrain give feature points. Disallow
        # recognised movable subjects, HUD and protected facilities below.
        landmarks = cv2.dilate(floor, np.ones((61, 61), np.uint8))
        # The cliffs, flowers and trees above the floor move with the camera.
        # Landscape: the top strip of the world (native y < 300) beside the HUD
        # stays available when Snorlax covers much of the ground. The fixed
        # HUD panels are excluded completely.
        landmarks[TOP:geo.work_box((0, 0, 1, 300))[3]] = 255
        landmarks[:TOP] = landmarks[BOTTOM:] = 0
        landmarks[hud_mask() > 0] = 0
        for l,t,r,b in TOUCH_HUD_WORK[:2]:
            patch = img[t:b, l:r]
            orange = cv2.inRange(patch, (0,110,210), (140,255,255))
            if cv2.countNonZero(orange) > .08 * orange.size:
                landmarks[t:b,l:r] = 0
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
        unresolved_pts = tuple((kind, native(*centre)) for kind, centre, _, _ in bubbles
                               if TOP <= centre[1] < BOTTOM and native(*centre) not in assigned)
        unresolved = tuple(kind for kind, _ in unresolved_pts)
        feet = self._feet_checks(helpers, drops, floor, protected)
        view = View(True,tuple(targets),home,img,ground,landmarks,
                    tuple((o.label,native(*o.point)) for o in helpers), unresolved, feet, tuple(reframe),
                    tuple(observed),visible_floor)
        view.station_ground=station_ground
        view.unresolved_bubble_points = unresolved_pts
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
        for mask_arr in (img, floor, ground, landmarks, visible_floor, protected, facility_protected, drop_protected, balloon_block):
            mask_arr.setflags(write=False)
        floor_model = getattr(self, '_last_floor_model', None) if scene in ADAPTIVE_FLOOR_SCENES else None
        view._preflight_static = (scene, island, floor, protected, facility_protected,
                                  drop_protected, balloon_block, ground, landmarks, floor_model)
        view.blocked_sightings = tuple(blocked_sightings)
        # Transient, full inspection only. No historical or reused view.
        if scene=="greengrass_isle" and any(o.label=="pureoil" for o in drops):
            view._oil_inspection=(id(view.image),tuple(drops))
        view._drop_group_cache = drop_cache
        view.stage_timing = {
            "bubble_s": round(t_bub1 - t_bub0, 4),
            "body_s": round(t_body1 - t_bub1, 4),
        }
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
    def _sweep_owner_box(owner, floor, protected, center, tip, width):
        """Measure below the 5.2-width tap ROI without changing the tap owner.

        On the far landscape camera Tyrantrum and Torterra extend to 7–8
        balloon widths below the tip. Horizontally bounded silhouette strips
        join separated feet across narrow floor-coloured bands. Reject isolated
        pixels/scenery and never count the HUD or a protected facility.
        """
        left, top, right, bottom = map(int, owner.box)
        cx = center[0]
        x0, x1 = max(0, cx-2*width), min(WORK[0], cx+2*width+1)
        y0, y1 = max(0, tip+3), min(BOTTOM, tip+9*width)
        if x1 <= x0 or y1 <= y0:
            return owner.box
        fg = (floor[y0:y1,x0:x1] == 0) & (protected[y0:y1,x0:x1] == 0)
        # Remove thin seams connecting the model to a nearby rock. Sparse
        # floor-coloured bodies instead rely on their thin visible outlines.
        if right-left >= width*2:
            fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
        _, cc, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
        # Count limbs which start inside / just below the owner and have
        # substantial support. Reject isolated grass/rocks below its feet.
        pieces = [(i, y0+int(y+h)) for i, (x,y,w,h,area) in enumerate(stats[1:],1)
                  if area >= .34*width**2 and w >= width*.35 and y0+y <= bottom+width*.45
                  and y0+y+h >= top and y0+y+h > bottom]
        if not pieces and right-left < width*1.5:
            # A narrow head fragment can be separated from the torso by
            # floor-coloured pixels (e.g. Heracross in the night cave).
            pieces = [(i, y0+int(y+h)) for i, (x,y,w,h,area) in enumerate(stats[1:],1)
                      if area >= .60*width**2 and w >= width and y0+y <= bottom+width*1.5
                      and x0+x <= cx <= x0+x+w and y0+y+h > bottom]
        if not pieces:
            return owner.box
        end = max(y for _,y in pieces)
        if right-left < width*1.5:
            for i,(x,y,w,h,area) in enumerate(stats[1:],1):
                if area >= .6*width**2 and w >= width and y0+y <= end and x0+x <= cx <= x0+x+w:
                    pieces.append((i, y0+int(y+h)))
            end = max(y for _,y in pieces)
        silhouette = np.isin(cc, [i for i,_ in pieces])
        # A clipping mask or nearby rock can join an exposed leg
        # to a narrow strip of background all the way to the search limit.
        # Trim the unsupported tail at the first sustained loss of width.
        if end >= y1-width*.4:
            support = silhouette.sum(axis=1)
            band = max(4, round(width*.3))
            for y in range(max(band,bottom-y0+band),len(support)-band):
                prev = np.median(support[y-band:y])
                if prev >= width and np.max(support[y:y+band]) <= .68*prev:
                    end = min(end, y0+y+round(.35*width))
                    break
        foot = silhouette[max(0,end-y0-round(width*.6)):end-y0]
        xs = np.flatnonzero(foot.sum(axis=0) >= 2)+x0
        if len(xs) < max(5, width*.25):
            return owner.box
        return min(left,int(xs[0])), top, max(right,int(xs[-1])+1), end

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
        if scene=="greengrass_isle":
            # ISS-118: a warm pale body above a separate green floor shadow.
            # Keep generic identity. Never infer a species from colour.
            pink=cv2.inRange(hsv,(0,6,165),(10,95,255)) | cv2.inRange(hsv,(145,6,165),(179,95,255))
            pink &= fg
            shadow=cv2.inRange(hsv,(48,115,70),(76,220,195))
            count,labels,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(pink,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
            bodies=[]
            for i,(x,y,w,h,n) in enumerate(stats[1:],1):
                if not (.4*width**2<n<10*width**2 and y<width*1.6 and abs(x0+x+w/2-cx)<width):
                    continue
                d=cv2.distanceTransform(np.pad((labels==i).astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
                d[pink==0]=0
                py,px=np.unravel_index(d.argmax(),d.shape)
                if d[py,px]<max(6,width*.18) or abs(x0+px-cx)>width*.8:
                    continue
                below=shadow[y+h:,max(0,px-width):px+width]
                if np.count_nonzero(below)>.32*width**2:
                    bodies.append(Object("helper",(int(x0+px),int(y0+py)),tuple(map(int,(x0+x,y0+y,x0+x+w,y0+y+h))),.8,"helper"))
            if bodies:
                return bodies[0] if len(bodies)==1 else None
            # Never select a detached, nearly uniform green oval as a body.
            count,labels,stats,_=cv2.connectedComponentsWithStats(fg)
            for i,(x,y,w,h,n) in enumerate(stats[1:],1):
                if y>width*1.6 and w>=h and n>=180 and np.count_nonzero(shadow[labels==i])>.92*n:
                    fg[labels==i]=0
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
        # Large owners may fill the old 5.2-width window, with an unrelated
        # small fragment scoring first. Search for a deep connected upper
        # body near the tail axis even when the exact .9w pixel is empty.
        if scene in ADAPTIVE_FLOOR_SCENES:
            large = []
            for idx in range(1, nc):
                bx, by, bw, bh, area = map(int, ns[idx])
                if (area <= 14000 or bw < width*2 or bh < width*2 or by > 2.6*width
                        or not x0+bx-width*.3 <= cx <= x0+bx+bw+width*.3):
                    continue
                mask = (nl == idx).astype(np.uint8)
                dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                yy, xx = np.nonzero(dist >= max(7, .22*width))
                dx, dy = abs(xx + x0 - cx), yy + y0 - tip
                ok = (dx <= .95*width) & (dy >= .65*width) & (dy <= 3.5*width)
                if not ok.any():
                    continue
                cost = dx + abs(dy - 1.55*width)*.6 - .45*np.minimum(dist[yy,xx], width)
                k = np.argmin(np.where(ok, cost, np.inf))
                point = int(x0+xx[k]), int(y0+yy[k])
                large.append(Object('helper', point, (x0+bx,y0+by,x0+bx+bw,y0+by+bh), .8, 'helper'))
            if len(large) == 1:
                return large[0]
            if large:
                return None
        if best is None:
            # FullScreen (2026-12-03 live, 怪顎龍): a large helper's body fills
            # the whole search window under its balloon (one 172x168 component,
            # 19,749 work px, over the 14,000 cap), so no owner was found and
            # the unresolved balloon blocked every drop below it. When the
            # pixel just under the balloon tail belongs to such a window-
            # filling non-floor body, tap there (the head under the tail).
            hx, hy = cx - x0, min(y1 - y0 - 1, round(width * .9) + (tip - y0))
            if 0 <= hy < nl.shape[0] and 0 <= hx < nl.shape[1] and nl[hy, hx]:
                idx = nl[hy, hx]
                bx, by, bw, bh, area = ns[idx]
                touches = sum((bx == 0, by == 0, bx + bw >= nl.shape[1], by + bh >= nl.shape[0]))
                if area > 14000 or (area >= 3000 and touches >= 2):
                    mask = (nl == idx).astype(np.uint8)
                    depth = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    if depth[hy, hx] >= 4:
                        box = (int(x0 + bx), int(y0 + by), int(x0 + bx + bw), int(y0 + by + bh))
                        return Object('helper', (int(x0 + hx), int(y0 + hy)), box, 0.70, 'helper')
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

    def _home_roles(self, image, objects, *, skip_helper=False):
        """Which of Snorlax / a helper is identified. These matches cannot produce taps."""
        seen = {obj.role for obj in objects}
        found = {}
        search = None
        for role in ('snorlax', 'helper'):
            found[role] = role in seen
            if found[role] or (role == 'helper' and skip_helper):
                continue
            # The camp HUD is independently required by inspect(). Identify visible
            # parts even when the meal animation changes posture or a body is clipped.
            if search is None:
                search = cv2.resize(image[max(0, TOP - 17):min(image.shape[0], BOTTOM + 20)], None,
                                    fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            # FullScreen: the landscape search area is ~5x the portrait one;
            # the identical score maps are computed concurrently (same result,
            # same order of evaluation below).
            patches = [p for p in self.home_templates[role]
                       if p.shape[0] < search.shape[0] and p.shape[1] < search.shape[1]]
            maps = list(self._pool.map(lambda p: cv2.matchTemplate(search, p, cv2.TM_CCOEFF_NORMED), patches))
            for patch, scores in zip(patches, maps):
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
        bubble_proves_helper = scene in FLOOR_SCENES and (
            any(t.bubble is not None for t in targets)
            or any(owner is not None for _, _, owner in reframe)
        )
        found = self._home_roles(image, objects, skip_helper=bubble_proves_helper)
        snorlax, helper = found['snorlax'], found['helper'] or bubble_proves_helper
        if snorlax and not helper and scene in FLOOR_SCENES:
            helper = bool(self._lapis_mew_bodies(image, floor, objects))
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
            elif dy>0: retained[BOTTOM+5-300:]=0
            else: retained[:TOP+11+300]=0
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
        cache = view.background_cache
        # v24h (運行流暢性 O3): 若 image 與 motion_mask 均為唯讀且物件身分未變，直接命中快取，
        # 避免每次背景核對重複計算 8.7 MB blake2b 雜湊。
        pair_ids = (id(view.image), id(view.motion_mask))
        if (cache.get('ids') == pair_ids and 'features' in cache
                and not view.image.flags.writeable and not view.motion_mask.flags.writeable):
            if 'gray' not in cache:
                cache['gray'] = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
            return cache
        signature = tuple(hashlib.blake2b(memoryview(np.ascontiguousarray(a)),digest_size=12).digest()
                          for a in (view.image,view.motion_mask))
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
            cache.update(signature=signature, ids=pair_ids, gray=gray, features=(points,desc))
        elif 'gray' not in cache:
            cache['gray'] = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
        return cache

    @staticmethod
    def _verify_grid_patches(gray0, gray1, coords, dx=0, dy=0):
        """v24h (運行流暢性 O3): 向量化批次驗證 25×25 格點紋理相關與亮度殘差。

        數學上與逐格呼叫 cv2.matchTemplate(TM_CCOEFF_NORMED) > 0.83 及
        _lighting_error(patch, other) < 17 完全等價，單次耗時由 ~234ms 降至 ~8ms。
        回傳 (locations, tested)。
        """
        if not coords:
            return [], 0
        patches_a = np.empty((len(coords), 625), dtype=np.float32)
        patches_b = np.empty((len(coords), 625), dtype=np.float32)
        for i, (x, y) in enumerate(coords):
            patches_a[i] = gray0[y - 12:y + 13, x - 12:x + 13].ravel()
            patches_b[i] = gray1[y + dy - 12:y + dy + 13, x + dx - 12:x + dx + 13].ravel()
        mean_a = patches_a.mean(axis=1, keepdims=True)
        ac = patches_a - mean_a
        denom_a = np.sum(ac * ac, axis=1)
        # std >= 8.0 <=> denom_a / 625 >= 64.0
        textured = denom_a >= (64.0 * 625.0)
        tested = int(np.count_nonzero(textured))
        if tested == 0:
            return [], 0
        idx = np.nonzero(textured)[0]
        A = patches_a[idx]
        B = patches_b[idx]
        ac_t = ac[idx]
        da_t = denom_a[idx]
        bc_t = B - B.mean(axis=1, keepdims=True)
        db_t = np.sum(bc_t * bc_t, axis=1)
        cross = np.sum(ac_t * bc_t, axis=1)
        denom = np.sqrt(np.maximum(1e-12, da_t * db_t))
        corr = cross / denom
        gain = cross / np.maximum(1.0, da_t)
        keep = (corr > 0.83) & (gain >= 0.30) & (gain <= 3.2)
        if not np.any(keep):
            return [], tested
        k_idx = np.nonzero(keep)[0]
        Ak = A[k_idx]
        Bk = B[k_idx]
        gk = gain[k_idx][:, None]
        scaled = gk * Ak
        offset = np.median(Bk - scaled, axis=1, keepdims=True)
        err = np.mean(np.abs(Bk - (scaled + offset)), axis=1)
        passed = idx[k_idx[err < 17.0]]
        return [coords[int(j)] for j in passed], tested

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

    def _pair_entry(self, caches):
        key = tuple(c['signature'] for c in caches)
        if not isinstance(self._pair_cache, OrderedDict):
            self._pair_cache = OrderedDict()
        entry = self._pair_cache.get(key)
        if entry is None:
            if len(self._pair_cache) >= 24:
                self._pair_cache.popitem(last=False)
            entry = {}
            self._pair_cache[key] = entry
        else:
            self._pair_cache.move_to_end(key)
        return entry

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
    def _historical_grid(first, mask):
        """Same ordered uint8 patches as the scalar grid. No live matches."""
        xs = np.arange(15, first.shape[1]-15, 23)
        ys = np.arange(19, first.shape[0]-19, 23)
        if not xs.size or not ys.size:
            return []
        iy, ix = np.nonzero(mask[np.ix_(ys,xs)])
        x, y = xs[ix], ys[iy]
        windows = np.lib.stride_tricks.sliding_window_view(first,(25,25))
        valid = []
        for i in range(0,len(x),128):
            a,b = x[i:i+128],y[i:i+128]
            patches = windows[b-12,a-12].reshape(-1,625)
            # Integer variance for a 25x25 uint8 patch. On the exact
            # threshold re-run the original scalar operation.
            sums = patches.sum(axis=1,dtype=np.int64)
            squares = np.einsum("ij,ij->i",patches,patches,dtype=np.int64)
            delta = 625*squares - sums*sums - (7*625)**2
            for j in np.flatnonzero(delta>=0):
                u,v = int(a[j]),int(b[j])
                if delta[j] or np.std(first[v-12:v+13,u-12:u+13])>=7:
                    valid.append((u,v))
        return valid

    @staticmethod
    def _landmark_shift(before, after, gs, direction, *, pool=None):
        # Large camera moves in nearly uniform sand may leave too few SIFT
        # descriptors. Register independent textured background patches along
        # the swipe axis and require broad spatial agreement.
        vertical = direction in ('up', 'down')
        first, last = (g.T if vertical else g for g in gs)
        m1, m2 = (v.motion_mask.T if vertical else v.motion_mask for v in (before, after))
        # v33: only the reference grid is reusable. Keep at most one set per
        # axis in each historical View. Never cache a match on the live frame.
        historical = getattr(before, '_historical_view', False)
        cache = before.background_cache if historical else None
        cacheable = (cache is not None and cache.get('gray') is gs[0]
                     and not before.motion_mask.flags.writeable)
        key = ('landmark_grid', vertical)
        saved = None
        if cacheable:
            stamp = tuple((a.shape, hashlib.blake2b(memoryview(np.ascontiguousarray(a)), digest_size=16).digest())
                          for a in (gs[0], before.motion_mask))
            saved = cache.get(key)
        if saved and saved[0] == stamp:
            points = saved[1]
        else:
            if cacheable and first.dtype==np.uint8 and first.ndim==2 and first.shape==m1.shape:
                points = Vision._historical_grid(first,m1)
            else:
                points = [(x, y) for y in range(19, first.shape[0] - 19, 23)
                          for x in range(15, first.shape[1] - 15, 23)
                          if m1[y, x] and np.std(first[y - 12:y + 13, x - 12:x + 13]) >= 7]
            if cacheable:
                cache[key] = (stamp, points)

        scan = getattr(after, "_drop_scan", None) if historical else None
        negative = None
        if scan is not None and cacheable:
            from sleep_history import ScanBands
            if isinstance(scan, ScanBands):
                negative = scan.for_axis(vertical, gs[1])

        def match_batch(batch):
            found = []
            band_y = -1
            for x, y in batch:
                sample = first[y - 12:y + 13, x - 12:x + 13]
                if negative is not None:
                    if y != band_y:
                        band_y = y
                        # The only possible correlation peaks have centres
                        # in this band. Do not crop competitors out of a search.
                        relevant = np.any(m2[y - 5:y + 6, 12:-12])
                        misses = negative.setdefault(y, set())
                    if not relevant:
                        continue
                    key_sample = sample.tobytes()
                    if key_sample in misses:
                        continue
                scores = cv2.matchTemplate(last[y - 17:y + 18], sample, cv2.TM_CCOEFF_NORMED)
                _, score, _, (rx, ry) = cv2.minMaxLoc(scores)
                if negative is not None and score < .85 and len(misses) < 128:
                    # Exact 625-byte pattern on the same numeric search band.
                    # Never memoise a position, a positive or a borderline score.
                    misses.add(key_sample)
                cx, cy = (rx + 12, y + ry - 5)
                if score < 0.88 or not m2[cy, cx]:
                    continue
                scores[:, max(0, rx - 6):rx + 7] = -1
                if scores.max() > score - 0.035:
                    continue
                observed = last[cy - 12:cy + 13, cx - 12:cx + 13]
                if Vision._lighting_error(sample,observed) > 16:
                    continue
                found.append((x, y, cx - x, cy - y))
            return found

        if historical and pool is not None and len(points) >= 16:
            # Reuse the recogniser's existing pool. Input order is preserved,
            # including the rows used for consensus and the median.
            size = (len(points) + 3) // 4
            batches = (points[i:i + size] for i in range(0, len(points), size))
            observations = [point for chunk in pool.map(match_batch, batches) for point in chunk]
        else:
            observations = match_batch(points)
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
            m0, m1 = before.motion_mask, after.motion_mask
            y_lo, y_hi = max(13, TOP + 5), min(BOTTOM - 11, WORK[1] - 13)
            ny_lo, ny_hi = max(13, TOP), min(BOTTOM, WORK[1] - 13)
            coords = []
            for y in range(y_lo, y_hi, 29):
                ny = y + dy
                if not (ny_lo <= ny < ny_hi):
                    continue
                row0, row1 = m0[y], m1[ny]
                for x in range(14, WORK[0] - 14, 29):
                    nx = x + dx
                    if 14 <= nx < WORK[0] - 14 and row0[x] and row1[nx]:
                        coords.append((x, y))
            locations, tested = self._verify_grid_patches(grays[0], grays[1], coords, dx=dx, dy=dy)
            if len(locations) >= max(5, .45 * tested) and np.min(np.ptp(locations, axis=0)) >= 66:
                return native(*map(float, shift))
        for direction in ('left', 'up'):
            shift = self._landmark_shift(before, after, grays, direction, pool=getattr(self, '_pool', None))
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
                # 以積分圖快速檢查每個 25×25 區塊內合法像素數 >= 575，再一次向量化驗證。
                elig_bin = (eligible != 0).astype(np.uint8)
                integ = cv2.integral(elig_bin)
                coords = []
                for y in range(max(13, TOP + 5), min(BOTTOM - 11, WORK[1] - 13), 29):
                    r0, r1 = y - 12, y + 13
                    for x in range(14, WORK[0] - 14, 29):
                        c0, c1 = x - 12, x + 13
                        cnt = int(integ[r1, c1] - integ[r0, c1] - integ[r1, c0] + integ[r0, c0])
                        if cnt >= 575:
                            coords.append((x, y))
                locations, tested = self._verify_grid_patches(gray[0], warped, coords)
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

    def green_still_after_tag_motion(self, before, early, late, direction):
        """Recheck an ambiguous downward departure, never a destination.

        Moving facility labels can dominate sparse upper-edge features.
        The caller only retains the *previous* edge for an uncounted retry.
        No input or count is authorized by this second measurement.
        """
        views = (before, early, late)
        if direction != "down" or any(
                not getattr(v, "camp", False) or getattr(v, "scene_key", None) != "greengrass_isle"
                or getattr(v, "image", None) is None or getattr(v, "motion_mask", None) is None
                or v.image.shape != (WORK[1], WORK[0], 3)
                or v.motion_mask.shape != (WORK[1], WORK[0]) for v in views):
            return False
        if any(np.array_equal(a.image, b.image) for a,b in ((before, early), (before, late), (early, late))):
            return False
        gray = [cv2.cvtColor(v.image, cv2.COLOR_BGR2GRAY) for v in views]
        for i in (1,2):
            pair = (gray[0], gray[i])
            if self.motion(before, views[i], direction) != "UNKNOWN":
                return False
            offset = self._sift_shift(before, views[i], pair)
            if offset is None or not (2.1 <= -offset[1] < 4 and abs(offset[0]) < 1.2):
                return False
            ground = self._landmark_shift(before, views[i], pair, direction)
            if ground is None or not np.array_equal(ground, (0, 0)):
                return False
        # Use independent masks and feature caches. Never change the ground
        # or protection masks on any image used for decisions or input.
        cleaned = []
        for view in views:
            mask = view.motion_mask.copy()
            for tag in self._facility_labels(cv2.cvtColor(view.image, cv2.COLOR_BGR2HSV)):
                if tag.label == "landscape_facility_tag":
                    x,y,r,b = tag.box
                    cv2.rectangle(mask,(x-4,y-8),(r+4,y+(b-y)//4+8),0,-1)
            if np.array_equal(mask, view.motion_mask):
                return False
            cleaned.append(replace(view, motion_mask=mask))
        for i,j in ((0,1),(0,2),(1,2)):
            if self.motion(cleaned[i], cleaned[j], direction) != "NO_MOVEMENT_CONFIRMED":
                return False
            shift = self._landmark_shift(cleaned[i], cleaned[j], (gray[i],gray[j]), direction)
            if shift is None or not np.array_equal(shift,(0,0)):
                return False
        return True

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
