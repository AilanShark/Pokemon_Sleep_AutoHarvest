"""FullScreen ingredient bag badge after a ground tap, native coordinates only.

v23c (user STEER 2026-12-04 07:38, live 07:33:07): the badge pops in with a
scale animation (seen 1.0x and 1.1x), sits a few pixels higher or lower, and a
flying ingredient can cover part of the number. Its text is red only when the
bag is full (video), dark gray otherwise: "800/800" in gray means this very
tap filled the last free slots, "768/800" means there is still space.
"""
from functools import lru_cache
import cv2
import numpy as np
import patrol_guard as guard

DATA = guard.ROOT / "patrol_data/datasets/fullscreen_sale_20261203"

# Search window (native) and the scales of the pop-in animation.
AREA = (1000, 200, 1900, 560)
SCALES = (0.94, 1.0, 1.05, 1.10, 1.15, 1.20)
ICON_MIN = 0.85          # yellow bag block; no badge scored above 0.68 in 1344 frames
TEXT_RED = 0.04          # share of red text pixels in the number box
TEXT_DARK = 0.05
FULL_MASK = 0.84         # whole "800/800" shape: full 0.896-0.997, gray 7xx/800 at most 0.755
HALF_MASK = 0.85         # red only: "0/800" with the "80" behind a flying item


@lru_cache(maxsize=1)
def _reference():
    return cv2.imdecode(np.fromfile(str(DATA / "full.png"), np.uint8), cv2.IMREAD_COLOR)


@lru_cache(maxsize=1)
def _parts():
    ref = _reference()
    if ref is None or ref.shape != (235, 830, 3):
        return None
    icon = ref[67:161, 173:305]
    number = ref[85:150, 432:620]
    mask = ((number[:, :, 2] > 170) & (number[:, :, 1] < 110) & (number[:, :, 0] < 110)).astype(np.uint8) * 255
    return icon, mask


def _best(search, template):
    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
        return -1.0
    return float(cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))[1])


def _red_counter(ink, scale, mask):
    """Allow other X/Y values only when aligned RED glyphs surround a slash."""
    # The old colour-only fallback allowed a single solid ingredient. Look
    # for actual number components on both sides of the bag's slash instead.
    stats = cv2.connectedComponentsWithStats(ink, 8)[2][1:]
    digits = []
    for x, y, w, h, area in stats:
        if (8*scale <= w <= 24*scale and 27*scale <= h <= 36*scale
                and 90*scale**2 <= area <= 450*scale**2):
            digits.append((x+w/2, y+h/2))
    if len(digits) < 5:
        return False
    slash = cv2.resize(mask[:, 87:104], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, score, _, (x,y) = cv2.minMaxLoc(cv2.matchTemplate(ink, slash, cv2.TM_CCOEFF_NORMED))
    if score < HALF_MASK:
        return False
    center = x + slash.shape[1]/2
    positions = [xx for xx, yy in digits if abs(yy - y - 32*scale) < 6*scale]
    return (sum(xx < center - 10*scale for xx in positions) >= 2
            and sum(xx > center + 10*scale for xx in positions) >= 2
            and len(positions) >= 5)


def badge_reading(native):
    """Scores of the bag badge, or None when no badge is on screen."""
    if native is None or getattr(native, "shape", None) != (2400, 3840, 3):
        return None
    try:
        parts = _parts()
    except (OSError, cv2.error):
        return None
    if parts is None:
        return None
    icon, mask = parts
    left, top, right, bottom = AREA
    area = native[top:bottom, left:right]
    best = (-1.0, None, None)
    for scale in SCALES:
        template = cv2.resize(icon, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        result = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(result)
        if score > best[0]:
            best = (float(score), scale, loc)
    score, scale, loc = best
    if score < ICON_MIN:
        return None
    # The number box keeps its offset from the icon at every scale.
    x0 = left + loc[0] + round((432 - 173) * scale)
    y0 = top + loc[1] + round((85 - 67) * scale)
    w, h, pad = round(188 * scale), round(65 * scale), round(12 * scale)
    box = native[max(0, y0 - pad):y0 + h + pad, max(0, x0 - pad):x0 + w + pad].astype(np.int16)
    b, g, r = box[:, :, 0], box[:, :, 1], box[:, :, 2]
    red = (r > 170) & (g < 110) & (b < 110)
    dark = (box.max(2) < 120) & ((box.max(2) - box.min(2)) < 40)
    # A flying item and the digits can be different colours. Shape
    # evidence for red text must come entirely from red strokes.
    red_share = float(red.mean())
    dark_share = float(dark.mean())
    ink = red if red_share >= TEXT_RED else dark
    text = ink.astype(np.uint8) * 255
    shape = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    half = w // 2
    alternative = (red_share >= 0.055 and dark_share < 0.015 and _red_counter(text, scale, mask))
    return {"icon": score, "scale": scale, "red": red_share, "dark": dark_share,
            "red_counter": bool(alternative),
            "mask": _best(text, shape), "left": _best(text, shape[:, :half]), "right": _best(text, shape[:, half:])}


def badge_state(native):
    """"red" (full, the tap was refused), "gray" (gray 800/800: just filled),
    "space" (gray count below 800) or None (no readable badge)."""
    reading = badge_reading(native)
    if not reading:
        return None
    if reading["red"] >= TEXT_RED and (reading["mask"] >= FULL_MASK
                                       or max(reading["left"], reading["right"]) >= HALF_MASK
                                       or reading["red_counter"]):
        return "red"
    if reading["red"] < 0.01 and reading["dark"] >= TEXT_DARK:
        return "gray" if reading["mask"] >= FULL_MASK else "space"
    return None


def full_hud(native):
    """The red full badge (kept name for the existing callers)."""
    return badge_state(native) == "red"


def blocked(kind, was_full, saw_full, returned, stationary):
    return kind == "ingredient" and not was_full and saw_full and returned and stationary
