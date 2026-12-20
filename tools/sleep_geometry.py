"""FullScreen (16:10 landscape) screen geometry, shared by every module.

Pokémon Sleep runs on its own MuMu logical display at 3840x2400 (ROTATION_90).
Unity draws the world with a fixed vertical field of view, so at the farthest
camera a world object is 0.823x its size on the portrait POCO F6 virtual
screen the recognisers were calibrated on (SIFT on Taupe Hollow frames,
2026-12-03: 0.8225-0.8237 over 10 frame pairs, up to 338 inliers).

The landscape native frame is therefore enlarged uniformly to a *virtual*
recognition canvas of 4666x2916 (x1.2151): helpers, balloons, berries,
ingredients and facilities have exactly their calibrated pixel size, and every
world threshold / template keeps its meaning. UI pages are not scaled this
way; they are re-sampled from landscape screenshots (see sleep_events).

Coordinate spaces (never mixed):
  native  - Android logical display of the game, 3840x2400 (= ADB screencap)
  virtual - recognition canvas, 4666x2916 (native x VIRTUAL_SCALE)
  work    - 0.4 x virtual, 1866x1166 (most masks and morphology)
  touch   - raw touchscreen axes of the display's input device (portrait
            2400x3840 panel rotated by 90 degrees: raw = (2400 - y, x))
The program never uses MuMu window or Windows screen coordinates.
"""
from __future__ import annotations

NATIVE_SCREEN = (3840, 2400)          # landscape game display (w, h)
VIRTUAL = (4666, 2916)                # recognition canvas (w, h)
VIRTUAL_SCALE = (VIRTUAL[0] / NATIVE_SCREEN[0], VIRTUAL[1] / NATIVE_SCREEN[1])
WORK = (round(VIRTUAL[0] * .4), round(VIRTUAL[1] * .4))   # (1866, 1166)
WORLD_SCALE_MEASURED = 0.823          # landscape native / portrait virtual object size

# Base (unrotated) size of the game display and the required rotation.
BASE_SIZE = "2400x3840"  # historical calibration

def landscape_size(size):
    w,h=size
    return type(w) is int and type(h) is int and w>0 and h>0 and w*5==h*8


def device_point(point,size):
    if not landscape_size(size) or any(not 0<=p<n for p,n in zip(point,NATIVE_SCREEN)):
        raise ValueError("Invalid landscape coordinate")
    return tuple(min(m-1,round(p*m/n)) for p,m,n in zip(point,size,NATIVE_SCREEN))


def reference_frame(image):
    import cv2
    size=image.shape[1],image.shape[0]
    if not landscape_size(size):
        raise ValueError("Expected 16:10 landscape")
    return image if size==NATIVE_SCREEN else cv2.resize(image,NATIVE_SCREEN,
        interpolation=cv2.INTER_LINEAR if size[0]<NATIVE_SCREEN[0] else cv2.INTER_AREA)

ROTATION = 1                          # ROTATION_90, `wm user-rotation lock 1`

# Fixed landscape HUD panels in native pixels (2026-12-03 camp screenshot,
# white/green panel components, padded by 10-20 px). Never tapped, never a
# drag start/end, never a sweep point, never a drop or balloon.
HUD_NATIVE = (
    (1296, 1652, 1885, 1824), # 活動橫幅，包含兩側邊緣
    (2340, 298, 2565, 493),   # 右上活動提示
    (1290, 20, 2535, 280),    # Snorlax name / total strength / energy bar
    (1305, 318, 1875, 468),   # research rank capsule + camera button
    (1290, 1862, 1890, 2080), # 任務 / 睡眠票證 / 商店
    (2000, 1878, 2560, 2052), # 下一個目標 (camera target)
    (0, 2130, 3840, 2400),    # bottom bar 寶可夢 / 選單 / 睡覺
)
# Top of the bottom bar (native); everything below is HUD.
BOTTOM_BAR_TOP = 2130
# General operations (patrol drags, post-help sweeps): inside the info bars.
# Points must also avoid HUD_NATIVE. Native x0, y0, x1, y1 (inclusive).
SAFE_ZONE_NATIVE = {"x0": 8, "y0": 290, "x1": 3832, "y1": 2122}
# Rectangle used for drag corridors (inside SAFE_ZONE, clear of the middle HUD
# columns at the top and bottom so a straight corridor never crosses a panel).
ACTION_NATIVE = (8, 478, 3832, 1852)

# Bottom bar buttons (native centres), sampled 2026-12-03.
BUTTON_POKEMON = (1380, 2290)
BUTTON_MENU = (1920, 2290)
BUTTON_SLEEP = (2460, 2290)
MENU_CLOSE_X = (1910, 2310)           # 主選單 bottom 「X」 bar

# Centre column of full-screen pages (main menu, research, bag, dialogs): the
# game lays them out like the portrait screen, at 1.11x the POCO scale.
# Cropping this column and scaling it to 1220 px wide gives a POCO-scale page.
PAGE_COLUMN_NATIVE = (1243, 2597)     # native x range (1354 px)
PAGE_WIDTH = 1220


def to_virtual(point):
    """native -> virtual."""
    return round(point[0] * VIRTUAL_SCALE[0]), round(point[1] * VIRTUAL_SCALE[1])


def to_native(point):
    """virtual -> native (clamped to the display)."""
    x = round(point[0] / VIRTUAL_SCALE[0])
    y = round(point[1] / VIRTUAL_SCALE[1])
    return min(NATIVE_SCREEN[0] - 1, max(0, x)), min(NATIVE_SCREEN[1] - 1, max(0, y))


def virtual_box(box):
    l, t, r, b = box
    return (*to_virtual((l, t)), *to_virtual((r, b)))


def work_box(box):
    """native box -> work box."""
    l, t, r, b = box
    sx, sy = WORK[0] / NATIVE_SCREEN[0], WORK[1] / NATIVE_SCREEN[1]
    return (int(l * sx), int(t * sy), int(round(r * sx)), int(round(b * sy)))


def in_hud_native(point, margin=0):
    x, y = point
    return any(l - margin <= x <= r + margin and t - margin <= y <= b + margin for l, t, r, b in HUD_NATIVE)


def in_safe_zone_native(point):
    x, y = point
    z = SAFE_ZONE_NATIVE
    return z["x0"] <= x <= z["x1"] and z["y0"] <= y <= z["y1"]


def raw_touch(point, rotation=ROTATION, raw_size=(2400, 3840)):
    """Native logical point -> raw touchscreen axes for sendevent.

    Verified live 2026-12-03 (display 2, /dev/input/event8, raw X 0-2400,
    raw Y 0-3840, viewport orientation 1): a raw drag built with
    raw = (2400 - y, x) moved the camera exactly like `input swipe`."""
    x, y = int(point[0]), int(point[1])
    if rotation == 1:
        return raw_size[0] - y, x
    # Other rotations were never verified on this emulator: refuse rather than
    # guess (a mirrored gesture could land on a facility or Snorlax).
    raise ValueError(f"touch mapping for display rotation {rotation} is not verified")
