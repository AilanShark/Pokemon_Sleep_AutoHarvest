"""Device display adapter (v13, 2026-11-26): POCO F6 phone or MuMu emulator.

All recognition, protected regions, red frame (ACTION_RECT), sweep offsets
and HUD anchors are calibrated on the POCO F6 portrait screen (1220×2712).
The MuMu instance ("5-PMSleep", 1440×3440 portrait, game on its own Android
display) is mapped onto that same *virtual* screen instead of recalibrating
everything:

* scale by width (1440 -> 1220). The HUD then has exactly the POCO size and
  horizontal positions (measured: anchor dx = 0, absdiff <= 5);
* the emulator has no status bar and no navigation-bar gap, and shows a
  taller world. Three bands are copied separately: top HUD (shift -143),
  world (centred crop, +73), bottom HUD (+291). Rows with no source (POCO
  status/navigation bar areas) stay black and never receive input.

Inputs are mapped back (virtual -> scaled -> native) and sent to the game's
own Android display (`input -d N`). Two-finger zoom uses root `sendevent` on
the touchscreen node whose input viewport is that display (monkey and
background Windows Ctrl+wheel were measured not to reach the game display).
The phone profile keeps the identity mapping and the original commands.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

import patrol_guard as guard

VIRTUAL = (1220, 2712)


class DisplayAdapter:
    def __init__(self, profile):
        self.profile = profile
        geo = profile.get("screen_geometry") or {"width": VIRTUAL[0], "height": VIRTUAL[1]}
        self.native = (int(geo["width"]), int(geo["height"]))
        vd = profile.get("virtual_display")
        self.virtual = bool(vd)
        self.scale = VIRTUAL[0] / self.native[0] if vd else 1.0
        self.scaled_h = round(self.native[1] * self.scale)
        # (virtual_start, virtual_end, source_start) in width-scaled pixels
        self.bands = [tuple(b) for b in vd["bands"]] if vd else []
        self.multi_display = bool(profile.get("multi_display"))
        self.android_display = None
        self.sf_display = None
        self.touch_device = None

    # ---- discovery (read-only ADB) ---------------------------------------
    def discover(self):
        """Find the Android display hosting Pokémon Sleep, its SurfaceFlinger id
        and the touchscreen node bound to it. Phone profile: nothing to do."""
        if not self.multi_display:
            return
        acts = guard.adb("shell", "dumpsys", "activity", "activities", timeout=15).replace("\r\n", "\n")
        displays = set()
        current = None
        for line in acts.splitlines():
            m = re.match(r"\s*Display #(\d+)", line)
            if m:
                current = int(m[1])
            elif current is not None and re.match(r"  \* Task\{.*A=\d+:" + re.escape(guard.PACKAGE) + r"\b", line):
                # Only a task listed directly under its display (two-space
                # indent); later "recent tasks" dumps repeat tasks deeper.
                displays.add(current)
        if not displays and self.profile.get("default_display") is not None:
            # v14: single-display instance (MuMu 4) with the game not running
            # (crash / force-stop / launcher in front). Bind to its only display so
            # the foreground check can report the launcher and recovery can relaunch.
            displays = {int(self.profile["default_display"])}
        if len(displays) != 1:
            raise guard.GuardError(f"DISPLAY_AMBIGUOUS：Pokémon Sleep 所在的模擬器顯示器無法唯一確認（{sorted(displays) or '未執行'}）")
        did = displays.pop()
        dump = guard.adb("shell", "dumpsys", "display", timeout=15).replace("\r\n", "\n")
        sf = None
        for block in re.split(r"mBaseDisplayInfo=", dump):
            if re.search(r"\bdisplayId " + str(did) + r",", block):
                m = re.search(r'uniqueId "local:(\d+)"', block)
                if m:
                    sf = m[1]
                    break
        if not sf:
            raise guard.GuardError(f"DISPLAY_UNAVAILABLE：找不到顯示器 {did} 的截圖編號")
        inp = guard.adb("shell", "dumpsys", "input", timeout=15).replace("\r\n", "\n")
        paths = {int(m[1]): m[2] for m in re.finditer(r"(?m)^\s+(\d+): [^\n]*\n(?:[^\n]*\n){0,3}?\s+Path: (/dev/input/event\d+)", inp)}
        touch = None
        for m in re.finditer(r"(?ms)^\s{2}Device \d+: [^\n]*Touchscreen\n\s+EventHub Devices: \[ (\d+) \](.*?)(?=^\s{2}Device \d+:|\Z)", inp):
            if re.search(r"Viewport INTERNAL: displayId=" + str(did) + r",", m[2]):
                touch = paths.get(int(m[1]))
                break
        if not touch:
            raise guard.GuardError(f"DISPLAY_UNAVAILABLE：找不到顯示器 {did} 的觸控裝置")
        self.android_display, self.sf_display, self.touch_device = did, sf, touch
        guard.DISPLAY_ID = did

    # ---- capture ------------------------------------------------------------
    def screencap_args(self):
        return ["-d", self.sf_display] if self.sf_display else []

    def to_virtual(self, native):
        if not self.virtual:
            return native
        scaled = cv2.resize(native, (VIRTUAL[0], self.scaled_h), interpolation=cv2.INTER_AREA)
        out = np.zeros((VIRTUAL[1], VIRTUAL[0], 3), np.uint8)
        for v0, v1, s0 in self.bands:
            s1 = min(self.scaled_h, s0 + (v1 - v0))
            if s1 > s0:
                out[v0:v0 + (s1 - s0)] = scaled[s0:s1]
        return out

    # ---- input --------------------------------------------------------------
    def band_of(self, y):
        for band in self.bands:
            v0, v1, s0 = band
            if v0 <= y < v1 and s0 + (y - v0) < self.scaled_h:
                return band
        return None

    def to_native(self, point):
        x, y = int(point[0]), int(point[1])
        if not self.virtual:
            return x, y
        band = self.band_of(y)
        if band is None or not 0 <= x < VIRTUAL[0]:
            raise guard.GuardError(f"COORDINATE_INVALID：虛擬座標 {point} 不在模擬器畫面範圍")
        v0, _, s0 = band
        nx = round(x / self.scale)
        ny = round((s0 + (y - v0)) / self.scale)
        return min(self.native[0] - 1, max(0, nx)), min(self.native[1] - 1, max(0, ny))

    def to_native_path(self, points):
        if self.virtual and len({self.band_of(p[1]) for p in points}) != 1:
            raise guard.GuardError("COORDINATE_INVALID：手勢跨越模擬器畫面的不同區段")
        return [self.to_native(p) for p in points]

    def input_args(self):
        return ["-d", str(self.android_display)] if self.android_display is not None else []

    def pinch_script(self, start, end, steps=14):
        """Root `sendevent` two-pointer gesture on the game display's touchscreen."""
        if not self.touch_device:
            return None
        (a0, b0), (a1, b1) = self.to_native_path([start[0], end[0]]), self.to_native_path([start[1], end[1]])
        dev = self.touch_device
        lines = []

        def ev(t, c, v):
            lines.append(f"sendevent {dev} {t} {c} {v}")
        for k in range(steps + 1):
            f = k / steps
            p = [round(a0[i] + (b0[i] - a0[i]) * f) for i in (0, 1)]
            q = [round(a1[i] + (b1[i] - a1[i]) * f) for i in (0, 1)]
            ev(3, 47, 0)
            if k == 0:
                ev(3, 57, 9101)
            ev(3, 53, p[0]); ev(3, 54, p[1])
            ev(3, 47, 1)
            if k == 0:
                ev(3, 57, 9102)
            ev(3, 53, q[0]); ev(3, 54, q[1])
            if k == 0:
                ev(1, 325, 1)
            ev(0, 0, 0)
            lines.append("sleep 0.016")
        lines.append(self.pinch_release())
        return "; ".join(lines)

    def pinch_frames(self, start, end, steps=14, native=False):
        """Binary input_event frames (struct timeval + type/code/value, 24 bytes
        each on this 64-bit guest) for one two-pointer gesture. Written with
        `dd` in event-sized blocks: the whole gesture takes ~0.9 s instead of
        ~3.9 s with one `sendevent` process per event, which the game turned
        into a sideways camera pan (2026-11-26 live measurement).
        v17: native=True takes native emulator pixels directly (the strip above
        Snorlax is hidden from the virtual screen)."""
        if not self.touch_device:
            return None
        import struct
        if native:
            for p in (*start, *end):
                if not (0 <= p[0] < self.native[0] and 0 <= p[1] < self.native[1]):
                    raise guard.GuardError(f"COORDINATE_INVALID：原生座標 {p} 不在模擬器畫面範圍")
            (a0, b0), (a1, b1) = (tuple(start[0]), tuple(end[0])), (tuple(start[1]), tuple(end[1]))
        else:
            (a0, b0), (a1, b1) = self.to_native_path([start[0], end[0]]), self.to_native_path([start[1], end[1]])

        def ev(t, c, v):
            return struct.pack("<qqHHi", 0, 0, t, c, v)
        frames = []
        for k in range(steps + 1):
            f = k / steps
            p = [round(a0[i] + (b0[i] - a0[i]) * f) for i in (0, 1)]
            q = [round(a1[i] + (b1[i] - a1[i]) * f) for i in (0, 1)]
            frames.append(ev(3, 47, 0) + (ev(3, 57, 9101) if k == 0 else b"") + ev(3, 53, p[0]) + ev(3, 54, p[1])
                          + ev(3, 47, 1) + (ev(3, 57, 9102) if k == 0 else b"") + ev(3, 53, q[0]) + ev(3, 54, q[1])
                          + (ev(1, 325, 1) if k == 0 else b"") + ev(0, 0, 0))
        frames.append(ev(3, 47, 0) + ev(3, 57, -1) + ev(3, 47, 1) + ev(3, 57, -1) + ev(1, 325, 0) + ev(0, 0, 0))
        return frames

    def pinch_command(self, remote, frames):
        offset, parts = 0, []
        for chunk in frames:
            parts.append(f"dd if={remote} of={self.touch_device} bs=24 skip={offset // 24} count={len(chunk) // 24} "
                         f"2>/dev/null; sleep 0.016")
            offset += len(chunk)
        return "; ".join(parts)

    def pinch_release(self):
        dev = self.touch_device
        return "; ".join(f"sendevent {dev} {t} {c} {v}" for t, c, v in
                         ((3, 47, 0), (3, 57, -1), (3, 47, 1), (3, 57, -1), (1, 325, 0), (0, 0, 0)))
