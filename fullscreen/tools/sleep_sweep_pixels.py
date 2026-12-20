"""Additional veto for the integer device pixel of a horizontal sweep.

The original virtual-point checks remain mandatory. No point is moved.
The same predicate is used for planning and the final command gate.
"""
from __future__ import annotations

import sleep_geometry as geo


def valid(size):
    return isinstance(size, tuple) and len(size) == 2 and geo.landscape_size(size)


def projected(reference, size, *, mask=None, zone=None):
    """Return the exact authorized device point, or None on any conflict."""
    if (not valid(size) or not isinstance(reference, (tuple, list)) or len(reference) != 2
            or any(type(x) is not int or not 0 <= x < end
                   for x, end in zip(reference, geo.NATIVE_SCREEN))):
        return None
    pixel = geo.device_point(reference, size)
    # Retain fractions until comparison. Rounding a second time would hide
    # some edge cases at 2304x1440 and on non-integer display ratios.
    mapped = tuple(value * grid / axis for value, grid, axis in
                   zip(pixel, geo.NATIVE_SCREEN, size))
    for x, y in (reference, mapped):
        if not geo.in_safe_zone_native((x, y)) or geo.in_hud_native((x, y), margin=12):
            return None
        if zone and not (zone["x0"] <= x <= zone["x1"] and zone["y0"] <= y <= zone["y1"]):
            return None
    if mask is not None:
        if mask.shape != geo.WORK[::-1]:
            return None
        wx, wy = (round(p * g / axis) for p, g, axis in zip(pixel, geo.WORK, size))
        if not (3 <= wx < geo.WORK[0] - 3 and 3 <= wy < geo.WORK[1] - 3):
            return None
        if mask[wy-3:wy+4, wx-3:wx+4].any():
            return None
    return pixel


def retain(points, size, mask, audit=None):
    """Filter already verified virtual candidates without repairing a bad point."""
    accepted = []
    used = set()
    for point in points:
        native = geo.to_native(point)
        pixel = projected(native, size, mask=mask)
        if pixel is None or pixel in used:
            if audit is not None:
                audit.setdefault("pixel_veto", []).append({
                    "reference": list(native), "viewport": list(size),
                    "reason": "duplicate" if pixel in used else "device_margin_or_mask"})
            continue
        accepted.append(point)
        used.add(pixel)
    return accepted
