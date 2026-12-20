"""Permit only the photographed 168-energy report on the way back from research.

No sale, item, schedule or entry actions live here. All rectangles address the
normalized landscape reference. A new layout or changed wording fails closed.
"""
import hashlib

import cv2
import numpy as np

import patrol_guard as guard
import sleep_geometry as geo
import sleep_social as social

RESULT = "SOCIAL_GROWTH_168"
PANEL = "af04e443896dc03c2df1cfb747e1ebb0cbd9de3de2c20a9f95822e348295623e"
PHASES = ("CAMP", "EXIT_PREVIOUS")


def button(image):
    """All report pixels, three calibrated patches and one green button."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.shape != (*geo.NATIVE_SCREEN[::-1], 3)):
        return None
    panel = image[193:2150, 1325:2515]
    if hashlib.sha256(panel.tobytes()).hexdigest() != PANEL:
        return None
    from sleep_sale_landscape import LandscapeSale
    anchors = LandscapeSale(None, image)
    if not all(anchors.matches(k) for k in ("growth_title", "growth_text", "growth_ok")):
        return None
    hsv = cv2.cvtColor(image[1550:2200, 1300:2540], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (56, 95, 110), (90, 255, 255))
    blocks = [r for r in cv2.connectedComponentsWithStats(green)[2][1:].tolist()
              if r[4] > 1800]
    if len(blocks) != 1:
        return None
    x, y, w, h, area = blocks[0]
    center = (1300 + x + w // 2, 1550 + y + h // 2)
    if (center != (1920, 2030) or not (590 <= w <= 598 and 148 <= h <= 152)
            or area < w * h * .90):
        return None
    return center


def visit(run, cp, account, token):
    """Immutable visit identity, including a restart with an outstanding receipt."""
    schedule = account.get("social_schedule") or {}
    receipt = run.get("social_result") or {}
    phase = cp.get("social_phase")
    slot = run.get("social_slot")
    opened = cp.get("social_opened_at")
    recorded = account.get("last_social_opened_at")
    if not opened and phase == "EXIT_PREVIOUS":
        opened = recorded
    if (phase not in PHASES or not token or cp.get("social_process") != token
            or cp.get("social_cleanup") or run.get("social_due") is not True
            or not slot or not opened or opened != recorded
            or schedule.get("pending_slot") or schedule.get("last_attempt_slot") != slot
            or schedule.get("result") != "RETURN_PENDING"
            or receipt.get("result") != "REWARD_CONFIRMED"
            or not receipt.get("evidence") or receipt != schedule.get("receipt")):
        return None
    try:
        last = schedule.get("last_success_slot")
        if (last and social.taipei(last) >= social.taipei(slot)
                or social.slot(schedule["last_attempt_at"]) != slot
                or not social.taipei(schedule["last_attempt_at"]) <= social.taipei(opened)
                <= social.taipei(receipt["at"]) <= social.taipei(guard.now())):
            return None
        picture = guard.run_image(receipt["evidence"])
        if not picture or len(picture.stem) != 64:
            return None
        with picture.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != picture.stem:
                return None
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return None
    return dict(slot=slot, opened=opened, receipt=receipt["at"], evidence=picture.stem,
                panel=PANEL, worker=token)
