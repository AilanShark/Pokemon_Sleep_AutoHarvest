"""Opt-in real menu round-trip. Never sets a zoom flag or calls set_far itself."""

import cv2
import numpy as np
from sleep_loop import clear_path, FrameChanged
from sleep_sale import SaleReader



import patrol_guard as guard


def exercise(engine, pokemon=False):
    from sleep_cmd import fixed_landmarks
    io, vision = engine.io, engine.vision
    reader = SaleReader()

    def capture(label):
        frame, view = engine._capture()
        io.record(f"回營專測 {label} {io.evidence(frame, 'return-'+label)}")
        return frame, view

    def screen(frame, view):
        return reader.screen(io.native_for(frame), camp_ready=view.camp)

    def note(message):
        io.record("回營專測 " + message)
        print("回營專測 " + message, flush=True)

    if not io.adapter.landscape or not io.adapter.android_display:
        return False
    first = engine._capture()[1]
    far_frame, far = capture("far")
    if not (first.camp and far.camp and engine._collect_stationary(first, far)):
        return False
    engine.recent_view = engine.observation_baseline = None
    engine.own_transition_pending = True
    if pokemon:
        with engine._update() as (_, cp, __, ___):
            cp["pokemon_reload"] = {"phase":"OPEN", "at":guard.now(), "reason":"回營專測"}
        for _ in range(8):
            note(engine.step())
            if not engine._state()[1].get("pokemon_reload"):
                break
            io.wait(1.3)
        if not engine._state()[1].get("zoom_required"):
            return False
    else:
        route = (("CAMP","menu"), ("MENU","close"))
        for page, key in route:
            prior = None
            for _ in range(5):
                frame, view = engine._capture()
                found = screen(frame,view)
                point = found.buttons.get(key) if found.kind == page else None
                if point and point == prior:
                    note(f"{page} {key} {point} {io.evidence(frame, 'return-'+key)}")
                    io.tap_native(frame,*point)
                    io.wait(1.3)
                    break
                prior = point
                io.wait(.35)
            else:
                return False
    engine.recent_view = None
    for attempt in range(6):
        returned_frame, returned = capture("returned"+str(attempt))
        if returned.camp:
            break
        io.wait(.6)
    if not returned.camp:
        return False
    engine.zoom_pending = True
    result = engine.step()
    note(result)
    return "預設鏡頭已核對" in result and not engine._state()[1].get("zoom_required")
