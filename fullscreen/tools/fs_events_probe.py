"""FullScreen diagnostics (read-only): run the page/event readers on landscape
native screenshots. Never sends input.

    python tools\\fs_events_probe.py <png> [phase ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sleep_geometry as geo  # noqa: E402
import sleep_events  # noqa: E402
from sleep_events import EventReader, to_page  # noqa: E402
from sleep_vision import read_image  # noqa: E402


def main():
    path = sys.argv[1]
    phases = sys.argv[2:] or ["START", "MENU", "RESULT", "RETURN", "RETURN_MENU"]
    native = cv2.imread(path)
    virtual = read_image(path)
    sleep_events.NATIVE_LOOKUP = lambda f: native if f is virtual else None
    reader = EventReader()
    page = to_page(virtual)
    out = Path(path).with_name(Path(path).stem + "_page.png")
    print(f"page {page.shape} -> {out.name}")
    cv2.imwrite(str(out), page)
    for name, call in (("interruption", lambda: reader.interruption(virtual)),
                       ("generic_notice", lambda: reader.generic_notice(virtual)),
                       ("manual_exit", lambda: reader.manual_exit(virtual)),
                       ("reentry", lambda: reader.reentry(virtual)),
                       ("popup PATROL", lambda: reader.popup(virtual, "PATROL")),
                       ("pokemon OPEN", lambda: reader.pokemon_reload(virtual, "OPEN", camp_ready=True))):
        try:
            print(f"{name:16s} {call()}")
        except Exception as exc:  # diagnostics only
            print(f"{name:16s} ERROR {type(exc).__name__}: {exc}")
    for phase in phases:
        for ready in (True, False):
            try:
                print(f"social {phase:12s} camp_ready={ready!s:5s} {reader.social(virtual, phase, camp_ready=ready)}")
            except Exception as exc:
                print(f"social {phase} ERROR {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
