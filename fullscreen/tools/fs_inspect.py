"""FullScreen diagnostics (read-only): run the camp recogniser on landscape
native screenshots and print / draw what it sees. Never sends input.

    python tools\\fs_inspect.py <png> [<png> ...] [--draw out_dir]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sleep_geometry as geo  # noqa: E402
from sleep_vision import Vision, read_image, reduced  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def to_virtual(native):
    if native.shape[:2] == (geo.VIRTUAL[1], geo.VIRTUAL[0]):
        return native
    return cv2.resize(native, geo.VIRTUAL, interpolation=cv2.INTER_LINEAR)


def describe(vision, path, draw=None):
    native = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    virtual = to_virtual(native)
    t = time.perf_counter()
    view = vision.inspect(virtual)
    dt = time.perf_counter() - t
    print(f"== {Path(path).name}: camp={view.camp} scene={view.scene_key} status={view.scene_status} "
          f"hud={view.hud_verified} island={view.island_match} home={view.home} {dt:.2f}s")
    for t_ in view.targets:
        print(f"   target {t_.kind:10s} {t_.label:14s} virtual={t_.point} native={geo.to_native(t_.point)}"
              + (f" bubble={geo.to_native(t_.bubble)}" if t_.bubble else ""))
    for label, p in view.helpers:
        print(f"   helper {label:14s} native={geo.to_native(p)}")
    for kind, centre, owner in view.reframe_bubbles:
        print(f"   reframe {kind} native={geo.to_native(centre)} owner={owner and geo.to_native(owner)}")
    for o in view.observed_drops:
        print(f"   observed drop {o.label} native={geo.to_native(o.point)}")
    if view.unresolved_bubbles:
        print("   unresolved", view.unresolved_bubbles)
    if draw:
        out = native.copy()
        if view.ground_mask is not None:
            g = cv2.resize(view.ground_mask, geo.NATIVE_SCREEN, interpolation=cv2.INTER_NEAREST)
            out[g > 0] = (out[g > 0] * .6 + np.array((0, 120, 0)) * .4).astype(np.uint8)
        for box in geo.HUD_NATIVE:
            cv2.rectangle(out, box[:2], box[2:], (0, 0, 255), 4)
        for t_ in view.targets:
            cv2.circle(out, geo.to_native(t_.point), 22, (255, 0, 255), 6)
            cv2.putText(out, f"{t_.kind}:{t_.label}", geo.to_native(t_.point), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 0, 255), 4)
        for label, p in view.helpers:
            cv2.circle(out, geo.to_native(p), 14, (0, 255, 255), 5)
        Path(draw).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(draw) / (Path(path).stem + "_seen.jpg")), cv2.resize(out, (1920, 1200)))
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--draw")
    args = ap.parse_args()
    t = time.perf_counter()
    vision = Vision(ROOT)
    print(f"Vision loaded in {time.perf_counter() - t:.1f}s; anchors={len(vision.anchors)} lower={len(vision.lower_anchors)}")
    for p in args.images:
        describe(vision, p, args.draw)


if __name__ == "__main__":
    main()
