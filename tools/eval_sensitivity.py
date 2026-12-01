"""Offline before/after comparison of recognition thresholds (development tool only).

The production program never imports this file. It replays saved native
screenshots through two independent Vision instances in the same order: one
with the baseline thresholds and one with the candidate thresholds, then
compares the harvest targets each view would offer. No ADB, no input.

    py -3.12 tools\\eval_sensitivity.py OUT_DIR --candidate @candidate.json --step 2 [--shard 0/4] [--glob PATTERN]

Writes OUT_DIR/report_*.json and crops of every changed target for visual review.
v11 candidate (2026-11-25): {"BUBBLE_INK_ERROR": {"help": 48.0, "candy": 50.0},
"BUBBLE_EDGE_REFRAME": true, "DROP_SQDIFF_MAX": 0.054, "DROP_ERROR_MAX": 21.0, "DROP_CORR_MIN": 0.64}
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sleep_vision as sv  # noqa: E402

# v10 behaviour (2026-11-25 before this tuning).
BASELINE = {"BUBBLE_INK_OVERLAP": {"help": 0.68, "candy": 0.68}, "BUBBLE_INK_ERROR": {"help": 48.0, "candy": 48.0},
            "BUBBLE_EDGE_REFRAME": False, "DROP_SQDIFF_MAX": 0.052, "DROP_ERROR_MAX": 20.0, "DROP_CORR_MIN": 0.66,
            "CYAN_MEADOW_FLOOR": False, "DROP_ACTOR_PIXEL_MASK": False}
# v12 (2026-11-26) comparison: --baseline v11 --candidate '{"CYAN_MEADOW_FLOOR": true, "DROP_ACTOR_PIXEL_MASK": true}'
V11 = {**BASELINE, "BUBBLE_INK_ERROR": {"help": 48.0, "candy": 50.0}, "BUBBLE_EDGE_REFRAME": True,
       "DROP_SQDIFF_MAX": 0.054, "DROP_ERROR_MAX": 21.0, "DROP_CORR_MIN": 0.64}


@contextlib.contextmanager
def thresholds(values):
    saved = {k: getattr(sv, k) for k in values}
    try:
        for k, v in values.items():
            setattr(sv, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(sv, k, v)


def summary(view):
    return {"targets": sorted((t.kind, t.label, tuple(t.point)) for t in view.targets),
            "observed": sorted((t.kind, t.label, tuple(t.point)) for t in getattr(view, "observed_drops", ())),
            "unresolved": sorted(view.unresolved_bubbles), "reframe": len(view.reframe_bubbles)}


def crop(image, point, label, out):
    x, y = point
    h, w = image.shape[:2]
    patch = image[max(0, y-140):min(h, y+140), max(0, x-140):min(w, x+140)].copy()
    cx, cy = x - max(0, x-140), y - max(0, y-140)
    cv2.circle(patch, (cx, cy), 9, (0, 0, 255), 2)
    cv2.imencode(".png", patch)[1].tofile(str(out / label))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--candidate", required=True, help="JSON object of thresholds to test")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--glob", default="patrol_data/runs/2026-11-2[45]/*/screenshots/*.png")
    p.add_argument("--shard", default="0/1", help="i/n: process the i-th contiguous block of n")
    p.add_argument("--baseline", choices=("v10", "v11"), default="v10")
    args = p.parse_args()
    global BASELINE
    if args.baseline == "v11":
        BASELINE = V11
    out = Path(args.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    text = Path(args.candidate[1:]).read_text(encoding="utf-8-sig") if args.candidate.startswith("@") else args.candidate
    candidate = {**BASELINE, **json.loads(text)}
    old, new = sv.Vision(ROOT), sv.Vision(ROOT)
    files = sorted(glob.glob(str(ROOT / args.glob)))[::args.step]
    shard, shards = map(int, args.shard.split("/"))
    size = -(-len(files) // shards)
    files = files[shard * size:(shard + 1) * size]
    tag = f"s{shard}_" if shards > 1 else ""
    report = {"baseline": BASELINE, "candidate": candidate, "frames": 0, "camp_frames": 0,
              "added": [], "removed": [], "moved_or_relabelled": 0, "unchanged_frames": 0}
    for index, file in enumerate(files):
        image = sv.read_image(file)
        if image is None or image.shape != (2712, 1220, 3):
            continue
        report["frames"] += 1
        with thresholds(BASELINE):
            a = old.inspect(image)
        with thresholds(candidate):
            b = new.inspect(image)
        if not (a.camp or b.camp):
            continue
        report["camp_frames"] += 1
        sa, sb = summary(a), summary(b)
        if sa == sb:
            report["unchanged_frames"] += 1
            continue
        ta, tb = set(sa["targets"]), set(sb["targets"])
        rel = os.path.relpath(file, ROOT)
        for kind, label, point in sorted(tb - ta):
            name = f"add_{tag}{len(report['added']):04d}_{kind}_{label}.png"
            crop(image, point, name, out / "crops")
            report["added"].append({"file": rel, "kind": kind, "label": label, "point": point, "crop": name})
        for kind, label, point in sorted(ta - tb):
            name = f"del_{tag}{len(report['removed']):04d}_{kind}_{label}.png"
            crop(image, point, name, out / "crops")
            report["removed"].append({"file": rel, "kind": kind, "label": label, "point": point, "crop": name})
        if sa["unresolved"] != sb["unresolved"] or sa["reframe"] != sb["reframe"] or sa["observed"] != sb["observed"]:
            report["moved_or_relabelled"] += 1
            report.setdefault("reframe_added", 0)
            report["reframe_added"] += max(0, sb["reframe"] - sa["reframe"])
        if index % 50 == 0:
            with (out / f"progress_{tag or 'all'}.txt").open("a", encoding="utf-8") as fp:
                fp.write(f"{index}/{len(files)} added {len(report['added'])} removed {len(report['removed'])}\n")
    (out / f"report_{tag or 'all'}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items()
                      if k not in ("baseline", "candidate")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
