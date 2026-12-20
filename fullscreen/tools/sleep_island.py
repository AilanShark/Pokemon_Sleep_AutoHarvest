"""Alternate verified camp layouts. All input still belongs to the patrol engine.

A layout can only add an independently verified coordinate system. A failed
historical lookup alone never establishes a camera, opens a page or earns a lap.
"""
from __future__ import annotations

import json
import cv2
import numpy as np

import patrol_guard as guard
import sleep_camera as sc

PAIR = guard.DATA / "datasets" / "fs_v33o" / "greengrass_pair.json"
PAIR_SHA = "4cebd3c99d0effccda65599e63880667a41b486368a459f5a298b6ed1d63b1ef"


def _checked_match(a, b, *, center=False):
    """Independent live agreement in native pixels, not a substitute for scene checks."""
    return (sc.aligned(a, center) and sc.aligned(b, center)
            and min(a["inliers"], b["inliers"]) >= 24
            and abs(a["scale"] - b["scale"]) <= .004
            and abs(a["dx"] - b["dx"]) <= 5 and abs(a["dy"] - b["dy"]) <= 6)


def _pair_info(env):
    if env.get("scene") != "greengrass_isle" or "camera" in env or "layout" in env:
        return None
    if not PAIR.exists():
        return None
    raw = PAIR.read_bytes()
    if guard.digest(raw) != PAIR_SHA:
        raise guard.GuardError("RULES_CHANGED：萌綠之島布局驗證清單雜湊不符")
    info = json.loads(raw)
    if {k:v for k,v in info["environment"].items() if k != "layout"} != env:
        return None
    return info


def _load_pair(info):
    """Require both authentic original images; do not fabricate a missing reference."""
    paths, images = [], []
    for record in info["returns"]:
        p = guard.run_image(record["path"])
        if p is None:
            return None
        buf = p.read_bytes()
        if p.stem != record["sha256"] or guard.digest(buf) != p.stem:
            raise guard.GuardError("RULES_CHANGED：萌綠之島回營原圖雜湊不符")
        im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if im is None or im.shape != (2400,3840,3):
            return None
        paths.append(p)
        images.append(im)
    if len(set(paths)) != 2 or len(images) != 2:
        return None
    return paths, images


def _confirmed_camera(info, paths, images):
    a,b = (sc.features(im, wide=True) for im in images)
    direct = sc.register(a,b,wide=True,green_camera=True)
    reverse = sc.register(b,a,wide=True,green_camera=True)
    if not (_checked_match(direct, reverse, center=True)
            and all(m["inliers"] >= 75 and abs(m["scale"]-1)<.004
                    and abs(m["dx"])<5 and abs(m["dy"])<5 for m in (direct,reverse))):
        return None
    cam = sc.Camera(info["environment"])
    if cam.path.name != info["key"]:
        return None
    if cam.path.exists():
        if (cam.reference is None or cam.data.get("sha256") != paths[0].stem
                or cam.data.get("source") != "pokemon-return"
                or cam.data.get("checks",{}).get("pair_sha256") != PAIR_SHA):
            raise guard.GuardError("RULES_CHANGED：萌綠之島布局狀態來源不符")
    else:
        cam._set_reference(images[0])
    cam.base_environment = {k:v for k,v in cam.env.items() if k != "layout"}
    cam.pair_checks = dict(second_return=direct,reverse=reverse,pair_sha256=PAIR_SHA,
                           proof=info["returns"][1]["path"],source=info["proof"])
    cam.pair_center = paths[0]
    return cam


def select_alternate(base, first, second):
    """Called only on the stable, same-scene, initial camera gate. No input."""
    if (not isinstance(base, sc.Camera) or getattr(base, "target", False)
            or first is second or not isinstance(first,np.ndarray) or not isinstance(second,np.ndarray)
            or first.dtype != np.uint8 or second.dtype != np.uint8
            or first.shape not in ((1166,1866,3),(2400,3840,3))
            or second.shape != (2400,3840,3) or np.shares_memory(first,second)):
        return None
    info = _pair_info(base.env)
    if not info or base.path.name == info["key"]:
        return None
    pair = _load_pair(info)
    if not pair:
        return None
    cam = _confirmed_camera(info,*pair)
    if cam is None:
        return None
    p,q = (sc.features(im, wide=True) for im in (first,second))
    rel = sc.register(p,q,wide=True,green_camera=True)
    if not (sc.aligned(rel,True) and abs(rel["dy"])<=6 and abs(rel["dx"])<=5):
        return None
    # Each current view must agree with a different verified return.
    a = sc.register(cam.wide_reference,p,wide=True,green_camera=True)
    b = sc.register(sc.features(pair[1][1],wide=True),q,wide=True,green_camera=True)
    if not _checked_match(a,b):
        return None
    current = cam.measure(second)
    if not _checked_match(b,current):
        return None
    return cam, dict(current, method="verified-layout", first=a,second=b)


def remember_alternate(camera):
    """Only a verified alternative may create a new key. Never overwrite a centre."""
    if camera.path.exists():
        if (camera.data.get("sha256") != camera.pair_center.stem
                or camera.data.get("checks",{}).get("pair_sha256") != PAIR_SHA):
            raise guard.GuardError("RULES_CHANGED：已有其他布局基準，停止校正")
        return
    if camera.path == sc.Camera(camera.base_environment).path:
        raise guard.GuardError("RULES_CHANGED：布局與舊基準鍵值衝突")
    camera.save(camera.pair_center, camera.pair_checks)
