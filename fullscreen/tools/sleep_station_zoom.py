"""v35e-03/04/05/06 (AGENTS F.70). Restore the default camera of 萌綠之島 only where the
station route would otherwise stop under a skill-zoomed local view.

Evidence (2026-12-17 22:30 to 12-18 19:00): a main skill leaves the game
camera about 1.06x closer and the zoom accumulates until a page return
(1.0588, 1.125, 1.20 measured against the default reference). The local view
that replaces the verified default camera has no calibrated top or bottom
stop, so the route re-discovers the rubber-banding lower edge and stops:
108 of 114 BOUNDARY_UNCONFIRMED stops ran under such a local view.

This module never moves the map, never pinches and never grants a stop, a
lap or a coordinate. It only books the existing 寶可夢 page round trip
(cp["pokemon_reload"] with camera=True). The page button, the page, the
return and the default camera are all verified by the unchanged
Engine._pokemon_reload and Engine._confirm_camp_zoom. A shared 30 minute
page cooldown, the page-return cap of three, pending trades, social
research, manual protection and P/Q/STOP all win. Attempt counters and the
lap count are kept (F.28: a camp return never renews a stage budget).
"""
from __future__ import annotations

import math

import patrol_guard as guard
import sleep_camera as camera
import sleep_field as field
import sleep_rebound as recovery

SCENE = "greengrass_isle"
MIN_GAP = 1800.0          # the shared page cooldown (sleep_skill_zoom.MIN_GAP)
ZOOM_MIN = 1.03           # clearly outside camera.aligned's 1.5 %, below one skill (~1.059)
ZOOM_MAX = 1.40
MIN_INLIERS = 40
KEEP = 8
ACTIVE = ("WAIT_PROTECTION", "RESERVED", "SENT_UNKNOWN", "RETURNED", "UNVERIFIED")
UNSETTLED = ("SENT_UNKNOWN", "OBSERVE", "UNDO_UNKNOWN", "UNDO_SENT")
BUSY = ("pokemon_reload", "camera_return", "camera_candidate", "station_reset", "intent", "pending_sweep",
        "game_reentry", "zoom_required", "retry_event", "screen_recovery", "social_cleanup", "acquisition")


def _elapsed(since, until):
    from sleep_skill_zoom import _elapsed as span
    return span(since, until)


def _fit(m):
    return bool(isinstance(m, dict) and all(type(m.get(k)) in (int, float) and math.isfinite(m[k])
                                            for k in ("scale", "dx", "dy", "inliers"))
                and ZOOM_MIN <= m["scale"] <= ZOOM_MAX and m["inliers"] >= MIN_INLIERS)


def _end_reference(e, default, side):
    """The default camera's own verified end image (camera_v25 "vertical"), hash checked."""
    import cv2
    import numpy as np
    item = (getattr(default, "data", None) or {}).get("vertical", {}).get(side)
    if not isinstance(item, dict) or item.get("camera_key") != default.path.name:
        return None
    path = guard.run_image(item.get("evidence"))
    if path is None:
        return None
    cache = e.__dict__.setdefault("_station_zoom_ends", {})
    if str(path) not in cache:
        raw = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if (guard.digest(raw) != path.stem or image is None or image.shape != (2400, 3840, 3)):
            return None
        cache.clear()
        cache[str(path)] = camera.features(image, wide=True)
    return cache[str(path)]


def _defaults(e, env):
    """v35e-04. The verified default layouts of this environment.

    萌綠之島 has two verified page-return layouts (sleep_island): the base key
    of camera.environment() (12-14 00:46) and the alternate key validated by
    the hash-checked return pair (12-14 12:18). The engine's camera gate
    keeps whichever one the live camp matches; since 12-14 that is the
    alternate. Measuring only the base layout never matched a live frame
    (12-19 01:20 to 01:37, every pair None), so no page return was booked.
    The alternate is used only as the engine itself would accept an existing
    file: same key, pokemon-return source, the pair hash and its centre hash.
    """
    cache = e.__dict__.setdefault("_station_zoom_defaults", {})
    token = tuple(sorted((k, str(v)) for k, v in env.items()))
    if token not in cache:
        found = []
        try:
            import sleep_island as island
            info = island._pair_info(env)
        except (guard.GuardError, OSError, KeyError, TypeError, ValueError):
            info = None   # never a booking from an unverified layout list
        if info:
            try:
                alt = camera.Camera(info["environment"])
                ok = (alt.path.name == info["key"] and alt.reference is not None
                      and not getattr(alt, "target", False)
                      and alt.data.get("source") == "pokemon-return"
                      and alt.data.get("checks", {}).get("pair_sha256") == island.PAIR_SHA
                      and alt.data.get("sha256") == info["returns"][0]["sha256"])
            except (KeyError, TypeError, ValueError, IndexError, OSError):
                ok = False
            if ok:
                found.append(alt)
        base = camera.Camera(env)
        if base.reference is not None and not getattr(base, "target", False):
            found.append(base)
        cache[token] = found
    return cache[token]


def _measure_pair(e, default, images):
    """Both frames against ONE default reference: the centre, else one verified end.

    A zoomed view near a map end shares little scenery with the centre image
    (12-18 05:18 to 07:55: 1.125x at the lower edge). The default camera keeps
    its measured end images; both flanks must support each fit (wide) and the
    F.60 green-island spread veto applies to any fit outside the default pose.
    """
    fits = [default.measure(im) for im in images]
    if all(map(_fit, fits)) and field._pan_agrees(*fits):
        return fits
    for side in ("down", "up"):
        ref = _end_reference(e, default, side)
        if ref is None:
            continue
        fits = [camera.register(ref, camera.features(im, wide=True), wide=True, green_camera=True)
                for im in images]
        if all(map(_fit, fits)) and field._pan_agrees(*fits):
            return [dict(f, method="end-" + side) for f in fits]
    return None


def measure(e, first, frame, view):
    """Two independent stable camp frames measured against the default camera.

    Returns the two fits only for a persistent, consistent zoom-in of the
    verified default layout under a live local view. Anything else is None.
    """
    cam = getattr(e, "camera", None)
    if not field.binding(cam):
        return None   # the default camera itself, or no camera: never here
    env = getattr(cam, "base_environment", None)
    if (not isinstance(env, dict) or env.get("scene") != SCENE
            or env != camera.environment(SCENE, e.io.profile)):
        return None
    # v35e-05: identity only. A live frame is a numpy array, and
    # "array in (None, frame)" raises ValueError (12-19 01:20 to 03:10:
    # every live measurement ended in that exception, so nothing was booked).
    source = getattr(first, "_source_frame", lambda: None)()
    if (not field.usable(first, view) or view.scene_key != SCENE
            or getattr(view, "_source_frame", lambda: None)() is not frame
            or source is None or source is frame
            or not e._collect_stationary(first, view)):
        return None
    native = e.io.native_for(frame)
    images = [first.image, native if native is not None else view.image]
    for default in _defaults(e, env):
        # Both frames against one reference of one verified layout.
        fits = _measure_pair(e, default, images)
        if fits:
            return [dict(f, layout=default.path.name) for f in fits]
    return None


def _page_log_recent(cp, now):
    for item in (cp or {}).get("pokemon_reload_log", ()):
        age = _elapsed(item.get("camp_at") or item.get("started_at"), now) if isinstance(item, dict) else -1
        if not 0 <= age or age < MIN_GAP:
            return True
    return False


def _recent_page(e, state, now, cp=None):
    """Any page return of this session in the last 30 minutes, or one unsettled."""
    if _page_log_recent(cp, now):
        return True
    sid = getattr(e, "session_id", None)
    session = state["sessions"][sid]
    for row in session.get("station_zoom_return", ()):
        age = _elapsed(row.get("at"), now) if isinstance(row, dict) else -1
        if not 0 <= age or age < MIN_GAP:
            return True
    visit = session.get("skill_zoom_visit")
    if isinstance(visit, dict) and (visit.get("state") not in ("VERIFIED", "CANCELLED")
                                    or _elapsed(visit.get("at"), now) < MIN_GAP):
        return True
    if (session.get("last_field_adjustment") or {}).get("status") in UNSETTLED:
        return True
    return any(run.get("session_id") == sid and _page_log_recent(run.get("cmd_checkpoint"), now)
               for run in state["runs"].values())


def eligible(e, run, cp, owner, now):
    """Existing page interlocks. Never for P/Q/STOP, manual protection or trades."""
    if (cp.get("scene_key") != SCENE or not getattr(e.io, "pokemon_reload_enabled", False)
            or not getattr(getattr(e.io, "adapter", None), "landscape", False)
            or e.io.manual_wait or not e.io.owns_input
            or run.get("run_id") != getattr(e, "cycle_id", None) or run.get("status") != "ACTIVE"
            or any(cp.get(k) for k in BUSY) or cp.get("camera_attempts", 0) >= 3
            or (cp.get("skill_zoom") or {}).get("state") in ACTIVE
            or (cp.get("seek_zoom") or {}).get("state") in ACTIVE
            or (cp.get("adjustment") or {}).get("status") in UNSETTLED
            or owner.get("active_bag_event_id") or owner.get("cmd_ingredient_blocked")):
        return False
    # The route's own unknown-motion counter is answered by the fresh
    # stationary pair that measure() requires; every other gate is unchanged.
    return bool(field.safe_context(e, run, {**cp, "unknown": 0}, owner))


def _declined(e, cause, why, detail=None):
    """v35e-05: the stop goes ahead as before; only its reason is recorded."""
    try:
        recovery.log(e, "定點停止未排入回營", cause=cause, why=why,
                     **({} if detail is None else {"detail": detail}))
    except Exception:   # a log line must never change the stop itself
        pass
    return None


def request(e, run, cp, first, frame, view, cause):
    """Book one verified page round trip instead of a station stop, or None."""
    try:
        owner = e._state()[2]
        if not eligible(e, run, cp, owner, guard.now()):
            return _declined(e, cause, "ineligible")
        if _recent_page(e, e.read(), guard.now(), cp):
            return _declined(e, cause, "recent_page")
        fits = measure(e, first, frame, view)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return _declined(e, cause, "error", f"{type(exc).__name__}: {exc}"[:160])
    if not fits:
        return _declined(e, cause, "no_measurement")
    proof = e.io.evidence(frame, "station-zoom-return")
    if not proof:
        return None
    local = e.camera.path.name
    from sleep_station_route import cooldown
    with e._update() as (r, c, o, session):
        now = guard.now()
        if (r.get("run_id") != run.get("run_id") or c.get("camera_key") != local
                or not eligible(e, r, c, o, now)
                or _recent_page(e, dict(sessions={e.session_id: session}, runs={}), now, c)):
            return None
        row = dict(at=now, cause=cause, local=local, layout=fits[1].get("layout"),
                   run=r.get("run_id"), laps=r.get("completed_laps"),
                   scale=[round(f["scale"], 5) for f in fits], dx=[round(f["dx"], 1) for f in fits],
                   dy=[round(f["dy"], 1) for f in fits], inliers=[int(f["inliers"]) for f in fits],
                   evidence=proof)
        if c.get("station_route"):
            # Same as the protected resume: a fresh observation, never a
            # page retry. The previous station counters stay in this record.
            cooldown(c, row)
        k = c.get(recovery.EVENT)
        if recovery.due(r, c):
            # As advance(): the episode history stays; it cannot stop the
            # route again under the restored camera before new evidence.
            k.update(protected=True, block="station_zoom_return", blocked_at=now)
        c["camera_attempts"] = c.get("camera_attempts", 0) + 1
        c["zoom_required"] = True
        c["pokemon_reload"] = dict(phase="OPEN", at=now, camera=True, station_zoom=True, evidence=proof,
                                   reason="定點受阻且主技能倍率持續，回營還原預設鏡頭")
        session["station_zoom_return"] = (list(session.get("station_zoom_return", ())) + [row])[-KEEP:]
    e.zoom_pending = False   # the persistent zoom_required still prevents any swipe
    e.recent_view = None
    recovery.log(e, "定點受阻，主技能倍率持續，排入寶可夢頁回營", cause=cause, local=local,
                 scale=row["scale"], inliers=row["inliers"], cycle=run.get("trigger_count"),
                 laps=run.get("completed_laps"), evidence=proof)
    return (f"{cause}；局部視角下主技能倍率持續（雙幀 {fits[0]['scale']:.3f}／{fits[1]['scale']:.3f}），"
            f"以既有寶可夢頁回營還原預設鏡頭，保留圈數、嘗試紀錄與待辦，證據 {proof}")
