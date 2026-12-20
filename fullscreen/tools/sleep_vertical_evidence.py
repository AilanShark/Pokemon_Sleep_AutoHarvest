"""Greengrass vertical safeguards. Evidence here can only veto a turn, retain
an existing opposite end or choose a subset of an already safe corridor.
"""
import math
from pathlib import Path


def _comparable(cp, cam):
    return bool(cp.get("scene_key") == "greengrass_isle" and cam
                and getattr(cam, "env", {}).get("scene") == cp["scene_key"]
                and cp.get("camera_key") and cp["camera_key"] == getattr(getattr(cam, "path", None),"name",None)
                and getattr(cam, "target", True) is False and not cp.get("zoom_required")
                and not any(cp.get(k) for k in ("pending_sweep","pokemon_reload","game_reentry","screen_recovery")))


def opposite_evidence(cp, cam, measurement, direction):
    """Positive y is above the observed reference. A reachable location farther
    in the requested direction contradicts an endpoint. No fixed island y.
    """
    if not _comparable(cp, cam) or not measurement or direction not in ("down","up"):
        return None
    d = 1 if direction == "down" else -1
    try:
        y = measurement["dy"]
        if (not math.isfinite(y) or not abs(measurement["scale"]-1) <= .006
                or not abs(measurement["dx"]) <= 8):
            return None
        if d*y > 100 and measurement.get("inliers",0)>=60 and not measurement.get("method"):
            return dict(method="past_reference", y=y, other=0, direction=direction)
        obs=cp.get("island_observations") or {}
        if (obs.get("scene") != cp["scene_key"] or obs.get("key") != cp["camera_key"]):
            return None
        rows={p["serial"]:p["dy"] for p in obs.get("traversal",[])
              if p.get("scene")==cp["scene_key"] and type(p.get("serial")) is int
              and math.isfinite(p["dy"]) and abs(p["scale"]-1)<=.006
              and d*(y-p["dy"])>120}
        if len(rows)>=2:
            return dict(method="two_farther_views",y=y,other=min(rows.values(),key=lambda x:x*d),
                        serials=sorted(rows)[-2:],direction=direction)
    except (TypeError, KeyError, ValueError):
        return None
    return None


def seek_retry(cp, cam, m, last, serial, key, count, owner):
    """Return a cap only after a failed same-direction gesture, never for HUD."""
    if (key!="patrol:seek-down" or cp.get("seek")!="down" or cp.get("last_stage")!=key
            or not 1<=count<24 or cp.get("intent") or cp.get("unknown") or not owner
            or not last or not m or not _comparable(cp,cam)):
        return None
    anchored = (last.get("method")=="prior_lap_top_veto" and last.get("up")
                and len(last.get("links",()))==3 and last.get("direction")=="down"
                and abs(m["scale"]-1)<=.006 and abs(m["dx"])<=6 and m["inliers"]>=60)
    if not anchored and not opposite_evidence(cp,cam,m,"down"):
        return None
    if (last.get("camera")!=cp["camera_key"] or last.get("stage")!=key or last.get("serial")!=serial
            or last.get("owner")!=owner or last.get("attempt")!=count
            or abs(last["y"]-m["dy"])>8 or cp.get("last_motion")!="NO_MOVEMENT_CONFIRMED"):
        return None
    # The long variant never exceeds the actual double-checked free strip
    # or the existing full vertical stroke. A second miss tries a short probe.
    return (750, 110, 310)[(count-1)%3]


def stale_start(engine, run, cp, stage, direction):
    """Reject an old same-top seek receipt on a legacy resume. Reacquire the
    start with existing limits, leaving the original evidence on disk.
    """
    from sleep_field import image_record
    cam = getattr(engine, "camera", None)
    if (direction!="up" or cp.get("seek") or not _comparable(cp,cam)
            or engine.zoom_pending or engine.skill_return or engine.pending_sweep
            or not engine.io.owns_input or engine.io.manual_wait or engine._stage(run,cp)!=(stage,direction)):
        return None
    origin=cp.get("target_origin") or {}
    edge=(cp.get("vertical_calibration") or {}).get("down") or {}
    proof=origin.get("evidence")
    if (origin.get("side")!="down" or origin.get("stage")!=stage or not proof
            or proof!=(cp.get("edge_evidence") or {}).get("down") or proof!=edge.get("evidence")
            or edge.get("camera_key")!=cp["camera_key"] or not edge.get("gesture")
            or not cp.get("start_reinits") and not run.get("stage_recovery_history")):
        return None
    # The archived image must be the actual post-seek view of this cycle.
    history=cp.get("island_observations") or {}
    rows=[row for row in history.get("settling",[]) if row.get("stage")=="patrol:seek-down"
          and row.get("rechecked") and (row.get("before_after") or [None])[-1]==proof]
    if len(rows)!=1:
        return None
    try:
        old=image_record(proof)
        if not old or old[0].stem!=Path(proof).stem:
            return None
        m=cam.measure(old[1])
        contradiction = opposite_evidence(cp,cam,m,"down")
        if not contradiction and run.get("completed_laps") and m:
            pair=rows[0]["before_after"]
            before=image_record(pair[0]) if len(pair)==2 else None
            if before and before[0].parent==old[0].parent:
                return previous_top(run,cp,cam,before[1],old[1],m)
        return contradiction
    except (AttributeError, TypeError, ValueError, KeyError, OSError):
        return None


def arrival(cp, stage, serial, paths):
    """One more independent *earlier* capture, not the original down edge."""
    from sleep_field import image_record
    if not stage.endswith("-up") or cp.get("last_motion")!="MOVED":
        return None
    table=cp.get("island_observations") or {}
    if (table.get("key")!=cp.get("camera_key") or table.get("scene")!="greengrass_isle"
            or cp.get("scene_key")!=table["scene"]):
        return None
    steps = table.get("settling") or []
    if not steps or steps[-1].get("stage")!=stage or steps[-1].get("serial")!=serial-1:
        return None
    pair=steps[-1].get("before_after")
    if (not pair or len(pair)!=2 or len(set(map(Path, [*paths,*pair])))!=6
            or len({Path(k).stem for k in [*paths,*pair]})!=6):
        return None
    item = image_record(pair[1])
    if not item or item[0].parent!=Path(paths[0]).parent:
        return None
    return pair[1],item[1]


def retained_pan(engine, cam, cp, run, key, direction, first, frame, view):
    """After exactly one F.49.1 hold, two *new* frames can still locate a
    partial-overlap view. Never manufacture a measured gesture. No use for
    seeking, HUD, returning, turning or counting. The prior unknown remains.
    """
    from time import monotonic
    import cv2
    import numpy as np
    import sleep_field as field
    from sleep_camera import features
    try:
        memory = getattr(engine, "_retained_pan", None)
        if (not memory or direction != "up" or cam is not engine.camera
                or not _comparable(cp, cam) or cam.turns or cp.get("intent")
                or cp.get("last_motion") != "UNKNOWN" or type(cp.get("unknown")) is not int
                or cp["unknown"] != 1 or cp.get("still") or cp.get("last_stage") != key
                or cp.get("seek") or not engine.token or engine.token != run.get("cmd_owner")
                or run.get("status") != "ACTIVE" or not run.get("run_id") or engine.cycle_id != run["run_id"]
                or engine._stage(run, cp) != (key, direction) or not engine._crossed_from_opposite(cp, direction)
                or not field._green_stage_open(cp) or not engine.io.directory):
            return None
        diagnostic = cp["unresolved_motion"][-1]
        tag = diagnostic["retained_opposite"]
        serial = tag["serial"]
        if (memory != (engine.token, run["segment_index"], tag) or not field._tag_control(engine, serial)
                or tag["key"] != cam.path.name or tag["run"] != run["run_id"] or tag["stage"] != key
                or tag["side"] != "down" or tag["position"] != cp["position"]
                or set(cp["edges"]) != {"down"} or tag["y"] != cp["edges"]["down"]
                or diagnostic["attempt"] != tag["attempt"] or diagnostic["stage"] != key
                or tag["attempt"] != run["attempts"][key] or not 1 <= tag["attempt"] < 24
                or not 0 < first._source_mono - tag["times"][-1] <= 65
                or not first._source_mono < view._source_mono <= monotonic()
                or not 0 < monotonic() - tag["times"][-1] <= 75
                or len(tag["images"]) != 4 or len(set(tag["images"])) != 4
                or len(tag["pairs"]) != 6 or [q[:2] for q in tag["pairs"]] != [
                        [0,1], [0,2], [0,3], [1,2], [1,3], [2,3]]
                or any(abs(x)>1 or abs(y)>1 or abs(s-1)>.001 or n<35
                       for _,_,x,y,s,n in tag["pairs"])):
            return None
        if ([diagnostic["before"], diagnostic["early_after"], diagnostic["after"]]
                != [tag["images"][0], tag["images"][2], tag["images"][3]]):
            return None
        edge = cp["vertical_calibration"]["down"]
        source = cp["target_origin"]
        if (source["stage"] != key or source["side"] != "down" or source["at"] != tag["at"]
                or source["evidence"] != tag["origin"] or cp["edge_evidence"]["down"] != tag["origin"]
                or edge["evidence"] != tag["origin"] or edge["camera_key"] != tag["key"]
                or edge["position_y"] != tag["y"] or not edge["gesture"] or not field.image_record(tag["origin"])
                or any(cp.get(k) for k in ("green_motion_debt","green_edge_link","retry_event"))):
            return None
        last = field.image_record(diagnostic["after"])
        if not last or last[0].parent != engine.io.directory / "screenshots":
            return None
        # Request the original direct, work and two-interior-route checks.
        # The separate entry point only permits this one unknown to reach
        # those checks. This function never edits the run/attempts/unknown.
        proof = field._vertical_pair(engine, cam, cp, first, frame, view, None)
        if (not proof or proof["method"] != "local_vertical_pair" or len(proof["via"]) != 2
                or min(v["inliers"] for r in proof["fits"] for v in r) < 60):
            return None
        earlier = first._source_frame()
        if earlier is None or view._source_frame() is not frame:
            return None
        previous = features(last[1], wide=True)
        links = []
        for current in (earlier, frame):
            raw = engine.io.native_for(current)
            if np.array_equal(raw, last[1]):
                return None
            fit = field._fixed_link(previous, features(raw, wide=True))
            if (not fit or fit["inliers"] < 60 or abs(fit["dx"]) > 3
                    or abs(fit["dy"]) > 4 or abs(fit["scale"]-1) > .004):
                return None
            links.append(fit)
        if not field._tag_control(engine, serial) or engine._retained_pan != memory:
            return None
        return dict(proof, retained_links=links, retained_serial=serial)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, OSError, cv2.error):
        return None


def previous_top(run, cp, cam, first, last, measurement):
    """An already completed lap can contradict a proposed lower edge.
    Re-register actual terrain in both directions. No migration of y,
    calibration, taps, attempts or edge credit between camera bindings.
    """
    import cv2
    import numpy as np
    from sleep_field import _fixed_link, image_record
    from sleep_camera import features, aligned
    try:
        done = run["completed_laps"]
        if (type(done) is not int or not 1 <= done < 4 or run["purpose"] != "patrol"
                or run["status"] != "ACTIVE" or not _comparable(cp, cam)
                or not aligned(measurement) or not math.isfinite(measurement["dy"])
                or len(run["direction_stages"]) != 2*done or len(run["lap_evidence"]) != done):
            return None
        top, bottom = run["direction_stages"][-2:]
        receipt = run["lap_evidence"][-1]
        if (any(s["lap"] != done or s["direction"] != direction or not s["help_checked"]
                or not s["candy_checked"] or not s["evidence"]
                for s, direction in ((top, "up"), (bottom, "down")))
                or receipt["lap"] != done or receipt["evidence"] not in bottom["evidence"]
                or not top["evidence"][-1] or top["evidence"][-1] == receipt["evidence"]
                or first is last or np.array_equal(first, last)):
            return None
        upper = image_record(top["evidence"][-1])
        lower = image_record(receipt["evidence"])
        if not upper or not lower or upper[0] == lower[0]:
            return None
        a, b = (features(im, wide=True) for im in (first, last))
        up = features(upper[1], wide=True)
        hits = [_fixed_link(a,b), _fixed_link(up,a), _fixed_link(up,b)]
        if any(not f or abs(f["dy"]) > 8 or abs(f["dx"]) > 3 or abs(f["scale"]-1) > .003
               or f["inliers"] < 100 for f in hits):
            return None
        # Even an inconsistent receipt may not authorize a lower edge.
        return dict(method="prior_lap_top_veto", y=measurement["dy"], direction="down",
                    up=upper[0].stem, lap=done, run=run["run_id"], links=hits)
    except (KeyError, TypeError, AttributeError, ValueError, IndexError, OSError, cv2.error):
        return None
