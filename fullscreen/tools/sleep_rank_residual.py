"""Identify a Snorlax rank animation after a receipted partial first row.

This module can only request a fresh ground search. It cannot send an input,
dismiss the banner, extend the deadline, confirm a skill or mark a collection.
The proof is local to a single, continuously controlled process.
"""
import hashlib
import time

import cv2
import numpy as np

import sleep_events as events
import sleep_field as field
import sleep_observations as book
from sleep_sweep_review import same_delivery


def _clean(view):
    return (book.ready(view) and view.scene_key == "greengrass_isle"
            and not getattr(view, "top_overlay", False)
            and not getattr(view, "illumination", None)
            and not (getattr(view, "stage_timing", None) or {}).get("fast_preflight"))


def spotlight(before, frame):
    """Snorlax is lit. Both sides darken in place. This is never enough alone."""
    if not _clean(before) or not isinstance(frame, np.ndarray):
        return False
    original = events.landscape_native(frame)
    if original is None or original.dtype != np.uint8 or original.shape[2:] != (3,):
        return False
    screen = events._Screen(events.to_page(frame), {})
    if not screen.skill_transition() or screen.skill_caption() is not None:
        return False
    a, b = (cv2.resize(img, (320, 200), interpolation=cv2.INTER_AREA)
            for img in (before.image, original))
    for strip in (b[2:13], b[-13:-2]):
        if strip.min() < 24 or strip.max() > 42 or strip.std() > 2:
            return False
    for side in (slice(0,80), slice(240,320)):
        green = a[40:160,side,1].astype(np.float32)
        dim = b[40:160,side,1]
        valid = green > 155
        if valid.mean() < .65:
            return False
        # The moving cloud in the right field can darken a minority of
        # patches a second time. Require the same central intensity ratio on
        # both flanks as well as broad dimming away from the bright centre.
        ratio = dim[valid] / green[valid]
        if (abs(float(np.median(ratio)) - .477) > .015
                or np.mean((ratio > .34) & (ratio < .58)) < .9
                or np.mean(np.abs(ratio - .477) < .04) < .67):
            return False
    core = b[88:124,120:200]
    bright = core.min(axis=2) > 173
    blue = (core[:,:,0] > 95) & (core[:,:,2] < 45)
    return bool(bright.mean() > .32 and blue.mean() > .24
                and a[88:124,120:200,1].mean() > 150)


def _valid(p, io):
    return (p and p.get("needs_new_owner") is True and p.get("canvas_veto") is True
            and p.get("redo_count") == 1 and p.get("tap_ack") and p.get("source") and p.get("track")
            and p.get("at") == p.get("tap_started") and type(p.get("at")) in (int,float)
            and type(p.get("partial_sent")) is int and p["partial_sent"] >= 2
            and not any(p.get(k) for k in ("declared_skill","skill_proof","skill_identity_conflict",
                        "unverified_delivery","full_bag_failure","_skill_indication","zoom_evidence",
                        "caption_observed","_unconfirmed_transition","skill_only"))
            and getattr(io,"owns_input",False) and not getattr(io,"manual_wait",True)
            and getattr(getattr(io,"adapter",None),"landscape",False) is True)


def begin(engine, event, before, frame):
    p = engine.pending_sweep
    if (not p or p.get("skill") is not False or p.get("skill_observed")
            or not _valid(p, engine.io) or event.kind != "WAIT" or event.result
            or getattr(event,"caption_blank",False) is not True
            or getattr(event,"declared_skill",None) or getattr(event,"skill_actor",None)
            or p.get("invalid_view") is not before or not 0 <= time.monotonic()-p["at"] < 24
            or not spotlight(before, frame)):
        return None
    return dict(kind="rank_spotlight", serial=engine.io.input_serial, sent=p["partial_sent"],
                track=p["track"], ack=p["tap_ack"], source=p["source"], phase="DARK",
                dark_sha256=hashlib.sha256(np.ascontiguousarray(frame)).hexdigest())


def notice(p, a, b, both_camp):
    """Invalidate the path at the first different page. Never classify a button."""
    proof = (p or {}).get("_rank_review")
    if not proof:
        return
    if (both_camp and not a and not b and proof["phase"] in ("EXIT","CAMP")):
        return
    if (not any((a,b)) or any(n and (n.result != "RANK_UP" or n.kind not in
            ("RECOVER_WAIT","RECOVER_TAP")) for n in (a,b))):
        p.pop("_rank_review",None)


def exited(p, a, b, io, path):
    proof = (p or {}).get("_rank_review")
    if not proof:
        return
    if (not path or proof["phase"] != "DARK" or not _valid(p,io)
            or not 0 <= time.monotonic()-p["at"] < 40
            or not all(n and n.result == "RANK_UP" and n.kind == "RECOVER_TAP"
                       and n.native and n.point for n in (a,b))
            or a.point != b.point or io.input_serial != proof["serial"] + 1):
        p.pop("_rank_review",None)
        return
    proof.update(phase="EXIT",exit_serial=io.input_serial,banner=str(path))


def returned(p, recovery, both_camp):
    proof = (p or {}).get("_rank_review")
    if not proof:
        return
    if (not both_camp or proof["phase"] != "EXIT" or recovery.get("page") != "RANK_UP"
            or recovery.get("action") != "RECOVER_TAP"
            or list((recovery.get("attempts") or {}).values()) != [1]):
        p.pop("_rank_review",None)
    else:
        proof["phase"]="CAMP"


def residual(engine, p, first, frame, view, deadline):
    tag = p.get("_rank_review")
    if (not tag or tag.get("phase") != "CAMP" or not _valid(p,engine.io)
            or p.get("skill") is not True or p.get("skill_observed") is not True
            or not tag.get("banner") or tag["track"] != p["track"] or tag["ack"] != p["tap_ack"]
            or tag["source"] != p["source"] or tag["sent"] != p["partial_sent"]
            or not tag["serial"] + 1 == tag.get("exit_serial") == engine.io.input_serial
            or not 0 <= time.monotonic()-p["at"] < deadline or engine.skill_return
            or not all(_clean(v) for v in (first,view))
            or first is view or book._pixels(first) == book._pixels(view)
            or getattr(first, "_source_frame", lambda:None)() is None
            or getattr(view, "_source_frame", lambda:None)() is not frame):
        return None
    fit = field.steady_sweep_ground(first,view)
    if not fit:
        return None
    review = dict(tag, ground=fit, viewport=list(engine.observations.viewport()),
                  work_sha256=[book._pixels(v) for v in (first,view)])
    with engine._update() as (run, cp, account, _):
        rows = cp.get("sweeps") or []
        if (engine.pending_sweep is not p or p.get("_rank_review") is not tag
                or run.get("status")!="ACTIVE" or run.get("run_id") != engine.cycle_id
                or not _valid(p,engine.io) or engine.io.input_serial != review["exit_serial"]
                or not 0 <= time.monotonic()-p["at"] < deadline
                or not rows or rows[-1].get("skill") is not False
                or not same_delivery(p,review,rows[-1])
                or cp.get("pending_sweep") != engine._sweep_record(p)
                or any(cp.get(k) for k in ("game_reentry","pokemon_reload","retry_event","intent",
                       "screen_recovery","social_cleanup","acquisition","skill_zoom"))
                or cp.get("manual_recovery",{}).get("phase") not in (None,"COMPLETED","RESUMED","EXPLICIT_RESUME")
                or account.get("active_bag_event_id") or account.get("cmd_ingredient_blocked")):
            return None
        engine._defer_sweep(cp,"已核實卡比獸升級橫幅與回營，第一列已送，另以新圖核對餘項")
        cp["deferred_collection"][-1]["camp_review"]=review
    engine.pending_sweep=engine.last_help_sweep=engine.recent_view=None
    engine.observation_baseline=(frame,view)
    return (f"確認卡比獸升級與單次退出，已送 {review['sent']} 點。"
            "雙幀回穩後另查殘留，未認定收清或技能發動")
