"""Short-lived FullScreen observations. No controller or ledger access.

Read only the current image. Scene IDs are diagnostic. The verified harvest
track and the owner's preflight remain the only sources of an action binding.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np

import patrol_guard as guard
import sleep_geometry as geo
import sleep_drop_model as drops
import sleep_reference as reference
import sleep_species as species


def ready(view):
    im = getattr(view, "image", None)
    return bool(getattr(view, "camp", False) and getattr(view, "hud_verified", False)
                and getattr(view, "scene_status", "") == "CAMP_READY" and view.scene_key
                and isinstance(im, np.ndarray) and im.shape == (*geo.WORK[::-1], 3)
                and im.dtype == np.uint8)


def _pixels(view):
    return hashlib.sha256(np.ascontiguousarray(view.image)).hexdigest()


def calibrate_local(camera):
    """Cross-check a local field reference against two signed-off returns.

    Cache only the ratio of the immutable reference images on this Camera.
    There is no update to the patrol camera and no conversion of a location.
    """
    if (not camera or getattr(camera,"target",True) or not getattr(camera,"wide_reference",None)
            or camera.data.get("source") not in ("live-observed","live-adjusted")
            or camera.env.get("scene")!="greengrass_isle" or not camera.data.get("sha256")):
        return
    env=getattr(camera,"base_environment",None)
    if not env or env!={k:v for k,v in camera.env.items() if k!="layout"}:
        return
    key=(camera.data["sha256"],camera.path.name,dict(env))
    if getattr(camera,"_helper_calibration_key",None)==key:
        return
    import sleep_skill_zoom as calibration
    camera._helper_calibration_key=key
    camera._helper_calibration=None
    pair=calibration._references(env)
    if not pair or len(set(pair[0]["hashes"]))!=2 or key[0] in pair[0]["hashes"]:
        return
    links = [calibration._link(s,camera.wide_reference) for s in pair[1]]
    if (len(links)==2 and calibration._matching(*links)
            and all(.66<=r["scale"]<=1.35 and abs(r["dx"])<=22 for r in links)):
        camera._helper_calibration=dict(anchor=key[0],scales=links,returns=pair[0],
                                      gain=round(sum(r["scale"]for r in links)*.5,6))
    elif (len(links)==2 and calibration._matching(*links)
          and all(1.10<=r["scale"]<=1.35 and 22<abs(r["dx"])<=170 for r in links)):
        camera._helper_calibration=calibration._enlarged_reference(camera, env, pair, links)
    elif (len(links)==2 and calibration._matching(*links) and all(
            1.10<=r["scale"]<=1.25 and 170<abs(r["dx"])<=.07*geo.NATIVE_SCREEN[0]
            and abs(r["dy"])<=.10*geo.NATIVE_SCREEN[1] and r["inliers"]>=125 for r in links)):
        camera._helper_calibration=calibration._enlarged_reference(camera,env,pair,links,size_only=True)


def _camera(camera, view):
    if not ready(view) or not camera or camera.env.get("scene") != view.scene_key:
        return None, "no_scene_reference"
    source = camera.data.get("source")
    if source == "pokemon-return" and not camera.target:
        gain = 1.
    elif (source == "target-calibration" and camera.target and view.scene_key == "taupe_hollow"
          and camera.data.get("target", {}).get("tag") == "v26-target-0870"):
        gain = camera.data["target"]["scale_vs_default"]
    elif (source in ("live-observed","live-adjusted") and view.scene_key=="greengrass_isle"
          and getattr(camera,"_helper_calibration",None)
          and camera._helper_calibration.get("anchor")==camera.data.get("sha256")
          and getattr(camera,"_helper_calibration_key",None)==(camera.data["sha256"],camera.path.name,
                                                              getattr(camera,"base_environment",None))):
        gain=camera._helper_calibration["gain"]
    else:
        return None, "local_without_absolute_calibration"
    fit = camera.measure(view.image)
    proof=getattr(camera,"_helper_calibration",None)
    if proof and proof.get("basis") in ("two_returns_two_local","displaced_size_only"):
        # This route estimates size only when dispersed local ground also
        # agrees with the normal camera fit on this very frame.
        import sleep_field as field
        import sleep_camera as poses
        if not fit or fit.get("inliers",0)<35 or not poses.aligned(fit):
            return None, "displaced_ground_unverified"
        local=field._fixed_link(camera.wide_reference, poses.features(view.image,wide=True))
        if not field._pan_agrees(fit, local):
            return None, "displaced_ground_unverified"
        if proof["basis"]=="displaced_size_only" and (local["inliers"]<75 or abs(local["dx"])>4
                or abs(local["scale"]-1)>.004):
            return None,"displaced_ground_unverified"
    if not fit or fit.get("inliers", 0) < 24 or not .66 <= fit.get("scale", 0)*gain <= 1.35:
        return None, "insufficient_terrain"
    return round(gain*fit["scale"], 6), dict(source=source, anchor=camera.data.get("sha256"),
                                             relative=fit, base=gain, calibration=getattr(camera,"_helper_calibration",None))


def _inherited(current, previous, *, verified=False):
    """Transfer scale only through an already verified static camp pair."""
    data = getattr(previous, "_field_camera", None)
    if not data or not data[0] or not ready(current) or previous.scene_key != current.scene_key:
        return None
    if not verified and not (getattr(current, "_stationary_ref_id", None) == id(previous)
                             and current.stage_timing.get("pixel_stationary")):
        return None
    return data[0], {"source":"static_pair", "base":data[0], "from":getattr(previous, "_field_token", None)}


def _box(box):
    return [*geo.to_native(box[:2]), *geo.to_native(box[2:])] if box else None


def _hint(actors, point):
    x,y = geo.to_native(point)
    matches = []
    for actor in actors:
        # Fragment-only identities cannot change the ROI or authorize a row.
        if actor.get("evidence",{}).get("shape_constraint"):
            continue
        if actor.get("safe_body_virtual") == list(point):
            return actor
        box = actor.get("bbox_reference")
        if box and box[0] <= x < box[2] and box[1] <= y < box[3]:
            matches.append(actor)
    return matches[0] if len(matches) == 1 else None


def _roi(point, box, old):
    # A crop boundary is never interpreted as the full contour.
    x,y = species._work(point)
    extents = [[x-78,y-78,x+78,y+78]]
    if box:
        extents.append([*species._work(box[:2]),*species._work(box[2:])])
    if old and old.get("box_work"):
        l,t,r,b = old["box_work"]
        extents.append([x-(r-l), y-(b-t), x+(r-l), y+(b-t)])
    l,t,r,b = [f(q[i] for q in extents) for i,f in enumerate((min,min,max,max))]
    w,h = geo.WORK
    return max(0,l-45),max(0,t-45),min(w,r+45),min(h,b+45)


def local(view, point, box, old, z, viewport, *, broad=False):
    """Return a unique current-pixel match and any observable contradiction."""
    if not ready(view) or not box or not point:
        return None, "no_valid_body"
    work = species._work(point)
    roi = _roi(point,box,old)
    ppu = z*geo.WORK[1]/36 if z else None
    hits = species.poses.detect(view.image,ppu,roi=roi)
    direct = [h for h in hits if species._contains(h,work)]
    if not direct and (broad or (old and old.get("species_id") and
                                (old["species_id"] not in species.poses.POSE_IDS or
                                 old["evidence"].get("source_image")))):
        hits = species.find(view.image,ppu,full=True,roi=roi)
        if old and old.get("species_id") and not any(species._contains(h,work) for h in hits):
            # An expansive search can bridge a wing to a nearby actor. Check
            # the independently detected current torso crop, never stored pixels.
            compact=_roi(point,box,None)
            if compact!=roi:
                adjacent=species.find(view.image,ppu,full=True,roi=compact)
                for q in adjacent:
                    if any(abs(a-b)<=3 for a,b in zip(q["box"],compact)):
                        q["evidence"]["crop_edge"]=True
                if any(species._contains(h,work) for h in adjacent):
                    hits=species._join(hits,adjacent)
    else:
        hits = species._join(hits,())
    matches = [h for h in hits if species._contains(h,work)]
    if len(matches) > 1:
        return None, "competing_cores"
    if not matches:
        return None, "no_current_core"
    found = matches[0]
    actor = species._measurement(found,z,viewport)
    if not actor.get("species_id"):
        return actor, "ambiguous_appearance"
    if found["evidence"].get("crop_edge") or any(abs(a-b) <= 3 for a,b in zip(found["box"],roi)):
        actor.update(clipped=True,geometry_verified=False)
    if species._overlap(actor["bbox_reference"],_box(box)) < .43:
        actor["geometry_verified"] = False
        return actor, "different_owner_extent"
    if old and old.get("species_id") and actor["species_id"] != old["species_id"]:
        return actor, "different_owner"
    if old and old.get("form_id") and actor.get("form_id") and actor["form_id"] != old["form_id"]:
        # Horn evidence can become unavailable at a turn. Two positive,
        # incompatible classifications cannot resolve the decision.
        return actor, "form_conflict"
    return actor, "measured"


def _brief(row):
    return {k:row.get(k) for k in ("target_id","species_id","form_id","name_zh_tw","variant","status",
            "pose","bbox_reference","geometry_verified","zoom","occluded","clipped")}


def _native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


class Observations:
    def __init__(self, io):
        self.io = io
        self.bundle = reference.identity()
        self.recent = None
        self.serial = 0
        self.prefix = uuid.uuid4().hex[:8]
        self.bound = None

    def viewport(self):
        value = tuple(self.io.adapter.actual)
        if not geo.landscape_size(value):
            raise ValueError("未確認有效 16:10 視口")
        return value

    def _record(self, event, **fields):
        path = Path(self.io.directory) / "helper_observations.jsonl"
        if path.resolve() != path.absolute():
            raise guard.GuardError("STATE_WRITE_FAILED：辨識紀錄路徑異常")
        path.parent.mkdir(exist_ok=True,parents=True)
        payload = dict(at=guard.now(),event=event,reference=self.bundle,viewport=self.viewport(),
                       display=self.io.adapter.android_display,serial=self.io.input_serial,**fields)
        line = json.dumps(payload, ensure_ascii=False, default=_native, separators=(",",":"), allow_nan=False)
        with path.open("a", encoding="utf-8", newline="\n") as out:
            out.write(line+"\n")

    @staticmethod
    def _home_body(actor):
        evidence=actor.get("evidence") or {}
        if (not actor.get("species_id") or actor.get("status")!="confirmed"
                or not actor.get("geometry_verified") or actor.get("clipped") or actor.get("occluded")
                or actor.get("safe_body_virtual") or actor.get("bubble_owner")
                or evidence.get("partial_hud") or evidence.get("shape_constraint")
                or not evidence.get("pose_source_sha256") or not evidence.get("calibration")
                or evidence.get("silhouette_iou",0)<.78 or evidence.get("margin",0)<.10
                or evidence.get("body_palette",0)<.70):
            return False
        ratios=actor.get("size_ratio")
        box=actor.get("bbox_reference")
        return bool(box and ratios and len(ratios)==2 and all(.85<=r<=1.15 for r in ratios)
                    and not any(species._overlap(box,rect)>0 for rect in geo.HUD_NATIVE[2:]))

    def home_pair(self, engine, first, frame, current):
        """Additional evidence for the existing Snorlax-plus-helper condition.

        Read fresh pixels twice at the end of a completed route. No movement,
        identity persistence, targeting, or change to the lap ledger.
        """
        if (not ready(first) or not ready(current) or first.scene_key!=current.scene_key
                or not first.home_snorlax or not current.home_snorlax or first is current
                or np.shares_memory(first.image,current.image)
                or any(v.targets or v.reframe_bubbles or v.unresolved_bubbles or v.observed_drops
                       or v.top_overlay or getattr(v,"offscreen_drops",()) for v in (first,current))
                or not self.recent or self.recent[0]!=first.scene_key or self.recent[1]!=engine.cycle_id
                or self.recent[3] is not getattr(first,"_field_actors",None)
                or self.io.manual_wait or not self.io.owns_input
                or self.io.input_serial != getattr(engine,"latest_input_serial",None)):
            return
        left=getattr(first,"_source_mono",None)
        right=getattr(current,"_source_mono",None)
        before=getattr(first,"_source_frame",lambda:None)()
        if (not left or not right or not 0<right-left<=5 or not 0<=time.monotonic()-right<=5
                or before is None or before is frame or getattr(current,"_source_frame",lambda:None)() is not frame):
            return
        old=[a for a in getattr(first,"_field_actors",()) if self._home_body(a)]
        zoom=getattr(first,"_field_camera",(None,None))[0]
        if (not old or not zoom or not engine._collect_stationary(first,current)
                or not all(engine.vision._home_roles(v.image,(),skip_helper=True)['snorlax']
                           for v in (first,current))):
            return
        z,_=_inherited(current,first) or _camera(getattr(engine,'camera',None),current)
        if not z or abs(z/zoom-1)>.005:
            return
        seen=species.describe(current,z,self.viewport())
        for a in old:
            box=a["bbox_reference"]
            possible=[b for b in seen if b.get("bbox_reference")
                      and species._overlap(b["bbox_reference"],box)>=.7]
            if len(possible)!=1:
                continue
            b=possible[0]
            if (not self._home_body(b) or b["species_id"]!=a["species_id"]
                    or b["pose"]!=a["pose"]
                    or any(a.get(k) and b.get(k) and a[k]!=b[k] for k in ("form_id","variant"))
                    or max(abs(x-y) for x,y in zip(box,b["bbox_reference"]))>37
                    or sum(species._overlap(t["bbox_reference"],b["bbox_reference"])>=.7 for t in old)!=1):
                continue
            if not 0<=time.monotonic()-right<=5 or self.io.input_serial!=engine.latest_input_serial:
                return
            proof=self.io.evidence(before,"camp-helper-first")
            self._record("return_pair",first=proof,first_actor=_brief(a),second_actor=_brief(b),
                         scene=first.scene_key,observed_mono=[left,right],snorlax_frames=2,
                         work_sha256=[_pixels(first),_pixels(current)])
            return species.name(b)

    def _identifier(self):
        self.serial += 1
        return f"view-{self.prefix}-{self.serial}"

    def _link(self, actors, scene, cycle, now):
        prev = self.recent
        earlier = prev[3] if prev and prev[:2] == (scene,cycle) and 0 < now-prev[2] <= 15 else ()
        def nearby(a,b):
            p,q = a.get("core_reference"),b.get("core_reference")
            return (p and q and a["species_id"] and a["species_id"] == b["species_id"]
                    and math.dist(p,q) <= 56 and species._overlap(a["bbox_reference"],b["bbox_reference"]) >= .55)
        for row in actors:
            prior = [o for o in earlier if nearby(row,o)]
            if len(prior) == 1 and sum(bool(nearby(o,prior[0])) for o in actors) == 1:
                row["target_id"] = prior[0]["target_id"]
            else:
                row["target_id"] = self._identifier()
            row["display_name"] = species.name(row)
        self.recent = (scene,cycle,now,actors)

    def field(self, view, camera, cycle):
        if not ready(view):
            self.recent = None
            return
        start = time.perf_counter()
        stamp = time.monotonic()
        size = self.viewport()
        if camera and camera.env.get("scene")==view.scene_key:
            calibrate_local(camera)
        z,proof = _camera(camera,view)
        measured = time.perf_counter()
        actors = species.describe(view,z,size)
        self._link(actors,view.scene_key,cycle,stamp)
        view._field_token = self._identifier()
        view._field_camera = (z,proof)
        view._field_actors = actors
        self._record("field", frame=view._field_token, cycle=cycle, work_sha256=_pixels(view),
                     capture_mono=getattr(view,"_source_mono",None), scene=view.scene_key,
                     zoom=z, terrain=proof, actors=actors, camera_ms=round((measured-start)*1000,2),
                     recognition_ms=round((time.perf_counter()-measured)*1000,2))

    def pair(self, first, current):
        inherited = _inherited(current,first)
        if inherited:
            current._field_camera = inherited
            current._field_token = getattr(first,"_field_token",None)

    @staticmethod
    def _lower_outline(actor, target):
        if (not actor or not actor.get("species_id") or target.kind!="help" or not target.bubble
                or not target.owner_box or not actor.get("geometry_verified") or actor.get("occluded")
                or actor.get("clipped") or actor["evidence"].get("silhouette_iou",0)<.78
                or not actor["evidence"].get("pose_source_sha256")
                or not actor["evidence"].get("calibration")
                or not all(.86<=v<=1.14 for v in actor["size_ratio"])):
            return None
        l,t,r,b=actor["bbox_reference"]
        owner=_box(target.owner_box)
        x,y=geo.to_native(target.point)
        if not (l<x<r and t<y<b and b>owner[3] and species._overlap((l,t,r,b),owner)>.67):
            return None
        return (*geo.to_virtual((l,t)),*geo.to_virtual((r,b)))

    def lower_pair(self, engine, first, view, target):
        """Supplement only a short torso box. No change to the bubble owner."""
        if (target.kind!="help" or not target.bubble or not target.owner_box or first is view
                or not ready(first) or not ready(view) or first.scene_key!=view.scene_key
                or not getattr(first,"_field_actors",None) or np.shares_memory(first.image,view.image)):
            return None
        previous=engine._same_harvest(target,view,first)
        if not previous or not previous.bubble or math.dist(previous.bubble,target.bubble)>30:
            return None
        hits=[q for q in first._field_actors if q["safe_body_virtual"]==list(previous.point)
              and q["bubble"]==list(previous.bubble) and q["bubble_owner"]=="help"]
        if len(hits)!=1:
            return None
        earlier=hits[0]
        box=self._lower_outline(earlier,previous)
        if (not box or not earlier["zoom"] or
                engine._hud_row_side(replace(previous,owner_box=box))!="down" or not engine._collect_stationary(first,view)):
            return None
        current=self.lower_repeat(view,target,earlier)
        if current and engine._hud_row_side(replace(target,owner_box=current[1]))=="down":
            return current

    def lower_repeat(self, view, target, old):
        if not ready(view) or not target or target.kind!="help" or not target.bubble:
            return None
        current,why=local(view,target.point,target.owner_box,old,old["zoom"],self.viewport())
        if why!="measured":
            return None
        box=self._lower_outline(current,target)
        if not box or current["pose"]!=old["pose"] or (
                max(abs(a-b) for a,b in zip(current["bbox_reference"],old["bbox_reference"]))>27
                or abs(current["model_bottom_y"]-old["model_bottom_y"])>15):
            return None
        return current,box

    def bind(self, old, current, target, track, camera):
        """Caller has already verified a unique v34 owner in the actual preflight."""
        self.bound = None
        if target.kind not in species.BODY or not ready(current):
            return
        start = time.perf_counter()
        t = tuple(target.point)
        size = self.viewport()
        if current is old and getattr(current,"_field_camera",None):
            data = current._field_camera
        else:
            data = _inherited(current,old,verified=True) or _camera(camera,current)
        current._field_camera = data
        current._field_token = self._identifier()
        z,proof = data
        prev = self.recent
        old_actor = (_hint(prev[3],t) if prev and prev[0] == current.scene_key
                     and time.monotonic()-prev[2] <= 15 else None)
        box = target.owner_box
        actor,why = local(current,t,box,old_actor,z,size,broad=True)
        if not actor or why in ("different_owner_extent","competing_cores"):
            choices = actor["candidates"] if actor else species._candidates(current.image,t,box)
            actor = species._unknown(t,z,why,choices,box)
        link = None
        if old_actor and why == "measured" and old_actor.get("bbox_reference") and actor.get("bbox_reference"):
            if species._overlap(old_actor["bbox_reference"],actor["bbox_reference"]) >= .61:
                link = old_actor["target_id"]
        actor.update(target_id=track, observation_id=link, safe_body_virtual=list(t),
                     bubble=list(target.bubble) if target.bubble else None,
                     bubble_owner=target.kind, v34_box_virtual=list(box) if box else None)
        actor["display_name"] = species.name(actor)
        self.bound = (track,current._field_token,actor,proof,round(1000*(time.perf_counter()-start),2))

    def bound_actor(self, view, track):
        item = self.bound
        if item and item[:2] == (track,getattr(view,"_field_token",None)):
            return item[2]
        return None

    def receipt(self, view, track, before, after, status, initial=None):
        actor = self.bound_actor(view,track)
        if not actor:
            return None
        tap_proof = vars(view).pop("_tap_proof",None)
        decision = before
        original = None
        basis = "retained_source"
        if tap_proof is not None:
            decision = None
            basis = "preflight_unavailable"
            if tap_proof[:2] == (track,self.bound[1]) and callable(tap_proof[2]):
                decision,original = tap_proof[2]()
                basis = "preflight"
        self._record("harvest", frame=self.bound[1], target_id=track, scene=view.scene_key, actor=actor,
                     terrain=self.bound[3], local_ms=self.bound[4], work_sha256=_pixels(view),
                     before=before, decision_frame=decision, original_frame=original, frame_basis=basis,
                     after=after, first_after_tap=initial, result=status)
        return actor

    def start_rows(self, view, body, box, pending, extra, camera, immediate, *, rechecked_zoom=None):
        """Build an advisory plan only after the original tap was acknowledged."""
        from sleep_drop_model import Grid
        source = pending.get("_actor")
        def fallback(reason, veto=False):
            return Grid((),dict(source="v34",reason=reason,veto=veto)), None

        if not (ready(view) and box and source and source.get("target_id") == pending.get("track")
                and pending.get("tap_ack") and pending.get("source") and pending.get("owner_box")
                and pending.get("point") and not pending.get("full_bag_failure")
                and not pending.get("unverified_delivery") and not self.io.manual_wait
                and self.io.owns_input and view.sweep_block is not None):
            return fallback("no_acknowledged_body_or_mask")
        if pending.get("skill_only") or pending.get("needs_new_owner") or pending.get("owner_checks"):
            # The existing two inspection proofs pin the entire v34 plan.
            return fallback("pinned_two_view_proof")
        before = pending.get("view")
        if not ready(before) or before.scene_key != view.scene_key:
            return fallback("no_same_scene_binding")
        if not source.get("species_id") or not source.get("safe_body_virtual"):
            return fallback("appearance_unconfirmed")
        if source["safe_body_virtual"] != list(pending["point"]) or source["bubble_owner"] != "help":
            return fallback("different_tap",True)
        # The immediate caller passed _collect_stationary. A later camera
        # transition needs its own measured terrain and a new local contour.
        if immediate:
            zoom = source["zoom"]
        elif rechecked_zoom is not None:
            zoom = rechecked_zoom
        else:
            zoom = getattr(view,"_field_camera",(None,None))[0]
            if not zoom:
                zoom,_ = _camera(camera,view)
        if not zoom:
            return fallback("unknown_absolute_scale")
        rivals = [t for t in view.targets if t.kind in species.BODY and math.dist(t.point,body) <= 90]
        if len(rivals)>1 or any(t.label != pending["label"] for t in rivals):
            return fallback("competing_owner",True)
        actor,why = local(view,body,box,source,zoom,self.viewport())
        if why != "measured":
            return fallback(why,why in ("competing_cores","different_owner","form_conflict","different_owner_extent"))
        # A second independent pose may differ from the standing pose. The
        # actual bound core, projected owner and fresh support have to agree.
        actor["target_id"] = pending["track"]
        if not actor.get("geometry_verified"):
            return fallback("current_contour_partial_or_uncalibrated")
        if source.get("form_id") != actor.get("form_id"):
            actor["form_id"] = None
        if actor.get("variant") != source.get("variant"):
            actor["variant"] = None
        actor["display_name"] = species.name(actor)
        grid = drops.propose(reference.drop_rules(),actor,zoom,skill=bool(
                              pending.get("skill") or pending.get("declared_skill")),drops=extra)
        if grid.points and not immediate:
            grid = drops.return_grid(view,source,actor,pending,grid)
        return grid, actor if grid.points else None

    def verify_rows(self, current, active, points):
        """A further veto. This code cannot clear the v34 masks or a canvas veto."""
        if not ready(current) or current.scene_key != active["scene"] or not points:
            return "營地或場景未核實"
        body,box,actor = active["body"],active["box"],active["actor"]
        if active["view"] is current:
            current_actor = actor
        else:
            current_actor,reason = local(current,body,box,actor,actor["zoom"],self.viewport())
            if reason != "measured":
                return "新圖未能核實同一個完整身體 " + reason
            if not current_actor["geometry_verified"]:
                detail = ("current_contour_clipped" if current_actor.get("clipped") else
                          "current_contour_occluded" if current_actor.get("occluded") else
                          "current_geometry_unverified")
                return "新圖未能核實同一個完整身體 " + detail
            if (abs(current_actor["center_x"]-actor["center_x"]) > min(42,actor["width"]*.12)
                    or abs(current_actor["model_bottom_y"]-actor["model_bottom_y"]) >
                       min(44,actor["height"]*.15)
                    or species._overlap(current_actor["bbox_reference"],actor["bbox_reference"]) < .72
                    or current_actor["pose"] != actor["pose"]):
                return "幫手已移動或姿態改變"
        if any(geo.to_native(p)[1] <= current_actor["model_bottom_y"] for p in points):
            return "剩餘連點已進入當前身體"
        if sum(t.kind in species.BODY and math.dist(t.point,body)<90 for t in current.targets)>1:
            return "新圖有多個競爭目標"
        return None

    def rows_evidence(self, pending, info, frame, view, points, delivered, duration, diagnostic=None):
        # No extra capture. Write an already acquired decision frame only
        # after the whole attempt exits the time-critical dispatch loop.
        path = original = None
        if diagnostic:
            path,original = diagnostic()
        elif (ready(view) and self.io.native_for(frame) is not None
                and any(pair[0] is frame for pair in self.io.frames)):
            path = self.io.evidence(frame,"rows-start")
        self._record("rows",target_id=pending["track"],ack=pending["tap_ack"],
                     scene=view.scene_key,attempt=pending.get("redo_count",0),
                     before=pending.get("source"),first_after_tap=path if info.get("immediate") else None,
                     decision_frame=path,original_frame=original,plan=info,
                     work_sha256=_pixels(view),points=points,delivered=delivered,
                     elapsed_ms=round(1000*duration,2))
        return path


def short(actor):
    return _brief(actor) if actor else None


def refresh_zoom(active, fit, base, current):
    # The caller has already proved a stationary live pair with distributed
    # landmarks. This step can only derive a scale, never a location or ID.
    if (not fit or active.get("immediate") is not False or active.get("view") is not base
            or base is current or not ready(base) or not ready(current)
            or active.get("scene")!=base.scene_key or current.scene_key!=base.scene_key
            or any(getattr(t,"top_overlay",False) or getattr(t,"_historical_view",False)
                   for t in (base,current))):
        return None
    actor=active.get("actor") or {}
    if (not actor.get("geometry_verified") or not active.get("track")
            or actor.get("target_id")!=active["track"]):
        return None
    z=actor.get("zoom")
    scale=fit.get("scale")
    if (not all(type(k) in (int,float) and math.isfinite(k) for k in
                (z,scale,fit.get("dx"),fit.get("dy")))
            or not .66<=z<=1.35 or abs(scale-1)>.004 or abs(fit["dx"])>3 or abs(fit["dy"])>4):
        return None
    fresh=z*scale
    independently=getattr(current,"_field_camera",None)
    if independently and independently[0]:
        if not math.isclose(fresh,independently[0],rel_tol=.004):
            return None
        fresh=independently[0]
    return fresh if .66<=fresh<=1.35 else None
