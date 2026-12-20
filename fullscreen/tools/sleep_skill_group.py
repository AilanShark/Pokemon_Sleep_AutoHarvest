"""Independent visual corroboration for the first return from an identified skill.

Only the current pair supplies any geometry. Neither an earlier model nor
a selected berry can be used as an input point. This function cannot dispatch.
"""
from __future__ import annotations
import math
import cv2
import numpy as np
import sleep_skill_identity as identity
from sleep_vision import reduced
import sleep_geometry as geo
from sleep_field import steady_sweep_ground


def _sight(view, zoom, viewport):
    import sleep_species as species
    if not zoom or not .93 <= zoom <= 1.12 or not geo.landscape_size(viewport):
        return None
    found = species.find(view.image, zoom * geo.WORK[1] / 36, full=True, display_extras=False)
    # This is supplementary evidence of uniqueness for a displaced actor.
    # Normal patrol, name recognition and the standard route do not need five.
    if len(found) != 5:
        return None
    ids, bodies = [], []
    for hit in found:
        sid = hit.get("species_id")
        ev = hit.get("evidence") or {}
        if (not sid or hit.get("status") != "confirmed" or not ev.get("calibration")
                or ev.get("partial_hud") or ev.get("split_banner")
                or hit.get("mask_status") != "visible_color_support"
                or ev.get("silhouette_iou", 0) < .69 or hit["score"] < .76):
            return None
        l,t,r,b = hit["box"]
        if (not (4 < l < r < geo.WORK[0]-4 and 4 < t < b < geo.WORK[1]-4)
                or any(species._overlap(hit["box"], other) > .08 for other in bodies)):
            return None
        bodies.append(hit["box"])
        ids.append(sid)
    if ids.count("282") != 1:
        return None
    subject = found[ids.index("282")]
    ev = subject["evidence"]
    if (ev["silhouette_iou"] < .84 or ev.get("margin",0) < .30
            or min(ev.get("body_palette") or 0, ev.get("face_palette") or 0) < .85):
        return None
    actor = species._measurement(subject, zoom, viewport)
    model = identity.actors(None, view, "gardevoir")
    if (not actor["geometry_verified"] or actor["pose"] != "front"
            or actor["form_id"] != "standard" or len(model) != 1
            or not identity._visible(model[0]) or tuple(actor["box_work"]) != model[0].box):
        return None
    return sorted(ids), model[0], subject


def _binding(pending, old, hit):
    actor = pending.get("_actor") or {}
    site, box = pending.get("point"), pending.get("owner_box")
    if (not site or not box or not pending.get("bubble") or not pending.get("track")
            or actor.get("target_id") != pending["track"] or actor.get("species_id") != "282"
            or actor.get("form_id") != "standard" or actor.get("pose") != "front"
            or actor.get("occluded") or actor.get("clipped") or not actor.get("geometry_verified")
            or actor.get("safe_body_virtual") != list(site) or actor.get("bubble_owner") != "help"
            or actor.get("v34_box_virtual") != list(box) or actor.get("bubble") != list(pending["bubble"])
            or tuple(actor.get("box_work") or ()) != old.box):
        return False
    point = reduced(site)
    x,y,r,b = old.box
    i,j = point[0]-x,point[1]-y
    if (not old.contains(point, 3) or abs(i/(r-x)-.5)>.12 or not .22<=j/(b-y)<=.50
            or cv2.distanceTransform(hit["mask"],cv2.DIST_L2,3)[j,i] < 6.):
        return False
    cues = [t for t in pending["view"].targets if t.kind in ("help","candy")
            and old.contains(reduced(t.point),-22)]
    if len(cues)!=1:
        return False
    t = cues[0]
    if (t.kind!="help" or t.label!=pending["label"] or not t.owner_box or not t.bubble
            or math.dist(reduced(t.point),point)>18
            or math.dist(reduced(t.bubble),reduced(pending["bubble"]))>10):
        return False
    for extent in (box,t.owner_box):
        a,c = reduced(extent[:2])
        u,v = reduced(extent[2:])
        if not all(a<=px<u and c<=py<v for px,py in (point,old.core)):
            return False
    return True


def _terrain(old, new, first, second, ratio):
    # Camera evidence is a veto. Fixed features are measured relative to
    # each separately observed silhouette. Never project a historic point.
    match = identity._correspondences(first,second)
    if match is None or not .94<=ratio<=1.06:
        return None
    a,b = match
    if len(a)<70:
        return None
    ow,nw = old.cue[0],new.cue[0]
    if abs(nw/ow-ratio)>.025:
        return None
    for xy in (a,b):
        if (np.count_nonzero(xy[:,0]<.4*geo.WORK[0])<6
                or np.count_nonzero(xy[:,0]>.6*geo.WORK[0])<6
                or np.ptp(xy[:,1])<geo.WORK[1]*.4):
            return None
    u = (a-old.centre)/ow
    v = (b-new.centre)/nw
    use = (np.linalg.norm(u,axis=1)<4.) & (np.linalg.norm(v,axis=1)<4.)
    if (use.sum()<32 or len(np.unique((a[use]//38).astype(int),axis=0))<8
            or min(np.ptp(u[use,0]),np.ptp(v[use,0]))<1.5
            or min(np.ptp(u[use,1]),np.ptp(v[use,1]))<1.5):
        return None
    offsets = v[use]-u[use]
    centre = np.median(offsets,axis=0)
    err = float(np.percentile(np.linalg.norm(offsets-centre,axis=1),90))
    if (not np.isfinite(offsets).all() or err>.04 or abs(centre[0])>.75 or abs(centre[1])>.12):
        return None
    return dict(neighbours=int(use.sum()),total=len(a),relative_shift=centre.round(5).tolist(),
                p90=round(err,5),width_ratio=round(nw/ow,5))


def _nearby_berry(view, model, points):
    # Restrict to a clear and immediately recoverable site. No inferred
    # object, blocked pixel, flight or queued/residual coordinates.
    candidates = []
    for item in view.targets:
        if item.kind!="berry" or not item.label:
            continue
        x,y = reduced(item.point)
        if (model.box[3] < y <= model.box[3]+model.cue[0]*.60
                and abs(x-model.centre[0])<=model.cue[0]*.60
                and any(math.dist(geo.to_native(item.point), geo.to_native(p))<=33 for p in points)):
            candidates.append(item)
    return candidates[0] if len(candidates)==1 else None


def verify(engine, pending, first, last):
    """No partial-row continuation, unverified captions, or historic scenes."""
    from sleep_observations import _camera
    before = pending.get("view")
    if (not before or pending.get("declared_skill")!="沙奈朵" or pending.get("skill") is not True
            or pending.get("label") not in ("helper","gardevoir") or not pending.get("skill_proof")
            or not pending.get("tap_ack") or not pending.get("source")
            or pending["source"]==pending["skill_proof"] or not pending.get("skill_only")
            or any(pending.get(k) for k in ("redo_count","needs_new_owner","partial_sent","completed_native",
                                             "_own_skill_rows","skill_identity_conflict","unverified_delivery",
                                             "full_bag_failure","_pixel_applied"))
            or not getattr(engine.io,"owns_input",False) or getattr(engine.io,"manual_wait",True)
            or not identity.serial_ok(pending,engine.io.input_serial)
            or len({id(before),id(first),id(last)})!=3 or not getattr(engine,"camera",None)
            or not all(identity._clean_scene(v,"greengrass_isle") for v in (before,first,last))
            or any(np.shares_memory(a.image,b.image) or np.array_equal(a.image,b.image)
                   for a,b in ((before,first),(before,last),(first,last)))):
        return None
    if (not all(any(t.kind=="berry" for t in v.targets) for v in (first,last))
            or not engine._collect_stationary(first,last)):
        return None
    # Separate scene fits. Camera changes cannot qualify an old projection.
    zooms = [_camera(engine.camera,v)[0] for v in (before,first,last)]
    if (not all(z and math.isfinite(z) for z in zooms) or abs(zooms[1]-zooms[2])>.003 or not (pending.get("_actor") or {}).get("zoom")
            or abs(zooms[0]-pending["_actor"]["zoom"])>.008):
        return None
    ground = steady_sweep_ground(first,last)
    if not ground:
        return None
    viewport = getattr(engine.io.adapter,"actual",None)
    if not viewport:
        return None
    views = [_sight(v,z,viewport) for v,z in zip((before,first,last),zooms)]
    if not all(views):
        return None
    ids, old, original = views[0]
    if not _binding(pending,old,original):
        return None
    model = views[1][1]
    if (not identity._same_pose(model,views[2][1]) or model.box!=views[2][1].box
            or model.core!=views[2][1].core):
        return None
    body,box = identity._body(model)
    bound = dict(pending,skill_model=model)
    prior = identity._sites(before,[old])
    proof=[]
    berries=[]
    for v,(labels,new,actor),zoom in zip((first,last),views[1:],zooms[1:]):
        if (ids!=labels or not identity.verify_live(engine.vision,v,bound,body,box)
                or actor["variant"]!=original["variant"]):
            return None
        features = _terrain(old,new,prior,identity._sites(v,[new]),zoom/zooms[0])
        if not features:
            return None
        grid = identity._rows(engine,v,pending["label"],new)
        berry = _nearby_berry(v,new,grid) if grid else None
        if not berry or any(t.kind=="berry" for t in (*before.targets,*before.observed_drops)):
            return None
        berries.append(berry)
        pts = [list(x) for x in grid]
        proof.append(dict(method="fresh_skill",species=new.species,body=list(new.core),work_box=list(new.box),
                          neighbourhood=features,steady=ground,independent=pts,plan=pts,
                          verification="complete_visible_group",confirmed=ids,berry=berry.label,
                          drop_virtual=list(berry.point),zoom=zoom))
    if (engine.io.manual_wait or not engine.io.owns_input
            or not identity.serial_ok(pending,engine.io.input_serial)
            or engine.io.adapter.actual!=viewport
            or berries[0].label!=berries[1].label or math.dist(berries[0].point,berries[1].point)>5
            or proof[0]["plan"]!=proof[1]["plan"]
            or math.dist(*(p["neighbourhood"]["relative_shift"] for p in proof))>.035):
        return None
    return dict(point=body,box=box,proof=proof,pose=model)
