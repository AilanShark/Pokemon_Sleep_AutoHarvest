"""Fresh post-skill identification of an exposed Shuckle in Greengrass.

The original tap and caption establish the debt. Independent exterior,
interior and landmark observations must bind it to the *fresh* models.
Landmark vectors are used for comparison only. No projected body, camera
anchor, drop, input or edge is returned. This module has no device access.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

import sleep_geometry as geo
import sleep_pose as pose
import sleep_skill_identity as identity
from sleep_field import steady_sweep_ground
from sleep_vision import reduced

TAG = "visible_shell"
SCENE = "greengrass_isle"


def _read(view):
    if not identity._clean_scene(view, SCENE):
        return None
    found = pose.detect(view.image)
    choices = [p for p in found if p.get("species_id") == "213"]
    if len(choices) != 1:
        return None
    hit = choices[0]
    ev = hit.get("evidence") or {}
    local = ev.get("local") or {}
    if (hit.get("status") != "confirmed" or hit.get("form_id") != "standard"
            or hit.get("variant") != "normal" or ev.get("pose") != "front"
            or hit.get("mask_status") != "visible_color_support"
            or ev.get("partial_hud") or ev.get("split_banner") or not ev.get("calibration")
            or not ev.get("pose_source_sha256") or hit.get("score",0) < .88
            or ev.get("silhouette_iou",0) < .88 or ev.get("margin",0) < .28
            or min(ev.get("body_palette") or 0, ev.get("face_palette") or 0) < .85
            or not .14 < local.get("red_shell",0) < .40 or local.get("neck",0) < .10
            or local.get("yellow",0) < .35):
        return None
    x,y,r,b = hit["box"]
    w,h = r-x,b-y
    model = identity.Actor("shuckle", (x,y,r,b), tuple(hit["point"]), (w,TAG))
    mask = hit["mask"]
    if (not identity._visible(model) or not 1.04 <= w/h <= 1.35
            or not (8 < x < r < geo.WORK[0]-8 and 8 < y < b < geo.WORK[1]-8)
            or mask.shape != (h,w) or not mask[model.core[1]-y,model.core[0]-x]):
        return None
    others = []
    for item in found:
        if item is hit:
            continue
        l,t,u,d = item["box"]
        if l < r+5 and x-5 < u and t < b+5 and y-5 < d:
            return None
        others.append(identity.Actor(str(item["species_id"]), (l,t,u,d),
                                     tuple(item["point"]), (u-l,0)))
    return model, hit, others


def _initial(pending, old, hit):
    a = pending.get("_actor") or {}
    box,point,bubble = (pending.get(k) for k in ("owner_box","point","bubble"))
    track = pending.get("track")
    if (not track or not box or not point or not bubble or a.get("target_id") != track
            or a.get("species_id") != "213" or a.get("form_id") != "standard"
            or a.get("variant") != "normal" or a.get("pose") != "front"
            or a.get("status") != "confirmed" or a.get("occluded") or a.get("clipped")
            or a.get("bubble_owner") != "help" or a.get("bubble") != list(bubble)
            or a.get("safe_body_virtual") != list(point) or a.get("v34_box_virtual") != list(box)
            or tuple(a.get("box_work") or ()) != old.box):
        return False
    site = reduced(point)
    x,y,r,b = old.box
    i,j = site[0]-x,site[1]-y
    if (not old.contains(site,3) or not .36 <= i/(r-x) <= .64 or not .40 <= j/(b-y) <= .78
            or cv2.distanceTransform(hit["mask"],cv2.DIST_L2,3)[j,i] < 3.):
        return False
    view = pending["view"]
    local = [t for t in view.targets if t.kind in ("help","candy") and old.contains(reduced(t.point),-22)]
    if len(local) != 1:
        return False
    t = local[0]
    if (t.kind != "help" or t.label != pending["label"] or not t.bubble or not t.owner_box
            or list(t.bubble) != list(bubble) or math.dist(reduced(t.point),site) > 12
            or view.unresolved_bubble_points or view.reframe_bubbles):
        return False
    for rect in (box,t.owner_box):
        l,u = reduced(rect[:2])
        right,foot = reduced(rect[2:])
        if not all(l <= k < right and u <= h < foot for k,h in (site,old.core)):
            return False
    return True


def _clear(view, model):
    return not (any(t.kind in ("candy","help") and model.contains(reduced(t.point),-22) for t in view.targets)
                or view.unresolved_bubble_points or view.reframe_bubbles
                or any(model.contains(reduced(p),-22) and
                       (name!="shuckle" or math.dist(reduced(p),model.core)>14) for name,p in view.helpers))


def _local_geometry(old, live, matches):
    # Compare vectors relative to independent measured centres. Neither
    # their ratio nor the old centre can be used to generate a position.
    proof = identity._neighbours(old,live,matches)
    if not proof or proof["neighbours"] < 24:
        return None
    u,v = matches
    a,b = u-old.centre,v-live.centre
    left,right = np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
    use = (left>95)&(right>95)&(left<=685)&(right<=685)
    if use.sum()<24:
        return None
    z = float(np.median(right[use]/left[use]))
    residual = np.linalg.norm(b[use]-z*a[use],axis=1)
    p80 = float(np.percentile(residual,80))
    sizes = [(live.box[j+2]-live.box[j])/(old.box[j+2]-old.box[j]) for j in (0,1)]
    if (not .92 <= z <= 1.12 or not p80 <= 5 or not float(np.median(residual)) <= 3
            or any(abs(r-z)>.04 for r in sizes)):
        return None
    return dict(proof,relative_scale=round(z,6),residual_p80=round(p80,4),measured_ratios=sizes)

def _same(saved, live):
    return (identity._same_pose(saved,live)
            and max(abs(a-b) for a,b in zip(saved.box,live.box)) <= 3
            and live.box[3] == saved.box[3])


def current(view, pending, saved):
    observed = _read(view)
    if not observed or pending.get("declared_skill")!="壺壺":
        return None
    model,hit,_ = observed
    if not _same(saved,model) or not _clear(view,model):
        return None
    return dict(method="fresh_skill_current",species=model.species,box=list(model.box),
                core=list(model.core),silhouette=hit["evidence"]["silhouette_iou"])


def row_limit(view, saved, xs):
    """Exclude rows near a second helper, including its upper extremities."""
    observed = _read(view)
    if not observed or not _same(saved,observed[0]) or not _clear(view,observed[0]) or not xs:
        return 0
    lo,hi = [reduced((x,0))[0] for x in (min(xs),max(xs))]
    edges = [m.box[1] for m in observed[2] if m.box[3] > saved.box[3]
             and m.box[0] <= hi+8 and lo-8 <= m.box[2]]
    return min(edges,default=geo.WORK[1])-7


def _plan(engine,view,label,model):
    body,box = identity._body(model)
    grid,actual = engine._row_plan(view,label,body,dict(scaled_box=box,skill_model=model))
    native = [tuple(geo.to_native(p)) for p in grid]
    levels = {y for _,y in native}
    if (not actual or tuple(actual)!=box or len(levels)!=2 or len(set(native))!=len(grid)
            or any(y<=geo.to_native(box[2:])[1] or sum(v==y for _,v in native)<2 for y in levels)
            or engine._safe_sweep_points(view,grid)!=grid):
        return None
    from sleep_vision import SWEEP_SPACING
    for y in {v for _,v in grid}:
        xs = sorted(x for x,j in grid if j==y)
        if any(b-a>SWEEP_SPACING for a,b in zip(xs,xs[1:])):
            return None
    return [list(p) for p in grid]


def verify(engine,pending,first,last):
    before = pending.get("view")
    io = engine.io
    size = getattr(io.adapter,"actual",None)
    if (not size or not geo.landscape_size(size) or not getattr(io.adapter,"landscape",False)
            or pending.get("declared_skill")!="壺壺" or pending.get("label") not in ("helper","shuckle")
            or pending.get("skill") is not True or not pending.get("skill_only")
            or not pending.get("source") or not pending.get("skill_proof") or not pending.get("tap_ack")
            or pending["source"]==pending["skill_proof"] or not getattr(engine,"camera",None)
            or any(pending.get(k) for k in ("redo_count","redo","needs_new_owner","partial_sent",
                   "completed_native","_own_skill_rows","skill_identity_conflict","unverified_delivery",
                   "full_bag_failure","_pixel_applied"))
            or io.manual_wait or not io.owns_input or not identity.serial_ok(pending,io.input_serial)
            or len({id(before),id(first),id(last)})!=3
            or not all(identity._clean_scene(v,SCENE) for v in (before,first,last))
            or any(np.shares_memory(a.image,b.image) or np.array_equal(a.image,b.image)
                   for a,b in ((before,first),(before,last),(first,last)))
            or not engine._collect_stationary(first,last)):
        return None
    ground = steady_sweep_ground(first,last)
    if not ground:
        return None
    looks = [_read(v) for v in (before,first,last)]
    if not all(looks):
        return None
    old,origin,others = looks[0]
    model = looks[1][0]
    if (not _initial(pending,old,origin) or model != looks[2][0]
            or looks[1][1]["evidence"]["pose_source_sha256"] != looks[2][1]["evidence"]["pose_source_sha256"]):
        return None
    prior = identity._sites(before,[old,*others])
    proof = []
    for v,(measured,hit,others) in zip((first,last),looks[1:]):
        if not _clear(v,measured):
            return None
        marks = identity._sites(v,[measured,*others])
        verified = _local_geometry(old,measured,identity._correspondences(prior,marks))
        if not verified:
            return None
        grid = _plan(engine,v,pending["label"],measured)
        if not grid:
            return None
        proof.append(dict(method="fresh_skill",species=measured.species,body=list(measured.core),
                     work_box=list(measured.box),neighbourhood=verified,steady=ground,
                     verification=TAG,silhouette=hit["evidence"]["silhouette_iou"],independent=grid,plan=grid))
    if (io.manual_wait or not io.owns_input or not identity.serial_ok(pending,io.input_serial)
            or io.adapter.actual!=size or proof[0]["plan"]!=proof[1]["plan"]
            or abs(proof[0]["neighbourhood"]["relative_scale"]-proof[1]["neighbourhood"]["relative_scale"])>.004):
        return None
    body,box = identity._body(model)
    return dict(point=body,box=box,proof=proof,pose=model)

def _red_alignment(first, last, model):
    """Check the rigid shell in one common window, independently of head motion."""
    l, t, r, b = model.box
    w, h = r-l, b-t
    if not (0 < l < r < geo.WORK[0] and 0 < t < b < geo.WORK[1] and 1.1 <= w/h <= 1.5):
        return None
    masks, centres, ends = [], [], []
    for v in (first, last):
        hue, sat, value = cv2.split(cv2.cvtColor(v.image[t:b,l:r], cv2.COLOR_BGR2HSV))
        red = ((hue < 9) | (hue > 170)) & (sat >= 110) & (value >= 135)
        ys, xs = np.nonzero(red)
        if not .07 <= len(xs)/(w*h) <= .13:
            return None
        if (not .42 <= (np.ptp(xs)+1)/w <= .58 or not .39 <= (np.ptp(ys)+1)/h <= .56
                or not .39 <= xs.mean()/w <= .61 or not .51 <= ys.mean()/h <= .71
                or xs.min() < 3 or xs.max() >= w-3):
            return None
        masks.append(red)
        centres.append((float(xs.mean()), float(ys.mean())))
        ends.append((int(ys.min()),int(ys.max())))
    dx, dy = (b-a for a,b in zip(*centres))
    if ends[0]!=ends[1] or abs(dx)>1 or abs(dy)>.5:
        return None
    # The outer three columns are already known empty. Offsets only test
    # mask overlap. They are never added to the model or to a tap.
    a, b = masks
    iou = max(float((a & q).sum()/(a | q).sum())
              for q in (b, np.roll(b,1,axis=1), np.roll(b,-1,axis=1)))
    if iou < .88:
        return None
    return dict(red_iou=iou, shell_delta=[dx,dy], vertical_extent=list(ends[0]))


def fixed_shell(engine, pending, base, live, body, box, frame, sent, row):
    """Unsent first row only. Confirm the entire existing plan on B and C."""
    from sleep_field import local_row_owner
    p = pending
    actor = p.get("_actor") or {}
    if (not identity.first_row_ready(engine,p,base,live,body,box,frame,sent,row,"shuckle")
            or actor.get("target_id") != p.get("track") or actor.get("species_id") != "213"
            or actor.get("form_id") != "standard" or actor.get("status") != "confirmed"
            or actor.get("variant") != "normal" or actor.get("pose") != "front"
            or actor.get("geometry_verified") is not True or actor.get("bubble_owner") != "help"
            or not p.get("bubble") or actor.get("safe_body_virtual") != list(p.get("point") or ())
            or tuple(actor.get("v34_box_virtual") or ()) != tuple(p.get("owner_box") or ())
            or p["skill_model"].cue[1] == TAG or live.sweep_block is None):
        return None
    owner = local_row_owner(base,live,box,body)
    if (not owner or owner["score"] < .94 or owner["core"] < .97
            or owner["delta"][1] != 0 or abs(owner["delta"][0]) > 2):
        return None
    pose = p["skill_model"]
    alignment = _red_alignment(base,live,pose)
    if not alignment:
        return None
    current = identity.pair(engine,p,base,live,row=row)
    if not current or not identity._same_pose(pose,current["pose"]) or pose.box != current["pose"].box:
        return None
    previous, baseline = p["owner_checks"]
    first, second = current["proof"]
    plan = baseline.get("plan")
    if (not plan or any(v.get("method")!="fresh_skill" or v.get("species")!="shuckle"
                       or v.get("plan")!=plan for v in (previous,baseline,first,second))
            or any(baseline.get(k)!=first[k] for k in ("work_box","body","independent"))
            or tuple(baseline["body"])!=pose.core or list(second["body"])!=list(owner["point"])
            or list(pose.box)!=owner["work_box"]
            or not identity.first_row_ready(engine,p,base,live,body,box,frame,sent,row,"shuckle")):
        return None
    return dict(owner, method="fixed_shell", species="shuckle", alignment=alignment,
                neighbourhood=second["neighbourhood"])
