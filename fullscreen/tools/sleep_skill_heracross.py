"""Fresh fixed-foot proof for a front-facing Heracross after a main skill.

In the photographed stance the head bobs as the arms fold. Test the two
feet separately from the moving shell. Never apply a shift to a coordinate.
"""
import math

import cv2
import numpy as np


def _landmark(before, after, x, y, w, h, scale):
    pad = round(32 * scale)
    if min(x, y) < pad or x+w+pad > after.shape[1] or y+h+pad > after.shape[0]:
        return None
    template = before[y:y+h, x:x+w]
    if min(w, h) < 18 or cv2.cvtColor(template, cv2.COLOR_BGR2GRAY).std() < 14:
        return None
    field = after[y-pad:y+h+pad, x-pad:x+w+pad]
    scores = cv2.matchTemplate(field, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (xx, yy) = cv2.minMaxLoc(scores)
    ygrid, xgrid = np.ogrid[:scores.shape[0], :scores.shape[1]]
    others = scores[(xgrid-xx)**2 + (ygrid-yy)**2 >= (14*scale)**2]
    if (not math.isfinite(best) or best < .93 or not others.size
            or not float(others.max()) < best - .18):
        return None
    return xx-pad, yy-pad, round(best, 5)


def stance(a, b, left, right):
    """Two separate feet at zero displacement, plus horn, face and abdomen."""
    if (a is b or a.shape != b.shape or np.shares_memory(a, b) or np.array_equal(a, b)
            or left.species != "heracross" or right.species != left.species):
        return None
    x, y, end, foot = left.box
    gap = foot-y-7
    scale = gap / 187
    if (not .90 <= scale <= 1.10 or not 1.15 <= (end-x)/gap <= 1.39
            or right.box[3] != foot or abs(right.box[0]+right.box[2]-x-end) > 2
            or max(abs(t-s) for t,s in zip(left.box, right.box)) > round(9*scale)
            or abs(left.core[0]-right.core[0]) > 2 or math.dist(left.core,right.core)>8):
        return None
    middle = (x+end)//2
    measurements = {}
    for name, base, dx, dy, width, height in (
            ("left", foot-4, -80, -19, 58, 24), ("right", foot-4, 24, -19, 58, 24),
            ("horn", y+3, -30, 0, 60, 57), ("face", y+3, -40, 45, 80, 68),
            ("shell", foot-4, -38, -85, 76, 61)):
        m = _landmark(a,b,middle+round(dx*scale),base+round(dy*scale),
                      round(width*scale),round(height*scale),scale)
        if not m or m[0] != 0 or (name in ("left","right") and m[1] != 0):
            return None
        measurements[name] = m
    ys = [measurements[name][1] for name in ("horn","face","shell")]
    if (max(ys)-min(ys)>1 or max(map(abs,ys))>round(8*scale)
            or abs(right.core[1]-left.core[1]-ys[1])>2
            or abs(right.box[1]-left.box[1]-ys[0])>2):
        return None
    return measurements


def _appearance(view, model):
    import sleep_pose
    l,t,r,b = model.box
    occupants = [v for v in sleep_pose.detect(view.image)
                 if v["species_id"] == "214" and math.dist(
                     ((v["box"][0]+v["box"][2])/2, (v["box"][1]+v["box"][3])/2),
                     model.centre) < 300]
    if len(occupants) != 1:
        return False
    pose = occupants[0]
    return (pose["form_id"] == "standard_female" and pose["status"] == "confirmed"
            and pose["variant"] == "normal" and pose["score"] >= .87
            and tuple(pose["box"]) == (l+3,t+3,r-3,b-4)
            and bool(pose["mask"][model.core[1]-t-3, model.core[0]-l-3]))


def _adjacent(engine, pending, base, live, body, box, frame, sent, row):
    """Provenance and two independent current actors for an unsent first row."""
    import sleep_skill_identity as identity
    if not identity.first_row_ready(engine,pending,base,live,body,box,frame,sent,row,"heracross"):
        return None
    p = pending
    origin = identity._origin(engine.vision,p)
    if not origin:
        return None
    source, group = origin
    sites = identity._sites(p["view"],group)
    a = identity._one(engine.vision,source,sites,base,row)
    b = identity._one(engine.vision,source,sites,live,row)
    if not a or not b:
        return None
    return a,b


def fixed_feet(engine, pending, base, live, body, box, frame, sent, row):
    """Additional evidence only for the *same* two whole rows. No retargeting."""
    import time
    import sleep_skill_identity as identity
    from sleep_loop import PENDING_SWEEP_SECONDS
    linked=_adjacent(engine, pending, base, live, body, box, frame, sent, row)
    if not linked:
        return None
    a,b=linked
    p,io=pending,engine.io
    pose,prior,start=p["skill_model"],p["owner_checks"],p["tap_started"]
    first, second = a[0], b[0]
    if (list(first.box)!=prior[-1]["work_box"] or list(first.core)!=prior[-1]["body"]
            or not _appearance(base,first) or not _appearance(live,second)):
        return None
    movement = stance(base.image,live.image,first,second)
    if not movement:
        return None
    # Derive the envelope from B and C, and require an exact match to the
    # previous envelope. The feet and row heights must agree independently.
    envelope = (min(first.box[0],second.box[0]), min(first.box[1],second.box[1]),
                max(first.box[2],second.box[2]), second.box[3])
    if envelope != pose.box:
        return None
    merged = identity.Actor(second.species, envelope, second.core, second.cue)
    plan = prior[0]["plan"]
    if not plan or plan!=prior[1]["plan"]:
        return None
    for view,actor in ((base,first),(live,second)):
        own = identity._rows(engine,view,p["label"],actor)
        joint = identity._rows(engine,view,p["label"],merged)
        if (not own or not joint or [list(t) for t in joint]!=plan
                or {y for _,y in own}!={y for _,y in joint}):
            return None
    if (not identity.serial_ok(p,io.input_serial) or io.manual_wait or not io.owns_input
            or not 0<=time.monotonic()-start<PENDING_SWEEP_SECONDS):
        return None
    return dict(method="fixed_feet", species=pose.species, core=list(second.core),
                work_box=list(envelope), landmarks=movement, neighbourhood=b[1])


def _body_mask(view, model):
    """Independent, complete front silhouette. No global bbox tolerance."""
    import sleep_pose
    near = [q for q in sleep_pose.detect(view.image)
            if q["species_id"]=="214" and math.dist(model.centre, (
                (q["box"][0]+q["box"][2])/2, (q["box"][1]+q["box"][3])/2)) < 300]
    if len(near)!=1:
        return None
    q = near[0]
    evidence = q["evidence"]
    if (q["status"]!="confirmed" or q["form_id"]!="standard_female"
            or q["variant"]!="normal" or not q["score"] >= .87
            or evidence.get("pose")!="front" or evidence.get("partial_hud") is not False
            or not evidence.get("calibration") or not evidence.get("pose_source_sha256")
            or not evidence.get("silhouette_iou",0)>=.83 or not evidence.get("margin",0)>=.20
            or not evidence.get("body_palette",0)>=.90 or not (evidence.get("face_palette") or 0)>=.90):
        return None
    l,t,r,b = q["box"]
    mask=q["mask"]
    if (not 0<l<r<view.image.shape[1] or not 0<t<b<view.image.shape[0]
            or mask.shape!=(b-t,r-l) or not 1.15<(r-l)/(b-t)<1.39
            or not 168<=b-t<=206 or not (l<model.core[0]<r and t<model.core[1]<b)
            or not mask[model.core[1]-t,model.core[0]-l]
            or not all(np.count_nonzero(part)>=40 for part in np.array_split(mask[-10:],2,axis=1))):
        return None
    return q


def outline_pair(engine, pending, base, live, body, box, frame, sent, row, owner):
    """A nominal one-pixel box difference is not motion evidence.
    Re-measure both complete masks. Only identical body masks and five
    stationary landmarks can support a new conservative two-row plan.
    """
    import time
    import sleep_skill_identity as identity
    from sleep_loop import PENDING_SWEEP_SECONDS
    p=pending
    if (not isinstance(owner,dict) or not owner.get("core",0)>=.98 or not owner.get("score",0)>=.99
            or getattr(engine,"_dynamic_rows",None) or not row
            or not row.bound(engine.vision,base,live)):
        return None
    pose = p.get("skill_model")
    if not pose or pose.species!="heracross":
        return None
    possible=[v for v in row.read(engine.vision,live,"heracross")
              if v.box[:3]==pose.box[:3] and v.box[3]==pose.box[3]+1 and v.core==pose.core]
    if len(possible)!=1:
        return None
    linked = _adjacent(engine,p,base,live,body,box,frame,sent,row)
    if not linked:
        return None
    (old,a), (current,b) = linked
    if (old!=pose or current!=possible[0] or old.cue!=current.cue
            or list(old.core)!=p["owner_checks"][-1]["body"]
            or list(old.box)!=p["owner_checks"][-1]["work_box"]
            or p["owner_checks"][0].get("plan")!=p["owner_checks"][1].get("plan")
            or not p["owner_checks"][0].get("plan")
            or tuple(owner.get("work_box",()))!=pose.box or tuple(owner.get("point",()))!=pose.core):
        return None
    left,right=_body_mask(base,old),_body_mask(live,current)
    if (not left or not right or tuple(left["box"])!=tuple(right["box"])
            or not np.array_equal(left["mask"],right["mask"])
            or np.shares_memory(left["mask"], right["mask"])
            or any(left["evidence"][k]!=right["evidence"][k] for k in ("calibration","pose_source_sha256"))):
        return None
    # The independently measured conservative hull in BOTH frames must
    # equal the entire newly detected actor. Reject any change to the core.
    for q in (left,right):
        l,t,r,bottom=q["box"]
        if (l-3,t-2,r+3,bottom+4)!=current.box:
            return None
    marks=stance(base.image,live.image,current,current)
    if (not marks or any(dx or dy or score<.98 for dx,dy,score in marks.values())
            or not engine._collect_stationary(base,live)):
        return None
    point,new_box=identity._body(current)
    if point!=tuple(body) or new_box[:3]!=tuple(box[:3]) or new_box[3]<=box[3]:
        return None
    proofs=[]
    for v,actor,neighbours in ((base,old,a),(live,current,b)):
        points=identity._rows(engine,v,"heracross",current)
        if (not points or any(identity.geo.to_native(t)==identity.geo.to_native(p["point"]) for t in points)
                or any(identity.geo.to_native(t)[1]<=identity.geo.to_native(new_box[2:])[1]for t in points)):
            return None
        proofs.append(dict(method="fresh_mask",species=current.species,body=list(current.core),
                        detector_box=list(actor.box),work_box=list(current.box),neighbourhood=neighbours,
                        mask_box=list(left["box"]),steady=row.ground(engine.vision,base,live),
                        independent=[list(t)for t in points],plan=[list(t)for t in points],caption=p["skill_proof"]))
    if (proofs[0]["plan"]!=proofs[1]["plan"] or not identity.serial_ok(p,engine.io.input_serial)
            or engine.io.manual_wait or not engine.io.owns_input
            or not 0<=time.monotonic()-p["tap_started"]<PENDING_SWEEP_SECONDS):
        return None
    return (dict(point=point,box=new_box,proof=proofs,pose=current),
            dict(method="identical_body_mask",dx=0,dy=current.box[3]-old.box[3],
                 measurement="detector_bottom",landmarks=marks,pixels=int(np.count_nonzero(left["mask"]))))
