"""Additional skill identity evidence for a verified upper torso and hem.

No input, scene changes, pre-skill projections or control state are issued
here. The normal skill receipt, deadlines and row gates remain mandatory.
"""
import math

import numpy as np

import sleep_field as field
import sleep_observations as book
import sleep_pose as poses
import sleep_skill_identity as identity
from sleep_skill_group import _binding
from sleep_vision import reduced


def _profile(view):
    if not identity._clean_scene(view,"greengrass_isle") or getattr(view,"illumination",None):
        return None
    models=identity._gardevoir(view)
    if len(models)!=1 or not identity._visible(models[0]):
        return None
    found=[m for m in poses.detect(view.image) if m["species_id"]=="282"]
    if len(found)!=1:
        return None
    hit=found[0]
    ev=hit["evidence"]
    if (hit.get("status")!="confirmed" or hit.get("form_id")!="standard"
            or hit.get("box")!=models[0].box or ev.get("pose")!="front"
            or ev.get("partial_hud") or not ev.get("calibration")
            or ev.get("silhouette_iou",0)<.88 or ev.get("margin",0)<.36
            or min(ev.get("face_palette") or 0,ev.get("body_palette") or 0)<.88):
        return None
    return models[0],hit


def _same_hem(a,b):
    # Arm and skirt edges may breathe. The bright foreground of the upper
    # body and the foot line must be stable independently on both frames.
    width=min(a.cue[0],b.cue[0])
    return (a.species==b.species=="gardevoir" and a.box[3]==b.box[3]
            and abs(a.box[1]-b.box[1])<=2 and abs(a.cue[0]-b.cue[0])<=3
            and math.dist(a.core,b.core)<=6 and math.dist(a.centre,b.centre)<=.065*width
            and max(abs(x-y) for x,y in zip(a.box,b.box))<=.08*width)


def _empty_owner_area(view,m):
    return not (any(t.kind in ("help","candy") and m.contains(reduced(t.point),-22)
                    for t in view.targets)
                or any(m.contains(reduced(pt),-55) for _,pt in view.unresolved_bubble_points)
                or any(m.contains(reduced(pt),-55) for _,pt,_ in view.reframe_bubbles)
                or any(m.contains(reduced(p),-22) and
                       (name!="gardevoir" or math.dist(reduced(p),m.core)>14) for name,p in view.helpers))


def _berries(view,model):
    # A pair in the new views corroborates stable ground. Neither centroid
    # is used as a body landmark or as a replacement row point.
    result=[]
    for t in view.targets:
        if t.kind!="berry" or t.label!="magoberry":
            continue
        x,y=reduced(t.point)
        if (model.box[3]<y<=model.box[3]+model.cue[0]*.6
                and abs(x-model.centre[0])<=model.cue[0]*.6):
            result.append(tuple(t.point))
    result.sort()
    if len(result)==2 and math.dist(*result)>50:
        return result
    return None


def verify(engine,p,a,b):
    old=p.get("view")
    actor=p.get("_actor") or {}
    io=engine.io
    if (p.get("declared_skill")!="沙奈朵" or p.get("skill") is not True
            or p.get("label") not in ("helper","gardevoir") or not p.get("skill_only")
            or not p.get("skill_proof") or not p.get("source") or p["source"]==p["skill_proof"]
            or not p.get("tap_ack") or not p.get("track") or not old
            or not getattr(io,"owns_input",False) or getattr(io,"manual_wait",True)
            or not getattr(getattr(io,"adapter",None),"landscape",False)
            or not identity.serial_ok(p,getattr(io,"input_serial",None))
            or not getattr(engine,"camera",None) or not getattr(engine,"observations",None)
            or any(p.get(k) for k in ("partial_sent","needs_new_owner","redo_count","completed_native",
                       "skill_identity_conflict","full_bag_failure","unverified_delivery","_own_skill_rows",
                       "_pixel_applied","owner_checks"))
            or actor.get("status")!="confirmed" or actor.get("variant")=="shiny"
            or not getattr(old,"_field_token",None)
            or engine.observations.bound_actor(old,p["track"]) is not actor
            or not all(identity._clean_scene(v,"greengrass_isle") for v in (old,a,b))
            or any(t.kind=="berry" for t in (*old.targets,*old.observed_drops))
            or any(np.shares_memory(x.image,y.image) or np.array_equal(x.image,y.image)
                   for x,y in ((old,a),(old,b),(a,b)))
            or not all(sum(t.kind=="berry" and t.label=="magoberry" for t in v.targets)>=2 for v in (a,b))
            or not engine._collect_stationary(a,b)):
        return None
    src=_profile(old)
    if not src or not _binding(p,*src):
        return None
    original,hit=src
    pt=reduced(p["point"])
    x,y,r,bottom=original.box
    if (not .22<=(pt[1]-y)/(bottom-y)<=.35 or abs(pt[0]-original.centre[0])>.09*(r-x)
            or math.dist(reduced(p["bubble"]),pt)>160):
        return None
    fits=[book._camera(engine.camera,v)[0] for v in (old,a,b)]
    if (not all(z and math.isfinite(z) for z in fits) or not actor.get("zoom")
            or abs(fits[0]-actor["zoom"])>.008 or abs(fits[1]-fits[2])>.003
            or not all(.94<=z/fits[0]<=1.06 for z in fits[1:])):
        return None
    steady=field.steady_sweep_ground(a,b)
    if not steady:
        return None
    sites=identity._sites(old,[original])
    records=[]
    for v,z in zip((a,b),fits[1:]):
        fresh=_profile(v)
        link=identity._one(engine.vision,original,sites,v) if fresh else None
        if not link or link[0]!=fresh[0] or fresh[1].get("variant")!=hit.get("variant"):
            return None
        model,proof=link
        h=model.box[3]-model.box[1]
        berries=_berries(v,model)
        if (proof["neighbours"]<32 or proof["total"]<70 or not berries
                or abs(h/(bottom-y)-z/fits[0])>.018 or abs(model.cue[0]/original.cue[0]-z/fits[0])>.026):
            return None
        plan=identity._rows(engine,v,p["label"],model)
        if not plan or engine._screen_sweep_points(v,plan)!=plan:
            return None
        records.append((model,proof,plan,berries,z))
    m,n=records[0][0],records[1][0]
    if (not _same_hem(m,n)
            or any(math.dist(i,j)>6 for i,j in zip(records[0][3],records[1][3]))):
        return None
    extent=(min(m.box[0],n.box[0]),min(m.box[1],n.box[1]),max(m.box[2],n.box[2]),n.box[3])
    union=identity.Actor("gardevoir",extent,n.core,(n.cue[0],"verified_dress"))
    body,box=identity._body(union)
    output=[]
    for v,(model,terrain,raw,berries,z) in zip((a,b),records):
        pts=identity._rows(engine,v,p["label"],union)
        if (not pts or {q[1] for q in pts}!={q[1] for q in raw}
                or engine._screen_sweep_points(v,pts)!=pts or not _empty_owner_area(v,union)):
            return None
        output.append(dict(method="fresh_skill",verification="upper_torso_two_berries",
                    species=model.species,body=list(model.core),work_box=list(model.box),
                    neighbourhood=terrain,steady=steady,zoom=z,berries=[list(q) for q in berries],
                    independent=[list(q) for q in raw],plan=[list(q) for q in pts]))
    if output[0]["plan"]!=output[1]["plan"]:
        return None
    return dict(point=body,box=box,pose=union,proof=output)


def current(view,p,saved):
    if (p.get("declared_skill")!="沙奈朵" or saved.cue[1]!="verified_dress"
            or p.get("unverified_delivery") or p.get("skill_identity_conflict")
            or len(p.get("owner_checks") or ())!=2):
        return None
    for record in p["owner_checks"]:
        if record.get("verification")!="upper_torso_two_berries":
            return None
    observed=_profile(view)
    if not observed or not _empty_owner_area(view,saved):
        return None
    item=observed[0]
    last=p["owner_checks"][-1]
    measured=identity.Actor("gardevoir",tuple(last["work_box"]),tuple(last["body"]),(saved.cue[0],0))
    if (not _same_hem(measured,item) or item.box[0]<saved.box[0]-3 or item.box[1]<saved.box[1]-3
            or item.box[2]>saved.box[2]+3 or item.box[3]!=saved.box[3]):
        return None
    return dict(method="verified_dress",species=item.species,core=list(item.core),box=list(item.box))
