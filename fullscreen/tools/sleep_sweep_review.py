"""FullScreen current-frame checks for a partially delivered help sweep.

The only actions allowed by this module are to retain the identical suffix
after the original safety checks, or to provide evidence for a fresh search.
No game or state I/O and no target or input coordinates are produced here.
"""
import math

import sleep_field as field
import sleep_geometry as geo
import sleep_observations as book
import sleep_species as species


def _source(p):
    actor = p.get("_actor") or {}
    point = p.get("point")
    box = p.get("owner_box")
    before = p.get("view")
    if (not p.get("track") or not p.get("source") or not p.get("tap_ack")
            or not point or not box or not p.get("bubble") or not book.ready(before)
            or not actor.get("geometry_verified") or actor.get("status") != "confirmed"
            or not actor.get("species_id") or actor.get("target_id") != p["track"]
            or actor.get("bubble_owner") != "help" or actor.get("bubble") != list(p["bubble"])
            or actor.get("safe_body_virtual") != list(point)
            or actor.get("v34_box_virtual") != list(box) or not actor.get("zoom")
            or not actor.get("pose") or actor.get("clipped") or actor.get("occluded")
            or any(p.get(k) for k in ("skill_only","skill_identity_conflict","unverified_delivery",
                                       "full_bag_failure","pixel_unsent","owner_checks"))):
        return None
    helpers = [t for t in before.targets if t.kind in species.BODY and math.dist(t.point,point)<110]
    if len(helpers) != 1:
        return None
    help_t = helpers[0]
    if (help_t.kind != "help" or help_t.label != p["label"] or tuple(help_t.point) != tuple(point)
            or tuple(help_t.bubble or ()) != tuple(p["bubble"]) or tuple(help_t.owner_box or ()) != tuple(box)):
        return None
    return actor


def _active(p, current, source, size):
    point = p["point"]
    if (not book.ready(current) or current.scene_key != p["view"].scene_key
            or current.sweep_block is None
            or any(t.kind in species.BODY and math.dist(t.point,point) < 110 for t in current.targets)
            or any(math.dist(pt,point)<110 for _,pt in current.unresolved_bubble_points)
            or len([pt for _,pt in current.helpers if math.dist(pt,point)<110])>1):
        return None
    actor,reason = book.local(current,point,p["owner_box"],source,source["zoom"],size)
    if (reason != "measured" or not actor or not actor.get("geometry_verified")
            or any(source.get(k)!=actor.get(k) for k in ("species_id","form_id","variant","pose"))
            or actor.get("occluded") or actor.get("clipped")
            or species._overlap(actor["bbox_reference"],source["bbox_reference"]) < .73):
        return None
    return actor


def local_body(p, active, base, current, size):
    """Additional generic-body evidence only after texture AND terrain pass."""
    source = _source(p)
    if (not source or not active or active["view"] is not base or active["track"] != p["track"]
            or p.get("label") != "helper" or tuple(active["body"]) != tuple(p["point"])
            or tuple(active["box"]) != tuple(p["owner_box"]) or p.get("needs_new_owner")
            or p.get("redo_count") or p.get("declared_skill") or p.get("skill")
            or len({id(v.image) for v in (base, current, p["view"])})!=3):
        return None
    checks=[]
    for v in (base,current):
        owner = field.local_row_owner(p["view"],v,p["owner_box"],p["point"])
        if not owner or not _active(p,v,source,size):
            return None
        ground = field.steady_sweep_ground(p["view"],v)
        if not ground:
            return None
        checks.append(dict(owner=owner,terrain=ground))
    return dict(method="three_confirmed_cores",matches=checks)


def same_suffix(p, active, actor, grid, fresh, sent, requested, safe):
    """A small change to the estimate does not move any recorded input.

    Pair BOTH complete plans in order, including the delivered prefix.
    No gaps or duplicated points. Veto a shift of more than four working
    pixels, a changed safety mask, geometry outside the current body span,
    different fallback, or any remaining point inside the fresh model.
    """
    if (not sent or not requested or not active or not _source(p) or not actor or not grid.points
            or any(p.get(k) for k in ("needs_new_owner","redo_count","skill","declared_skill","skill_observed"))
            or active["track"]!=p.get("track")):
        return None
    old = active.get("plan",())
    previous = active["actor"]
    details = grid.details
    if (len(old)!=len(fresh) or tuple(old[:len(sent)])!=tuple(sent)
            or tuple(old[len(sent):len(sent)+len(requested)])!=tuple(requested)
            or len(set(old))!=len(old) or len(set(fresh))!=len(fresh)
            or not actor["geometry_verified"] or actor.get("occluded") or actor.get("clipped")
            or any(actor.get(k)!=previous.get(k) for k in ("species_id","form_id","variant","pose"))
            or details.get("source")!=active.get("basis") or details.get("source")=="v34"
            or details.get("reason")!=active.get("reason")
            or len({y for _,y in old})!=2 or len({y for _,y in fresh})!=2
            or not all(sum(b==y for _,b in side)>=2 for side in (old,fresh) for _,y in side)):
        return None
    if (not math.isclose(previous["zoom"],actor["zoom"],rel_tol=.004)
            or species._overlap(previous["bbox_reference"],actor["bbox_reference"])<.92):
        return None
    width,height=geo.WORK
    dx = max(abs(a[0]-b[0])*width/geo.VIRTUAL[0] for a,b in zip(old,fresh))
    dy = max(abs(a[1]-b[1])*height/geo.VIRTUAL[1] for a,b in zip(old,fresh))
    remaining=list(old[len(sent):])
    if (dx>4 or dy>4 or any(geo.to_native(q)[1]<=actor["model_bottom_y"] for q in remaining)
            or safe(remaining)!=remaining):
        return None
    return dict(method="verified_original_suffix",dx_work=round(dx,3),dy_work=round(dy,3),
                current_plan=[list(q) for q in fresh],already_sent=len(sent),checked=len(remaining))


def partial_review(engine,p,first,view,age,deadline):
    """No positive skill sign, trial already made and old plan refused.

    Require the same actor, the same fixed ground and a completed first row.
    Never use this classification to send anything or infer collection.
    """
    io=engine.io
    count=p.get("partial_sent")
    if (not p.get("_unconfirmed_transition") or p.get("skill") is not True
            or p.get("needs_new_owner") is not True or p.get("canvas_veto") is not True
            or p.get("redo_count")!=1 or type(count) is not int or count<2
            or len(set(p.get("completed_native",())))!=count
            or not 25 < age < deadline or engine.skill_return
            or any(p.get(k) for k in ("_skill_indication","declared_skill","skill_proof",
                       "caption_observed","skill_observed","zoom_evidence"))
            or not getattr(io,"owns_input",False) or getattr(io,"manual_wait",True)
            or not getattr(io.adapter,"landscape",False) or not getattr(engine,"observations",None)):
        return None
    source = _source(p)
    old = p.get("invalid_view")
    if (not source or not book.ready(old)
            or tuple(p.get("invalid_body") or ())!=tuple(p["point"])
            or tuple(p.get("invalid_box") or ())!=tuple(p["owner_box"])):
        return None
    frames=[p["view"],old,first,view]
    if (any(not book.ready(v) for v in frames)
            or len({book._pixels(v) for v in frames})!=len(frames)):
        return None
    size=engine.observations.viewport()
    measured=[_active(p,v,source,size) for v in (old,first,view)]
    if not all(measured):
        return None
    fits=[]
    for a,b in ((0,1),(1,2),(1,3),(2,3)):
        ground=field.steady_sweep_ground(frames[a],frames[b])
        if not ground:
            return None
        fits.append(ground)
    # Only pass identifiers and evidence to the residual queue. No point,
    # direction, camera override, synthetic skill or successful collection.
    return dict(kind="partial_camp_review",serial=io.input_serial,sent=count,
                work_sha256=[book._pixels(v) for v in frames],species_id=source["species_id"],
                ground=fits,viewport=list(size))


def same_delivery(p,proof,row):
    """Match the actual irreversible part of this exact tap before yielding."""
    seen = row.get("frame_check") or {}
    dispatch = (row.get("row_strategy") or {}).get("device_dispatch") or {}
    n=proof["sent"]
    values=row.get("sent_native",[])
    actual=dispatch.get("device_xy",[])
    if (row.get("track")!=p["track"] or row.get("target_id")!=p["track"] or row.get("tap_ack")!=p["tap_ack"]
            or row.get("result")!="INTERRUPTED" or row.get("redo_count")!=0
            or row.get("sent")!=n or type(row.get("planned")) is not int or row["planned"]<=n
            or seen.get("phase")!="pre-row" or seen.get("row")!=2 or seen.get("sent")!=n
            or seen.get("serial_after")!=proof["serial"] or seen.get("serial_before")!=proof["serial"]-n
            or seen.get("complete") is not True or len(seen.get("images",[]))!=2
            or len(values)!=n or len(actual)!=n or dispatch.get("reference_match") is not True
            or dispatch.get("viewport")!=proof["viewport"]
            or not all(isinstance(q,(list,tuple)) and len(q)==2 and all(type(k) is int for k in q)
                       for q in values+actual)):
        return False
    return (len({q[1] for q in values})==1 and len(set(map(tuple,actual)))==n
            and set(map(tuple,values))==set(p["completed_native"])
            and all(tuple(x)==geo.device_point(v,tuple(proof["viewport"])) for v,x in zip(values,actual)))
