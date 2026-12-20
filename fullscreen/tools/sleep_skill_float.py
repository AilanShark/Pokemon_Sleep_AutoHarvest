"""First independent re-identification of an airborne helper after a caption.

Coordinates come exclusively from freshly observed body pixels. A detached
green projection is a consistency check only. The caller must still verify
the row's two texture peaks, current body, all masks, clocks and journal.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import sleep_geometry as geo
import sleep_pose as poses
import sleep_skill_identity as identity
import sleep_species as species
from sleep_field import steady_sweep_ground
from sleep_vision import reduced




def _dense_sites(view,model):
    """Independent work-resolution SIFT on the same fixed terrain.
    Results are normalized only for the standard correspondence filter.
    No pixels from the body, movable cues, centre column or HUD."""
    if not identity._clean_scene(view,"greengrass_isle"):
        return None
    cols,rows=geo.WORK
    terrain=getattr(view,"motion_mask",None)
    if not isinstance(terrain,np.ndarray) or terrain.shape!=(rows,cols):
        return None
    mask=cv2.erode(np.uint8(terrain!=0)*255,np.ones((7,7),np.uint8))
    mask[:,int(cols*400/960):math.ceil(cols*575/960)]=0
    for rect in geo.HUD_NATIVE:
        x,y,r,b=geo.work_box(rect)
        cv2.rectangle(mask,(x-16,y-16),(r+16,b+16),0,-1)
    x,y,r,b=model.box
    cv2.rectangle(mask,(x-18,y-18),(r+18,b+22),0,-1)
    for t in (*view.targets,*view.observed_drops):
        cv2.circle(mask,reduced(t.point),40,0,-1)
        if t.bubble:
            cv2.circle(mask,reduced(t.bubble),40,0,-1)
    for _,pt in view.helpers:
        cv2.circle(mask,reduced(pt),52,0,-1)
    gray=cv2.cvtColor(view.image,cv2.COLOR_BGR2GRAY)
    key,desc=cv2.SIFT_create(nfeatures=4600,contrastThreshold=.012).detectAndCompute(gray,mask)
    if desc is None or len(key)<90:
        return None
    points=np.float32([k.pt for k in key])*np.float32([960/cols,600/rows])
    return points,desc

def _confirm_flanks(before,v,source,actor,sparse):
    """A high-resolution retry is only for thin lateral support, not
    disagreement, unregistered frames, or a changed helper neighbourhood."""
    if not sparse or len(sparse[0])<70:
        return None
    p,q=sparse
    a=p-source.centre
    b=q-actor.centre
    r=np.linalg.norm(a,axis=1)
    s=np.linalg.norm(b,axis=1)
    near=(r>95)&(s>95)&(r<=685)&(s<=685)
    agrees=((a*b).sum(axis=1)>=.96*r*s)&(np.abs(r-s)<=.25*np.minimum(r,s))
    if (near.sum()<32 or not np.all(agrees[near]) or not any(
            min((v[near,0]<-45).sum(),(v[near,0]>45).sum())<2 for v in (a,b))):
        return None
    paired=identity._correspondences(_dense_sites(before,source),_dense_sites(v,actor))
    proof=identity._neighbours(source,actor,paired)
    if (not proof or proof["neighbours"]<32 or proof["neighbours"]!=proof["considered"]
            or proof["total"]<70):
        return None
    return dict(proof,method="work_grid_bilateral",sparse_agreed=int(near.sum()))


def _torso(hit):
    """Sometimes the largest distance-transform peak is an ear. Recover
    a deep central pixel on the SAME visible body component, never the floor.
    The caller has already verified pose, palette, shape and dimensions.
    """
    x,y,r,b=hit["box"]
    m=hit["mask"]
    px,py=hit["point"]
    w,h=r-x,b-y
    if (not isinstance(m,np.ndarray) or m.shape!=(h,w) or min(h,w)<20
            or not x<=px<r or not y<=py<b or not m[py-y,px-x]):
        return None
    if .25<=(py-y)/h<=.70:
        return px,py
    if (not .11<=(py-y)/h<.25 or abs(px-(x+r)*.5)>.20*w):
        return None
    _,labels=cv2.connectedComponents(np.uint8(m!=0))
    main=labels[py-y,px-x]
    if not main or np.count_nonzero(labels==main)<.75*np.count_nonzero(m):
        return None
    keep=np.uint8(labels==main)
    depth=cv2.distanceTransform(np.pad(keep,1),cv2.DIST_L2,3)[1:-1,1:-1]
    ys,xs=np.nonzero(depth>=max(6.,min(w,h)*.08))
    centre=(np.abs(xs-w*.5)<w*.15)&(np.abs(ys-h*.50)<h*.11)
    if centre.sum()<20:
        return None
    xs,ys=xs[centre],ys[centre]
    order=np.argmin((xs-(w-1)*.5)**2+(ys-(h-1)*.5)**2)
    return int(xs[order]+x),int(ys[order]+y)


def _landing(before,first,second,poses,fresh):
    """Use actual stationary berry row only for a detached floating body
    whose original first row would not clear the ground. No transfer to
    ingredients or another scene. The ground point only vetoes unsafe rows.
    """
    if any(q.kind in ("ingredient","berry") for q in (*before.targets,*before.observed_drops)):
        return None
    left,top,right,bottom=fresh.box
    height=bottom-top
    cx=(left+right)*.5
    y=max(h["ground"][1] for _,h in poses)
    original=geo.to_virtual((0,geo.to_native(identity.native(0,bottom))[1]+40))[1]
    if reduced((0,original))[1]>y:
        return None
    snapshots=[]
    for view in (first,second):
        if view.observed_drops or getattr(view,"blocked_sightings",()):
            return None
        drops=[q for q in view.targets if q.kind in ("ingredient","berry")]
        if len(drops)!=2 or any(q.kind!="berry" or not q.label for q in drops):
            return None
        data=sorted((q.point[0],q.point[1],q.label) for q in drops)
        (u,v,a),(j,k,b)=data
        if a!=b or abs(v-k)>18 or not u<identity.native(round(cx),0)[0]<j:
            return None
        for xx,yy,_ in data:
            px,py=reduced((xx,yy))
            if (abs(px-cx)>.50*(right-left) or not y+12<py<=bottom+height
                    or geo.in_hud_native(geo.to_native((xx,yy)),12)):
                return None
        snapshots.append(data)
    if not all(a[2]==b[2] and math.dist(a[:2],b[:2])<=4 for a,b in zip(*snapshots)):
        return None
    end=round(sum(t[1]for t in snapshots[-1])/2)
    start=round((end+identity.native(0,bottom)[1])*.5)
    if reduced((0,start))[1]<=y+3 or end-start<35:
        return None
    return start,end

def _body(view,z,viewport,*,entire):
    if not z or not .68<=z<=1.25 or not viewport or not geo.landscape_size(viewport):
        return None
    ppu=geo.WORK[1]*z/36
    hits=(species.find(view.image,ppu,full=True,display_extras=False) if entire else poses.detect(view.image,ppu))
    named=[h for h in hits if h.get("species_id")=="151"]
    if len(named)!=1:
        return None
    h=named[0]
    ev=h["evidence"]
    floor=h.get("ground")
    if (not floor or h["status"]!="confirmed" or h["form_id"]!="standard"
            or h.get("mask_status")!="visible_color_support" or ev.get("pose")!="front"
            or not ev.get("pose_source_sha256") or not ev.get("calibration")
            or ev.get("silhouette_iou",0)<.72 or ev.get("margin",0)<.25
            or min(ev.get("body_palette") or 0, ev.get("face_palette") or 0)<.86
            or min(ev.get("local",{}).get(k,0) for k in ("warm_core","pink_support"))<.87):
        return None
    obs=species._measurement(h,z,viewport)
    if (not obs["geometry_verified"] or obs["clipped"] or obs["occluded"]
            or not all(.85<=r<=1.15 for r in obs["size_ratio"])):
        return None
    x,y,r,b=h["box"]
    w,hgt=r-x,b-y
    pt=_torso(h)
    if (not pt or not .60<=w/hgt<=1.16 or abs(pt[0]-floor[0])>.22*w
            or not .07*hgt<=floor[1]-b<=.34*hgt or not species._contains(h,pt)
            or not .25<=(pt[1]-y)/hgt<=.70 or species._contains(h,floor)
            or geo.in_hud_native(geo.to_native(identity.native(*floor)),margin=12)):
        return None
    model=identity.Actor("mew",h["box"],pt,(w,"floating_body"))
    if not identity._visible(model):
        return None
    if any(m is not h and species._overlap(m["box"],h["box"])>.04 for m in hits):
        return None
    return model, h


def _source(pending,model,hit):
    actor=pending.get("_actor") or {}
    p=pending.get("point")
    if (not p or not pending.get("bubble") or not pending.get("owner_box")
            or not pending.get("track") or actor.get("target_id")!=pending["track"]
            or actor.get("species_id")!="151" or actor.get("form_id")!="standard"
            or actor.get("safe_body_virtual")!=list(p) or actor.get("bubble_owner")!="help"
            or actor.get("bubble")!=list(pending["bubble"])
            or actor.get("v34_box_virtual")!=list(pending["owner_box"])
            or actor.get("occluded") or actor.get("clipped") or not actor.get("geometry_verified")
            or not actor.get("floating") or tuple(actor.get("box_work") or ())!=model.box):
        return False
    point=reduced(p)
    l,t,r,b=model.box
    if (not model.contains(point,3) or not species._contains(hit,point)
            or abs(point[0]-model.core[0])>(r-l)*.16
            or cv2.distanceTransform(hit["mask"],cv2.DIST_L2,3)[point[1]-t,point[0]-l]<6.):
        return False
    cues=[q for q in pending["view"].targets if q.kind in ("help","candy")
          and model.contains(reduced(q.point),-22)]
    if len(cues)!=1:
        return False
    cue=cues[0]
    if (cue.kind!="help" or cue.label!=pending["label"] or not cue.owner_box or not cue.bubble
            or math.dist(reduced(cue.point),point)>18
            or math.dist(reduced(cue.bubble),reduced(pending["bubble"]))>10):
        return False
    for box in (cue.owner_box,pending["owner_box"]):
        x,y=reduced(box[:2])
        u,v=reduced(box[2:])
        if not all(x<=a<u and y<=c<v for a,c in (point,model.core)):
            return False
    return True


def _alone(v,model):
    return (not any(t.kind in ("help","candy") and model.contains(reduced(t.point),-22)
                    for t in v.targets)
            and not any(model.contains(reduced(pt),-55) for _,pt in v.unresolved_bubble_points)
            and not any(model.contains(reduced(pt),-55) for _,pt,_ in v.reframe_bubbles)
            and not any(model.contains(reduced(pt),-22) and
                        (name!="mew" or math.dist(reduced(pt),model.core)>14) for name,pt in v.helpers))


def _floating_pair(a,b):
    first,x=a
    second,y=b
    if (x["variant"]!=y["variant"] or not all(species._contains(h,m.core)
            for h,m in ((x,second),(y,first))) or math.dist(first.core,second.core)>6.
            or math.dist(x["ground"],y["ground"])>4.
            or any(abs(p-q)>limit for p,q,limit in zip(first.box,second.box,(4,5,4,5)))):
        return None
    box=tuple(fn(p,q) for p,q,fn in zip(first.box,second.box,(min,min,max,max)))
    if min(x["ground"][1],y["ground"][1])<=box[3]:
        return None
    return identity.Actor("mew",box,second.core,(box[2]-box[0],"floating_body"))


def verify(e,pending,first,last):
    from sleep_observations import _camera
    before=pending.get("view")
    if (not before or pending.get("declared_skill")!="夢幻" or pending.get("skill") is not True
            or pending.get("label") not in ("helper","mew") or not pending.get("skill_only")
            or not pending.get("skill_proof") or not pending.get("tap_ack")
            or not pending.get("source") or pending["source"]==pending["skill_proof"]
            or any(pending.get(k) for k in ("redo_count","needs_new_owner","partial_sent","completed_native",
                        "_own_skill_rows","skill_identity_conflict","unverified_delivery","full_bag_failure","_pixel_applied"))
            or not getattr(e,"camera",None) or not e.io.owns_input or e.io.manual_wait
            or not identity.serial_ok(pending,e.io.input_serial)
            or not all(identity._clean_scene(v,"greengrass_isle") for v in (before,first,last))
            or any(np.shares_memory(a.image,b.image) or np.array_equal(a.image,b.image)
                   for a,b in ((before,first),(before,last),(first,last)))
            or not e._collect_stationary(first,last)):
        return None
    steady=steady_sweep_ground(first,last)
    if not steady:
        return None
    viewport=getattr(e.io.adapter,"actual",None)
    views=(before,first,last)
    z=[_camera(e.camera,v)[0] for v in views]
    if (not all(z) or abs(z[1]-z[2])>.003 or not (pending.get("_actor")or{}).get("zoom")
            or abs(z[0]-pending["_actor"]["zoom"])>.008):
        return None
    sets=[_body(v,s,viewport,entire=True) for v,s in zip(views,z)]
    if not all(sets):
        return None
    source,ha=sets[0]
    if not _source(pending,source,ha):
        return None
    fresh=_floating_pair(sets[1],sets[2])
    if not fresh:
        return None
    landing=_landing(before,first,last,sets[1:],fresh)
    if landing:
        fresh=identity.Actor("mew",fresh.box,fresh.core,(*fresh.cue,landing))
    reference=identity._sites(before,[source])
    proof=[]
    for v,(actor,h),zoom in zip(views[1:],sets[1:],z[1:]):
        if (not _alone(v,actor) or not _alone(v,fresh) or h["variant"]!=ha["variant"]
                or not species._contains(h,fresh.core)):
            return None
        # The unchanged v34 static-neighbour test is mandatory for EACH
        # post-skill image. No transform is used to derive any contact point.
        matches=identity._correspondences(reference,identity._sites(v,[actor]))
        terrain=identity._neighbours(source,actor,matches)
        if not terrain and landing:
            terrain=_confirm_flanks(before,v,source,actor,matches)
        if landing:
            actor=identity.Actor("mew",actor.box,actor.core,(*actor.cue,landing))
        independent=identity._rows(e,v,pending["label"],actor)
        plan=identity._rows(e,v,pending["label"],fresh)
        if (not terrain or not independent or not plan
                or min(reduced(pt)[1] for pt in plan)<=h["ground"][1]):
            return None
        proof.append(dict(method="fresh_skill",species="mew",body=list(actor.core),work_box=list(actor.box),
                          neighbourhood=terrain,steady=steady,independent=[list(q) for q in independent],
                          plan=[list(q) for q in plan],verification="floating_body",zoom=zoom,
                          ground_work=list(h["ground"]),variant=h["variant"],viewport=list(viewport),
                          landing=list(landing) if landing else None))
    if (proof[0]["plan"]!=proof[1]["plan"] or not identity.serial_ok(pending,e.io.input_serial)
            or not e.io.owns_input or e.io.manual_wait or e.io.adapter.actual!=viewport):
        return None
    point,box=identity._body(fresh)
    return dict(point=point,box=box,proof=proof,pose=fresh)


def current(v,pending,saved):
    """Further veto after the normal live terrain and texture checks."""
    checks=pending.get("owner_checks") or []
    if (len(checks)!=2 or pending.get("declared_skill")!="夢幻" or saved.species!="mew"
            or not all(k.get("verification")=="floating_body" for k in checks)):
        return None
    info=checks[1]
    found=_body(v,info["zoom"],info["viewport"],entire=False)
    if not found:
        return None
    actor,h=found
    if (not _alone(v,saved) or not _alone(v,actor) or h["variant"]!=info["variant"]
            or not species._contains(h,saved.core) or math.dist(saved.core,actor.core)>4.
            or math.dist(h["ground"],info["ground_work"])>4.
            or max(abs(a-b) for a,b in zip(saved.box,actor.box))>5
            or actor.box[3]>saved.box[3] or h["ground"][1]<=saved.box[3]
            or any(reduced(p)[1]<=h["ground"][1] for p in info["plan"])):
        return None
    return dict(method="fresh_floating_body",species="mew",box=list(actor.box),core=list(actor.core))
