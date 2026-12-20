"""DEC-43. Identify a helper in current camp observations after a proven skill.

This module has no device interface. Models come solely from the pixels in
the supplied View. The pre-tap identity and static neighbourhood are vetoes,
never a source of coordinates. All public geometry here is work pixels.
"""
import math
from dataclasses import dataclass
import cv2
import numpy as np

import sleep_camera as camera
import sleep_geometry as geo
from sleep_vision import WORK, native, reduced

ACTOR = {"蜥蜴王":"sceptile", "赫拉克羅斯":"heracross", "壺壺":"shuckle",
         "快龍":"dragonite", "暴飛龍":"salamence", "夢幻":"mew", "沙奈朵":"gardevoir"}


@dataclass(frozen=True)
class Actor:
    species: str
    box: tuple
    core: tuple
    cue: tuple

    @property
    def centre(self):
        x,y,r,b=self.box
        return ((x+r)/2., (y+b)/2.)

    def contains(self, p, margin=0):
        x,y,r,b=self.box
        return x+margin <= p[0] < r-margin and y+margin <= p[1] < b-margin


def _regions(hsv, low, high, area):
    mask=cv2.inRange(hsv,low,high)
    _,_,rects,_=cv2.connectedComponentsWithStats(mask)
    return [tuple(map(int,v))for v in rects[1:] if v[4]>=area]


def _head_joint(hsv, rect, core, w, sign):
    """Separate a crest touching high foliage using its own light-green plate
    and scarlet lip. Do not cut, shift or extend the sides or foot line.
    All dimensions are measured here, with no previous frame geometry.
    """
    l,t,bw,bh,area=rect
    cx,cy=core
    if not (l>0 and t>0 and l+bw<hsv.shape[1] and t+bh<hsv.shape[0]
            and 4.35<=bw/w<=5.60 and 4.75<bh/w<=6.25
            and 3.15*w<cy-t<=4.70*w and 1.30*w<=t+bh-cy<=1.62*w
            and 7.0*w*w<area<=12*w*w and .30<=((cx-l) if sign>0 else (l+bw-cx))/bw<=.46):
        return None
    patch=hsv[t:t+bh,l:l+bw]
    heads=[r for r in _regions(patch,(55,78,185),(65,134,224),int(.55*w*w))
           if 1.8*w<cy-(t+r[1])<3.1*w]
    if len(heads)!=1:
        return None
    x,y,u,v,n=heads[0]
    if not (1.15*w<=u<=1.34*w and 1.20*w<=v<=1.46*w
            and .38<=n/(u*v)<=.68 and 2.58*w<=cy-(t+y)<=2.78*w
            and .49*w<=-sign*(l+x+u/2-cx)<=.85*w):
        return None
    lips=[r for r in _regions(patch,(163,103,130),(179,255,255),int(.019*w*w))
          if .92*w<cy-(t+r[1])<2.1*w]
    if len(lips)!=1:
        return None
    i,j,a,b,p=lips[0]
    if not (.36*w<=a<=.54*w and .21*w<=b<=.39*w
            and .12<=p/(a*b)<=.33 and 1.31*w<=cy-(t+j+b/2)<=1.58*w
            and abs(i+a/2-(x+u/2))<.18*w and y+.68*v<j<y+v):
        return None
    mask=cv2.inRange(patch,(48,38,65),(69,215,255))
    _,lbl,rects,_=cv2.connectedComponentsWithStats(mask)
    candidates=[z for z,f in enumerate(rects) if z and tuple(f)==(0,0,bw,bh,area)]
    if len(candidates)!=1:
        return None
    m=np.uint8(lbl==candidates[0])
    # Above the forehead midpoint keep only pixels belonging to the measured head.
    _,hl,hr,_=cv2.connectedComponentsWithStats(cv2.inRange(patch,(55,78,185),(65,134,224)))
    plates=[z for z,f in enumerate(hr) if z and tuple(f)==heads[0]]
    if len(plates)!=1 or np.count_nonzero(m[hl==plates[0]])!=n:
        return None
    brow=y+v//2
    m[:brow]*=np.uint8(hl[:brow]==plates[0])
    _,_,trim,_=cv2.connectedComponentsWithStats(m)
    parts=[r for r in trim[1:] if tuple(r[:4])==(0,y,bw,bh-y) and 6.4*w*w<r[4]<9.5*w*w]
    if len(parts)!=1 or np.count_nonzero(m)-parts[0][4]>.1*w*w:
        return None
    return (l,t+y,bw,bh-y,int(parts[0][4]))

def _sceptile(image):
    """Measure the standing green form. The scarlet stripe, neck and paired
    seed bulbs distinguish it from plants, drop piles and other green actors.
    No inherited centre, template location or reference scale is used.
    """
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    stripes=_regions(hsv,(165,105,164),(179,255,255),240)
    seeds=_regions(hsv,(13,145,184),(26,255,255),112)
    bodies=_regions(hsv,(48,38,65),(69,215,255),7600)
    found=[]
    for x,y,w,h,n in stripes:
        if not (35<=w<=89 and .31<=h/w<=.58 and .23<=n/(w*h)<=.70):
            continue
        cx,cy=x+w//2,y+h//2
        local=[(i+u//2,j+v//2) for i,j,u,v,area in seeds
               if .27*w<=u<=.46*w and .27*w<=v<=.46*w and .80<=u/v<=1.20
               and .59<=area/(u*v)<=.90 and abs(i+u//2-cx)<w and cy-1.71*w<j+v//2<cy-.81*w]
        high=[p for p in local if abs(p[0]-cx)<=.13*w and 1.26*w<=cy-p[1]<=1.62*w]
        low=[p for p in local if .28*w<=abs(p[0]-cx)<=.55*w and .94*w<=cy-p[1]<=1.26*w]
        if len(high)!=1 or len(low)!=1 or not .18*w<=low[0][1]-high[0][1]<=.45*w:
            continue
        sign=1 if low[0][0]>cx else -1
        model=[]
        for raw_body in bodies:
            l,t,bw,bh,area=raw_body
            if bh>4.75*w and cy-t>3.15*w:
                split=_head_joint(hsv,raw_body,(cx,cy),w,sign)
                if split is None:
                    continue
                l,t,bw,bh,area=split
            if not (4.0<=bw/w<=6.25 and 3.65<=bh/w<=4.75 and .26<=area/(bw*bh)<=.56
                    and 2.15*w<=cy-t<=3.15*w and 1.14*w<=t+bh-cy<=1.82*w
                    and .24<=((cx-l) if sign>0 else (l+bw-cx))/bw<=.49):
                continue
            # The head/mouth above and the broad dark tail on the bulb side
            # must be present separately. A lone stripe cannot locate a body.
            upper=hsv[t:y-w//2,l:l+bw]
            lips=cv2.inRange(upper,(163,103,130),(179,255,255))
            if sign>0:
                tail=hsv[t:t+bh,cx+int(1.15*w):l+bw]
            else:
                tail=hsv[t:t+bh,l:cx-int(1.15*w)]
            if (not upper.size or not tail.size or cv2.countNonZero(lips)<w*w*.012 or
                    cv2.countNonZero(cv2.inRange(tail,(47,43,60),(73,223,157)))<w*w*.42):
                continue
            model.append(Actor("sceptile",(l,t,l+bw,t+bh),(cx,cy),(w,sign)))
        if len(model)==1:
            found.append(model[0])
    return found


def _gardevoir(view):
    """Current pixels only. A pale caption/HUD must never extend the skirt."""
    import sleep_pose as poses
    if not view or not _clean_scene(view,getattr(view,'scene_key',None)):
        return []
    img=view.image
    choices=[h for h in poses.detect(img) if h["species_id"]=="282"]
    if len(choices)!=1:
        return []
    q=choices[0]
    e=q["evidence"]
    if (q["form_id"]!="standard" or e["pose"]!="front" or e.get("partial_hud")
            or e["silhouette_iou"]<.8 or e["margin"]<.20 or e["body_palette"]<.59
            or (e["face_palette"] or 0)<.50 or not e.get("calibration")):
        return []
    x,y,r,b=q["box"]
    w,h=r-x,b-y
    if not (.60<w/h<.86 and 130<=h<=340):
        return []
    for rect in geo.HUD_NATIVE[2:]:
        l,t,u,v=geo.work_box(rect)
        if max(0,min(r,u)-max(l,x))*max(0,min(b,v)-max(t,y))>.018*w*h:
            return []
    # Torso, distinct from a dress hem. Check the material at this very
    # point and later require both independently detected bubble boxes.
    a,z=round(h*.25),round(h*.57)
    d,i,j=poses._depth(q["mask"][a:z])
    if d<6 or abs(i-w/2)>.15*w or not q["mask"][a+j,i]:
        return []
    return [Actor("gardevoir",q["box"],(x+i,y+a+j),(w,0))]


def actors(vision,view,species):
    if species=="gardevoir":
        return _gardevoir(view)
    if species=="sceptile":
        return _sceptile(view.image)
    if species not in ACTOR.values():
        return []
    # Retain the normal detector and require its independently emitted helper.
    out=[]
    for obj in vision._objects(view.image,view.scene_key,roles={"helper"}):
        if obj.role!="helper" or obj.label!=species:
            continue
        matches=[p for name,p in view.helpers if name==species and tuple(reduced(p))==tuple(obj.point)]
        if len(matches)!=1:
            continue
        l,t,r,b=map(int,obj.box)
        model=Actor(species,(l,t,r,b),tuple(map(int,obj.point)),(r-l,0))
        if min(r-l,b-t)>=24 and model.contains(model.core,3):
            out.append(model)
    return out

class RowScan:
    """One synchronous, unsent DEC-48 preflight. Never store on engine or View.

    Extract each fresh image separately. The terrain and identity masks are
    different, but can filter the same raw descriptors. Both the old-envelope
    veto and new two-row verification see the same complete list of actors.
    """
    def __init__(self,vision,first,second):
        self.vision=vision
        self.views=(first,second)
        self.images=(first.image,second.image)
        self.masks=(first.motion_mask,second.motion_mask)
        self.features={}
        self.models={}

    def bound(self,vision,first,second):
        return (vision is self.vision and first is self.views[0] and second is self.views[1]
                and first is not second and all(v.image is image and v.motion_mask is mask
                    for v,image,mask in zip(self.views,self.images,self.masks)))

    def wide(self,view):
        if not self.bound(self.vision,*self.views) or not any(view is v for v in self.views):
            return camera.features(view.image,wide=True)
        key=id(view)
        if key not in self.features:
            self.features[key]=camera.features(view.image,wide=True)
        return self.features[key]

    def ground(self,vision,first,second):
        from sleep_field import steady_sweep_ground
        if not self.bound(vision,first,second):
            return None
        if not hasattr(self,'_ground'):
            self._ground=steady_sweep_ground(first,second,_wide=self.wide)
        return self._ground

    def read(self,vision,view,species):
        if not self.bound(vision,*self.views) or not any(view is v for v in self.views):
            return ()
        key=(id(view),species)
        if key not in self.models:
            self.models[key]=tuple(actors(vision,view,species))
        return self.models[key]


def _sites(view, models, row=None):
    mask=view.motion_mask
    if not isinstance(mask,np.ndarray) or mask.shape!=view.image.shape[:2]:
        return None
    points,desc=row.wide(view) if row is not None else camera.features(view.image,wide=True)
    if desc is None or len(points)<36:
        return None
    allow=cv2.erode(np.uint8(mask!=0),np.ones((5,5),np.uint8))
    for m in models:
        x,y,r,b=m.box
        cv2.rectangle(allow,(x-14,y-15),(r+14,b+18),0,-1)
    for t in (*view.targets,*view.observed_drops):
        cv2.circle(allow,reduced(t.point),36,0,-1)
        if t.bubble:
            cv2.circle(allow,reduced(t.bubble),36,0,-1)
    x,y=np.floor(points*np.array(WORK)/[960,600]).astype(int).T
    ok=allow[np.clip(y,0,WORK[1]-1),np.clip(x,0,WORK[0]-1)]!=0
    if ok.sum()<32:
        return None
    return points[ok],desc[ok]


def _correspondences(base, current):
    """Use fixed landmark matches for identity only. Do not return a matrix."""
    if not base or not current:
        return None
    p,x=base
    q,y=current
    def mutual(a,b):
        return {i.queryIdx:i.trainIdx for i,j in cv2.BFMatcher().knnMatch(a,b,k=2)
                if i.distance < .72*j.distance}
    reverse=mutual(y,x)
    good=[(i,j)for i,j in mutual(x,y).items()if reverse.get(j)==i]
    if len(good)<24:
        return None
    a=p[[i for i,j in good]]
    b=q[[j for i,j in good]]
    # Geometric consistency rejects independently moving objects. No camera
    # transform is ever applied to the old model, body, rows or input points.
    mat,inliers=cv2.estimateAffinePartial2D(a,b,ransacReprojThreshold=1.8)
    if (mat is None or not np.isfinite(mat).all() or abs(mat[0,1])>.01
            or inliers.sum()<24 or inliers.mean()<.65 or mat[0,0]<=0):
        return None
    a,b=[points[inliers.ravel()!=0]for points in (a,b)]
    if not camera._green_distributed(a) or not camera._green_distributed(b):
        return None
    return a*np.array(WORK)/[960,600], b*np.array(WORK)/[960,600]


def _neighbours(old,new,pair):
    """The same fixed objects must surround both independent detections.
    A neighbour that could explain two bodies cannot resolve their identity.
    """
    if not pair or old.species!=new.species:
        return None
    p,q=pair
    a=p-old.centre
    b=q-new.centre
    r=np.linalg.norm(a,axis=1)
    s=np.linalg.norm(b,axis=1)
    # Static features within an actor's box were masked before matching.
    sel=(r>95)&(s>95)&(r<=685)&(s<=685)
    if sel.sum()<8:
        return None
    agree=((a*b).sum(axis=1) >= .96*r*s) & (np.abs(r-s)<=.25*np.minimum(r,s))
    if np.mean(agree[sel])<.88:
        return None
    seen=agree&sel
    for vec,points in ((a,p),(b,q)):
        v=vec[seen]
        # Reject a single patch, or a match based on only a distant flank.
        if (len(np.unique((points[seen]//38).astype(int),axis=0))<5
                or not np.any(np.linalg.norm(v,axis=1)<390)
                or np.ptp(v[:,0])<220 or np.ptp(v[:,1])<140
                or min((v[:,0]<-45).sum(),(v[:,0]>45).sum())<2):
            return None
    return dict(neighbours=int(seen.sum()),considered=int(sel.sum()),total=int(len(p)))


def _visible(m):
    l,t,r,b=m.box
    return (0<l<r<WORK[0] and 0<t<b<WORK[1] and m.contains(m.core,3)
            and geo.to_native(native(0,b))[1]+8<geo.BOTTOM_BAR_TOP-12)


def _origin(vision,pending):
    scene=pending["view"]
    species=ACTOR.get(pending.get("declared_skill"))
    label=pending["label"]
    if not species or label not in (species,"helper") or not pending.get("owner_box"):
        return None
    pt=reduced(pending["point"])
    if species=="gardevoir":
        # An explicit caption without a supported tap and the preflight
        # appearance is insufficient for the new route.
        actor=pending.get("_actor") or {}
        if (not pending.get("track") or actor.get("target_id")!=pending["track"]
                or actor.get("species_id")!="282" or actor.get("form_id")!="standard"
                or actor.get("pose")!="front" or not actor.get("geometry_verified")
                or actor.get("safe_body_virtual")!=list(pending["point"])
                or actor.get("bubble_owner")!="help" or not pending.get("bubble")
                or actor.get("bubble")!=list(pending["bubble"])
                or not actor.get("box_work") or actor.get("occluded") or actor.get("clipped")):
            return None
        found=_gardevoir(scene)
        if (not found or max(abs(u-v)for u,v in zip(found[0].box,actor["box_work"]))>4
                or math.dist(found[0].core,pt)>28):
            return None
        import sleep_pose as pose
        # The tap must be on observed foreground, not a hole in a rectangle.
        local=[m for m in pose.detect(scene.image)if m["species_id"]=="282"]
        x,y,r,b=found[0].box
        if (len(local)!=1 or not (x<=pt[0]<r and y<=pt[1]<b)
                or not local[0]["mask"][pt[1]-y,pt[0]-x]):
            return None
        candidates=found
    else:
        candidates=actors(vision,scene,species)
    hit=[m for m in candidates if _visible(m) and m.contains(pt,3)]
    if len(hit)!=1:
        return None
    model=hit[0]
    cues=[t for t in scene.targets if t.kind=="help" and t.bubble and t.owner_box
          and t.label==label and model.contains(reduced(t.point),3)]
    if len(cues)!=1 or math.dist(pt,reduced(cues[0].point))>18:
        return None
    for b in (pending["owner_box"],cues[0].owner_box):
        x,y=reduced(b[:2])
        u,v=reduced(b[2:])
        if not (x<=pt[0]<u and y<=pt[1]<v and x<=model.core[0]<u and y<=model.core[1]<v):
            return None
    return model,candidates


def _one(vision,source,sites,view,row=None):
    options=actors(vision,view,source.species) if row is None else row.read(vision,view,source.species)
    choices=[m for m in options if _visible(m)]
    if not choices:
        return None
    geom=_correspondences(sites,_sites(view,options,row))
    linked=[(m,proof)for m in choices if (proof:=_neighbours(source,m,geom))]
    if len(linked)!=1:
        return None
    model,proof=linked[0]
    if any(other!=model and math.dist(other.centre,model.centre)<300 for other in options):
        return None
    for name,point in view.helpers:
        if model.contains(reduced(point),-22) and (name!=model.species or math.dist(reduced(point),model.core)>14):
            return None
    # Another body cue can mean a new obligation or a competing owner.
    if any(t.kind in ("help","candy") and model.contains(reduced(t.point),-22) for t in view.targets):
        return None
    if any(model.contains(reduced(pt),-55) for _,pt in view.unresolved_bubble_points):
        return None
    if any(model.contains(reduced(pt),-55) for _,pt,_ in view.reframe_bubbles):
        return None
    return model,proof

def _clean_scene(v, scene):
    return bool(v and v.camp and v.scene_key and v.scene_key==scene and v.hud_verified
                and not v.top_overlay and not getattr(v,"_historical_view",False)
                and isinstance(v.image,np.ndarray) and v.image.shape==(WORK[1],WORK[0],3)
                and isinstance(v.sweep_block,np.ndarray) and v.sweep_block.shape==v.image.shape[:2])


def _body(model):
    return tuple(native(*model.core)), (*native(*model.box[:2]),*native(*model.box[2:]))


def _same_pose(a,b):
    # Small breathing and limb movements must leave the foot line and
    # orientation intact. Don't combine different poses, sizes or actors.
    return (a.species==b.species and a.cue[1]==b.cue[1] and a.box[3]==b.box[3]
            and abs(a.cue[0]-b.cue[0])<=3 and math.dist(a.core,b.core)<=8
            and max(abs(x-y) for x,y in zip(a.box,b.box))<=8)


def _rows(engine,view,label,model):
    point,box=_body(model)
    request={"scaled_box":box}
    if model.species=="mew" and model.cue[1]=="floating_body" and len(model.cue)==3:
        request["skill_model"]=model
    pts,actual=engine._row_plan(view,label,point,request)
    ns=[tuple(geo.to_native(p)) for p in pts]
    lines={y for _,y in ns}
    if (not actual or tuple(actual)!=box or len(lines)!=2 or len(set(ns))!=len(pts)
            or any(sum(y==r for x,y in ns)<2 for r in lines)
            or any(y<=geo.to_native(box[2:])[1] for _,y in ns)
            or engine._safe_sweep_points(view,pts)!=pts):
        return None
    return pts


def pair(engine,pending,first,second,*,row=None):
    """Independently find the same named actor on each new image. Verify
    two complete rows twice, then recheck the common plan on both masks.
    """
    from sleep_field import steady_sweep_ground
    before=pending["view"]
    if (len({id(v)for v in (before,first,second)})!=3
            or not all(_clean_scene(v,before.scene_key) for v in (before,first,second))
            or any(np.shares_memory(a.image,b.image) for a,b in
                   ((before,first),(before,second),(first,second)))
            or np.array_equal(first.image,second.image)
            or not engine._collect_stationary(first,second)):
        return None
    label=pending["label"]
    src=_origin(engine.vision,pending)
    if not src:
        return None
    steady=(steady_sweep_ground(first,second) if row is None else
            row.ground(engine.vision,first,second))
    if not steady:
        return None
    ref,group=src
    sites=_sites(before,group)
    found=[]
    for v in (first,second):
        observed=_one(engine.vision,ref,sites,v,row)
        if not observed:
            return None
        model,proof=observed
        plan=_rows(engine,v,label,model)
        if not plan:
            return None
        found.append((model,proof,plan))
    a,b=[item[0]for item in found]
    if not _same_pose(a,b):
        return None
    # Only these two live measurements may define the conservative outer
    # contour. Their independently checked lower edges must already agree.
    model=Actor(b.species,(min(a.box[0],b.box[0]),min(a.box[1],b.box[1]),
                           max(a.box[2],b.box[2]),b.box[3]),b.core,b.cue)
    point,box=_body(model)
    obs=[]
    for v,(m,proof,raw) in zip((first,second),found):
        plan=_rows(engine,v,label,model)
        if not plan or {y for x,y in plan}!={y for x,y in raw}:
            return None
        obs.append(dict(method="fresh_skill",species=m.species,body=list(m.core),
                        work_box=list(m.box),neighbourhood=proof,steady=steady,
                        independent=[list(p)for p in raw],plan=[list(p)for p in plan]))
    if obs[0]["plan"]!=obs[1]["plan"]:
        return None
    return dict(point=point,box=box,proof=obs,pose=model)


def verify_live(vision,view,pending,body,box,*,row=None):
    """Another independent detection for every row, including refreshes."""
    saved=pending["skill_model"]
    if (not _clean_scene(view,pending["view"].scene_key)
            or _body(saved)!=(tuple(body),tuple(box))):
        return None
    if saved.species=="mew" and saved.cue[1]=="floating_body":
        from sleep_skill_float import current
        return current(view,pending,saved)
    if saved.species=="shuckle" and saved.cue[1]=="visible_shell":
        from sleep_skill_shell import current
        return current(view,pending,saved)
    if saved.species=="gardevoir" and saved.cue[1]=="verified_dress":
        from sleep_skill_dress import current
        return current(view,pending,saved)
    candidates=actors(vision,view,saved.species) if row is None else row.read(vision,view,saved.species)
    matches=[m for m in candidates if _visible(m) and _same_pose(m,saved)]
    if len(matches)!=1 or any(math.dist(m.centre,saved.centre)<300
                              for m in candidates if m!=matches[0]):
        return None
    live=matches[0]
    # No extension beyond the envelope used for the full new plan. A new
    # competing bubble or moved silhouette invalidates both rows.
    if (live.box[0]<saved.box[0]-3 or live.box[1]<saved.box[1]-3 or live.box[2]>saved.box[2]+3
            or live.box[3]>saved.box[3]+3
            or any(t.kind in ("help","candy") and live.contains(reduced(t.point),-22) for t in view.targets)
            or any(live.contains(reduced(pt),-55) for _,pt in view.unresolved_bubble_points)
            or any(live.contains(reduced(pt),-55) for _,pt,_ in view.reframe_bubbles)
            or any(live.contains(reduced(p),-22) and
                   (name!=live.species or math.dist(reduced(p),live.core)>14) for name,p in view.helpers)):
        return None
    return dict(method="fresh_skill_current",species=live.species,box=list(live.box),core=list(live.core))


def local_actor(vision,view,pending,body,box):
    """Partial row only, after two texture peaks and fixed terrain agreed.
    The deepest core may jump between limbs even in a stationary silhouette.
    """
    saved=pending["skill_model"]
    if not _clean_scene(view,pending["view"].scene_key) or _body(saved)!=(tuple(body),tuple(box)):
        return None
    if saved.species=="mew" and saved.cue[1]=="floating_body":
        # Never weaken a failed airborne check by using a terrestrial cue.
        return None
    if saved.species=="shuckle" and saved.cue[1]=="visible_shell":
        return None
    found=actors(vision,view,saved.species)
    if len(found)!=1:
        return None
    live=found[0]
    if (not _visible(live) or live.species!=saved.species or live.cue[1]!=saved.cue[1]
            or max(abs(x-y) for x,y in zip(live.box,saved.box))>3
            or live.box[3]>saved.box[3]+1
            or any(t.kind in ("help","candy") and live.contains(reduced(t.point),-22) for t in view.targets)
            or view.unresolved_bubble_points or view.reframe_bubbles
            or any(live.contains(reduced(p),-22) and name!=live.species for name,p in view.helpers)):
        return None
    return dict(method="local_silhouette",species=live.species,box=list(live.box))


def _interruption(record, count, before, after):
    """Match one controller's partial row against its own refusal evidence."""
    check=record.get('frame_check')
    points=record.get('sent_native')
    if not (isinstance(check,dict) and check.get('complete') is True
            and check.get('phase') in ('pre-row','refresh') and check.get('row') in (1,2)
            and type(count) is int and count>0 and type(before) is type(after) is int
            and 0<=before<after and before+count==after
            and check.get('serial_before')==before and check.get('serial_after')==after
            and check.get('sent')==count and not check.get('evidence_error')
            and len(points or ())==count and sum(record.get('sent_per_row',()))==count):
        return None
    images=check.get('images')
    if (not isinstance(images,list) or len(images)!=2 or images[0]==images[1]
            or not all(isinstance(x,str) and len(x)==68 and x.endswith('.png')
                       and not set(x[:64])-set('0123456789abcdef') for x in images)):
        return None
    if not all(isinstance(p,(list,tuple)) and len(p)==2 and
               all(type(a) is int for a in p) for p in points):
        return None
    sent=tuple(map(tuple,points))
    if len(set(sent))!=count:
        return None
    return (before,after,sent,tuple(images))


def serial_ok(p,current):
    """The serial at the caption remains immutable. No unrelated input allowed."""
    start=p.get('skill_serial')
    if type(start) is not int or type(current) is not int or start<0:
        return False
    for _,record in p.get('_own_skill_rows',()):
        if record[0]!=start:
            return False
        start=record[1]
    return current==start


def interrupted(p,audit,sent,before,after,planned):
    # An in-memory, negative-only receipt. It must also match the committed
    # interrupted attempt before either freshly re-detected row can be sent.
    p['skill_only']=p['needs_new_owner']=True
    receipt=_interruption(audit,sent,before,after)
    old=p.get('_own_skill_rows',())
    retry=p.get('redo_count',0)
    if (not receipt or not serial_ok(p,before) or not p.get('skill_proof')
            or p.get('skill') is not True or p.get('unverified_delivery')
            or (old and old[-1][0]+1!=retry)
            or not set(receipt[2])<=set(planned)):
        p['unverified_delivery']=True
        return
    p['_own_skill_rows']=old+((retry,receipt),)


def journal_ok(p,debt,past):
    receipts=p.get('_own_skill_rows',())
    if not receipts:
        return True
    if (not p.get('skill_only') or not p.get('needs_new_owner')
            or debt.get('needs_new_owner') is not True
            or not len(past)==p.get('redo_count')==receipts[-1][0]+1
            or p.get('partial_sent')!=debt.get('partial_sent')
            or p.get('partial_sent')!=len(receipts[-1][1][2])):
        return False
    for index,receipt in receipts:
        if not 0<=index<len(past):
            return False
        r=past[index]
        if (r.get('result')!='INTERRUPTED' or r.get('skill') is not True
                or r.get('redo_count')!=index or r.get('label')!=p.get('label')
                or _interruption(r,r.get('sent'),*receipt[:2])!=receipt
                or not set(receipt[2])<=set(p.get('completed_native',()))):
            return False
    return True


def projected_pose_conflict(p,first,last,point):
    """Veto only. Stable terrain does not imply a stationary actor.

    Two standing Sceptiles on opposing sides of the camp are common. Look
    for mutually contradictory models near the projected point. These
    detections do not authorize a new point or widen the projection limit.
    """
    if p.get('declared_skill')=="沙奈朵" and p.get("skill") is True and p.get("_actor"):
        site=reduced(point)
        a,b=_gardevoir(first),_gardevoir(last)
        if (not a or not b or not all(m[0].contains(site,3) for m in (a,b))
                or not _same_pose(a[0],b[0])):
            return True
        # A torso-only v34 projection must not be used for rows inside
        # the visible dress. Demand the full fresh-pair proof in this case.
        box=p.get("scaled_box") or p.get("owner_box")
        return not box or reduced(box[2:])[1]<max(a[0].box[3],b[0].box[3])
    if p.get('declared_skill')!='蜥蜴王' or p.get('skill') is not True:
        return False
    site=reduced(point)
    seen=[]
    for frame in (first,last):
        nearby=[m for m in _sceptile(frame.image) if _visible(m) and m.contains(site,-18)]
        if len(nearby)>1:
            return True
        if nearby:
            if not nearby[0].contains(site,3):
                return True
            seen.append(nearby[0])
    if len(seen)!=2:
        return False
    a,b=seen
    return (a.cue[1]!=b.cue[1] or math.dist(a.core,b.core)>8
            or abs(a.box[3]-b.box[3])>8 or abs(a.cue[0]-b.cue[0])>3)


@dataclass(frozen=True)
class FirstSkillRows:
    """New coordinates are usable only in the originating unsent row preflight."""
    frame: object
    serial: int
    deadline: float
    prior: tuple
    plan: tuple
    commit: object


def pixel_pair(engine, pending, base, live, frame, body, box, sent, *, row=None):
    """DEC-48. Discard all old geometry. A one-pixel observation is only
    a reason to start pair() on B and C, never a displacement to apply.
    """
    import time
    from sleep_loop import PENDING_SWEEP_SECONDS
    from sleep_field import skill_pixel_shift
    p=pending
    io=engine.io
    pose=p.get("skill_model")
    prior=p.get("owner_checks") or ()
    start=p.get("tap_started")
    if (p is not engine.pending_sweep or sent or p.get("skill_only") is not True
            or p.get("skill") is not True or not p.get("skill_proof")
            or not p.get("pixel_unsent") or p.get("_pixel_applied") or len(prior)!=2
            or not pose or pose.species!=ACTOR.get(p.get("declared_skill"))
            or _body(pose)!=(tuple(body),tuple(box))
            or not p.get("track") or not p.get("tap_ack") or not p.get("source")
            or any(p.get(k) for k in ("skill_identity_conflict","full_bag_failure","unverified_delivery",
                        "redo_count","partial_sent","completed_native","_own_skill_rows","redo"))
            or engine.skill_return or engine._sweep_blocked
            or getattr(io,"sweep_refreshing",False) or getattr(io,"sweep_first_at",None) is not None
            or getattr(io,"sweep_sent",None)!=[] or not serial_ok(p,io.input_serial)
            or not io.owns_input or io.manual_wait or not io.adapter.landscape
            or type(start) not in (int,float) or start!=p.get("at")
            or not 0<=time.monotonic()-start<PENDING_SWEEP_SECONDS
            or getattr(io,"skill_sweep_deadline",None)!=start+PENDING_SWEEP_SECONDS):
        return None
    # Use only the latest, independent adjacent images of this sweep.
    # An earlier successful comparison is a veto on identity drift only.
    previous=getattr(base,"_source_frame",lambda:None)()
    checks=getattr(io,"sweep_timing",None)
    if (not checks or len(checks)!=1 or checks[0].get("row")!=1
            or checks[0].get("sent")!=0 or checks[0].get("refreshed")!=0
            or previous is None or previous is frame or len(io.frames)<2
            or io.frames[-2][0] is not previous or io.frames[-1][0] is not frame
            or not _clean_scene(base,p["view"].scene_key) or not _clean_scene(live,base.scene_key)
            or prior[-1].get("body")!=list(pose.core)
            or any(k.get("caption")!=p["skill_proof"] or not k.get("image") for k in prior)
            or len({prior[0]["image"],prior[1]["image"],p["source"],p["skill_proof"]})!=4):
        return None
    texture=skill_pixel_shift(base,live,box,body)
    if not texture or texture["dx"]!=0 or abs(texture["dy"])!=1:
        return None
    # Original actor, orientation and foot line must still be present.
    # Re-run the complete detector/row builder on each new image.
    if not verify_live(engine.vision,live,p,body,box,row=row):
        return None
    fresh=pair(engine,p,base,live,row=row)
    if not fresh or len(fresh["proof"])!=2:
        return None
    a,b=fresh["proof"]
    last=fresh["pose"]
    if (not _same_pose(pose,last) or a["body"]!=prior[-1]["body"]
            or a["work_box"]!=prior[-1]["work_box"]
            or a["work_box"][3]!=b["work_box"][3] or b["work_box"][3]!=pose.box[3]
            or last.box[3]!=pose.box[3] or a["plan"]!=b["plan"]
            or b["body"][1]-a["body"][1]!=texture["dy"]
            or _body(last)!=(fresh["point"],fresh["box"])
            or any(geo.to_native(t)==geo.to_native(p["point"]) for t in b["plan"])
            or not 0<=time.monotonic()-start<PENDING_SWEEP_SECONDS
            or not serial_ok(p,io.input_serial) or io.manual_wait or not io.owns_input):
        return None
    for item in (a,b):
        item["caption"]=p["skill_proof"]
    return fresh,texture


def first_row_ready(engine, pending, base, live, body, box, frame, sent, row, species):
    """Provenance and two independent current actors for an unsent first row."""
    import time
    from sleep_loop import PENDING_SWEEP_SECONDS
    p = pending
    io = engine.io
    pose = p.get("skill_model")
    prior = p.get("owner_checks") or ()
    start = p.get("tap_started")
    if (not pose or species not in ("heracross","shuckle") or pose.species != species
            or ACTOR.get(p.get("declared_skill")) != species
            or p.get("label") != pose.species or p is not engine.pending_sweep
            or p.get("skill_only") is not True or p.get("skill") is not True
            or not p.get("skill_proof") or not p.get("source") or not p.get("tap_ack")
            or not p.get("track") or not p.get("pixel_unsent") or len(prior)!=2
            or any(p.get(k) for k in ("skill_identity_conflict","full_bag_failure","unverified_delivery",
                    "redo_count","partial_sent","completed_native","_own_skill_rows","redo","_pixel_applied"))
            or engine.skill_return or engine._sweep_blocked or sent or io.sweep_sent!=[]
            or io.sweep_first_at is not None or not io.owns_input or io.manual_wait
            or getattr(io,"sweep_refreshing",False) or not io.adapter.landscape
            or not serial_ok(p,io.input_serial) or not row
            or type(start) not in (float,int) or p.get("at") != start
            or not 0 <= time.monotonic()-start < PENDING_SWEEP_SECONDS
            or io.skill_sweep_deadline != start + PENDING_SWEEP_SECONDS
            or not row.bound(engine.vision,base,live)
            or _body(pose)!=(tuple(body),tuple(box))
            or not all(_clean_scene(v,"greengrass_isle") for v in (base,live,p["view"]))):
        return False
    previous = getattr(base,"_source_frame",lambda:None)()
    if (not io.sweep_timing or len(io.sweep_timing)!=1 or io.sweep_timing[0].get("row")!=1
            or io.sweep_timing[0].get("sent")!=0 or io.sweep_timing[0].get("refreshed")!=0
            or previous is None or previous is frame or len(io.frames)<2
            or io.frames[-2][0] is not previous or io.frames[-1][0] is not frame
            or any(m.get("caption")!=p["skill_proof"] or not m.get("image") for m in prior)
            or len({prior[0]["image"],prior[1]["image"],p["source"],p["skill_proof"]}) != 4
            or not row.ground(engine.vision,base,live)):
        return False
    return True
