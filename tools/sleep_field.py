"""FullScreen island observations, independent of the actuator.

No function here issues ADB calls. Only a proven current view and the
controller's existing safety checks can authorize a game operation.
"""
from __future__ import annotations
import math
import json
from pathlib import Path

import cv2
import numpy as np

import island_initialize as field
import patrol_guard as guard
import sleep_camera as camera
import sleep_geometry as geo


def sightings(v):
    """Rejected candidates are not executable and stay out of the drop ledger."""
    return tuple(v.observed_drops)+tuple(getattr(v,"blocked_sightings",()))


def row_span(view):
    """Two-dimensional drag-space measurement, not a gesture recommendation."""
    g=getattr(view,'ground_mask',None)
    if not isinstance(g,np.ndarray) or g.shape!=field.WORK[:2]:
        return 0
    return int(np.count_nonzero(np.any(g,axis=0)))


def obstructed(a,b):
    """Independent evidence of a real inability to patrol, not geometric drift."""
    if not usable(a,b) or not field.stationary_views(a,b):
        return False
    if any(v.targets or v.unresolved_bubble_points or v.reframe_bubbles for v in (a,b)):
        return False
    # Both otherwise verified frames must lack even a short vertical corridor.
    def blocked(v):
        g=v.ground_mask
        if not isinstance(g,np.ndarray) or g.shape!=field.WORK[:2] or not np.count_nonzero(g):
            return False
        return not np.any(cv2.erode(g,np.ones((46,1),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0))
    return all(blocked(v) for v in (a,b))


def support(e,first,frame,second,env,*,defer=False):
    """Multiple current views can corroborate a usable scene without page visits."""
    if defer or getattr(e.io,'manual_wait',True):
        # Recovery is observation-only. Defer all optional work to the
        # first ordinary step, with a persistent camera gate before any swipe.
        with e._update() as (_,state,__,___):
            state['zoom_required']=True
        e.zoom_pending=False
        return '保護核對僅觀察，回到巡場先用新雙幀核對取景'
    if obstructed(first,second):
        return None
    current=getattr(e,'camera',None)
    if current is not None and current.reference is not None:
        measured=[current.measure(v.image) for v in (first,second)]
        if all(m and abs(m['scale']-1)<=.015 and abs(m['dx'])>22 for m in measured):
            # Known horizontal displacement is not a new preset or a page trigger.
            return None
    return pose_pair(e,first,frame,second,env)


def observation_only(e,frame,view):
    """Initialise diagnostics even for a previously unlabelled terrain.

    A camera fit cannot make an unsupported scene safe for the input layer.
    """
    if not (getattr(getattr(e.io,'adapter',None),'landscape',False)
            and getattr(view,'hud_verified',False) and isinstance(getattr(view,'image',None),np.ndarray)
            and view.image.shape==field.WORK and not getattr(view,'top_overlay',True)):
        return None
    pictures=[view.image]
    proof=[str(e.io.evidence(frame,'unknown-island-first'))]
    for _ in range(2):
        current,v=e._next_frame(.35)
        if (getattr(v,'scene_status',None)!='UNSUPPORTED_CAMP_SCENE' or not v.hud_verified
                or not isinstance(v.image,np.ndarray) or v.image.shape!=field.WORK or v.top_overlay):
            break
        pictures.append(v.image)
        proof.append(str(e.io.evidence(current,'unknown-island-observation')))
    result=field.scene_probe(pictures)
    result.update(sources=proof,reason="unverified_protection_masks",at=guard.now())
    e._record_screen(f"未命名島嶼唯讀初始化 {result}，未核實禁區或島別，不授予操作")
    return result


def useful_pose(a,b):
    """Reject unusable or contradictory visibility even if registration succeeded."""
    if not usable(a,b) or any(row_span(x)<160 for x in (a,b)):
        return False
    if any(x.island_match and x.island_match[0]!=x.scene_key for x in (a,b)):
        return False
    return bool(stable_centres(a,b))


def trial_clear(e,run,cp,owner):
    # Authorization for a rollback has its own narrower checks.
    return safe_context(e,run,{**cp,'zoom_required':False},owner,rollback=True)


def check_reservation(e,trial):
    run,cp,owner=e._state()
    actual=cp.get("adjustment") or {}
    intent=cp.get("intent") or {}
    expected="field_undo" if trial["status"]=="UNDO_UNKNOWN" else "field_pinch"
    return (intent.get("kind")==expected and actual.get("status")==trial["status"]
            and actual.get("owner")==trial["owner"]==e.token and run.get("cmd_owner")==e.token
            and actual.get("proof")==trial["proof"] and actual.get("at")==trial["at"]
            and actual.get("env")==e.camera.env and
            e.io.input_serial==trial.get("serial_after",trial["serial"])
            and trial_clear(e,run,{**cp,'intent':None},owner))


def rollback_trial(e,run,cp,owner,a,frame,b,env,result,proof):
    """Undo one *measured* detrimental pinch under the original controller only.

    A stale, interrupted or ambiguous request is never reissued or reversed.
    """
    trial=cp['adjustment']
    if (trial.get('status')!='OBSERVE' or trial.get('owner')!=e.token
            or e.io.input_serial!=trial.get("serial_after") or trial.get('scene')!=env['scene']
            or getattr(getattr(e,'camera',None),'env',None)!=trial.get('env')
            or not .80<=result['scale']<=.979 or abs(result['dx'])>22 or abs(result['dy'])>95
            or not trial_clear(e,run,cp,owner) or not _clear_views(a,b)
            or not e._collect_stationary(a,b) or not field.stationary_views(a,b)):
        return None
    raw=e.io.native_for(frame)
    route=pinch_route(e.vision,a,b,raw,trial["plan"]["travel"]) if raw is not None else None
    expected=([tuple(pt) for pt in trial['start']],[tuple(pt) for pt in trial['end']])
    if route!=expected:
        return None
    reverse=(route[1],route[0])
    marker=dict(trial,status="UNDO_UNKNOWN",before_undo=str(proof),bad_fit=result,undo_started=guard.now())
    with e._update() as (current,state,acct,s):
        if not trial_clear(e,current,state,acct) or state['adjustment']!=trial:
            return None
        state["intent"]=dict(kind="field_undo",at=marker["undo_started"],proof=str(proof))
        state["adjustment"]=s["last_field_adjustment"]=marker
    def recheck(f):
        if not check_reservation(e,marker):
            return False
        current=e.vision.inspect(f)
        img=e.io.native_for(f)
        return bool(img is not None and _clear_views(b,current) and e._collect_stationary(b,current)
                    and field.stationary_views(b,current)
                    and pinch_route(e.vision,b,current,img,trial["plan"]["travel"])==expected)
    e.io.native_pinch(frame,*reverse,recheck=recheck,require_fresh=True)
    with e._update() as (_,state,__,s):
        state["intent"]=None
        state['adjustment']=s['last_field_adjustment']=dict(marker,status="UNDO_SENT",undo_serial=e.io.input_serial)
    e.own_transition_pending=True
    e.zoom_pending=True
    e.recent_view=None
    e.io.wait(1.2)
    return '實測調整無益，已在原路徑送出一次還原，等待兩張新圖確認，未計圈'


def log_init(e,cam,a,frame,b,env):
    """Cache a short diagnostic for the *current* view, not stale action data."""
    raw=e.io.native_for(frame)
    if raw is None or raw.shape!=field.NATIVE:
        return None
    x=cam.measure(a.image)
    y=cam.measure(raw)
    if not (camera.aligned(x) and camera.aligned(y) and abs(x['dx']-y['dx'])<=5
            and abs(x['dy']-y['dy'])<=7 and abs(x['scale']-y['scale'])<=.004):
        return None
    return dict(scene=b.scene_key,key=cam.path.name,source=cam.data.get("source"),
                at=guard.now(),match=[x,y],centres=stable_centres(a,b),
                usable_columns=[row_span(v) for v in (a,b)],native=list(geo.NATIVE_SCREEN),
                default_reference=cam.data.get("source")=='pokemon-return' and not cam.target,
                default_scale=round(y['scale']*(.87 if cam.target else 1),5)
                if cam.target or cam.data.get("source")=='pokemon-return' else None,
                current_scale=y['scale'],source_vetoed=len(sightings(b)),supports_touch=False,
                version=env.get("version"),inputs=getattr(e.io,"input_serial",None))


def recent_border(view):
    """An unavailable item near one named foot, away from top/bottom overlays."""
    for label,pt,rect in view.feet_regions:
        l,t,r,b=rect
        if label in ('helper','unknown','') or t<565 or b>2220 or not (l<=0 or r>=geo.VIRTUAL[0]):
            continue
        if not any(n==label and math.dist(p,pt)<55 for n,p in view.helpers):
            continue
        drops=[o for o in sightings(view) if o.kind in ('ingredient','berry')
               and l<=o.point[0]<=r and t<=o.point[1]<=b and not _overlaps(o,view.targets,55)]
        if not drops and sum(n==label for n,p in view.helpers)==1:
            yield dict(owner=label,side="left" if l<=0 else "right",item=label,kind="clipped_helper",
                       clipped=max(-l,r-geo.VIRTUAL[0]),point=list(pt))
            continue
        if len(drops)!=1 or len(_overlaps(drops[0],sightings(view),55))!=1:
            continue
        x,y=drops[0].point
        owners=[n for n,p,(l1,t1,r1,b1) in view.feet_regions if l1<=x<=r1 and t1<=y<=b1]
        if owners!=[label] or sum(n==label for n,p in view.helpers)!=1:
            continue
        yield dict(owner=label,side='left' if l<=0 else 'right',item=drops[0].label,
                   kind=drops[0].kind,clipped=max(-l,r-geo.VIRTUAL[0]),point=list(drops[0].point))


def still_clipped(plan,a,b):
    """History selects a hypothesis; require it again in two live observations."""
    ref=plan['observations'][-1]
    def compatible(o):
        return all(o[k]==ref[k] for k in ('owner','side','item','kind'))
    aa=[v for v in recent_border(a) if compatible(v)]
    bb=[v for v in recent_border(b) if compatible(v)]
    return bool(len(aa)==len(bb)==1 and math.dist(aa[0]['point'],bb[0]['point'])<=22)




def usable(a,b):
    return (a is not b and all(getattr(v,'camp',False) and getattr(v,'hud_verified',False)
            and getattr(v,'scene_status',None)=='CAMP_READY' and not getattr(v,'top_overlay',True)
            and isinstance(getattr(v,'image',None),np.ndarray) and v.image.shape==field.WORK
            for v in (a,b)) and bool(getattr(a,'scene_key',None))
            and a.scene_key==getattr(b,'scene_key',None) and a.image is not b.image)


def body_x(vision,view):
    """Horizontal support only. Snorlax height and vertical position are not a scale."""
    hsv=cv2.cvtColor(view.image,cv2.COLOR_BGR2HSV)
    o=vision._cyan_snorlax(hsv) or vision._mumu_snorlax(hsv)
    if o is None:
        return None
    l,t,r,b=o.box
    if r-l<210 or b-t<160 or l<2 or r>=geo.WORK[0]-2:
        return None
    # Arms may fold asymmetrically. When visible use only the two coloured
    # sides of the torso bracketing a continuous central belly, never the
    # leftmost/rightmost arm. Do not change the protection contour.
    cx,cy=o.point
    h=b-t
    strip=hsv[max(t,cy+round(.09*h)):min(b,cy+round(.245*h)),l:r]
    mid=cx-l
    if strip.size and mid>45 and strip.shape[1]-mid>45:
        teal=cv2.inRange(strip,(84,85,40),(101,255,190))
        belly=cv2.bitwise_or(cv2.inRange(strip,(15,20,190),(40,140,255)),
                             cv2.inRange(strip,(135,10,175),(179,75,255)))
        rows=[]
        for side,inside in zip(teal,belly):
            u=np.flatnonzero(side[:mid])
            v=np.flatnonzero(side[mid:])+mid
            if len(u)<10 or len(v)<10:
                continue
            gap=int(v[0]-u[-1]-1)
            width=int(v[-1]-u[0]+1)
            if (width>=155 and gap>max(65,.43*width)
                    and np.count_nonzero(inside[u[-1]+1:v[0]])>=.9*gap
                    and abs(int(v[-1]-v[0])-int(u[-1]-u[0]))<=.15*width):
                rows.append((int(u[0])+int(v[-1])+1)*.5+l)
        if len(rows)>=max(14,.35*len(teal)) and np.percentile(rows,90)-np.percentile(rows,10)<7:
            cx=float(np.median(rows))
    return round((cx-geo.WORK[0]/2)*geo.NATIVE_SCREEN[0]/geo.WORK[0],2)


def independent_centres(v):
    """Deduplicate helper and attributed body coordinates within a frame.

    A generic body is a positional sighting, never a species identification.
    """
    points=[]
    for label,pt in v.helpers:
        if not any(math.dist(pt,p[1])<=80 for p in points):
            points.append((label,tuple(map(int,pt))))
    for t in v.targets:
        if (t.kind in ("help","candy") and t.bubble and t.owner_box is not None
                and not any(math.dist(t.point,p[1])<=80 for p in points)):
            points.append((t.label,tuple(map(int,t.point))))
    return points


def stable_centres(a,b):
    left,right=independent_centres(a),independent_centres(b)
    found=[]
    for lab,pt in right:
        anchors=[u for l,u in left if l==lab and math.dist(u,pt)<55]
        if len(anchors)==1 and sum(l==lab and math.dist(x,anchors[0])<55 for l,x in right)==1:
            found.append((lab,pt))
    return found


def corridor_support(a,b):
    """Count independent columns with clear vertical runs in both frames.

    A wide intersection is evidence of usable space, never a planned path.
    """
    masks=[getattr(x,"ground_mask",None) for x in (a,b)]
    if any(not isinstance(m,np.ndarray) or m.shape!=field.WORK[:2] or m.dtype!=np.uint8 for m in masks):
        return None
    mask=cv2.bitwise_and(*masks)
    sy=geo.WORK[1]/geo.NATIVE_SCREEN[1]
    sx=geo.WORK[0]/geo.NATIVE_SCREEN[0]
    mask[:math.ceil(geo.ACTION_NATIVE[1]*sy)]=0
    mask[math.floor(geo.ACTION_NATIVE[3]*sy):]=0
    for l,t,r,bot in geo.HUD_NATIVE:
        cv2.rectangle(mask,(int(l*sx)-6,int(t*sy)-6),(math.ceil(r*sx)+6,math.ceil(bot*sy)+6),0,-1)
    paths=cv2.erode(mask,np.ones((98,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return [int(np.count_nonzero(np.any(paths[:,s],axis=0))) for s in (slice(12,725),slice(1140,-12))]


def local_support(vision,a,b,facts):
    """Relative origin only. A body or vertical offset alone cannot reject a layout."""
    cols=facts['corridors']
    verified=getattr(vision,"_view_owner",None)
    if (verified is None or any(getattr(v,"_verified_by",None) is not verified for v in (a,b))
            or not cols or min(cols)<34 or facts['terrain']['geometry']['inliers']<70
            or min(facts['terrain']['geometry']['sites'])<15):
        return False
    # Preserve F.55 bilateral registration and safety constraints. Use a
    # local zero only when the input classifier itself is consistent.
    return all(v.scene_key==facts["scene"] and v.hud_verified and v.sweep_block is not None
               and v.sweep_block.shape==field.WORK[:2] and np.count_nonzero(v.sweep_block)>15000
               for v in (a,b))


def inspect_pair(vision,a,b):
    """Check a new local pose without requiring a prior terrain or scale file."""
    if not usable(a,b) or np.array_equal(a.image,b.image):
        return None
    f=field.describe_pair(a.image,b.image)
    if not f['stable'] or not f['ground_agrees']:
        return None
    support=[body_x(vision,v) for v in (a,b)]
    torso=all(k is not None and abs(k)<=22 for k in support) and abs(support[0]-support[1])<=12
    helpers=stable_centres(a,b)
    if len(helpers)>5:
        return None
    if any(v.ground_mask is None or v.ground_mask.shape!=field.WORK[:2] for v in (a,b)):
        return None
    clear=cv2.bitwise_and(a.ground_mask,b.ground_mask)
    strips=[int(cv2.countNonZero(clear[:,s])) for s in (slice(0,730),slice(1136,None))]
    if min(strips)<3000:
        return None
    if any(v.island_match and v.island_match[0]!=a.scene_key for v in (a,b)):
        return None
    lanes=corridor_support(a,b)
    facts=dict(scene=a.scene_key,terrain=f,centers_x=support,helpers=helpers,walkable_pixels=strips,
               corridors=lanes,absolute_default_known=False)
    if not lanes or not max(lanes):
        return None
    if torso and helpers:
        return dict(facts,confirmed_by="paired_torso_and_helpers")
    if local_support(vision,a,b,facts):
        return dict(facts,confirmed_by="bilateral_clear_ground")
    return None


def observed_environment(env,sha,kind):
    if kind not in ('observed','adjusted') or len(sha)!=64 or any(t not in '0123456789abcdef' for t in sha):
        raise ValueError('invalid island observation')
    return dict(env,layout=kind+'-'+sha[:16])


def image_record(path):
    p=guard.run_image(path)
    if p is None:
        return None
    raw=p.read_bytes()
    if guard.digest(raw)!=p.stem:
        return None
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
    return (p,im) if im is not None and im.shape==field.NATIVE else None


def audit_local(cam,kind,expected):
    """A saved scene binding depends on two distinct, authentic raw frames."""
    data=cam.data
    if (not cam.path.is_file() or cam.reference is None or not isinstance(data,dict)
            or data.get('source')!='live-'+kind or data.get('sha256')!=expected
            or data.get('version')!='field-1' or data.get('absolute_default_known') is not False):
        return False
    q=data.get('checks')
    if not isinstance(q,dict):
        return False
    path=q.get('first') if kind=='observed' else q.get('before')
    early=guard.run_image(path)
    if not early or early.stem==expected or guard.digest(early.read_bytes())!=early.stem:
        return False
    if kind=='observed':
        done=q.get("direct") or {}
        return (done.get("stable") is True and done.get("ground_agrees") is True
                and q.get('supports_touch') is False and isinstance(q.get('fresh'),dict)
                and q['fresh'].get('scene')==cam.env.get("scene"))
    measured=q.get("measured") or {}
    return (.88<=measured.get('scale',0)<=.975 and abs(measured.get('dx',999))<=22
            and abs(measured.get('dy',999))<=80)


def from_observation(env,path,checks,*,kind='observed'):
    """Store an operating pose under its own key. Never mark it as a default."""
    result=image_record(path)
    if not result:
        return None
    p,image=result
    if not isinstance(checks,dict) or not env.get('scene'):
        return None
    scope=observed_environment(env,p.stem,kind)
    pending=camera.Camera(scope)
    pending.base_environment=env
    if pending.path.exists():
        return pending if audit_local(pending,kind,p.stem) else None
    saved=dict(environment=scope,center=str(p.relative_to(guard.ROOT)),sha256=p.stem,at=guard.now(),
               version='field-1',source='live-'+kind,checks=checks,absolute_default_known=False,
               safe=geo.SAFE_ZONE_NATIVE,exclusions=geo.HUD_NATIVE,units='native px; relative to recorded pose')
    pending._set_reference(image)
    pending.data=saved
    camera.STORE.mkdir(parents=True,exist_ok=True)
    guard.atomic_json(pending.path,saved)
    return pending if audit_local(pending,kind,p.stem) else None


def _pan_pair_sources(cam, cp):
    """Two distinct heights in this observation's own recorded vertical traverse."""
    tab = cp.get("island_observations") or {}
    if (tab.get("scene") != "greengrass_isle" or tab.get("key") != cam.path.name
            or cp.get("camera_key") != cam.path.name or cp.get("scene_key") != tab["scene"]):
        return []
    # Inputs restart at zero after handover. Never join two records just on a serial.
    samples = tab.get("traversal", [])
    steps = tab.get("settling", [])
    if not samples or len(samples) != len(steps):
        return []
    mid = []
    for sample, step in reversed(list(zip(samples, steps))):
        paths = step.get("before_after")
        if (sample.get("scene") != tab["scene"] or sample.get("serial") != step.get("serial")
                or type(step.get("serial")) is not int or sample.get("at", "") < cam.data["at"]
                or not isinstance(paths, list) or len(paths) != 2 or paths[0] == paths[1]
                or not str(step["stage"]).startswith(("patrol:", "hud-reframe:", "recover-drop:", "recheck-feet"))
                or not math.isfinite(sample["scale"]) or abs(sample["scale"]-1) > .01):
            continue
        y = sample["dy"]
        if .15*geo.NATIVE_SCREEN[1] <= abs(y) <= .66*geo.NATIVE_SCREEN[1]:
            mid.append((y, paths[0], step["serial"]))
    # Prefer interior views, but never extrapolate merely from a nominal height.
    mid.sort(key=lambda p: abs(abs(p[0])-.4*geo.NATIVE_SCREEN[1]))
    if not mid:
        return []
    for i, (y, source, serial) in enumerate(mid):
        for item in mid[i+1:]:
            if (item[1] != source and item[2] != serial and item[0]*y > 0
                    and abs(item[0]-y) >= 120 and Path(source).parent == Path(item[1]).parent):
                return [mid[i], item]
    return []


def _pan_fit(a, b):
    v = camera.register(a, b, wide=True, green_camera=True)
    if (not camera.aligned(v) or v["inliers"] < 35 or abs(v["dx"]) > 6
            or abs(v["scale"]-1) > .01 or not all(math.isfinite(v[x]) for x in ("scale","dx","dy"))):
        return None
    return v


def _pan_combine(a, b):
    # Each translation refers to the same native screen centre.
    return dict(scale=a["scale"]*b["scale"], dx=b["scale"]*a["dx"]+b["dx"],
                dy=b["scale"]*a["dy"]+b["dy"], inliers=min(a["inliers"], b["inliers"]))


def _pan_agrees(a, b):
    return bool(a and b and abs(a["scale"]-b["scale"]) <= .004
                and abs(a["dx"]-b["dx"]) <= 5 and abs(a["dy"]-b["dy"]) <= 6)


def _pan_routes(cam, sources, frames):
    """Cross-check both fresh images by two independent routes, never a chained odometer."""
    mid = []
    for y, filename, serial in sources:
        record = image_record(filename)
        if not record:
            return None
        path, image = record
        if path.parent.name != "screenshots" or (mid and mid[0][0].parent != path.parent):
            return None
        features = camera.features(image, wide=True)
        # A prior indirect result is never authority. Always demand a new direct
        # connection of this observation to the untouched original local reference.
        measured = _pan_fit(cam.wide_reference, features)
        if measured is None or abs(measured["dy"]-y) > 6:
            return None
        mid.append((path, features, measured, serial))
    if len(mid) != 2 or mid[0][0] == mid[1][0]:
        return None
    across = _pan_fit(mid[0][1], mid[1][1])
    if not across or not _pan_agrees(_pan_combine(mid[0][2], across), mid[1][2]):
        return None
    one, two = (camera.features(im, wide=True) for im in frames)
    stable = _pan_fit(one, two)
    if not stable or abs(stable["dx"]) > 3 or abs(stable["dy"]) > 4 or abs(stable["scale"]-1) > .004:
        return None
    routes = []
    for _, features, measured, _ in mid:
        pair = []
        for fresh in (one, two):
            leg = _pan_fit(features, fresh)
            if not leg or measured["dy"]*leg["dy"] <= 0:
                return None
            fit = _pan_combine(measured, leg)
            if not camera.aligned(fit) or abs(fit["dx"]) > 6 or abs(fit["scale"]-1) > .01:
                return None
            pair.append(fit)
        if not _pan_agrees(_pan_combine(pair[0], stable), pair[1]):
            return None
        routes.append(pair)
    if not all(_pan_agrees(a,b) for a,b in zip(*routes)):
        return None
    return dict(routes[0][1], method="local_vertical_pair",
                inliers=min(s["inliers"] for pair in routes for s in pair),
                via=[(p.stem,serial) for p,_,_,serial in mid], fits=routes)


def _pan_binding_matches(engine, cp, saved):
    """Some continuous cycles keep only the session binding. Never borrow another run's motion."""
    if "field_binding" in cp:
        return cp["field_binding"] == saved
    sid = getattr(engine, "session_id", None)
    run_id = getattr(engine, "cycle_id", None)
    owner = getattr(engine, "token", None)
    if not sid or not run_id or not owner:
        return False
    state = engine.read()
    session = state["sessions"][sid]
    run = state["runs"][run_id]
    persisted = run["cmd_checkpoint"]
    return bool(session.get("controller") == "CMD"
                and session.get("active_run") == session.get("pending_cycle_run") == run_id
                and run.get("session_id") == sid and run.get("status") == "ACTIVE"
                and run.get("cmd_owner") == owner and session.get("field_binding") == saved
                and "field_binding" not in persisted
                and persisted.get("camera_key") == cp.get("camera_key") == saved["key"]
                and persisted.get("scene_key") == cp.get("scene_key") == saved["base"]["scene"]
                and persisted.get("island_observations") == cp.get("island_observations")
                and persisted.get("last_motion") == cp.get("last_motion")
                and not any(persisted.get(k) for k in ("unknown", "intent", "pending_sweep",
                                                       "game_reentry", "pokemon_reload")))


def confirmed_vertical_pose(engine, cam, cp, first, frame, view, *, work_fits=None):
    """Only for a missing direct fit. No edge, count, input or object location is returned."""
    if cp.get("last_motion") not in ("MOVED","NO_MOVEMENT_CONFIRMED") or cp.get("unknown"):
        return None
    return _vertical_pair(engine, cam, cp, first, frame, view, work_fits)


def _vertical_pair(engine, cam, cp, first, frame, view, work_fits):
    """Shared image checks. Each caller separately qualifies its motion history."""
    try:
        if (getattr(engine.io,"manual_wait",True) or not getattr(engine.io.adapter,"landscape",False)
                or not usable(first,view) or view.scene_key != "greengrass_isle"
                or getattr(cam,"target",True) or getattr(cam,"turns",None) or not cam.wide_reference
                or cam.data.get("source") != "live-observed"
                or cp.get("intent") or cp.get("pending_sweep")
                or cp.get("game_reentry") or cp.get("pokemon_reload")
                or getattr(engine,"pending_sweep",None) or getattr(engine,"skill_return",False)
                or not engine._collect_stationary(first,view)):
            return None
        saved = binding(cam)
        if (not saved or saved["mode"] != "observed" or saved["base"].get("scene") != view.scene_key
                or cam.env != observed_environment(saved["base"],saved["source"],"observed")
                or not _pan_binding_matches(engine,cp,saved) or cam.data["environment"] != cam.env
                or guard.read_json(cam.path) != json.loads(json.dumps(cam.data))
                or not audit_local(cam,"observed",saved["source"])):
            return None
        src = guard.run_image(cam.data["center"])
        if not src or src.stem != saved["source"] or guard.digest(src.read_bytes()) != src.stem:
            return None
        sources = _pan_pair_sources(cam,cp)
        if not sources:
            return None
        earlier = getattr(first, "_source_frame", lambda: None)()
        later = getattr(view, "_source_frame", lambda: None)()
        if earlier is None or later is not frame or earlier is frame:
            return None
        a,b = engine.io.native_for(earlier),engine.io.native_for(frame)
        if (any(not isinstance(im,np.ndarray) or im.shape != field.NATIVE or im.dtype != np.uint8 for im in (a,b))
                or np.array_equal(a,b)):
            return None
        # Missing overlap is distinct from real, conflicting camera measurements.
        primary = (cam.measure(a), cam.measure(b))
        if all(primary) or any(v is not None and not camera.aligned(v) for v in primary):
            return None
        proof = _pan_routes(cam,sources,(a,b))
        if not proof:
            return None
        direct = work_fits if work_fits is not None else (cam.measure(first.image), cam.measure(view.image))
        for fits in (primary, direct):
            for i, match in enumerate(fits):
                if match is not None and (not camera.aligned(match) or
                        not all(_pan_agrees(match, route[i]) for route in proof["fits"])):
                    return None
        return proof
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, cv2.error):
        return None



def _fixed_link(a, b):
    """A local fit needs distributed support in both images, in both directions."""
    ab = _pan_fit(a, b)
    if not ab:
        return None
    ba = _pan_fit(b, a)
    if not ba:
        return None
    closure = _pan_combine(ab, ba)
    if abs(closure["scale"] - 1) > .004 or abs(closure["dx"]) > 3 or abs(closure["dy"]) > 4:
        return None
    return ab


def _green_stage_open(cp):
    # The marker survives an explicit resume. A waiting or unrecognised
    # phase is never usable. New frames and normal controller checks remain.
    r=cp.get("manual_recovery")
    return r is None or (isinstance(r,dict) and r.get("phase") in
                         ("COMPLETED","RESUMED","EXPLICIT_RESUME"))


def _tag_origin(run,cp,key,direction):
    """Only the already established opposite, never a newly inferred edge."""
    if direction not in ('up','down') or key!=f"patrol:lap-{run.get('completed_laps',-2)+1}-{direction}":
        return None
    side="down" if direction=="up" else "up"
    record=cp.get('target_origin') or {}
    edge=(cp.get('vertical_calibration') or {}).get(side) or {}
    path=record.get('evidence')
    y=(cp.get('edges') or {}).get(side)
    if (run.get("purpose")!="patrol" or run.get("status")!="ACTIVE"
            or not 0<=run.get("completed_laps",-1)<4 or not _green_stage_open(cp)
            or cp.get('scene_key')!='greengrass_isle' or not cp.get('camera_key')
            or cp.get('camera_key')!=edge.get('camera_key') or not edge.get('gesture')
            or not isinstance(y,(float,int)) or not math.isfinite(y) or edge.get('position_y')!=y
            or record.get('stage')!=key or record.get('side')!=side or not path
            or (cp.get('edge_evidence') or {}).get(side)!=path or edge.get('evidence')!=path
            or not edge.get('at') or record.get('at','')<edge['at']
            or any(cp.get(k) for k in ('seek','unknown','zoom_required','pending_sweep','game_reentry',
                        'pokemon_reload','green_edge_link','green_motion_debt','screen_recovery','retry_event'))):
        return None
    return dict(side=side,y=y,origin=path,stage=key,run=run['run_id'],key=cp['camera_key'],
                at=record['at'],position=list(cp['position']))


def _animated_face(vision, views, masked, gray, direction, origin, tag_signal):
    """Veto only on motion copies. The original boundary proof remains mandatory.

    A stationary planning/dispatch pair can lose its fixed features after masking
    floating facility labels. Require that every significant remaining vector is
    local to the visible animated face, with no evidence of a global shift.
    """
    from dataclasses import replace
    if (direction!="down" or origin is None or origin.shape!=field.NATIVE
            or vision.motion(views[0],views[1],direction)!="NO_MOVEMENT_CONFIRMED"):
        return None
    fit=vision._sift_model(masked[0],masked[1])
    if fit is None:
        return None
    _,p,q=fit
    d=q-p
    active=np.max(np.abs(d),axis=1)>1.
    if (not np.all(np.isfinite(d)) or not np.all(np.isfinite(p))
            or not np.all(np.isfinite(q)) or np.count_nonzero(active)<6
            or np.count_nonzero(~active)<5 or np.max(np.abs(d))>7.
            or np.unique(np.rint(p[active]).astype(int),axis=0).shape[0]<4
            or np.max(np.abs(d[active,0]))>2.
            or abs(np.median(d[active,1]))<2. or np.ptp(p[active,0])<50
            or not (np.all(d[active,1]>1.) or np.all(d[active,1]<-1.))):
        return None
    bands=[]
    for v in views:
        hsv=cv2.cvtColor(v.image,cv2.COLOR_BGR2HSV)
        guards=[a.box for a in vision._snorlax_guards(hsv) if a.label=="snorlax_body"]
        if len(guards)!=1:
            return None
        x,y,r,b=guards[0]
        w,h=r-x,b-y
        if (w<250 or w>620 or not (0<x<r<v.image.shape[1] and 0<y<y+h*.20<v.image.shape[0])):
            return None
        bands.append((x+round(.27*w),y,r-round(.27*w),y+round(.20*h)))
    l,t=max(v[0] for v in bands),max(v[1] for v in bands)
    r,b=min(v[2] for v in bands),min(v[3] for v in bands)
    pts=np.concatenate((p[active],q[active]))
    if not (l<=min(pts[:,0]) and max(pts[:,0])<r and t<=min(pts[:,1]) and max(pts[:,1])<b):
        return None
    def exclude(v):
        mask=v.motion_mask.copy()
        mask[t:b,l:r]=0
        return replace(v,motion_mask=mask)
    clip=[exclude(v) for v in masked]
    face=[exclude(v) for v in views]
    signal=vision._sift_shift(face[0],face[3],(gray[0],gray[3]))
    if (signal is None or not (abs(signal[0])<1.2 and 2.1<=abs(signal[1])<6.5)
            or not np.all(np.abs(signal-tag_signal)<.6)):
        return None
    return clip,dict(face_box=[l,t,r,b],motion_points=int(active.sum()),signal_without_face=list(map(float,signal)))


def _tag_still(vision,views,natives,direction,*,origin=None,arrival=None):
    """DEC-47, all six independent pairs. A veto on losing the old origin,
    never an affirmative boundary test. Keep actor and safety masks intact.
    """
    from dataclasses import replace
    from itertools import combinations
    if len(views)!=4 or len(natives)!=4:
        return None
    pairs=list(combinations(range(4),2))
    if (direction not in ('up','down') or any(v.scene_key!='greengrass_isle' for v in views)
            or any(not usable(views[i],views[j]) or np.array_equal(views[i].image,views[j].image)
                   for i,j in pairs)):
        return None
    gray=[cv2.cvtColor(v.image,cv2.COLOR_BGR2GRAY) for v in views]
    # Small, predominantly vertical SIFT signal from the moving labels.
    signal=vision._sift_shift(views[0],views[3],(gray[0],gray[3]))
    if signal is None or not (abs(signal[0])<1.2 and 2.1<=abs(signal[1])<6.5):
        return None
    extended=abs(signal[1])>=4
    # An upward arrival also needs a fifth independent reference. It can
    # preserve the opposite only, never create the missing upper endpoint.
    arrival_path = None
    if extended and direction=="up":
        if not arrival or origin is not None or signal[1]>=0:
            return None
        arrival_path,origin = arrival
        if not arrival_path or any(np.array_equal(origin,im) for im in natives):
            return None
    if extended and (origin is None or origin.shape!=field.NATIVE):
        return None
    masked=[]
    tags=[]
    for v in views:
        mask=v.motion_mask.copy()
        tags.append([])
        for hit in vision._facility_labels(cv2.cvtColor(v.image,cv2.COLOR_BGR2HSV)):
            if hit.label=="landscape_facility_tag":
                x,y,r,b=hit.box
                cv2.rectangle(mask,(x-4,y-8),(r+4,y+(b-y)//4+8),0,-1)
                tags[-1].append((x,y,r,b))
        if np.array_equal(mask,v.motion_mask):
            return None
        masked.append(replace(v,motion_mask=mask))
    features=[camera.features(image,wide=True) for image in natives]
    extra={}
    overlay=None
    first_pair=vision.motion(masked[0],masked[1],direction)
    if first_pair!="NO_MOVEMENT_CONFIRMED":
        if first_pair!="UNKNOWN" or extended:
            return None
        # Only the two pre-dispatch views disagree after suppressing tags.
        # F.62 excludes independently verified animated foreground. Require
        # the stronger origin proof as well as the six original pairs.
        revised=_animated_face(vision,views,masked,gray,direction,origin,signal)
        if revised is None:
            return None
        overlay,face_proof=revised
    if extended or overlay is not None:
        # A larger signal is only meaningful when the actual tags explain
        # it. Independently match all four frames to the proven upper edge.
        offsets=[]
        for x,y,r,b in tags[0]:
            near=[q for q in tags[-1] if abs(q[0]-x)<=2 and abs(q[2]-r)<=2
                  and abs((q[1]-y)-float(signal[1]))<=1.5]
            if len(near)==1:
                offsets.append(near[0][1]-y)
        if len(offsets)<2:
            return None
        origin_sites=camera.features(origin,wide=True)
        fixes=[_fixed_link(origin_sites,t) for t in features]
        if any(not q or abs(q["scale"]-1)>.001 or abs(q["dx"])>1 or abs(q["dy"])>1
               or q["inliers"]<75 for q in fixes):
            return None
        if arrival_path:
            extra=dict(tag_offsets=list(map(int,offsets)),arrival_links=fixes,arrival_image=arrival_path)
        else:
            extra=dict(tag_offsets=list(map(int,offsets)),upper_links=fixes)
        if overlay is not None:
            extra["dynamic_foreground"]=face_proof
    proof=[]
    for i,j in pairs:
        link=_fixed_link(features[i],features[j])
        if (not link or abs(link["scale"]-1)>.001 or abs(link['dx'])>1 or abs(link['dy'])>1):
            return None
        for group in (views,masked):
            ground=vision._landmark_shift(group[i],group[j],(gray[i],gray[j]),direction)
            if ground is None or not np.array_equal(ground,(0,0)):
                return None
        if (i,j)!=(0,1) and vision.motion(masked[i],masked[j],direction)!="NO_MOVEMENT_CONFIRMED":
            return None
        if overlay is not None:
            ground=vision._landmark_shift(overlay[i],overlay[j],(gray[i],gray[j]),direction)
            if (ground is None or not np.array_equal(ground,(0,0))
                    or vision.motion(overlay[i],overlay[j],direction)!="NO_MOVEMENT_CONFIRMED"):
                return None
        proof.append([i,j,float(link['dx']),float(link['dy']),float(link['scale']),int(link['inliers'])])
    return dict(pairs=proof,signal=list(map(float,signal)),**extra)


def _tag_control(engine,serial):
    return (type(serial) is int and engine.io.input_serial==serial and engine.io.owns_input
            and not engine.io.manual_wait and not engine.zoom_pending and not engine.skill_return
            and not engine.pending_sweep and engine.io.adapter.landscape)


def retained_origin(engine,run,cp,key,direction,paths,views,dispatch,serial):
    """Check the planning, dispatch, early and late native images from one drag."""
    from sleep_vision import as_canvas
    saved=getattr(engine.vision,'last_shift',None)
    try:
        rec=_tag_origin(run,cp,key,direction)
        if (not rec or not _tag_control(engine,serial) or engine._stage(run,cp)!=(key,direction)
                or engine.cycle_id!=run['run_id'] or not engine.camera
                or engine.camera.path.name!=rec['key'] or engine.camera.env.get('scene')!=cp['scene_key']
                or len(paths)!=4 or len(set(paths))!=4 or rec['origin'] in paths
                or not image_record(rec['origin']) or len(views)!=3
                or cp.get('last_stage')!=key or (cp.get("intent") or {}).get("stage")!=key
                or (cp.get("intent") or {}).get("kind")!="swipe"):
            return None
        stamps=[views[0]._source_mono,dispatch[0],views[1]._source_mono,views[2]._source_mono]
        if not all(math.isfinite(a) and a<b and math.isfinite(b) for a,b in zip(stamps,stamps[1:])):
            return None
        raw=[]
        for view in views:
            frame=view._source_frame()
            if frame is None:
                return None
            raw.append(engine.io.native_for(frame))
        raw.insert(1,dispatch[1])
        for path,im in zip(paths,raw):
            item=image_record(path)
            if (not item or item[0].parent!=engine.io.directory/'screenshots'
                    or not np.array_equal(item[1],im)):
                return None
        planned,early,last=views
        check=engine.vision.inspect(as_canvas(raw[1]))
        # F.49.1 still requires all six pairs and the real dispatch image.
        # An extended tag test may only preserve an already proven upper
        # departure at its exact height, not a location along the route.
        origin=None
        if direction=="down" and rec["side"]=="up" and abs(rec["position"][1]-rec["y"])<=1:
            item=image_record(rec["origin"])
            origin=item[1] if item else None
        before=None
        if (direction=="up" and rec["side"]=="down" and getattr(engine,"_crossed_from_opposite",lambda *_:False)(cp,"up")
                and rec["position"][1]-rec["y"]>2*geo.VIRTUAL[1]//5):
            from sleep_vertical_evidence import arrival
            before=arrival(cp,key,serial,paths)
        if before:
            evidence=_tag_still(engine.vision,(planned,check,early,last),raw,direction,arrival=before)
        else:
            evidence=_tag_still(engine.vision,(planned,check,early,last),raw,direction,origin=origin)
        if evidence and _tag_control(engine,serial):
            return dict(rec,**evidence,images=list(paths),times=stamps,serial=serial,attempt=cp["intent"]["attempt"])
    except (AttributeError,KeyError,IndexError,TypeError,ValueError,OSError,cv2.error):
        return None
    finally:
        engine.vision.last_shift=saved
    return None


def preserve_origin(engine,run,cp,key,direction,proof):
    if not proof or not _tag_control(engine,proof.get("serial")):
        return None
    rec=_tag_origin(run,cp,key,direction)
    if (not rec or any(proof.get(k)!=v for k,v in rec.items())
            or engine._stage(run,cp)!=(key,direction)
            or run.get('attempts',{}).get(key)!=proof.get('attempt')):
        return None
    return {rec['side']:rec['y']}


def green_origin_seed(run,cp,stage,direction,new_key):
    """DEC-40. Save only provenance, no old locations or gesture coordinates."""
    try:
        side={"up":"down","down":"up"}[direction]
        prior=cp["target_origin"]
        edge=cp["vertical_calibration"][side]
        source=prior["evidence"]
        old_key=cp["camera_key"]
        if (cp["scene_key"]!="greengrass_isle" or cp.get("seek") or not _green_stage_open(cp)
                or not run.get("run_id") or not stage.startswith("patrol:lap-")
                or prior["stage"]!=stage or prior["side"]!=side or not prior.get("at")
                or not source or source!=cp["edge_evidence"][side] or source!=edge["evidence"]
                or old_key!=edge.get("camera_key") or old_key==new_key or not edge.get("at")
                or not edge.get("gesture") or cp.get("pending_sweep") or cp.get("intent")
                or cp.get("game_reentry") or cp.get("pokemon_reload")):
            return None
        if side=="up":
            last=run["direction_stages"][-1]
            if (last["direction"]!="up" or last["lap"]!=run["completed_laps"]+1
                    or last["evidence"][-1]!=source or not last.get("help_checked") or not last.get("candy_checked")):
                return None
        return dict(run=run["run_id"],stage=stage,side=side,source=source,
                    origin_at=prior["at"],edge_at=edge["at"],previous=old_key,current=new_key)
    except (KeyError,AttributeError,TypeError,IndexError):
        return None


def _green_record(key):
    """Resolve a profile without accepting a path from checkpoint data."""
    import hashlib
    if (not isinstance(key,str) or len(key)!=21 or key[16:]!=".json" or
            any(c not in "0123456789abcdef" for c in key[:16])):
        return None
    path=camera.STORE/key
    if not path.is_file() or path.resolve()!=path:
        return None
    data=guard.read_json(path)
    env=data["environment"]
    if (env.get("scene")!="greengrass_isle" or env.get("native")!=[3840,2400]
            or env.get("rotation")!=90 or not env.get("layout")
            or hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()[:16]!=key[:16]):
        return None
    rec=image_record(data["center"])
    if not rec or rec[0].stem!=data.get("sha256"):
        return None
    kind=data["source"]
    if kind=="pokemon-return":
        q=data["checks"]
        other=guard.run_image(q.get("proof"))
        if (not other or other.stem==rec[0].stem or guard.digest(other.read_bytes())!=other.stem
                or env["layout"]!="greengrass-"+rec[0].stem[:16]
                or not all(camera.aligned(q.get(k),center=True) for k in ("second_return","reverse"))):
            return None
    elif kind in ("live-observed","live-adjusted"):
        from types import SimpleNamespace
        if (env["layout"]!=kind[5:]+"-"+rec[0].stem[:16] or
                not audit_local(SimpleNamespace(path=path,data=data,reference=True,env=env),kind[5:],rec[0].stem)):
            return None
    else:
        return None
    return data,rec[1]

def _zoom_link(a,b):
    """Reciprocal, independently distributed terrain. No touch transforms."""
    ab=camera.register(a,b,wide=True,green_camera=True)
    ba=camera.register(b,a,wide=True,green_camera=True)
    # Outside the same-pose tolerance, green_camera enforces trimmed
    # support on BOTH sides in BOTH images. Large lateral shifts are not
    # covered by the vertical-only calibration.
    if any(not m or m["inliers"]<35 or abs(m["scale"]-1)<=.015
           or not .8<=m["scale"]<=1.25 or abs(m["dx"])>6
           or not all(math.isfinite(m[k]) for k in ("dx","dy","scale")) for m in (ab,ba)):
        return None
    for m,n in ((ab,ba),(ba,ab)):
        unit=_pan_combine(m,n)
        if (abs(unit["scale"]-1)>.004 or abs(unit["dx"])>3 or abs(unit["dy"])>4):
            return None
    return ab


def _zoom_origin_fit(side,origin,reference,a,b):
    """Map the fixed boundary of the viewport, not its centre.
    Reference is a separately verified current-scale layout photograph.
    """
    if side not in ("up","down"):
        return None
    steady=_fixed_link(a,b)
    if not steady or abs(steady["scale"]-1)>.004 or abs(steady["dx"])>3 or abs(steady["dy"])>4:
        return None
    via=_zoom_link(origin,reference)
    if not via:
        return None
    links=[]
    for live in (a,b):
        direct=_zoom_link(origin,live)
        current=_fixed_link(reference,live)
        if not current or not direct:
            return None
        indirect=_pan_combine(via,current)
        if not _pan_agrees(indirect,direct):
            return None
        # Upper and lower endpoints are clamped at opposite screen edges.
        # Applied only to a proven origin, never to points or helper boxes.
        limit=(-1 if side=="up" else 1)*(field.NATIVE[0]/2)
        y=direct["dy"]-(1-direct["scale"])*limit
        alt=indirect["dy"]-(1-indirect["scale"])*limit
        if abs(y-alt)>6 or not math.isfinite(y) or not math.isfinite(alt):
            return None
        links.append(dict(direct=direct,via_reference=indirect,dy=round(y,2),control_dy=round(alt,2)))
    m,n=links[0]["direct"],links[1]["direct"]
    if (not _pan_agrees(_pan_combine(m,steady),n) or abs(m["dx"]-n["dx"])>3
            or abs(m["dy"]-n["dy"])>4 or abs(m["scale"]-n["scale"])>.004
            or abs(links[0]["dy"]-links[1]["dy"])>4):
        return None
    return dict(method="green_cross_scale_origin",side=side,dy=links[1]["dy"],
                to_reference=via,pair=links,steady=steady)

def verify_origin_pair(io, frames, paths):
    if (len(paths)!=2 or len(frames)!=2 or not all(paths) or len(set(paths))!=2
            or frames[0] is frames[1]):
        return False
    for f,path in zip(frames,paths):
        try:
            saved=image_record(path)
            if not saved or saved[0].parent.name!="screenshots" or not np.array_equal(saved[1],io.native_for(f)):
                return False
        except (OSError,ValueError,TypeError,AttributeError,cv2.error):
            return False
    return True


def _return_context(run,cp,cam,seed,*,social=False):
    """Narrow F.42 case. No evidence of the down leg itself can come from this link."""
    if (run.get('purpose')!='patrol' or run.get('status')!='ACTIVE'
            or not run.get("cmd_owner") or not run.get("run_id") or not _green_stage_open(cp)
            or cp.get("scene_key")!='greengrass_isle' or cam.target or cam.turns
            or cam.env.get("scene")!=cp["scene_key"] or cam.data.get("source")!="pokemon-return"
            or run["run_id"]!=seed['run'] or seed['previous']!=cam.path.name or seed['side']!='up'
            or not seed['source'] or not seed.get('stage')
            or cp.get("last_motion") not in ("MOVED","NO_MOVEMENT_CONFIRMED")
            or any(cp.get(k) for k in ("seek","unknown","intent","pending_sweep","target_origin",
                    "edges","game_reentry","pokemon_reload","green_motion_debt","screen_recovery",
                    "last_vertical_path","retry_event","acquisition","social_cleanup"))):
        return False
    # The last real gesture can be an auxiliary reframe. It is not an
    # endpoint. Require its own scope to match the live downward stage.
    if seed["stage"]!=cp.get("last_stage"):
        part=cp.get("reframe_stage") or {}
        if not (social and cp.get("last_stage")=="reframe-bubble-help"
                and cp.get("last_motion")=="MOVED" and part.get("stage")==seed["stage"]
                and type(part.get("count")) is int and part["count"]>0):
            return False
    lap=run["completed_laps"]+1
    rows=run["direction_stages"]
    if not (1<=lap<=4 and len(rows)==2*lap-1 and seed['stage']==f"patrol:lap-{lap}-down"):
        return False
    row=rows[-1]
    edge=cam.data["vertical"]["up"]
    return (row["lap"]==lap and row["direction"]=="up" and row["help_checked"] and row["candy_checked"]
            and row['evidence'][-1]==seed['source']==edge['evidence']
            and edge['camera_key']==cam.path.name and seed["edge_at"]==edge["at"]
            and bool(edge.get("gesture")) and seed["edge_at"]<=seed['origin_at'])


def _return_receipt(event,run_id):
    if (not event or event.get("sale_cycle")!=run_id or not event.get('event_id')
            or event.get("resolution_status")!="RESOLVED" or event.get("sale_phase")
            or event.get('sale_submission_status')!='CONFIRMED' or event.get("sale_result_basis")!="receipt"
            or not event.get("post_exit_checked") or not event.get("below_cap_verified")
            or event.get("completed_sales_count")!=1 or event.get("total_sold_quantity")!=11
            or len(event.get('transactions') or [])!=1):
        return False
    tx=event["transactions"][0]
    bag=event["post_exit_check"]
    return (bag["total_verified"] is True and 0<=bag["used"]<bag["capacity"]
            and tx['quantity']==11 and tx['basis']=='receipt' and tx['item']==event["sale_item"]==bag['item']
            and tx['after_used']==bag["used"] and tx['after_capacity']==bag["capacity"]
            and tx["before_used"]-tx["after_used"]==11
            and event['opened_at']<=tx['at']<=event['resolved_at'])


def sale_return_seed(e,run,cp,account,cam,detail,old,local):
    """A -> verified local -> the same A. Keep only a reference, never Y or a touch."""
    try:
        if (e.camp_return_reason!="選單／食材包包" or e.pending_sweep or e.skill_return
                or not e.io.owns_input or e.io.manual_wait or not e.io.adapter.landscape
                or e.cycle_id!=run["run_id"] or old.get("returned") or old["current"]==old["previous"]
                or old.get('local_scope')!=[run["cmd_owner"],run["segment_index"]]
                or old['current']!=local["key"] or local["mode"]!="observed"
                or old["current"]!=cp["camera_key"] or not _return_context(run,cp,cam,old)
                or not detail or detail["key"]!=old["previous"] or detail["source"]!="pokemon-return"
                or detail["scene"]!=cp["scene_key"] or not detail["default_reference"]
                or detail['version']!=cam.env['version'] or not cam.env['version']
                or detail['inputs']!=e.io.input_serial or len(detail['match'])!=2
                or not all(camera.aligned(m,center=True) for m in detail['match'])):
            return None
        # The bag transition must be the only completed sale in this short interval.
        events=[v for v in account["bag_events"].values() if v.get('sale_cycle')==run['run_id']
                and v.get('opened_at','')>=local["at"]]
        if len(events)!=1 or not _return_receipt(events[0],run["run_id"]):
            return None
        event=events[0]
        if not old["origin_at"]<=local["at"]<=event["opened_at"]<=event["resolved_at"]<=detail["at"]:
            return None
        return dict(old,current=cam.path.name,returned=dict(via=old['current'],at=detail['at'],
                    local_at=local['at'],local_source=local['source'],event=event["event_id"],
                    resolved=event["resolved_at"],owner=run['cmd_owner'],segment=run['segment_index']))
    except (AttributeError,KeyError,IndexError,TypeError,ValueError):
        return None


def social_return_seed(e,run,cp,account,cam,detail,old,local):
    """An inert in-process pointer while the normal social return finishes.

    It cannot survive a new worker and never carries a position. Nothing is
    added to the checkpoint or the receipt during the pending return.
    """
    try:
        slot=run["social_slot"]
        visit=account["social_schedule"]
        receipt=run["social_result"]
        action=cp["intent"]
        scope=[e.token,run["segment_index"]]
        if (e.camp_return_reason!="社群研究" or e.pending_sweep or e.skill_return
                or any(cp.get(k) for k in ("pending_sweep","screen_recovery","game_reentry","unknown",
                    "retry_event","pokemon_reload","green_motion_debt","acquisition","wait_stage"))
                or not receipt.get("at") or not cp.get("social_opened_at")
                or not e.io.owns_input or e.io.manual_wait or not e.io.adapter.landscape
                or e.cycle_id!=run["run_id"] or not e.token or run["cmd_owner"]!=e.token
                or run["status"]!="ACTIVE" or run["purpose"]!="patrol" or not _green_stage_open(cp)
                or run["social_due"] or run.get("social_interruption") or cp.get("social_cleanup")
                or cp["social_phase"]!="FINISHED" or cp["social_process"]!=e.token
                or (action["kind"],action["phase"],action["next"])!=("social","RETURN_MENU","CAMP")
                or not slot or visit["last_attempt_slot"]!=slot or visit.get("pending_slot")
                or visit["result"]!="RETURN_PENDING" or visit["attempts"]!=1
                or receipt!=visit["receipt"] or receipt["result"]!="REWARD_CONFIRMED"
                or not receipt.get("evidence") or account.get("active_bag_event_id")
                or old.get("returned") or old["local_scope"]!=scope or old["run"]!=run["run_id"]
                or old["side"]!="up" or cp.get("seek") or not 0<=run["completed_laps"]<4
                or len(run['direction_stages'])!=run["completed_laps"]*2+1
                or old["stage"]!=f"patrol:lap-{run['completed_laps']+1}-down"
                or old["current"]==old["previous"] or old["current"]!=cp["camera_key"]
                or old["current"]!=local["key"] or local["mode"]!="observed"
                or detail["key"]!=cam.path.name or detail["key"]!=old["previous"]
                or detail["source"]!="pokemon-return" or not detail["default_reference"]
                or detail["scene"]!="greengrass_isle" or detail["version"]!=cam.env["version"]
                or not cam.env["version"] or detail["inputs"]!=e.io.input_serial
                or len(detail["match"])!=2 or not all(camera.aligned(m,center=True) for m in detail["match"])
                or not old["origin_at"]<=local["at"]<=visit["last_attempt_at"]<=cp["social_opened_at"]
                       <=receipt["at"]<=detail["at"] or slot>visit["last_attempt_at"]):
            return None
        return dict(old,current=cam.path.name,returned=dict(via=old["current"],at=detail["at"],
            local_at=local["at"],local_source=local["source"],owner=e.token,segment=run["segment_index"],
            slot=slot,attempt=visit["last_attempt_at"],opened=cp["social_opened_at"],
            receipt=dict(receipt),serial=e.io.input_serial))
    except (KeyError,TypeError,ValueError,AttributeError,IndexError):
        return None


def _social_origin_valid(e,run,cp,account,seed):
    """A pending visit is never evidence. Re-check after commit and at use."""
    visit=account["social_schedule"]
    done=seed["returned"]
    result=done["receipt"]
    return bool(getattr(e,"_social_origin_candidate",None) is seed and not cp.get("green_edge_link")
                and cp["social_phase"]=="FINISHED" and not run["social_due"]
                and not cp.get("social_cleanup") and not run.get("social_interruption")
                and done["owner"]==e.token==cp["social_process"]==run["cmd_owner"]
                and not cp.get("seek") and 0<=run["completed_laps"]<4
                and seed["stage"]==f"patrol:lap-{run['completed_laps']+1}-down"
                and e.io.input_serial==done["serial"]==cp["field_check"]["inputs"]
                and not any(account.get(k) for k in ("active_bag_event_id","cmd_ingredient_blocked","banner_recovery"))
                and not any(visit.get(k) for k in ("receipt","pending_slot"))
                and visit["attempts"]==1 and done["attempt"]==visit["last_attempt_at"]
                and done["opened"]==cp["social_opened_at"]
                and visit["last_success_slot"]==visit["last_attempt_slot"]==run["social_slot"]==done["slot"]
                and visit["result"]==result["result"]=="REWARD_CONFIRMED"
                and visit["last_receipt"]==run["social_result"]==result
                and visit["camp_evidence"] and visit["camp_evidence"]!=result["evidence"]
                and done["at"]<=visit["last_success_at"])


def returned_origin_valid(e,run,cp,account,cam,seed,*,social=False):
    """Recheck the original, binding and receipt before and inside the state transaction."""
    try:
        returned=seed['returned']
        now=cp["field_check"]
        if social:
            if not _social_origin_valid(e,run,cp,account,seed):
                return False
        else:
            event=account["bag_events"][returned['event']]
            if not (event["event_id"]==returned["event"] and event["resolved_at"]==returned["resolved"]
                    and _return_receipt(event,run['run_id'])
                    and seed["origin_at"]<=returned["local_at"]<=event["opened_at"]<=event["resolved_at"]<=now["at"]):
                return False
        return bool(_return_context(run,cp,cam,seed,social=social) and not cp.get("zoom_required")
                    and not cp.get("field_binding") and cp['camera_key']==seed['current']==seed['previous']
                    and seed['current']!=returned['via'] and cp["edge_evidence"]["up"]==seed["source"]
                    and returned['owner']==run['cmd_owner'] and returned['segment']==run['segment_index']
                    and seed['local_scope']==[run['cmd_owner'],run['segment_index']]
                    and now['source']=="pokemon-return" and now["key"]==cam.path.name
                    and now["default_reference"] and now['at']==returned['at']
                    and now["scene"]==cp["scene_key"] and now['version']==cam.env["version"]
                    and len(now["match"])==2 and all(camera.aligned(x,center=True) for x in now["match"])
                    and e.cycle_id==run['run_id'] and e.io.owns_input and not e.io.manual_wait
                    and e.io.adapter.landscape and not e.pending_sweep and not e.skill_return and not e.zoom_pending)
    except (AttributeError,KeyError,IndexError,TypeError,ValueError):
        return False


def returned_origin_fit(e,run,cp,stage,direction,early,frame,late,*,social=False):
    """F.42 only. The temporary view cannot supply a displacement or a touch."""
    try:
        seed=e._social_origin_candidate if social else cp['green_edge_link']
        account=e._state()[2]
        cam=e.camera
        if (direction!='down' or stage!=seed['stage'] or not usable(early,late)
                or early.scene_key!='greengrass_isle' or early._source_frame() is None
                or late._source_frame() is not frame or early._source_frame() is frame
                or not returned_origin_valid(e,run,cp,account,cam,seed,social=social)
                or not e._collect_stationary(early,late)):
            return None
        if social:
            # Keep disk/PNG work out of the checkpoint transaction.
            visit=account["social_schedule"]
            images=(visit["last_receipt"]["evidence"],visit["camp_evidence"])
            if any(not image_record(p) for p in images):
                return None
        primary,center=_green_record(seed['previous'])
        via,_=_green_record(seed['returned']['via'])
        base=lambda d:{k:v for k,v in d['environment'].items() if k!='layout'}
        if (primary!=json.loads(json.dumps(cam.data)) or primary['environment']!=cam.env
                or via['source']!='live-observed' or base(via)!=base(primary)
                or via["sha256"]!=seed['returned']["local_source"] or via['at']!=seed['returned']['local_at']
                or via['sha256']==primary['sha256'] or cam.wide_reference is None):
            return None
        first=e.io.native_for(early._source_frame())
        last=e.io.native_for(frame)
        if (first is None or last is None or np.shares_memory(first,last) or np.array_equal(first,last)
                or any(np.array_equal(f,center) for f in (first,last))):
            return None
        fit=camera.greengrass_offset(cam,seed["source"],first,last)
        if not fit or not math.isfinite(fit['dy']) or fit['dy']>=0:
            return None
        # Explicitly reject color/actor-only evidence and require both sides.
        if not steady_sweep_ground(early,late):
            return None
        fit.update(method="same_default_after_social" if social else "same_default_after_sale",stage=stage,serial=e.io.input_serial)
        if social:
            fit.update(camp=visit["camp_evidence"],completed=visit["last_success_at"])
        return fit
    except (OSError,ValueError,AttributeError,TypeError,IndexError,KeyError,cv2.error):
        return None


def cross_scale_origin(engine,run,cp,stage,direction,early,frame,late):
    """Rebase the opposite origin only. Never use a different layout to grant an edge."""
    try:
        seed=cp["green_edge_link"]
        cam=engine.camera
        side={"up":"down","down":"up"}[direction]
        scene="greengrass_isle"
        if (not run.get("run_id") or seed["run"]!=run["run_id"] or seed["stage"]!=stage
                or seed["side"]!=side or seed["current"]!=cam.path.name
                or seed["current"]!=cp["camera_key"] or seed["previous"]==seed["current"]
                or cp["scene_key"]!=scene or cam.env["scene"]!=scene or cam.target or cam.turns
                or not engine.io.adapter.landscape or engine.io.manual_wait or engine.zoom_pending
                or not _green_stage_open(cp) or not usable(early,late) or late.scene_key!=scene
                or not engine._collect_stationary(early,late)
                or any(cp.get(k) for k in ("seek","unknown","intent","pending_sweep","target_origin",
                        "edges","game_reentry","pokemon_reload","zoom_required","green_motion_debt"))):
            return None
        old_data,old_ref=_green_record(seed["previous"])
        new_data,new_ref=_green_record(seed["current"])
        base=lambda d:{k:v for k,v in d["environment"].items() if k!="layout"}
        if (new_data!=json.loads(json.dumps(cam.data)) or old_data["sha256"]==new_data["sha256"]
                or base(old_data)!=base(new_data) or new_data["environment"]!=cam.env):
            return None
        record=old_data["vertical"][side]
        if (record["camera_key"]!=seed["previous"] or seed["edge_at"]!=record["at"]
                or record["evidence"]!=seed["source"] or not record.get("gesture")):
            return None
        if side=="up":
            row=run["direction_stages"][-1]
            if (row["direction"]!="up" or row["lap"]!=run["completed_laps"]+1
                    or row["evidence"][-1]!=seed["source"] or not row["help_checked"] or not row["candy_checked"]):
                return None
        raw=image_record(seed["source"])
        if not raw or raw[0].parent.name!="screenshots" or raw[0].stem in (old_data["sha256"],new_data["sha256"]):
            return None
        first=early._source_frame()
        if first is None or first is frame or late._source_frame() is not frame:
            return None
        native=[engine.io.native_for(x) for x in (first,frame)]
        if (any(not isinstance(im,np.ndarray) or im.shape!=field.NATIVE or im.dtype!=np.uint8 for im in native)
                or np.array_equal(*native) or any(np.array_equal(raw[1],f) or
                        np.array_equal(new_ref,f) or np.array_equal(old_ref,f) for f in native)):
            return None
        ref,origin,a,b=(camera.features(im,wide=True) for im in (new_ref,raw[1],*native))
        fit=_zoom_origin_fit(side,origin,ref,a,b)
        if not fit:
            return None
        # If the previous profile can see this edge and the new reference,
        # it must agree independently. Do not infer a centre on a local pose.
        old=camera.features(old_ref,wide=True)
        anchor=camera.register(old,origin,wide=True,green_camera=True)
        baseline=camera.register(old,ref,wide=True,green_camera=True)
        if anchor and (not camera.aligned(anchor) or abs(anchor["scale"]-1)>.01 or abs(anchor["dx"])>6):
            return None
        if baseline and (abs(baseline["scale"]-fit["to_reference"]["scale"])>.004 or abs(baseline["dx"])>6):
            return None
        if anchor and baseline and not _pan_agrees(_pan_combine(anchor,fit["to_reference"]),baseline):
            return None
        fit.update(current=seed["current"],previous=seed["previous"],source=raw[0].stem,
                   old_anchor=anchor,profile_fit=baseline,stage=stage)
        return fit
    except (OSError,ValueError,TypeError,AttributeError,KeyError,IndexError,cv2.error):
        return None


def _stage_heights(cp, stage, start, end, since, frame_dir):
    """DEC-42. Choose two real interior heights before reading any match result."""
    from datetime import datetime
    tab = cp["island_observations"]
    if (tab["scene"] != "greengrass_isle" or tab["key"] != cp["camera_key"]
            or len(tab["traversal"]) != len(tab["settling"]) or abs(end-start) < 360):
        return None
    stamp = datetime.fromisoformat(since)
    if not stamp.tzinfo:
        return None
    pool = []
    for visit, step in zip(tab["traversal"], tab["settling"]):
        if step["stage"] != stage:
            continue
        when = datetime.fromisoformat(visit["at"])
        if when <= stamp:
            continue  # An earlier attempt at the same lap is not this stage.
        paths = step.get("before_after")
        if not paths:
            continue
        serial = visit["serial"]
        if (visit["scene"] != tab["scene"] or type(serial) is not int or serial != step["serial"]
                or not isinstance(paths,list) or len(paths)!=2 or paths[0]==paths[1]
                or not math.isfinite(visit["scale"]) or abs(visit["scale"]-1)>.01
                or not math.isfinite(visit["dy"])):
            return None
        y = visit["dy"]
        if (Path(paths[0]).parent != frame_dir or Path(paths[1]).parent != frame_dir
                or not min(start,end)+120 <= y <= max(start,end)-120 or abs(y)<120):
            continue
        pool.append(dict(y=y,at=visit["at"],file=paths[0],serial=serial))
    # Distinct, ordered samples from a single forward passage, not a sum of swipes.
    pairs = [(p,q) for i,p in enumerate(pool) for q in pool[i+1:]
             if p["file"]!=q["file"] and p["serial"]<q["serial"]
             and datetime.fromisoformat(p["at"])<datetime.fromisoformat(q["at"])
             and (q["y"]-p["y"])*(1 if end>start else -1)>=120]
    return min(pairs, key=lambda v: abs(v[0]["y"]-(2*start+end)/3)
               +abs(v[1]["y"]-(start+2*end)/3), default=None)


def _same_scale_paths(engine, run, cp, side, source, origin, ref_link, a, b, steady):
    """No direct endpoint overlap. Independently close both routes against both
    the old endpoint and the intact local reference, on each new image.
    Nothing in this function can move the camera, assert a new end or count a lap.
    """
    cam = engine.camera
    record = cp["target_origin"]
    direction = {"down":"up","up":"down"}[side]
    stage = record["stage"]
    if (not run.get("run_id") or run.get("status")!="ACTIVE" or run.get("completed_laps",4)>=4
            or not stage.startswith("patrol:lap-") or engine._stage(run,cp)!=(stage,direction)
            or run.get("run_id") != engine.cycle_id or record.get("evidence")!=str(source)
            or getattr(engine,"skill_return",False) or getattr(engine,"pending_sweep",None)
            or engine.zoom_pending or cp.get("green_motion_debt") or cp.get("green_edge_link")
            or cp.get("last_motion") not in ("MOVED","NO_MOVEMENT_CONFIRMED")
            or any(camera.register(t,origin,wide=True) is not None for t in (a,b))):
        return None
    edge = cp["vertical_calibration"][side]
    if (cam.data.get("vertical",{}).get(side)!=edge or not edge.get("at")
            or edge["at"]>record["at"] or cam.data["at"]>record["at"]):
        return None
    if side=="up":
        last=run["direction_stages"][-1]
        if (last["direction"]!="up" or last["lap"]!=run["completed_laps"]+1
                or last["evidence"][-1]!=str(source) or not last.get("help_checked")
                or not last.get("candy_checked")):
            return None
    saved=binding(cam)
    if (not saved or saved["mode"]!="observed" or not _pan_binding_matches(engine,cp,saved)
            or observed_environment(saved["base"],saved["source"],"observed")!=cam.env
            or not audit_local(cam,"observed",saved["source"])):
        return None
    base=image_record(cam.data["center"])
    if not base or base[0].stem!=saved["source"] or base[0].stem==source.stem:
        return None
    ref=cam.wide_reference
    fresh=[_fixed_link(ref,f) for f in (a,b)]
    if (not all(fresh) or not _pan_agrees(_pan_combine(fresh[0],steady),fresh[1])):
        return None
    start=camera.register(ref,origin,wide=True)
    if not start or not _pan_agrees(_pan_combine(start,ref_link),dict(dx=0.,dy=0.,scale=1.)):
        return None
    end=fresh[-1]["dy"]
    if (end-start["dy"])*(1 if direction=="up" else -1)<=0:
        return None
    pair=_stage_heights(cp,stage,start["dy"],end,record["at"],source.parent)
    if not pair:
        return None
    results,details,mids=[],[],[]
    used={source.stem,base[0].stem}
    for step in pair:
        item=image_record(step["file"])
        if not item or item[0].parent!=source.parent or item[0].stem in used:
            return None
        used.add(item[0].stem)
        mid=camera.features(item[1],wide=True)
        t=_fixed_link(ref,mid)
        old=_fixed_link(origin,mid)
        if (not t or not old or abs(t["dy"]-step["y"])>6
                or not _pan_agrees(_pan_combine(ref_link,t),old)):
            return None
        links=[_fixed_link(mid,k) for k in (a,b)]
        if not all(links):
            return None
        fits=[_pan_combine(t,leg) for leg in links]
        for fit,leg,expected in zip(fits,links,fresh):
            projected=_pan_combine(old,leg)
            if (not _pan_agrees(fit,expected) or not _pan_agrees(projected,_pan_combine(ref_link,expected))
                    or any(abs(m["dx"])>6 or abs(m["scale"]-1)>.01 for m in (fit,projected))):
                return None
        if not _pan_agrees(_pan_combine(fits[0],steady),fits[1]):
            return None
        mids.append(mid)
        results.append(fits)
        details.append(dict(sha=item[0].stem,at=step["at"],serial=step["serial"],
                            from_center=t,from_origin=old,pair=links))
    across=_fixed_link(*mids)
    if (not across or any(not _pan_agrees(_pan_combine(details[0][k],across),details[1][k])
                          for k in ("from_center","from_origin"))
            or abs(details[1]["from_center"]["dy"]-details[0]["from_center"]["dy"])<120
            or not all(_pan_agrees(p,q) for p,q in zip(*results))):
        return None
    return dict(fits=results,via=details,primary=fresh,across=across,stage=stage,run=run["run_id"],
                reference=saved["source"],origin_at=record["at"])


def local_edge_pair(engine, cp, side, early, late, *, same_side=False, stage_run=None):
    """F.60. Verify an existing edge in this layout. Never originate a new edge or tap.

    Match the photograph of the established boundary itself, not the sign of
    a coordinate relative to the centre of a possibly off-centre observation.
    Only trust new records that bind the gesture, image and camera together.
    """
    try:
        cam = engine.camera
        record = cp["vertical_calibration"][side]
        key = cam.path.name
        scene = "greengrass_isle"
        source = record["evidence"]
        if (side not in ("up", "down") or not source or cp["edge_evidence"][side] != source
                or not record.get("gesture") or record.get("camera_key") != key or not key
                or cp.get("camera_key") != key or cp.get("scene_key") != scene
                or cam.env.get("scene") != scene or cam.target or getattr(cam, "turns", None)
                or cam.data["environment"] != cam.env or guard.read_json(cam.path) != json.loads(json.dumps(cam.data))
                or not engine.io.adapter.landscape or engine.io.manual_wait
                or cp.get("unknown") or cp.get("zoom_required") or cp.get("pending_sweep")
                or cp.get("game_reentry") or cp.get("pokemon_reload") or not _green_stage_open(cp)
                or not usable(early,late) or late.scene_key != scene or not engine._collect_stationary(early,late)):
            return None
        if same_side:
            if not engine._verified_edge(cp, side):
                return None
        elif (cp.get("intent") or cp.get("seek") or cp.get("edges") or
              (cp.get("target_origin") or {}).get("evidence") != source or cp["target_origin"].get("side") != side):
            return None
        proof = image_record(source)
        if not proof or proof[0].parent.name != "screenshots":
            return None
        x, y = early._source_frame(), late._source_frame()
        if x is None or y is None or x is y:
            return None
        native = [engine.io.native_for(f) for f in (x,y)]
        if (any(not isinstance(f,np.ndarray) or f.shape != field.NATIVE or f.dtype != np.uint8 for f in native)
                or np.array_equal(*native) or any(np.array_equal(proof[1], f) for f in native)):
            return None
        origin, a, b = (camera.features(im,wide=True) for im in (proof[1], *native))
        steady = _fixed_link(a,b)
        if (not steady or abs(steady["dx"]) > 3 or abs(steady["dy"]) > 4 or abs(steady["scale"]-1) > .004):
            return None
        direct = [_fixed_link(origin,f) for f in (a,b)]
        # Very distant ends can have no overlap. Require two independently
        # registered intermediate heights and a verified local camera binding.
        method = "edge_pair_direct"
        via, bridge = [], None
        if not all(direct):
            if same_side or cam.data.get("source") != "live-observed":
                return None
            # No bypass for a contradictory origin-to-current transform.
            if any(not m and camera.register(origin, f, wide=True) is not None for m,f in zip(direct,(a,b))):
                return None
            link = _fixed_link(origin,cam.wide_reference)
            pan = confirmed_vertical_pose(engine,cam,cp,early,y,late)
            if not link:
                return None
            # DEC-42. The centre may already see both current frames even
            # though neither overlaps the far edge. A weak or one-sided raw
            # direct fit, conflicting pose or missing second height is a veto.
            if not pan and stage_run is not None and not any(direct):
                bridge=_same_scale_paths(engine,stage_run,cp,side,proof[0],origin,link,a,b,steady)
                pan=bridge
            if not pan:
                return None
            merged = [[_pan_combine(link,leg) for leg in path] for path in pan["fits"]]
            if (len(merged) != 2 or not all(_pan_agrees(u,v) for u,v in zip(*merged))
                    or any(abs(m["dx"]) > 6 or abs(m["scale"]-1) > .01 for pair in merged for m in pair)
                    or any(d and not _pan_agrees(d,m) for pair in merged for d,m in zip(direct,pair))):
                return None
            method, via, direct = "edge_pair_overlap", pan["via"], merged[0]
        m, n = direct
        if (abs(m["dy"]-n["dy"]) > 4 or abs(m["dx"]-n["dx"]) > 3 or
                abs(m["scale"]-n["scale"]) > .004 or not _pan_agrees(_pan_combine(m,steady),n)):
            return None
        # If an independent reference is visible it must not contradict the local result.
        base = camera.register(cam.wide_reference,origin,wide=True)
        for live,delta in zip((a,b),direct):
            check = camera.register(cam.wide_reference, live, wide=True)
            if any(z and (not camera.aligned(z) or abs(z["scale"]-1) > .01 or abs(z["dx"]) > 6)
                   for z in (base,check)):
                return None
            if base and check and not _pan_agrees(_pan_combine(base,delta),check):
                return None
        if same_side and any(math.hypot(m["dx"]*geo.VIRTUAL_SCALE[0],m["dy"]*geo.VIRTUAL_SCALE[1]) > 24
                             for m in direct):
            return None
        result=dict(method=method,dy=n["dy"],relative=direct,steady=steady,via=via,key=key,source=proof[0].stem)
        if bridge:
            result.update(method="green_same_scale_origin",route={k:v for k,v in bridge.items() if k!="via"})
        return result
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, cv2.error):
        return None



def steady_sweep_ground(base, live, *, _wide=None):
    """Use only the terrain masks of the two full inspections, not sky/actors or HUD colour."""
    if not usable(base,live):
        return None
    def terrain(v):
        xy, desc = _wide(v) if _wide is not None else camera.features(v.image,wide=True)
        mask = v.motion_mask
        if desc is None or not isinstance(mask,np.ndarray) or mask.shape != v.image.shape[:2]:
            return None
        x,y = np.floor(xy * np.array([mask.shape[1]/960,mask.shape[0]/600])).astype(int).T
        keep = mask[np.clip(y,0,mask.shape[0]-1),np.clip(x,0,mask.shape[1]-1)] != 0
        return (xy[keep],desc[keep]) if keep.sum() >= 35 else None
    a,b = terrain(base),terrain(live)
    fit = _fixed_link(a,b) if a and b else None
    if (not fit or abs(fit["scale"]-1) > .004 or abs(fit["dx"]) > 3 or abs(fit["dy"]) > 4):
        return None
    return fit


def find_row_owner(base, live, box, body):
    return _row_texture(base,live,box,body,False)


def local_row_owner(base,live,box,body):
    return _row_texture(base,live,box,body,"local")


def skill_pixel_shift(base, live, box, body):
    """Displacement evidence only. A match cannot supply a touch coordinate."""
    return _row_texture(base,live,box,body,True)


def _row_texture(base, live, box, body, one_vertical):
    """Re-detect the owner itself on the new pixels even after the bubble disappeared.

    An irreversible partial row may not be retargeted. Require a distinct
    high-contrast interior match and the same measured location in work pixels.
    This is a veto, never a substitute for a harvest/body or safe-zone check.
    """
    from sleep_vision import reduced
    if not box or len(box)!=4 or not body:
        return None
    l,t = reduced(box[:2])
    r,b = reduced(box[2:])
    u,v = reduced(body)
    h,w = base.image.shape[:2]
    if not (0 <= l < u < r <= w and 0 <= t < v < b <= h and min(r-l,b-t) >= 28):
        return None
    # Exclude feet, label, background margins and floating items outside the body.
    dx,dy = (r-l)//6,(b-t)//6
    x,y,end,bot = l+dx,t+dy,r-dx,b-dy
    template = base.image[y:bot,x:end]
    if (min(template.shape[:2]) < 16 or
            cv2.cvtColor(template,cv2.COLOR_BGR2GRAY).std() < 12):
        return None
    pad = max(24, min(90, (r-l)//2))
    left,top = max(x-pad,0),max(y-pad,0)
    roi = live.image[top:min(h,bot+pad),left:min(w,end+pad)]
    scores = cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
    _, score, _, (px,py) = cv2.minMaxLoc(scores)
    if not math.isfinite(score) or score < .85:
        return None
    yy,xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
    far = scores[(xx-px)**2+(yy-py)**2 >= max(12,min(template.shape[:2])//3)**2]
    if not far.size or not float(far.max()) < score-.08:
        return None
    # The outer silhouette can animate. Re-locate the interior around the
    # acknowledged body independently. It must be uniquely stationary, with
    # supporting model texture at the very same location on the new image.
    radius = min(36,u-l,r-u,v-t,b-v)
    if radius < 12:
        return None
    patch = base.image[v-radius:v+radius,u-radius:u+radius]
    if cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).std()<12:
        return None
    cx,cy = max(0,u-radius-pad),max(0,v-radius-pad)
    search = live.image[cy:min(h,v+radius+pad),cx:min(w,u+radius+pad)]
    body_scores = cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
    _, peak, _, (mx,my) = cv2.minMaxLoc(body_scores)
    yy,xx = np.ogrid[:body_scores.shape[0],:body_scores.shape[1]]
    alternatives = body_scores[(xx-mx)**2+(yy-my)**2 >= radius**2]
    if (not math.isfinite(peak) or peak < .90 or not alternatives.size
            or not float(alternatives.max()) < peak-.08):
        return None
    fresh_x, fresh_y = mx+cx+radius, my+cy+radius
    if one_vertical=="local":
        # Two independent template peaks must agree. This tolerance never
        # authorises a body tap or a new projection of a previous frame.
        delta=(fresh_x-u,fresh_y-v)
        if (max(map(abs,delta))>min(4,radius//4) or
            abs(px+left-x-delta[0])>2 or abs(py+top-y-delta[1])>2):
            return None
        return dict(method="local_core",delta=delta,score=float(score),core=float(peak),
                    point=[fresh_x,fresh_y],work_box=[l,t,r,b])
    if one_vertical:
        step=fresh_y-v
        if (fresh_x!=u or abs(step)!=1 or px+left!=x or py+top-y!=step
                or not float(scores[y-top,x-left])>=.80):
            return None
        return dict(dx=0,dy=int(step),score=round(score,4),core=round(peak,4))
    if ((fresh_x,fresh_y)!=(u,v) or abs(px+left-x)>2 or abs(py+top-y)>5
            or not float(scores[y-top,x-left])>=.80):
        return None
    return dict(score=round(score,4), core=round(peak,4), point=[fresh_x,fresh_y],
                work_box=[fresh_x-(u-l),fresh_y-(v-t),fresh_x+(r-u),fresh_y+(b-v)])


def verified_local(env,record,a,b,*,engine=None,cp=None,frame=None):
    if not usable(a,b) or not isinstance(record,dict) or record.get("base")!=env or env.get('scene')!=a.scene_key:
        return None
    key=record.get('source')
    if not isinstance(key,str) or record.get('mode') not in ('observed','adjusted'):
        return None
    try:
        scope=observed_environment(env,key,record['mode'])
    except ValueError:
        return None
    cam=camera.Camera(scope)
    if (cam.path.name!=record.get('key') or cam.data.get('at')!=record.get('at')
            or not audit_local(cam,record['mode'],key)):
        return None
    x,y=cam.measure(a.image),cam.measure(b.image)
    if ((x is None or y is None) and engine is not None and cp and frame is not None
            and record.get("mode")=="observed" and env.get("scene")=="greengrass_isle"):
        cam.base_environment=env
        proof=confirmed_vertical_pose(engine,cam,cp,a,frame,b,work_fits=(x,y))
        if proof:
            return cam,proof
    if not (camera.aligned(x) and camera.aligned(y) and min(x["inliers"],y["inliers"])>=24
            and abs(x["scale"]-y["scale"])<.004 and abs(x['dx']-y['dx'])<=5 and abs(x['dy']-y['dy'])<=6):
        return None
    cam.base_environment=env
    return cam,y


def binding(cam):
    if (not isinstance(getattr(cam,"data",None),dict)
            or cam.data.get("source") not in ("live-observed","live-adjusted")):
        return None
    return dict(base=cam.base_environment,source=cam.data["sha256"],mode=cam.data["source"][5:],
                key=cam.path.name,at=cam.data["at"])


def _overlaps(t,pts,dist):
    return [p for p in pts if p.kind==t.kind and p.label==t.label and math.dist(p.point,t.point)<=dist]


def occluded_foot(v):
    """Require a real unsweepable residual and exactly one local named owner.

    Mere proximity to a drop, an unconfirmed disappearance, a blocked skill
    or a walking body is insufficient. This function grants no drop tap.
    """
    out=[]
    if not getattr(v,'camp',False) or getattr(v,'sweep_block',None) is None:
        return out
    for t in sightings(v):
        if (t.kind not in ('berry','ingredient') or len(_overlaps(t,sightings(v),55))!=1
                or _overlaps(t,v.targets,55)):
            continue
        x,y=t.point
        owners=[(lab,pt) for lab,pt,(l,top,r,b) in v.feet_regions if l<=x<r and top<=y<b]
        if len(owners)!=1:
            continue
        lab,body=owners[0]
        if lab in ('helper','unknown','') or sum(k==lab and math.dist(body,p)<125 for k,p in v.helpers)!=1:
            continue
        wx,wy=round(x*geo.WORK[0]/geo.VIRTUAL[0]),round(y*geo.WORK[1]/geo.VIRTUAL[1])
        if 0<=wy<v.sweep_block.shape[0] and 0<=wx<v.sweep_block.shape[1] and v.sweep_block[wy,wx]>0:
            out.append((str(lab),tuple(map(int,body)),t))
    return out


def station_evidence(a,b,cp):
    """Link a repeated occlusion to one already-tracked item in world space."""
    if not usable(a,b) or cp.get("position") is None or not field.stationary_views(a,b):
        return None
    early=occluded_foot(a)
    late=occluded_foot(b)
    if not early or not late:
        return None
    dx,dy=cp['position']
    tracks=cp.get("pending_drops",[])+cp.get("tracks",[])
    for lab,body,t in late:
        compatible=[q for name,p,q in early if name==lab and math.dist(body,p)<=32
                    and q.kind==t.kind and q.label==t.label and math.dist(q.point,t.point)<=22]
        if len(compatible)!=1:
            continue
        world=(int(t.point[0]-dx),int(t.point[1]-dy))
        matches=[x for x in tracks if x.get('id') and x.get("kind")==t.kind and x.get("label")==t.label
                 and x.get("state") in ("SEEN","PENDING","PRESENT","UNKNOWN")
                 and not x.get("unlocated") and x.get("world") and not x.get("hud_verified")
                 and not x.get("superseded_by_spawn") and math.dist(x["world"],world)<=22]
        if len(matches)!=1:
            continue
        if not (matches[0].get("attempts",0)>=1 or matches[0].get("reposition_count",0)>=1
                or matches[0].get("rescan_count",0)>=1):
            continue
        return dict(owner=lab,world_body=[int(body[0]-dx),int(body[1]-dy)],
                    item=matches[0]["id"],world=list(world),kind=t.kind,label=t.label,scene=b.scene_key)
    return None


def same_block(a,b):
    return bool(a and b and all(a.get(k)==b.get(k) for k in ('scene','owner','kind','label','item'))
                and math.dist(a['world_body'],b['world_body'])<=48 and math.dist(a["world"],b["world"])<=22)


def qualify_station(previous,current,stage,now,*,minimum=90):
    """A repeat must persist past a different vertical traversal and fresh rechecks."""
    if current is None:
        return None,False
    if (not previous or not same_block(previous,current) or now<previous["since"]
            or now-previous["since"]>1800 or stage<previous["stage"]):
        return dict(current,since=now,stage=stage,samples=1,last=now),False
    if now-previous['last']<4:
        return previous,False
    updated=dict(previous,samples=previous['samples']+1,last=now)
    return updated,(stage>previous['stage'] and now-previous['since']>=minimum and updated['samples']>=3)


def note_view(cp,view,match,*,sid=None,prior=None):
    """Call inside an existing checkpoint update. Never infer a missing fifth helper."""
    if (not view.camp or not getattr(view,'hud_verified',False)
            or not getattr(view,'scene_key',None) or not camera.aligned(match)):
        return
    table=cp.get("island_observations") or {}
    state=(view.scene_key,cp.get('camera_key'))
    if (table.get("scene"),table.get("key"))!=state:
        table=dict(scene=state[0],key=state[1],shots=0,top_helpers=0,visible_drops=0,
                   clear_drop_targets=0,unresolved_bubbles=0,traversal=[],border=[],station_review=0)
        cp['island_observations']=table
    pts=independent_centres(view)
    count=len(pts)
    table["shots"]+=1
    table["top_helpers"]=max(table["top_helpers"],count if count<=5 else 0)
    if count>5:
        table["ambiguous_owners"]=table.get("ambiguous_owners",0)+1
    table["visible_drops"]+=len(sightings(view))+sum(t.kind in ('ingredient','berry') for t in view.targets)
    table["clear_drop_targets"]+=sum(t.kind in ('ingredient','berry') for t in view.targets)
    table["unresolved_bubbles"]+=len(view.unresolved_bubble_points)
    row=dict(at=guard.now(),serial=sid,dy=float(match['dy']),scale=float(match['scale']),
             helpers=count,feet=list(view.feet_checks),scene=view.scene_key,
             five_verified=bool(count==5 and usable(prior,view) and len(stable_centres(prior,view))==5
                 and not view.unresolved_bubble_points and not prior.unresolved_bubble_points
                 and not view.reframe_bubbles and not prior.reframe_bubbles
                 and len(view.feet_regions)==5 and all(0<l<r<geo.VIRTUAL[0] and 0<t<b<geo.VIRTUAL[1]
                         for _,_,(l,t,r,b) in view.feet_regions)))
    if usable(prior,view) and not (view.unresolved_bubble_points or prior.unresolved_bubble_points):
        stable=stable_centres(prior,view)
        row["named_in_view"]=sorted({label for label,pt in stable
            if label not in ("","helper","unknown") and sum(n==label for n,_ in stable)==1
            and any(n==label and l>0 and r<geo.VIRTUAL[0] and l<=pt[0]<=r
                    for n,_,(l,t,r,b) in view.feet_regions)})
    if match.get("method") == "local_vertical_pair":
        row["pose_proof"] = match
    table['traversal']=[*table['traversal'][-63:],row]
    if count==5 and not view.unresolved_bubble_points:
        table["five_in_one_frame"]=True
    # A clipped named foot region AND an unresolved drop on that same
    # side supply evidence of a lateral limit. Merely seeing fewer than
    # five helpers is never a zoom trigger.
    for pending in recent_border(view):
        table["border"]=[*table["border"][-7:],dict(pending,at=row["at"],serial=sid,
                                                    stage=cp.get('last_stage'),dy=row['dy'])]


def motion_record(cp,stage,serial,elapsed,reobserved,bounce=None,*,upper_bound=True,proof=None):
    entry=cp.get("island_observations")
    if not entry:
        return
    key='settling'
    entry[key]=[*entry.get(key,[])[-63:],dict(stage=stage,serial=serial,
        elapsed_s=round(elapsed,3),rechecked=bool(reobserved),rebound_px=bounce,
        timing_is_upper_bound=upper_bound,before_after=proof)]


def report(run):
    cp=run.get("cmd_checkpoint") or {}
    tab=cp.get("island_observations") or {}
    moves=tab.get('traversal',[])
    settles=tab.get('settling',[])
    def stats(seq):
        return dict(min=min(seq),max=max(seq),mean=round(sum(seq)/len(seq),2),n=len(seq)) if seq else None
    stage_order=[(s.get("lap"),s.get("direction")) for s in run.get("direction_stages",[])]
    edges=cp.get("vertical_calibration") or {}
    interval=field.vertical_coverage([m['dy'] for m in moves],geo.ACTION_NATIVE[3]-geo.ACTION_NATIVE[1])
    side_proofs=[(edges.get(side) or {}).get('evidence') for side in ('up','down')]
    both=all(side_proofs) and len(set(side_proofs))==2
    tracks=cp.get('tracks',[])+cp.get('pending_drops',[])
    sweeps=cp.get("sweeps",[])
    receipts={tr.get("id") for tr in tracks if tr.get("kind") in ('berry','ingredient') and tr.get("hud_verified") and tr.get("id")}
    actual=[s for s in sweeps if s.get("result")=='SENT' and s.get("sent") and len(s.get("sent_per_row") or [])==2
            and min(s["sent_per_row"])>=2 and s.get("sent")==sum(s["sent_per_row"]) and not s.get("interrupted")]
    five=sum(bool(m.get('five_verified')) for m in moves)
    overlap=bool(interval and interval["overlap_complete"] and len(moves)>1 and both)
    warnings=[]
    if not both:
        warnings.append("endpoints_incomplete")
    if not overlap:
        warnings.append("no_continuous_vertical_sequence")
    # Across a continuous vertical traverse. Repeated species remain ambiguous.
    named={name for m in moves for name in m.get("named_in_view",[])}
    if five<2 and not (overlap and len(named)==5):
        warnings.append("five_helpers_not_reconfirmed")
    if tab.get("border") or tab.get("unresolved_bubbles") or tab.get("ambiguous_owners"):
        warnings.append("unresolved_visibility")
    if not receipts:
        warnings.append("no_drop_receipt_evidence")
    duration=None
    if run.get("started_at") and run.get("completed_at"):
        from datetime import datetime
        duration=round((datetime.fromisoformat(run["completed_at"])-datetime.fromisoformat(run["started_at"])).total_seconds(),3)
        if duration<=0:
            duration=None
    from sleep_acceptance import efficiency
    assessment=efficiency(duration,run.get("completed_laps")) if duration else None
    stats_by_kind={}
    for t in tracks:
        name=t.get("kind","?")
        status=t.get("state","?")
        counts=stats_by_kind.setdefault(name,{})
        counts[status]=counts.get(status,0)+1
    return dict(scene=tab.get("scene",cp.get("scene_key")),key=tab.get("key",cp.get("camera_key")),samples=tab.get("shots",0),
                duration_s=duration,efficiency=assessment,named_across_views=sorted(named),track_outcomes=stats_by_kind,
                two_rows_per_hour=round(len(actual)*3600/duration,3) if duration else None,
                visible_hits=sum(s.get("visible_hits") or 0 for s in actual),
                vacated=sum(s.get("vacated") or 0 for s in actual),
                incomplete_sweeps=sum(s.get("result")=="INTERRUPTED" for s in sweeps),
                observed_peak=tab.get("top_helpers"),all_five_same_frame=tab.get("five_in_one_frame",False),
                five_verified_count=five,operational_coverage="candidate" if not warnings else "incomplete",
                complete_coverage_proven=False,limits=warnings,vertical_window=interval,both_endpoint_records=both,
                stage_order=stage_order,completed_laps=run.get('completed_laps'),last_check=cp.get('field_check'),
                observed_drops=tab.get('visible_drops'),targetable=tab.get("clear_drop_targets"),
                clipped_sightings=len(tab.get("border",[])),adjustment=(cp.get("adjustment") or {}).get('status'),
                distinct_hud_receipts=len(receipts),logged_sweeps=len(sweeps),two_rows_sent=len(actual),
                scale=stats([m['scale'] for m in moves]),
                checked_after_s=stats([s['elapsed_s'] for s in settles if s['rechecked']]),
                bounce=stats([s['rebound_px'] for s in settles if s.get('rebound_px') is not None]),
                exclusions="Sightings are not distinct receipts. Absence is not clearance. Verify original endpoint PNGs separately.")


def choice(run):
    """Plan at most one small reversible trial where a real obstruction persists."""
    cp=run.get('cmd_checkpoint') or {}
    o=cp.get('island_observations') or {}
    if not o.get("key") or not o.get("scene") or o['key']!=cp.get('camera_key'):
        return None
    if cp.get("adjustment") or o.get("five_in_one_frame") and not o.get("border"):
        return None
    # Neither historical mismatch nor a bounce on its own warrants a pinch.
    for i,a in enumerate(o.get("border",[])):
        for b in o["border"][i+1:]:
            if (a['serial'] is not None and b['serial'] is not None and a['serial']!=b['serial']
                    and abs(a["dy"]-b["dy"])>=80 and a['stage']!=b['stage']
                    and all(a[k]==b[k] for k in ('side','owner','item','kind'))):
                return dict(reason="repeated_clipped_item",travel=40 if max(a['clipped'],b['clipped'])>=85 else 28,
                            observations=[a,b],
                            scene=o['scene'],key=o['key'])
    return None


def rebound_candidate(previous,early,late,direction):
    """Support only a small, measured return after our own same-axis drag."""
    if not (usable(previous,early) and usable(early,late) and direction in ("up","down")):
        return None
    a=field.transform(previous.image,early.image)
    b=field.transform(previous.image,late.image)
    c=field.transform(early.image,late.image)
    if any(not s or abs(s['scale']-1)>.006 or abs(s['dx'])>5 for s in (a,b,c)):
        return None
    if abs(a['dy']+c['dy']-b['dy'])>7:
        return None
    result=field.rebound({'scale':1,'dx':0,'dy':0},a,b,direction)
    if not result or not 0<result['return_px']<=135 or abs(c['dy'])<1:
        return None
    return result


def _source_mask(view):
    block=getattr(view,'sweep_block',None)
    if not isinstance(block,np.ndarray) or block.shape!=field.WORK[:2]:
        return None
    return np.where(block>0,255,0).astype(np.uint8)


def pinch_route(vision,first,second,native,travel):
    """Use only horizontally symmetric two-finger segments, never a pan."""
    if not usable(first,second) or travel not in (28,40) or native.shape!=field.NATIVE:
        return None
    from sleep_zoom import landscape_zoom_veto
    masks=[_source_mask(v) for v in (first,second)]
    if any(m is None for m in masks):
        return None
    veto=landscape_zoom_veto(vision,native)
    if veto is None or veto.shape!=field.WORK[:2]:
        return None
    total=cv2.bitwise_or(cv2.bitwise_or(*masks),veto)
    return camera.target_pinch(total,travel=travel)


def compare_zoom(before,a,b):
    if not usable(a,b):
        return None
    pair=field.transform(a.image,b.image)
    if not field.stable(pair):
        return None
    x,y=[field.transform(before,v.image) for v in (a,b)]
    if not x or not y or abs(x["scale"]-y["scale"])>.004 or abs(x['dx']-y['dx'])>5 or abs(x["dy"]-y["dy"])>6:
        return None
    return y


def safe_context(engine,run,cp,owner,*,rollback=False):
    """Only a calm harvest gap may authorize an optional action."""
    from sleep_loop import drop_reload_blocked
    sch=owner.get("social_schedule") or {}
    import sleep_social as social
    if (getattr(engine.io,'manual_wait',True) or not getattr(engine.io,"owns_input",False)
            or not getattr(getattr(engine.io,"adapter",None),"landscape",False)
            or (guard.DATA/"state/protected_wait.json").exists()
            or any((guard.DATA/"control"/n).exists() for n in ("PAUSE","USER_P","STOP","USER_Q","Q"))
            or any(cp.get(key) for key in ("pending_sweep","pokemon_reload","retry_event","intent","game_reentry",
                                           "screen_recovery","social_cleanup","zoom_required","acquisition"))
            or any(getattr(engine,key,None) for key in ("pending_sweep","skill_return","candy_followup",
                                                        "walking_target","notice_pending","away_page","skill_started"))
            or (not rollback and getattr(engine,"zoom_pending",False))
            or cp.get("manual_recovery",{}).get("phase") not in (None,"COMPLETED","RESUMED","EXPLICIT_RESUME")
            or sch.get("pending_slot") or (sch and social.due(sch,guard.now())) or run.get("social_due") or owner.get("banner_recovery")
            or cp.get('social_phase') not in (None,"START","FINISHED")
            or drop_reload_blocked(owner,sch) or cp.get("unknown") or run.get("status")!="ACTIVE"):
        return False
    return True


def _point_count(view):
    return min(5,len(independent_centres(view)))


def _clear_views(a,b):
    return (usable(a,b) and not any(v.targets or v.unresolved_bubble_points or v.reframe_bubbles for v in (a,b)))


def eligible_zoom(engine,run,cp,owner,a,b):
    """Only trial a change after observed loss of coverage."""
    if not (cp.get('island_observations',{}).get('border') and safe_context(engine,run,cp,owner)
            and _clear_views(a,b) and hasattr(engine.io,'native_pinch')):
        return None
    plan=choice(run)
    cam=getattr(engine,"camera",None)
    if (not plan or not cam or getattr(cam,'target',True) or cam.path.name!=plan['key']
            or cam.env.get('scene')!=plan["scene"] or cam.env.get('scene')!=a.scene_key
            or cam.data.get('source') not in ('pokemon-return','live-observed')
            or cp.get("station_reset") or cp.get("adjustment") or cp.get("seek") or not still_clipped(plan,a,b)
            or cp.get('pending_sweep') or not engine._collect_stationary(a,b)):
        return None
    if not all(camera.aligned(cam.measure(v.image)) for v in (a,b)):
        return None
    # A full reset is never used to reach a favourable test position.
    if not field.stationary_views(a,b):
        return None
    return plan


def zoom_step(e,run,cp,owner,a,frame,b,plan):
    """Dispatch exactly one reviewed trial; on uncertain submission, observe only."""
    native=e.io.native_for(frame)
    if native is None:
        return None
    route=pinch_route(e.vision,a,b,native,plan['travel'])
    if not route:
        return None
    session=e.read()['sessions'][e.session_id]
    last=session.get('last_field_adjustment')
    if last and (last.get("env")==e.camera.env or last.get('status') in ("SENT_UNKNOWN","OBSERVE","UNDO_UNKNOWN","UNDO_SENT")):
        return None
    path=e.io.evidence(frame,"field-pinch-before")
    if image_record(path) is None:
        return None
    policy=e.camera
    marker=dict(status='SENT_UNKNOWN',at=guard.now(),env=policy.env,scene=b.scene_key,proof=str(path),
                plan=plan,start=route[0],end=route[1],owner=e.token,old_key=policy.path.name,
                serial=e.io.input_serial,visible_before=min(_point_count(a),_point_count(b)))
    with e._update() as (active,state,acct,s):
        if s.get("last_field_adjustment")!=last or not safe_context(e,active,state,acct):
            return None
        state["intent"]={"kind":"field_pinch","at":marker['at'],"proof":str(path)}
        state["adjustment"]=marker
        state["zoom_required"]=True
        s["last_field_adjustment"]=marker.copy()
    def recheck(f):
        if not check_reservation(e,marker):
            return False
        current=e.vision.inspect(f)
        raw=e.io.native_for(f)
        return (raw is not None and _clear_views(b,current) and e._collect_stationary(b,current)
                and camera.aligned(policy.measure(raw)) and still_clipped(plan,b,current)
                and pinch_route(e.vision,b,current,raw,plan["travel"])==route)
    try:
        e.io.native_pinch(frame,*route,recheck=recheck,require_fresh=True)
    except Exception as ex:
        if getattr(ex,"input_not_sent",False):
            with e._update() as (_,state,__,s):
                state["intent"]=None
                state["adjustment"]=dict(marker,status="CANCELLED_BEFORE_INPUT")
                s["last_field_adjustment"]=last
        raise
    with e._update() as (_,state,__,s):
        marker["status"]="OBSERVE"
        marker["serial_after"]=e.io.input_serial
        state["adjustment"]=marker
        state["intent"]=None
        s["last_field_adjustment"]=marker.copy()
    e.own_transition_pending=True
    e.recent_view=None
    e.zoom_pending=True
    e.io.wait(1.2)
    return f"持續有邊緣掉落物受阻，已送出一次受保護雙指試調，等待新圖核對，證據 {path}"


def zoom_result(e,run,cp,owner,a,frame,b,env):
    """Never reissue an uncertain gesture or assign an old body point."""
    trial=cp.get('adjustment') or {}
    if trial.get("status") not in ('SENT_UNKNOWN','OBSERVE','UNDO_UNKNOWN','UNDO_SENT'):
        return None
    if (not usable(a,b) or trial.get("scene")!=a.scene_key
            or any(trial.get("env",{}).get(key)!=value for key,value in env.items())):
        return e._bounded_wait(frame,"field-zoom","調整後場景待重新辨識")
    source=image_record(trial["proof"])
    if source is None:
        return e._bounded_wait(frame,"field-zoom","調整前證據不足，未重送")
    result=compare_zoom(source[1],a,b)
    if result is None:
        return e._bounded_wait(frame,"field-zoom","等待調整回穩，未重送")
    if camera.aligned(result,True):
        restored=trial['status'].startswith('UNDO_')
        proof=e.io.evidence(frame,'field-pinch-original-confirmed')
        completed=dict(trial,status="RESTORED" if restored else "UNCHANGED",observed=result,at_end=guard.now(),after=str(proof))
        with e._update() as (_,state,__,s):
            state['adjustment']=s['last_field_adjustment']=completed
            state["intent"]=None
        return ("還原後雙幀與原視角相符" if restored else "試調後未見實質倍率差異")+"，未重送，重新核對原視角"
    if trial['status'].startswith("UNDO_"):
        return e._bounded_wait(frame,"field-zoom","未能核實還原，停止操作，不重複送出")
    # No guessed gain. A useful measured zoom-out must retain independent
    # ground, helpers and horizontal alignment within the native limits.
    if (not .88<=result["scale"]<=.975 or abs(result["dx"])>22 or abs(result["dy"])>80
            or min(_point_count(a),_point_count(b))<trial["visible_before"]
            or not useful_pose(a,b) or still_clipped(trial['plan'],a,b)
            or not field.ground_agrees(field.ground_signature(a.image),field.ground_signature(b.image))):
        proof=e.io.evidence(frame,"field-pinch-inconclusive")
        undo=rollback_trial(e,run,cp,owner,a,frame,b,env,result,proof)
        if undo:
            return undo
        return e._bounded_wait(frame,"field-zoom","試調後視野或定位未通過，保留證據，禁止重送")
    proof=e.io.evidence(frame,"field-pinch-after")
    new=from_observation(env,proof,dict(before=trial["proof"],measured=result),kind='adjusted')
    if new is None:
        return e._bounded_wait(frame,"field-zoom","換算新視角未通過，禁止重送")
    completed=dict(trial,status="MEASURED",observed=result,after=str(proof),at_end=guard.now())
    with e._update() as (_,state,__,s):
        state['adjustment']=s['last_field_adjustment']=completed
        state['intent']=None
    e.camera=new
    return e._release_camera(new,f"新視角雙幀核對 {result}，重新辨識幫手與收穫區，不計圈")


def maybe_reset_position(e,run,cp,owner,a,frame,b):
    """Use a single saved reservation, never race a sale or social slot."""
    if (not safe_context(e,run,cp,owner) or not _clear_views(a,b) or cp.get('station_reset')
            or not getattr(e.io,'pokemon_reload_enabled',False) or cp.get('seek')
            or cp.get("adjustment",{}).get("status") in ("SENT_UNKNOWN","OBSERVE","UNDO_UNKNOWN","UNDO_SENT")
            or cp.get("scene_key")!=a.scene_key or not getattr(e,"camera",None)
            or not cp.get('camera_key') or cp['camera_key']!=e.camera.path.name
            or not cp.get("tracks") and not cp.get('pending_drops')):
        return None
    finding=station_evidence(a,b,cp)
    if not finding or not e._collect_stationary(a,b):
        return None
    match=e.camera.measure(b.image)
    if not camera.aligned(match):
        return None
    marker,eligible=qualify_station(cp.get('station_watch'),finding,len(run.get("direction_stages",[])),e.clock())
    if marker==cp.get("station_watch"):
        return None
    proof=e.io.evidence(frame,"station-observation")
    marker=dict(marker,evidence=[*(marker.get("evidence") or [])[-3:],str(proof)])
    from sleep_loop import drop_reload_ready
    priors=e.read()["runs"] if eligible else {}
    with e._update() as (current,state,account,session):
        state["station_watch"]=marker
        if not eligible or not safe_context(e,current,state,account):
            return None
        from sleep_skill_zoom import locked
        if (locked(session,current,guard.now()) or state.get("skill_zoom",{}).get("state")=="WAIT_PROTECTION"
                or not drop_reload_ready(session,priors,e.session_id,guard.now())):
            return None
        if len(set(marker['evidence']))<3:
            return None
        stamp=guard.now()
        session["drop_reload_reserved_at"]=stamp
        state['station_reset']=dict(marker,status="RESERVED",at=stamp)
        state["pokemon_reload"]=dict(phase="OPEN",at=stamp,reason="同幫手實物持續受站位阻擋",
                                    station=True,evidence=str(proof))
    e.recent_view=None
    return "同一幫手與原物經跨段重查仍受站位阻擋，保留證據，待核對寶可夢頁重置站位"


def safe_to_open_position(e,run,cp,account,first,view):
    """Cancel even a reserved OPEN when the evidence is no longer present."""
    if not cp.get("pokemon_reload",{}).get("station"):
        return True
    pending=cp.get("station_reset") or {}
    return bool(pending.get("status")=="RESERVED"
                and bool(_clear_views(first,view))
                and safe_context(e,run,{**cp,"pokemon_reload":None},account)
                and same_block(pending,station_evidence(first,view,cp))
                and e._collect_stationary(first,view))


def pose_pair(e,a,frame,b,env,*,pending=False):
    """Probe using three or more independent observations in two successive steps."""
    if not usable(a,b) or getattr(e.io,"manual_wait",True) or pending:
        return None
    facts=inspect_pair(e.vision,a,b)
    if not facts:
        e._island_pending=None
        return None
    stamp=e.clock()
    before=getattr(e,"_island_pending",None)
    if (before is None or before['env']!=env or before['serial']!=e.io.input_serial
            or not 0<stamp-before['since']<50):
        proof=e.io.evidence(frame,"field-first")
        e._island_pending=dict(since=stamp,env=env,source=str(proof),serial=e.io.input_serial,facts=facts)
        e.recent_view=None
        return e._bounded_wait(frame,"field-observe","取得目前島嶼的雙側地標、可收穫區與水平中心，獨立複核中")
    proof=e.io.evidence(frame,"field-second")
    e._island_pending=None
    x,y=image_record(before['source']),image_record(proof)
    if x is None or y is None or x[0]==y[0]:
        return None
    # This is a local operating pose, never a declaration of a new default.
    pair=field.describe_pair(x[1],y[1])
    if not (pair['stable'] and pair['ground_agrees']):
        return None
    if before["facts"]["confirmed_by"]==facts["confirmed_by"]=="paired_torso_and_helpers":
        if abs(before["facts"]["centers_x"][-1]-facts["centers_x"][-1])>12:
            return None
    elif (min(before['facts']['corridors']+facts['corridors'])<34
          or pair['geometry']['inliers']<70 or min(pair["geometry"]["sites"])<15):
        return None
    checks=dict(first=before['source'],second=str(proof),original=before['facts'],fresh=facts,
                direct=pair,at=guard.now(),supports_touch=False)
    cam=from_observation(env,proof,checks)
    if cam is None:
        return None
    e.camera=cam
    return e._release_camera(cam,f"兩組現場地形與可操作性核對通過 {cam.path.name}，建立局部視角，不推定絕對預設倍率")


def local_drag_state(before, early, late, direction, *, evidence=None):
    """Diagnostic only. Never supplies a position or increases a lap."""
    if direction not in ("up","down") or not usable(before,early) or not usable(early,late):
        return "INSUFFICIENT"
    a,b,c = [field.transform(x.image,y.image) for x,y in
             ((before,early),(early,late),(before,late))]
    if not all((a,b,c)):
        return "UNREGISTERED"
    if evidence is not None:
        evidence["geometry"]=[a,b,c]
    if any(abs(t["scale"]-1)>.006 for t in (a,b,c)):
        return "SCALE_CHANGED"
    if any(abs(t["dx"])>5 for t in (a,b,c)) or abs(a["dy"]+b["dy"]-c["dy"])>7:
        return "INCONSISTENT"
    sign=1 if direction=="up" else -1
    if sign*a["dy"]>16 and sign*b["dy"] < -16:
        return "RETURNING"
    if not field.stable(b):
        return "MOVING"
    if field.stable(c):
        return "STILL_OR_MISSED"
    return "ADVANCING" if sign*c["dy"]>0 else "REVERSED"


def short_after_reverse(cp, stage, serial, attempt, token, stamp):
    """Choose a shorter next probe only. Never change motion or grant an edge.

    Some lower-edge rebound sequences move in the reverse direction repeatedly,
    without alternating around a stationary position. Require consecutive actual
    drags and three distributed registrations per observation. Drop all hints
    after a control, stage, scale, scene, camera or controller change.
    """
    from datetime import datetime
    table=cp.get("island_observations") or {}
    if (stage!="patrol:seek-down" or cp.get("last_stage")!=stage or cp.get("seek")!="down"
            or table.get("scene")!="greengrass_isle" or table["scene"]!=cp.get("scene_key")
            or not table.get("key") or table["key"]!=cp.get("camera_key")
            or not token or type(serial) is not int or type(attempt) is not int or not 2<=attempt<24
            or cp.get("intent") or cp.get("pending_sweep") or cp.get("zoom_required")
            or cp.get("game_reentry") or cp.get("pokemon_reload") or cp.get("screen_recovery")):
        return False
    n=3 if cp.get("last_motion")=="NO_MOVEMENT_CONFIRMED" and cp.get("still")==1 else 2
    if n==2 and cp.get("last_motion")!="UNKNOWN":
        return False
    poses=table.get("traversal",[])[-n:]
    steps=table.get("settling",[])[-n:]
    if len(poses)!=n or len(steps)!=n:
        return False
    samples=set()
    try:
        now=datetime.fromisoformat(stamp)
        previous=None
        for j,(p,s) in enumerate(zip(poses,steps)):
            info=s.get("reverse_probe") or {}
            idx=serial-n+j+1
            time_at=datetime.fromisoformat(p["at"])
            gap=(now-time_at).total_seconds()
            if (p.get("serial")!=idx or s.get("serial")!=idx or s["stage"]!=stage
                    or p["scene"]!=table["scene"] or s.get("rechecked") is not True
                    or info["attempt"]!=attempt-n+j+1 or info["owner"]!=token
                    or info["camera"]!=table["key"] or not .994<=p["scale"]<=1.006
                    or not 0<=gap<=110 or (j==n-1 and gap>55)
                    or previous and not 0<(time_at-previous).total_seconds()<=55):
                return False
            previous=time_at
            (x,y),(x2,y2)=info["gesture"]
            if x!=x2 or y-y2<68:
                return False
            files=s["before_after"]
            if (len(files)!=2 or len(set(files))!=2 or any(not isinstance(path,str)
                    or Path(path).suffix!=".png" or len(Path(path).stem)!=64 for path in files)):
                return False
            samples.add(files[0])
            a,b,c=info["geometry"]
            if (not field.stable(b) or any(m["inliers"]<24 or min(m["sites"])<6 or
                    not .994<=m["scale"]<=1.006 or not abs(m["dx"])<=5 or
                    not m["p80"]<=6 or not m["closure"]<=3 for m in (a,b,c))
                    or not abs(a["dy"]+b["dy"]-c["dy"])<=7):
                return False
            if j<2:
                if (info["state"]!="REVERSED" or not 7<c["dy"]<=165 or not 0<a["dy"]<=175):
                    return False
            elif (info["state"]!="STILL_OR_MISSED" or not field.stable(c)
                  or not field.stable(a) or not info.get("short")):
                return False
    except (KeyError,TypeError,ValueError,OverflowError,IndexError):
        return False
    return len(samples)==n


def oscillating(cp,stage):
    """Only shorten the next verified corridor. Never infer an edge."""
    obs=cp.get("island_observations") or {}
    if not cp.get("camera_key") or obs.get("key")!=cp["camera_key"]:
        return False
    poses=obs.get("traversal",[])[-5:]
    steps=obs.get("settling",[])[-5:]
    if len(poses)!=5 or len(steps)!=5:
        return False
    if any(p.get("serial")!=s.get("serial") or not s.get("rechecked") or s.get("stage")!=stage
           or p.get("scene")!=cp.get("scene_key") or not .994<=p.get("scale",0)<=1.006
           for p,s in zip(poses,steps)):
        return False
    heights=[p["dy"] for p in poses]
    delta=np.diff(heights)
    return bool(max(heights)-min(heights)<=320 and abs(heights[-1]-heights[0])<=160
                and min(abs(delta))>=45 and all(delta[:-1]*delta[1:]<0))


def safe_rebound(e,prior,early,late,direction):
    """No input, no implicit boundary; insist on another *stable* observation."""
    if not getattr(e,'_field_drag_observed',False) or not usable(early,late):
        return None
    seen=rebound_candidate(prior,early,late,direction)
    if not seen:
        return None
    f,v=e._next_frame(.45)
    if not usable(late,v) or not field.stable(field.transform(late.image,v.image)):
        return None
    e._field_measured_rebound=seen["return_px"]
    e._record_screen(f"垂直拖曳後實測回彈 {seen['return_px']} 原生像素，雙側地標已回穩，另核對實際巡場進度")
    return f,v
