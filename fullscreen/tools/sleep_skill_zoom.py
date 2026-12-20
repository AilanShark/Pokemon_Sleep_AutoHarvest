"""Skill zoom recovery. This module never issues input or supplies tap coordinates.

Use an authenticated camp-return reference only for deciding whether a failed
skill lookup warrants *one* normal page visit. A key or a scale cannot grant a
gesture. A new engine can never exercise an interrupted engine's reservation.
"""
import math
import time

import numpy as np

import patrol_guard as guard
import sleep_camera as camera
import sleep_field as field
import sleep_skill_identity as ident
import sleep_social as social

STEP_CHANGE=.05
FROM_DEFAULT=.10
MAX_AGE=420.
MIN_GAP=1800.
# The page check follows a completed fixed no-touch window after the 90 s
# sweep timeout (PROTECTED_REGION_UNCERTAIN). v35e-03 (F.70): that program-
# error window is now 30 s; keep this gate equal to it (was 120 with the wait).
WAIT=30.


def _link(a,b):
    if not a or not b:
        return None
    x=camera.register(a,b,wide=True,green_camera=True)
    y=camera.register(b,a,wide=True,green_camera=True)
    if not x or not y or min(x["inliers"],y["inliers"])<35:
        return None
    z=field._pan_combine(x,y)
    if (not all(math.isfinite(t[k]) for k in ("scale","dx","dy") for t in (x,y,z))
            or min(x["scale"],y["scale"])<=0 or abs(z["scale"]-1)>.004
            or abs(z["dx"])>3 or abs(z["dy"])>4):
        return None
    return x


def _matching(a,b):
    return bool(a and b and abs(a["scale"]-b["scale"])<=.004
                and abs(a["dx"]-b["dx"])<=5 and abs(a["dy"]-b["dy"])<=6)


def _references(env):
    # A provisional local binding can be useful for patrol, but it does not
    # establish an original zoom. Prefer two signed-off independent returns.
    import sleep_island as island
    info=island._pair_info(env)
    if info:
        approved=island._load_pair(info)
        if not approved:
            return None
        paths,pics=approved
        refs=tuple(camera.features(pic,wide=True) for pic in pics)
        same=_link(*refs)
        if not (camera.aligned(same,True) and same["inliers"]>=75
                and abs(same["scale"]-1)<.004 and abs(same["dx"])<5 and abs(same["dy"])<5):
            return None
        return dict(key=info["key"],hashes=[p.stem for p in paths]),refs
    cam=camera.Camera(env)
    if (cam.data.get("source")!="pokemon-return" or not cam.wide_reference
            or not cam.data.get("sha256") or not cam.data.get("checks")):
        return None
    return dict(key=cam.path.name,hashes=[cam.data["sha256"]]),(cam.wide_reference,)*2


def _enlarged_reference(cam, env, known, links=None, *, size_only=False):
    """Measure a displaced observation without changing its camera model.

    The two prior return frames and the two original local frames must agree
    through all four routes. Use scale only, never map an old tap or an edge.
    """
    import hashlib
    import json
    if (not known or not cam or getattr(cam, "target", True)
            or not getattr(cam, "wide_reference", None) or not env
            or env.get("scene") != "greengrass_isle" or getattr(cam, "base_environment", None) != env
            or len(set(known[0].get("hashes", ()))) != 2 or len(known[1]) != 2):
        return None
    data = cam.data
    digest = data.get("sha256")
    if (data.get("source") != "live-observed" or not isinstance(digest, str)
            or len(digest) != 64 or not set(digest) <= set("0123456789abcdef")
            or cam.env != field.observed_environment(env, digest, "observed")
            or data.get("environment") != cam.env
            or cam.path.name != hashlib.sha256(json.dumps(cam.env, sort_keys=True).encode()).hexdigest()[:16]+".json"
            or not field.audit_local(cam, "observed", digest)):
        return None
    checks = data["checks"]
    before = field.image_record(checks["first"])
    current = field.image_record(checks.get("second"))
    if (not before or not current or before[0].parent != current[0].parent
            or current[0] != guard.run_image(data.get("center")) or current[0].stem != digest
            or len({before[0].stem, digest, *known[0]["hashes"]}) != 4):
        return None
    early, latest = (camera.features(t[1], wide=True) for t in (before, current))
    if (latest[1] is None or not all(np.array_equal(x, y) for x,y in zip(latest, cam.wide_reference))):
        return None
    stable = field._fixed_link(early, latest)
    if (not stable or stable["inliers"] < 100 or abs(stable["dx"]) > 3
            or abs(stable["dy"]) > 4 or abs(stable["scale"]-1) > .003):
        return None
    refs = known[1]
    end = [_link(r, latest) for r in refs] if links is None else links
    start = [_link(r, early) for r in refs]
    if (len(end) != 2 or not _matching(*start) or not _matching(*end)
            or not all(_matching(field._pan_combine(a, stable), b) for a,b in zip(start, end))):
        return None
    if size_only:
        # Measured displaced camera, strictly two returns x two observations.
        # Never feed this branch to seek/return calibration or input projection.
        links4=start+end
        if (not all(1.10<=t["scale"]<=1.25 and 170<abs(t["dx"])<=.07*camera.geo.NATIVE_SCREEN[0]
                    and abs(t["dy"])<=.10*camera.geo.NATIVE_SCREEN[1] and t["inliers"]>=125 for t in links4)
                or any(max(t[k]for t in links4)-min(t[k]for t in links4)>limit
                    for k,limit in (("scale",.0015),("dx",2),("dy",2)))):
            return None
    elif not all(1+FROM_DEFAULT <= t["scale"] <= 1.35 and 22 < abs(t["dx"]) <= 170
                       and abs(t["dy"]) <= 600 and t["inliers"] >= 75 for t in start+end):
        return None
    backwards = [[_link(view, r) for r in refs] for view in (early,latest)]
    for direct, inverses in zip((start, end), backwards):
        if (not _matching(*inverses) or not all(t["inliers"] >= 75 for t in inverses)
                or not all(_matching(field._pan_combine(a, b), dict(dx=0, dy=0, scale=1))
                           for a,b in zip(direct, inverses))):
            return None
    if size_only:
        for forward,reverse in zip((start,end),backwards):
            for a,b in zip(forward,reverse):
                loop=field._pan_combine(a,b)
                if (b["inliers"]<110 or abs(loop["dx"])>2 or abs(loop["dy"])>2
                        or abs(loop["scale"]-1)>.0015):
                    return None
    return dict(anchor=digest, first=before[0].stem, scales=end, initial=start, reverse=backwards,
                returns=known[0], stable=stable, gain=round(sum(t["scale"] for t in end)*.5, 6),
                basis="displaced_size_only" if size_only else "two_returns_two_local")


def _sites(e,v,actor):
    return ident._sites(v,ident.actors(e.vision,v,actor))


def _live(e,a,b,scene):
    return (field.usable(a,b) and all(ident._clean_scene(v,scene) for v in (a,b))
            and not np.shares_memory(a.image,b.image) and e._collect_stationary(a,b)
            and bool(field.steady_sweep_ground(a,b)))


def _fits(refs,pa,pb):
    x,y=(_link(r,t) for r,t in zip(refs,(pa,pb)))
    if _matching(x,y):
        return x,y
    return None


def _worse(prior,after,relative):
    return (abs(relative["scale"]-1)>=STEP_CHANGE
            and abs(after["scale"]-1)>=FROM_DEFAULT
            and abs(after["scale"]-1)>abs(prior["scale"]-1)+.035
            and _matching(field._pan_combine(prior,relative),after))


def measure(e,p,a,b):
    scene=getattr(p["view"],"scene_key",None)
    species=ident.ACTOR.get(p["declared_skill"])
    if (not scene or not species or not ident._clean_scene(p["view"],scene)
            or not _live(e,a,b,scene)):
        return None
    src,pa,pb=(_sites(e,v,species)for v in (p["view"],a,b))
    relative=_fits((src,src),pa,pb)
    if not relative or min(abs(x["scale"]-1) for x in relative)<STEP_CHANGE:
        return None
    env=camera.environment(scene,e.io.profile)
    known=_references(env)
    if not known:
        return None
    binding,refs=known
    prior=_link(refs[0],src)
    placed=_fits(refs,pa,pb)
    if not prior or not placed or not all(_worse(prior,x,m) for x,m in zip(placed,relative)):
        return None
    return dict(env=env,binding=binding,actor=species,prior=prior,relative=relative,post=placed)


def blocked_pair(e,p,a,frame,b):
    """Only record repeated failure on distinct stable camp pairs, never page here."""
    if (p.get("zoom_evidence") or p.get("zoom_checked") or p.get("skill_identity_conflict")
            or p.get("unverified_delivery") or p.get("full_bag_failure")
            or not p.get("declared_skill") or not p.get("skill_proof") or p.get("skill") is not True
            or p.get("skill_serial")!=e.io.input_serial or e.io.manual_wait or not e.io.owns_input
            or getattr(b,"_source_frame",lambda:None)() is not frame
            or not field.usable(a,b) or not e._collect_stationary(a,b)):
        return
    from sleep_loop import PENDING_SWEEP_SECONDS
    now=time.monotonic()
    earlier=p.get("first_miss")
    first=getattr(a,"_source_frame",lambda:None)()
    if (first is None or first is frame or not 0<=now-p["tap_started"]<PENDING_SWEEP_SECONDS-8):
        return
    if earlier is None:
        p["first_miss"]=(now,a._source_frame,b._source_frame)
        return
    if now-earlier[0]<5 or any(f() is pic for f in earlier[1:] for pic in (first,frame)):
        return
    p["zoom_checked"]=True
    result=measure(e,p,a,b)
    if not result or time.monotonic()-p["tap_started"]>PENDING_SWEEP_SECONDS:
        return
    pics=[e.io.evidence(pic,"skill-zoom-checked") for pic in (first,frame)]
    if (len(set(pics+[p.get("source"),p["skill_proof"]]))!=4 or not all(pics)
            or e.io.input_serial!=p["skill_serial"] or time.monotonic()-p["tap_started"]>PENDING_SWEEP_SECONDS):
        return
    p["zoom_evidence"]=dict(result,proof=pics,source=p["source"],caption=p["skill_proof"],
                            failed_pair_gap=round(now-earlier[0],3),observed=guard.now())


def timeout(e,p):
    """At the unchanged deadline keep a diagnostic record, not a page request."""
    from sleep_loop import PENDING_SWEEP_SECONDS
    info=p.get("zoom_evidence")
    # Input stops at >=90. A camera-recovery diagnostic has the stricter
    # requirement of a positively expired budget, never equality or NaN.
    start=p.get("tap_started")
    if type(start) not in (int,float) or not math.isfinite(start):
        return
    if (not info or e.io.manual_wait or not e.io.owns_input or not p.get("skill_only")
            or not p.get("tap_ack") or not p.get("track") or p.get("unverified_delivery")
            or e.io.input_serial!=p.get("skill_serial") or p.get("skill_identity_conflict")
            or p.get("full_bag_failure") or not time.monotonic()-start>PENDING_SWEEP_SECONDS):
        return
    with e._update() as (run,cp,account,session):
        debt=cp.get("pending_sweep") or {}
        if (run.get("run_id")!=e.cycle_id or cp.get("pokemon_reload") or account.get("active_bag_event_id")
                or any(debt.get(k)!=p.get(k)for k in ("track","tap_ack","source"))
                or cp.get("skill_zoom",{}).get("state") in ("RESERVED","RETURNED","UNVERIFIED","VERIFIED")):
            return
        proof=dict(info,track=p["track"],tap_ack=p["tap_ack"],run=e.cycle_id,
                   state="WAIT_PROTECTION",timeout=guard.now(),serial=e.io.input_serial)
        cp["skill_zoom"]=proof
        # No saved coordinate, and no authority after process replacement.
        e._skill_zoom_waiting=(p["tap_ack"],time.monotonic())


def protection_finished(e):
    # Called only after Controls.wait completed normally. P/Q, early failure,
    # a new process or a reconstructed old wait cannot synthesize this link.
    anchor=vars(e).get("_skill_zoom_waiting")
    e._skill_zoom_waiting=e._skill_zoom_resume=None
    if (type(anchor) is tuple and len(anchor)==2 and isinstance(anchor[0],str) and anchor[0]
            and type(anchor[1]) in (int,float) and math.isfinite(anchor[1])
            and WAIT<=time.monotonic()-anchor[1]<=MAX_AGE):
        e._skill_zoom_resume=anchor



def _elapsed(since,until):
    try:
        return (social.taipei(until)-social.taipei(since)).total_seconds()
    except (OverflowError,TypeError,ValueError,AttributeError):
        return -1


def locked(session,run,stamp):
    if not isinstance(session,dict):
        return True
    previous=session.get("skill_zoom_visit")
    if previous is None:
        return False
    return (not isinstance(previous,dict) or previous.get("state") not in ("VERIFIED","CANCELLED")
            or previous.get("run")==run.get("run_id")
            or _elapsed(previous.get("at"),stamp)<MIN_GAP)


def _allowed(e,run,cp,account,a,b,opening):
    z=cp.get("skill_zoom") or {}
    token=getattr(e,"_skill_zoom_token",None)
    if (not token or token[0]!=z.get("tap_ack") or z.get("state")!=("RESERVED" if opening else "WAIT_PROTECTION")
            or not WAIT<=time.monotonic()-token[1]<=MAX_AGE
            or not WAIT<=_elapsed(z.get("timeout"),guard.now())<=MAX_AGE
            or e.io.input_serial!=z["serial"] or run.get("run_id")!=z["run"] or run["run_id"]!=e.cycle_id
            or cp.get("scene_key")!=z["env"]["scene"] or camera.environment(cp["scene_key"],e.io.profile)!=z["env"]
            or not getattr(e.io,"pokemon_reload_enabled",False) or cp.get("station_reset")
            or cp.get("camera_attempts",0)>=3 or cp.get("camera_candidate") or cp.get("camera_return")
            or cp.get("adjustment",{}).get("status") in ("SENT_UNKNOWN","OBSERVE","UNDO_UNKNOWN","UNDO_SENT")
            or not field.safe_context(e,run,{**cp,"pokemon_reload":None} if opening else cp,account)
            or not field._clear_views(a,b) or any(v.observed_drops for v in (a,b))):
        return False
    # A checked residual is no permission to resubmit the expired sweep.
    task=[d for d in cp.get("sweep_rescans",()) if d.get("kind")=="sweep_residual"
          and d.get("result")=="RESCANNED_UNCONFIRMED"
          and all(d.get(k)==z[k] for k in ("track","tap_ack","source"))
          and str(d.get("reason","")).startswith("暫停或停止：PROTECTED_REGION_UNCERTAIN：水平連點未送出")
          and _elapsed(z["timeout"],d.get("checked_at"))>=WAIT]
    return len(task)==1 and not any(d.get("kind")=="sweep_residual" for d in cp.get("deferred_collection",()))


def _recheck(e,z,a,b,*,returned=False):
    if not _live(e,a,b,z["env"]["scene"]):
        return None
    known=_references(z["env"])
    if not known or known[0]!=z["binding"]:
        return None
    fits=_fits(known[1],_sites(e,a,z["actor"]),_sites(e,b,z["actor"]))
    if not fits:
        return None
    if returned:
        return fits if all(camera.aligned(item) for item in fits) else None
    if all(abs(item["scale"]-1)>=FROM_DEFAULT and _matching(item,z["post"][-1]) for item in fits):
        return fits
    return None


def _fresh(e,z,a,frame,b,phase):
    x=getattr(a,"_source_frame",lambda:None)()
    if x is None or x is frame or getattr(b,"_source_frame",lambda:None)() is not frame:
        return None
    paths=[e.io.evidence(v,"skill-zoom-"+phase) for v in (x,frame)]
    used=[z["source"],z["caption"],*z["proof"],*z.get("stable",[]),*z.get("open_pair",[])]
    return paths if all(paths) and len(set(paths))==2 and not set(used).intersection(paths) else None


def _cancel(e,reason):
    with e._update() as (_,s,__,session):
        z=s["skill_zoom"]
        if (s.get("pokemon_reload") or {}).get("skill_zoom")==z["tap_ack"]:
            s.pop("pokemon_reload",None)
        saved=session.get("skill_zoom_visit") or {}
        if saved.get("ack")==z["tap_ack"] and saved.get("state")=="RESERVED":
            saved["state"]="CANCELLED"
        z.update(state="CANCELLED",reason=reason,checked=guard.now())
    e._skill_zoom_token=None


def propose(e,run,cp,owner,a,frame,b):
    from sleep_loop import drop_reload_ready
    z=cp.get("skill_zoom") or {}
    if z.get("state")!="WAIT_PROTECTION":
        return None
    if not _allowed(e,run,cp,owner,a,b,False):
        _cancel(e,"控制、時限、優先回收、交易社群或保護條件未核實")
        return None
    state=e.read()
    session=state["sessions"][e.session_id]
    now=guard.now()
    if ((session.get("last_field_adjustment")or{}).get("status") in ("SENT_UNKNOWN","OBSERVE","UNDO_UNKNOWN","UNDO_SENT")
            or locked(session,run,now) or not drop_reload_ready(dict(session),state["runs"],e.session_id,now)
            or any(_elapsed(m.get("camp_at"),now)<MIN_GAP for m in cp.get("pokemon_reload_log",()))):
        _cancel(e,"同圈、冷卻或前次結果未確認")
        return None
    fits=_recheck(e,z,a,b)
    proof=_fresh(e,z,a,frame,b,"stable") if fits else None
    if not proof:
        _cancel(e,"雙幀無法確認原倍率擾動仍持續")
        return None
    with e._update() as (r,s,o,session):
        now=guard.now()
        if (s.get("skill_zoom")!=z or locked(session,r,now) or not _allowed(e,r,s,o,a,b,False)
                or not drop_reload_ready(session,state["runs"],e.session_id,now)):
            return None
        session["drop_reload_reserved_at"]=now
        session["skill_zoom_visit"]=dict(state="RESERVED",at=now,run=z["run"],ack=z["tap_ack"])
        s["skill_zoom"].update(state="RESERVED",stable=proof,persisted=fits,at=now)
        s["pokemon_reload"]=dict(phase="OPEN",at=now,reason="主技能後重辨逾時且營地倍率持續受擾",
                                 camera=True,skill_zoom=z["tap_ack"],evidence=proof[-1])
    e.recent_view=None
    return "主技能後重辨失敗，保護及殘留複查完成，倍率擾動持續，待新畫面核對一次回營"


def open_check(e,run,cp,owner,a,frame,b):
    z=cp.get("skill_zoom") or {}
    if (not z or cp["pokemon_reload"].get("skill_zoom")!=z.get("tap_ack")
            or not _allowed(e,run,cp,owner,a,b,True) or not _recheck(e,z,a,b)):
        return None
    return _fresh(e,z,a,frame,b,"open")


def begin(e,r,s,o,session,proof,a,b):
    z=s.get("skill_zoom") or {}
    active=session.get("skill_zoom_visit") or {}
    if ((session.get("last_field_adjustment")or{}).get("status") in ("SENT_UNKNOWN","OBSERVE","UNDO_UNKNOWN","UNDO_SENT")
            or not proof or active.get("state")!="RESERVED" or active.get("ack")!=z.get("tap_ack")
            or not _allowed(e,r,s,o,a,b,True) or active.get("run")!=e.cycle_id):
        return False
    active.update(state="SENT_UNKNOWN")
    z.update(state="SENT_UNKNOWN",open_pair=proof)
    s["camera_attempts"]=s.get("camera_attempts",0)+1
    e._skill_zoom_token=None
    return True


def on_return(e,s,session,ack,proof):
    z=s.get("skill_zoom") or {}
    ticket=session.get("skill_zoom_visit") or {}
    if ticket.get("ack")==ack==z.get("tap_ack") and z.get("state")==ticket.get("state")=="SENT_UNKNOWN":
        ticket.update(state="RETURNED")
        z.update(state="RETURNED",returned=guard.now(),return_image=proof)
        e._confirm_skill_zoom=ack


def outcome(e,cam,pair):
    """Only a fresh, measured, re-inspected return confirms the correction."""
    ack=getattr(e,"_confirm_skill_zoom",None)
    if not ack or not pair:
        return None
    a,frame,b,env=pair
    z=e._state()[1].get("skill_zoom") or {}
    if z.get("state")!="RETURNED" or z.get("tap_ack")!=ack or env!=z["env"]:
        return None
    fits=_recheck(e,z,a,b,returned=True)
    pictures=_fresh(e,z,a,frame,b,"after") if fits else None
    valid=bool(pictures and z["return_image"] not in pictures and not getattr(cam,"target",False)
               and all(camera.aligned(cam.measure(v.image)) for v in (a,b)))
    return dict(ack=ack,state="VERIFIED" if valid else "UNVERIFIED",key=cam.path.name,
                confirmed=guard.now(),fits=fits,frames=pictures,
                scene=env["scene"],helpers=[len(v.helpers) for v in (a,b)],
                drops=[len(v.observed_drops) for v in (a,b)],targets=[len(v.targets) for v in (a,b)])


def finish(e,cp,session,result):
    ticket=session.get("skill_zoom_visit") or {}
    z=cp.get("skill_zoom") or {}
    if result and ticket.get("ack")==result["ack"]==z.get("tap_ack") and z.get("state")==ticket.get("state")=="RETURNED":
        z.update(state=result["state"],result=result)
        ticket.update(state=result["state"])
        e._confirm_skill_zoom=None


# F.59 / ISS-122. This is evidence of blocked patrol, never a skill identity,
# endpoint, movement credit, or an alternative coordinate transform for input.
_SEEK = "patrol:seek-down"
_GREEN = "greengrass_isle"


def _turns(heights):
    """Two real advances separated by a slow multi-gesture return.

    Never grants an edge. Ten to sixteen consecutive source views are
    needed before considering four independently verified photographs.
    """
    if (not 10<=len(heights)<=16 or
            any(type(y) not in (int,float) or not math.isfinite(y) for y in heights)
            or max(heights)-min(heights)>320):
        return None
    delta=[b-a for a,b in zip(heights,heights[1:])]
    drops=[j for j,d in enumerate(delta) if d<=-130]
    if len(drops)!=2:
        return None
    a,b=drops
    if not 4<=b-a<=11 or len(delta)-1-b>4:
        return None
    rise=delta[a+1:b]
    if (sum(d>12 for d in rise)<3 or min(rise)<-8 or max(rise)>105
            or sum(rise)<130 or abs(heights[a]-heights[b])>56
            or abs(heights[a+1]-heights[b+1])>56):
        return None
    return a,a+1,b,b+1


def _rebound_turns(heights):
    """Two short, large returns separated by real travel toward the bottom."""
    if (not 10 <= len(heights) <= 16
            or any(type(y) not in (int,float) or not math.isfinite(y) for y in heights)
            or max(heights)-min(heights) > 320):
        return None
    steps = [b-a for a,b in zip(heights, heights[1:])]
    peaks = [j for j,d in enumerate(steps) if d >= 130]
    if len(peaks) != 2 or len(steps)-1-peaks[-1] > 3:
        return None
    # A short first part of the same reversal can precede its large step.
    u,v = (k-1 if k and 12 <= steps[k-1] <= 105 else k for k in peaks)
    p,q = (k+1 for k in peaks)
    if (not 4 <= v-u <= 9 or not 3 <= v-p <= 8
            or not all(170 <= heights[b]-heights[a] <= 320 for a,b in ((u,p),(v,q)))
            or abs(heights[u]-heights[v]) > 42 or abs(heights[p]-heights[q]) > 42):
        return None
    travel = steps[p:v]
    if (sum(d < -12 for d in travel) < 3 or min(travel) < -130 or sum(travel) > -160
            or max(travel) > 65 or sum(max(0,d) for d in travel) > 70
            or any(d < -150 for d in steps)):
        return None
    return u,p,v,q


def _alternating(heights):
    shifts = [v-u for u,v in zip(heights, heights[1:])]
    return (max(heights)-min(heights) <= 320 and abs(heights[-1]-heights[0]) <= 160
            and sum(d>=65 for d in shifts) >= 2 and sum(d<=-65 for d in shifts) >= 2
            and sum(a*b<0 and min(abs(a),abs(b))>=45 for a,b in zip(shifts,shifts[1:])) >= 3)


def _turn_references(rows,base,refs):
    """Gaps between camera angles can hide one of the two default views.

    Both returns must independently establish enlargement on different
    peaks. Six direct, bidirectional fixed-terrain links verify both trips.
    The resulting data are usable for a calibration proposal only.
    """
    import cv2
    from pathlib import Path
    from itertools import combinations
    turns=_turns([r[1]for r in rows])
    if not turns:
        return None
    shots=[]
    for i in turns:
        serial,y,path,_=rows[i]
        p=guard.run_image(path)
        if not p or p!=Path(path):
            return None
        raw=p.read_bytes()
        if guard.digest(raw)!=p.stem:
            raise guard.GuardError("RULES_CHANGED：折返原圖雜湊不符")
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None or image.shape!=(2400,3840,3):
            return None
        shot=camera.features(image,wide=True)
        fits=[_link(r,shot) for r in refs]
        if any(f and not 1+FROM_DEFAULT<=f['scale']<=1.25 for f in fits):
            return None
        shots.append((dict(serial=serial,dy=y,path=path,direct=fits),shot))
    relation={}
    for i,j in combinations(range(4),2):
        fit=field._fixed_link(shots[i][1],shots[j][1])
        if (not fit or fit["inliers"]<35 or abs(fit["scale"]-1)>.004
                or abs(fit["dx"])>4 or abs(fit["dy"]-(shots[j][0]["dy"]-shots[i][0]["dy"]))>6):
            return None
        relation[i,j]=fit
    # Neither an unsupported local oscillation nor just one reference is
    # allowed on this additional route. Keep the original branch separate.
    peaks=[shots[j][0]["direct"] for j in (0,2)]
    switch=next((k for k in (0,1) if peaks[0][k] and peaks[1][1-k]),None)
    if switch is None:
        return None
    first=peaks[0][switch]
    second=peaks[1][1-switch]
    reverse=field._fixed_link(shots[2][1],shots[0][1])
    if not reverse or not _matching(field._pan_combine(second,reverse),first):
        return None
    selected=[]
    for j,(row,shot) in enumerate(shots):
        p=field._pan_combine(first,relation[0,j]) if j else first
        if any(q and not _matching(p,q) for q in row["direct"]):
            return None
        if j not in (0,2):
            continue
        other=field._pan_combine(second,reverse) if j==0 else second
        if not _matching(p,other):
            return None
        proof=[dict(s[0],from_first=relation[0,i] if i else None) for i,s in enumerate(shots)]
        selected.append((dict(serial=row["serial"],dy=row["dy"],path=row["path"],
                         fits=[p,other] if switch==0 else [other,p],turns=proof,
                         links=[dict(pair=[a,b],fit=t)for (a,b),t in relation.items()]),shot))
    return base,selected


def _renewed_bottom_search(run, cp, previous, binding, directory):
    """A completed recovery of the upward leg can precede a *new* seek.

    Keep the whole recovery history. Check the actual restart marker produced
    by Engine._restart_from_start, not any old image or lap as a landmark.
    Only the new camera's consecutive trials can qualify for _seek_landmarks.
    """
    from pathlib import Path
    completed=run.get("completed_laps")
    if type(completed) is not int or not 0<=completed<4:
        return False
    lap=completed+1
    stage=f"patrol:lap-{lap}-up"
    resets=cp.get("start_reinits")
    if (previous.get("stage")!=stage or previous.get("attempts")!={}
            or previous.get("reason")!="BOUNDARY_UNCONFIRMED：缺少對側邊界，已達重定位上限"
            or not previous.get("start_reinits") or not isinstance(resets,list) or not resets
            or not isinstance(resets[-1],dict) or cp.get("edges") or cp.get("zoom_required")
            or any(str(k).startswith(f"patrol:lap-{lap}-") for k in run.get("attempts",{}))
            or any(not isinstance(s,dict) or s.get("lap")==lap for s in run.get("direction_stages",()))):
        return False
    fresh=resets[-1]
    path=fresh.get("evidence")
    if (fresh.get("stage")!=stage or fresh.get("lap")!=lap or not isinstance(path,str)
            or Path(path).parent!=Path(directory)/"screenshots" or Path(path).suffix!=".png"
            or len(Path(path).stem)!=64
            or not 0<=_elapsed(run.get("segment_started_at"),previous.get("at"))
            or not 0<_elapsed(previous.get("at"),fresh.get("at"))
            or not 0<_elapsed(fresh.get("at"),binding.get("at"))):
        return False
    source=guard.run_image(path)
    if not source or source!=Path(path):
        return False
    if guard.digest(source.read_bytes())!=source.stem:
        raise guard.GuardError("RULES_CHANGED：新尋邊起點重整證據雜湊不符")
    return True


def _seek_window(run,cp,serial,stamp,directory):
    """Require current oscillation. First search can recover before exhaustion."""
    from pathlib import Path
    table=cp.get("island_observations") or {}
    binding=cp.get("field_binding") or {}
    prev=(run.get("stage_recovery_history") or [None])[-1]
    n=run.get("attempts",{}).get(_SEEK,0)
    if (not directory or type(serial) is not int or type(n) is not int or not 10<=n<=24
            or cp.get("seek")!="down" or cp.get("last_stage")!=_SEEK
            or cp.get("scene_key")!=_GREEN or table.get("scene")!=_GREEN
            or binding.get("mode")!="observed" or not binding.get("key")
            or binding["key"]!=table.get("key") or binding["key"]!=cp.get("camera_key")):
        return None
    if prev is not None:
        if not isinstance(prev,dict):
            return None
        if prev.get("stage")==_SEEK:
            if (prev.get("attempts",{}).get(_SEEK)!=24
                    or not str(prev.get("reason","")).startswith("BOUNDARY_UNCONFIRMED")):
                return None
        elif not _renewed_bottom_search(run,cp,prev,binding,directory):
            return None
    # Attempts span rebindings. A new camera can only contribute its own
    # consecutive tail; never require (or borrow) the preceding camera's rows.
    available=min(n,16,len(table.get("traversal",[])),len(table.get("settling",[])))
    n=10
    for length in range(10,available+1):
        if _turns([item.get("dy") for item in table["traversal"][-length:]]):
            n=length
            break
    else:
        # Preserve the previous ten-frame alternating window if present.
        tail=[q.get("dy") for q in table.get("traversal",[])[-10:]]
        if (len(tail)==10 and all(type(y) in (int,float) and math.isfinite(y) for y in tail)
                and not _alternating(tail)):
            for length in range(10,available+1):
                if _rebound_turns([q.get("dy") for q in table["traversal"][-length:]]):
                    n=length
                    break
    poses=table.get("traversal",[])[-n:]
    steps=table.get("settling",[])[-n:]
    if len(poses)!=n or len(steps)!=n:
        return None
    rows=[]
    for item,step in zip(poses,steps):
        files=step.get("before_after")
        i=item.get("serial")
        y=item.get("dy")
        scale=item.get("scale")
        at=item.get("at")
        if (type(i) is not int or i!=step.get("serial") or step.get("stage")!=_SEEK
                or item.get("scene")!=_GREEN or step.get("rechecked") is not True
                or type(y) not in (int,float) or not math.isfinite(y)
                or type(scale) not in (int,float) or not .994<=scale<=1.006
                or not isinstance(files,list) or len(files)!=2 or files[0]==files[1]
                or not all(isinstance(p,str) and Path(p).parent==Path(directory)/"screenshots"
                           and Path(p).suffix==".png" and len(Path(p).stem)==64 for p in files)
                or not 0<=_elapsed(at,stamp)<=900 or (prev is not None and _elapsed(prev.get("at"),at)<0)
                or _elapsed(binding.get("at"),at)<0
                or (rows and (i!=rows[-1][0]+1 or _elapsed(rows[-1][3],at)<=0))):
            return None
        rows.append((i,y,files[0],at))
    if (rows[-1][0]!=serial or _elapsed(rows[-1][3],stamp)>75
            or _elapsed(rows[0][3],rows[-1][3])<60 or len({r[2] for r in rows})!=len(rows)):
        return None
    heights=[r[1] for r in rows]
    return rows if (_turns(heights) or _alternating(heights) or _rebound_turns(heights)) else None


def _seek_landmarks(env,rows):
    """Prefer two default links. If both are out of view, independently
    verify a repeated local excursion, never an absolute zoom or endpoint."""
    import cv2
    from pathlib import Path
    known=_references(env)
    if not known or len(set(known[0]["hashes"]))!=2:
        return None
    base,refs=known
    if _turns([r[1] for r in rows]):
        return _turn_references(rows,base,refs)
    selected=[]
    local=[]
    # At the lower edge the least displaced frames share the most fixed
    # terrain with default. Never use one unverified pose to justify another.
    for serial,y,path,stamp in sorted(rows,key=lambda t:-t[1])[:6]:
        p=guard.run_image(path)
        if not p or p!=Path(path):
            return None
        raw=p.read_bytes()
        if guard.digest(raw)!=p.stem:
            raise guard.GuardError("RULES_CHANGED：尋邊原圖雜湊不符")
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None or image.shape!=(2400,3840,3):
            return None
        sites=camera.features(image,wide=True)
        fits=[_link(r,sites) for r in refs]
        if not all(fits):
            if not any(fits):
                local.append((dict(serial=serial,dy=y,path=path,local=True),sites))
            continue
        if not _matching(*fits) or not all(1+FROM_DEFAULT<=f["scale"]<=1.25 for f in fits):
            return None
        if selected:
            old=selected[0]
            if abs(y-old[0]["dy"])<18:
                continue
            link=field._fixed_link(old[1],sites)
            if (not link or abs(link["dy"]-(y-old[0]["dy"]))>6
                    or not all(_matching(field._pan_combine(a,link),b)
                               for a,b in zip(old[0]["fits"],fits))):
                return None
        selected.append((dict(serial=serial,dy=y,path=path,fits=fits),sites))
        if len(selected)==2:
            return base,selected
    if len(local)!=6 or len(rows)<10:
        return None
    # Check a real change of direction in three consecutive source frames.
    # Prior movement alone, a missed swipe or static scenery is insufficient.
    lookup={r["serial"]:(r,f) for r,f in local}
    for i in range(len(rows)-3,-1,-1):
        trial=rows[i:i+3]
        h=[r[1] for r in trial]
        if (h[0]-h[1])*(h[2]-h[1])<=0 or min(abs(h[0]-h[1]),abs(h[2]-h[1]))<65:
            continue
        triple=[]
        for serial,y,path,_ in trial:
            if serial not in lookup:
                p=guard.run_image(path)
                if not p or p!=Path(path):
                    return None
                raw=p.read_bytes()
                if guard.digest(raw)!=p.stem:
                    raise guard.GuardError("RULES_CHANGED：尋邊局部原圖雜湊不符")
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                if image is None or image.shape!=(2400,3840,3):
                    return None
                lookup[serial]=(dict(serial=serial,dy=y,path=path,local=True),camera.features(image,wide=True))
            triple.append(lookup[serial])
        for u,v in ((0,1),(1,2),(0,2)):
            fit=field._fixed_link(triple[u][1],triple[v][1])
            if (not fit or abs(fit["dy"]-(h[v]-h[u]))>6 or abs(fit["scale"]-1)>.004
                    or abs(fit["dx"])>4):
                return None
        return base,triple
    return None


def _origin_link(cam, pic, proof):
    """Require bidirectional evidence even near the limit of field overlap."""
    direct = field._fixed_link(cam.wide_reference, pic)
    if direct:
        return direct, None
    # A non-matching pair of estimates is a veto. Only a missing forward
    # registration may use the first independent view of this same binding.
    if camera.register(cam.wide_reference, pic, wide=True, green_camera=True):
        return None, None
    back = field._pan_fit(pic, cam.wide_reference)
    if not back or back["inliers"] < 50 or abs(back["scale"]-1) > .004 or abs(back["dx"]) > 4:
        return None, None
    first = field.image_record(cam.data["checks"]["first"])
    if not first or first[0].stem != proof["first"]:
        return None, None
    start = camera.features(first[1], wide=True)
    early = field._fixed_link(start, pic)
    same = field._fixed_link(cam.wide_reference, start)
    if (not early or not same or same["inliers"] < 100 or early["inliers"] < 50
            or abs(same["scale"]-1) > .003 or abs(same["dx"]) > 3 or abs(same["dy"]) > 4):
        return None, None
    result = field._pan_combine(same, early)
    closure = field._pan_combine(result, back)
    if abs(closure["scale"]-1) > .004 or abs(closure["dx"]) > 3 or abs(closure["dy"]) > 4:
        return None, None
    return result, dict(first=same, terrain=early, reverse=back, closure=closure)


def _rebound_landmarks(cam, binding, rows):
    """Corroborate four independent frames using the actual local camera.

    Keep the default references as the return target. Do not extrapolate
    default coordinates into the region that is outside both default views.
    """
    from itertools import combinations
    from pathlib import Path
    indices = _rebound_turns([r[1] for r in rows])
    if (not indices or not cam or cam.path.name != binding.get("key")
            or cam.data.get("sha256") != binding.get("source")
            or cam.data.get("at") != binding.get("at") or binding.get("mode") != "observed"):
        return None
    env = binding["base"]
    known = _references(env)
    proof = _enlarged_reference(cam, env, known)
    if not proof:
        return None
    chosen = []
    seen = {proof["anchor"], proof["first"], *known[0]["hashes"]}
    for k in indices:
        serial, y, path, stamp = rows[k]
        original = field.image_record(path)
        if (not original or original[0] != Path(path) or original[0].stem in seen
                or not 0 < _elapsed(binding["at"], stamp)):
            return None
        seen.add(original[0].stem)
        pic = camera.features(original[1], wide=True)
        fit, alternate = _origin_link(cam, pic, proof)
        if (not fit or fit["inliers"] < 50 or abs(fit["dx"]) > 4
                or abs(fit["scale"]-1) > .004 or abs(fit["dy"]-y) > 6):
            return None
        # A direct link to either default may be missing, never contradictory.
        for ref, prior in zip(known[1], proof["scales"]):
            direct = _link(ref, pic)
            if direct and not _matching(field._pan_combine(prior, fit), direct):
                return None
        chosen.append((dict(serial=serial, dy=y, path=path, local=True,
                            rebound=True, origin=fit, alternate=alternate), pic))
    links = []
    for i,j in combinations(range(4),2):
        left,right = chosen[i],chosen[j]
        fit = field._fixed_link(left[1], right[1])
        if (not fit or fit["inliers"] < 75 or abs(fit["scale"]-1) > .004
                or abs(fit["dx"]) > 4 or abs(fit["dy"]-(right[0]["dy"]-left[0]["dy"])) > 6
                or not _matching(field._pan_combine(left[0]["origin"], fit), right[0]["origin"])):
            return None
        links.append(dict(pair=[i,j], fit=fit))
    chosen[0][0].update(links=links, enlarged=proof)
    return known[0], chosen


def _seek_evidence(cam, binding, rows):
    h = [r[1] for r in rows]
    if _turns(h) or (len(h)==10 and _alternating(h)):
        return _seek_landmarks(binding["base"], rows)
    return _rebound_landmarks(cam, binding, rows)


def _seek_scale(selected,a,b):
    live=[ident._sites(v,()) for v in (a,b)]
    if not all(live):
        return None
    same=field._fixed_link(*live)
    if not same or abs(same["dy"])>4 or abs(same["dx"])>3 or abs(same["scale"]-1)>.004:
        return None
    placed=[]
    rebound = len(selected)==4 and all(item.get("rebound") for item,_ in selected)
    if (len(selected)==3 or rebound) and all(item.get("local") for item,_ in selected):
        for row,anchor in selected:
            for pose in live:
                offset=field._fixed_link(anchor,pose)
                if not offset or abs(offset["dy"])>330 or abs(offset["scale"]-1)>.004:
                    return None
                if rebound and (abs(offset["dx"])>4 or offset["inliers"]<50):
                    return None
                fit=dict(offset,dy=offset["dy"]+row["dy"],basis="local")
                if any(not _matching(o,fit) for o in placed):
                    return None
                placed.append(fit)
        return placed if len(placed)==2*len(selected) else None
    for row,anchor in selected:
        for pose in live:
            offset=field._fixed_link(anchor,pose)
            if not offset or abs(offset["dy"])>330:
                return None
            for reference in row["fits"]:
                fit=field._pan_combine(reference,offset)
                if (not 1+FROM_DEFAULT<=fit["scale"]<=1.25
                        or any(not _matching(other,fit) for other in placed)):
                    return None
                placed.append(fit)
    return placed if len(placed)==8 else None


def _seek_safe(e,run,cp,owner,a,b,opening=False):
    import sleep_rebound as obstruction
    cam=getattr(e,"camera",None)
    required=obstruction.due(run,cp)
    if (not cam or getattr(cam,"target",True) or cam.path.name!=cp.get("camera_key")
            or (cam.data.get("source")!="live-observed" and not
                (required and cam.data.get("source") in ("pokemon-return","live-adjusted")))
            or e.cycle_id!=run.get("run_id")
            or not getattr(e.io,"pokemon_reload_enabled",False) or cp.get("station_reset")
            or cp.get("camera_return") or cp.get("camera_candidate") or cp.get("target_origin")
            or cp.get("camera_attempts",0)>=3 or cp.get("skill_zoom",{}).get("state") in
                ("WAIT_PROTECTION","RESERVED","SENT_UNKNOWN","RETURNED","UNVERIFIED")
            or cp.get("adjustment",{}).get("status") in ("SENT_UNKNOWN","OBSERVE","UNDO_UNKNOWN","UNDO_SENT")
            or any(t.get("kind")=="sweep_residual" for t in cp.get("deferred_collection",()))
            or not field.safe_context(e,run,{**cp,"pokemon_reload":None} if opening else cp,owner)
            or not field._clear_views(a,b) or any(v.observed_drops for v in (a,b))
            or any(getattr(v,"blocked_sightings",()) for v in (a,b))):
        return None
    env=camera.environment(_GREEN,e.io.profile)
    if required:
        if (getattr(cam,"base_environment",getattr(cam,"env",None))!=env or cp.get("scene_key")!=_GREEN
                or (guard.DATA/"control"/"P").exists() or cp.get("seek")!="down"
                or run.get("cmd_owner")!=getattr(e,"token",None)):
            return None
        return obstruction.rows(e,run,cp,guard.now())
    if (cp.get("field_binding") or {}).get("base")!=env:
        return None
    return _seek_window(run,cp,e.io.input_serial,guard.now(),getattr(e.io,"directory",None))


def _seek_fresh(e,a,frame,b,used):
    first=getattr(a,"_source_frame",lambda:None)()
    if first is None or first is frame or getattr(b,"_source_frame",lambda:None)() is not frame:
        return None
    paths=[e.io.evidence(f,"seek-zoom") for f in (first,frame)]
    return paths if all(paths) and len(set(paths))==2 and not set(used).intersection(paths) else None


def _unused_skill_reservation(session,run,cp,now):
    """One fresh seek after a cancelled, never opened skill request.

    A cancelled seek or even one attempted OPEN remains ineligible. Keep
    locked() unchanged for skills, general camera recovery and other callers.
    """
    if not isinstance(session,dict):
        return False
    prior=session.get("skill_zoom_visit")
    last=cp.get("skill_zoom")
    rid=run.get("run_id")
    if (not isinstance(prior,dict) or not isinstance(last,dict) or not rid
            or set(prior)!={"run","state","at","ack"} or prior["state"]!="CANCELLED"
            or prior["run"]!=rid or last.get("run")!=rid or last.get("state")!="CANCELLED"
            or last.get("open_pair") or cp.get("camera_attempts",0)!=0 or cp.get("seek_zoom")
            or cp.get("pokemon_reload") or cp.get("camera_return") or cp.get("camera_candidate")
            or cp.get("seek")!="down" or cp.get("last_stage")!=_SEEK or cp.get("scene_key")!=_GREEN
            or _elapsed(prior["at"],session.get("drop_reload_reserved_at"))!=0):
        return False
    return bool(_elapsed(run.get("started_at"),prior["ack"])>=0
                and 0<_elapsed(prior["ack"],prior["at"])
                and _elapsed(prior["at"],now)>=MIN_GAP
                and 0<_elapsed(prior["at"],(cp.get("field_binding") or {}).get("at"))
                and 0<=_elapsed(prior["ack"],last.get("tap_ack"))
                and 0<=_elapsed(prior["at"],last.get("checked"))
                and 0<_elapsed(last.get("tap_ack"),last.get("checked"))
                and _elapsed(last.get("checked"),now)>=0)


def _seek_session(session,run,cp,now):
    return ((not locked(session,run,now) or _unused_skill_reservation(session,run,cp,now))
            and (session.get("last_field_adjustment") or {}).get("status")
            not in ("SENT_UNKNOWN","OBSERVE","UNDO_UNKNOWN","UNDO_SENT")
            and not any(_elapsed(log.get("camp_at"),now)<MIN_GAP for log in cp.get("pokemon_reload_log",())))


def propose_seek(e,run,cp,owner,a,frame,b):
    from sleep_loop import drop_reload_ready
    import sleep_rebound as obstruction
    required=obstruction.due(run,cp)
    def reject(cause):
        if required:
            obstruction.refused(e,cause)
        return None
    if cp.get("seek_zoom") or not cp.get("seek"):
        return reject("同一循環已有尋邊校正紀錄")
    rows=_seek_safe(e,run,cp,owner,a,b)
    if not rows or not _live(e,a,b,_GREEN):
        return reject("同一工作、連續手勢、優先收穫或穩定營地雙幀不足")
    session_state=e.read()
    session=session_state["sessions"][e.session_id]
    now=guard.now()
    if (not _seek_session(session,run,cp,now)
            or not drop_reload_ready(dict(session),session_state["runs"],e.session_id,now)):
        return reject("共用冷卻、交易或前一次校正仍未解除")
    serial=rows[-1][0]
    previous=getattr(e,"_seek_probe",None)
    if not required and previous and previous[:2]==(e.cycle_id,cp["camera_key"]) and 0<=serial-previous[2]<3:
        return None
    e._seek_probe=(e.cycle_id,cp["camera_key"],serial)
    env=camera.environment(_GREEN,e.io.profile) if required else cp["field_binding"]["base"]
    landmarks=(obstruction.evidence(e,cp,rows) if required else
               _seek_evidence(e.camera,cp["field_binding"],rows))
    if not landmarks:
        return reject("四張原圖的分散固定地標或回營基準不足")
    base,selected=landmarks
    scale=_seek_scale(selected,a,b)
    used=[r[2] for r in rows]
    proof=_seek_fresh(e,a,frame,b,used) if scale else None
    if not proof:
        return reject("新雙幀與局部固定地標不一致")
    with e._update() as (r,s,o,session):
        now=guard.now()
        if (s.get("seek_zoom") or not _seek_session(session,r,s,now)
                or _seek_safe(e,r,s,o,a,b)!=rows
                or not drop_reload_ready(session,session_state["runs"],e.session_id,now)
                or not _seek_session(session,r,s,now)):
            return None
        key="seek-"+guard.digest(str(proof).encode())[:24]
        unused=(dict(session["skill_zoom_visit"]) if _unused_skill_reservation(session,r,s,now) else None)
        session["drop_reload_reserved_at"]=now
        session["skill_zoom_visit"]=dict(state="RESERVED",at=now,run=e.cycle_id,ack=key,basis="seek")
        s["seek_zoom"]=dict(state="RESERVED",at=now,run=e.cycle_id,ack=key,serial=serial,
                env=env,binding=base,poses=[i[0] for i in selected],stable=proof,scale=scale,
                heights=[r[1] for r in rows],stage=_SEEK)
        if required:
            s["seek_zoom"].update(obstruction=obstruction.summary(s[obstruction.EVENT]),
                basis="repeated_blockage",prior_camera=s["camera_key"],absolute_required=False,
                trigger_serial=serial,trigger_laps=r["completed_laps"])
        if unused:
            s["seek_zoom"]["previous_cancelled_skill"]=unused
        s["pokemon_reload"]=dict(phase="OPEN",at=now,reason="萌綠下端局部地形反覆折返" if scale[0].get("basis")=="local" else "萌綠下端往返受阻且持續放大",
                                 camera=True,seek_zoom=key,evidence=proof[-1])
    e._seek_token=(key,rows,selected,time.monotonic())
    e.recent_view=None
    if required:
        obstruction.log(e,"下端受阻待開頁",ack=key,serial=serial,source="固定背景交叉核對",
                        **obstruction.summary(cp[obstruction.EVENT]))
    return "尋邊反覆折返，多組地形核對受阻，待新雙幀確認一次回營"


def _seek_valid(e,r,s,o,a,b,session):
    token=getattr(e,"_seek_token",None)
    z=s.get("seek_zoom") or {}
    visit=session.get("skill_zoom_visit") or {}
    return bool(token and len(token)==4 and token[0]==z.get("ack")==visit.get("ack")
                ==(s.get("pokemon_reload") or {}).get("seek_zoom")
                and z.get("state")==visit.get("state")=="RESERVED" and visit.get("basis")=="seek"
                and z.get("run")==visit.get("run")==e.cycle_id and z.get("serial")==e.io.input_serial
                and z.get("env")==camera.environment(_GREEN,e.io.profile)
                and 0<=time.monotonic()-token[3]<=35 and 0<=_elapsed(z.get("at"),guard.now())<=35
                and session.get("drop_reload_reserved_at")==z.get("at")
                and (session.get("last_field_adjustment") or {}).get("status")
                not in ("SENT_UNKNOWN","OBSERVE","UNDO_UNKNOWN","UNDO_SENT")
                and token[1]==_seek_safe(e,r,s,o,a,b,True))


def seek_open(e,r,s,o,a,frame,b):
    session=e.read()["sessions"][e.session_id]
    if not _seek_valid(e,r,s,o,a,b,session) or not _live(e,a,b,_GREEN):
        return None
    z=s["seek_zoom"]
    fits=_seek_scale(e._seek_token[2],a,b)
    if not fits or not all(_matching(z["scale"][0],fit) for fit in fits):
        return None
    if z.get("basis")=="repeated_blockage" and (
            z.get("trigger_laps")!=r.get("completed_laps") or s.get("camera_key")!=z.get("prior_camera")
            or not all(entry.get("obstructed") for entry in z["poses"])):
        return None
    return _seek_fresh(e,a,frame,b,[*z["stable"],*(row[2] for row in e._seek_token[1])])


def seek_cancel(e,s,session):
    z=s.get("seek_zoom") or {}
    saved=session.get("skill_zoom_visit") or {}
    s.pop("pokemon_reload",None)
    if z.get("ack") and saved.get("ack")==z["ack"] and saved.get("state")==z.get("state")=="RESERVED":
        saved["state"]=z["state"]="CANCELLED"
    e._seek_token=None


def seek_begin(e,r,s,o,session,proof,a,b):
    if not proof or not _seek_valid(e,r,s,o,a,b,session):
        return False
    session["skill_zoom_visit"]["state"]="SENT_UNKNOWN"
    s["seek_zoom"].update(state="SENT_UNKNOWN",open_pair=proof)
    s["camera_attempts"]=s.get("camera_attempts",0)+1
    e._seek_token=None
    return True


def seek_return(e,cp,session,key,proof):
    z=cp.get("seek_zoom") or {}
    ticket=session.get("skill_zoom_visit") or {}
    if (key and ticket.get("ack")==key==z.get("ack") and ticket.get("basis")=="seek"
            and z.get("state")==ticket.get("state")=="SENT_UNKNOWN"):
        ticket["state"]="RETURNED"
        z.update(state="RETURNED",returned=guard.now(),return_image=proof)
        e._confirm_seek_zoom=key


def seek_outcome(e,cam,pair):
    key=getattr(e,"_confirm_seek_zoom",None)
    z=e._state()[1].get("seek_zoom") or {}
    if not key or not pair or z.get("state")!="RETURNED" or z.get("ack")!=key:
        return None
    a,frame,b,env=pair
    known=_references(env) if env==z["env"] and _live(e,a,b,_GREEN) else None
    fits=None
    if known and known[0]==z["binding"]:
        fits=_fits(known[1],ident._sites(a,()),ident._sites(b,()))
    pics=_seek_fresh(e,a,frame,b,[*z["stable"],*z["open_pair"],z["return_image"]]) if fits else None
    ok=bool(pics and not getattr(cam,"target",False) and all(camera.aligned(t,True) for t in fits)
            and all(camera.aligned(cam.measure(v.image)) for v in (a,b)))
    return dict(ack=key,state="VERIFIED" if ok else "UNVERIFIED",confirmed=guard.now(),
                key=cam.path.name,frames=pics,fits=fits,helpers=[len(v.helpers) for v in (a,b)],
                targets=[len(v.targets) for v in (a,b)],drops=[len(v.observed_drops) for v in (a,b)])


def seek_finish(e,cp,session,result):
    z=cp.get("seek_zoom") or {}
    ticket=session.get("skill_zoom_visit") or {}
    if (result and ticket.get("ack")==result["ack"]==z.get("ack") and ticket.get("basis")=="seek"
            and z.get("state")==ticket.get("state")=="RETURNED"):
        z.update(state=result["state"],result=result)
        ticket["state"]=result["state"]
        if z.get("basis")=="repeated_blockage":
            k=cp.get("lower_obstruction") or {}
            k.update(required=False,post_check=result["state"],resolved=True)
            if result["state"]!="VERIFIED":
                cp["zoom_required"]=True
    e._confirm_seek_zoom=None
