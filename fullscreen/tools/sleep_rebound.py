"""Bottom search obstruction evidence. Never an input, edge or pose oracle.

An episode can survive a camera rebind. Its old coordinates never can.
Only same-controller, fresh consecutive gestures with independently confirmed
ground are eligible to request a new two-frame check of the page entrance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import patrol_guard as guard
import sleep_camera as camera
import sleep_field as field

KEY = "patrol:seek-down"
SCENE = "greengrass_isle"
EVENT = "lower_obstruction"


def log(e, event, **detail):
    e._record_screen("CAMERA_RECOVERY "+json.dumps(dict(event=event, **detail),
                        ensure_ascii=False,separators=(",",":"),allow_nan=False))


def scope(run, cp, key):
    return bool(key==KEY and cp.get("scene_key")==SCENE and cp.get("seek")=="down"
                and run.get("run_id") and 0<=run.get("completed_laps",4)<4)


def _matches(k,run):
    return bool(k and k.get("run")==run.get("run_id") and k.get("stage")==KEY
                and k.get("laps")==run.get("completed_laps"))


def _finite(d, keys):
    return all(type(d.get(k)) in (float,int) and math.isfinite(d[k]) for k in keys)


def _good_fit(f):
    return (isinstance(f,dict) and _finite(f,("dx","dy","scale","inliers","p80","closure"))
            and abs(f["dx"])<=5 and abs(f["scale"]-1)<=.006 and f["inliers"]>=35
            and len(f.get("sites",()))==2 and min(f["sites"])>=6
            and 0<=f["p80"]<=6 and 0<=f["closure"]<=3)


def _motion(geometry):
    if not geometry or len(geometry)!=3 or not all(map(_good_fit,geometry)):
        return None
    a,b,c=geometry
    if abs(a["dy"]+b["dy"]-c["dy"])>7 or not field.field.stable(b):
        return None
    return float(c["dy"])


def _path(p):
    return isinstance(p,str) and p.endswith(".png") and len(Path(p).stem)==64 and all(
        c in "0123456789abcdef" for c in Path(p).stem)


def observe(e,run,cp,key,attempt,local,geometry,motion,shift,gesture,files,serial):
    """Inside the existing movement commit. Return a log event, never alter counters."""
    if (not scope(run,cp,key) or not getattr(e,"token",None) or
            type(serial) is not int or not files or len(files)!=2 or not all(map(_path,files))
            or files[0]==files[1] or not cp.get("camera_key")):
        return
    (x,y),(xx,yy)=gesture
    if x!=xx or y-yy<68:
        return
    dy=_motion(geometry)
    reverse=bool(local=="REVERSED" and dy is not None and 7<dy<=165)
    stall=motion=="UNKNOWN" and local not in ("SCALE_CHANGED","MOVING","INCONSISTENT")
    visit=cp.get("seek_zoom") or {}
    verified=(visit.get("state")=="VERIFIED" and visit.get("run")==run["run_id"]
              and not visit.get("progress"))
    progress=bool(motion=="MOVED" and shift and shift[1]<-24 and dy is not None
                  and dy<-15 and local=="ADVANCING")
    k=cp.get(EVENT)
    if not _matches(k,run) or k.get("resolved"):
        if not (reverse or stall or verified):
            return
        k=cp[EVENT]=dict(run=run["run_id"],stage=key,laps=run["completed_laps"],
            cycle=run.get("trigger_count"),since=guard.now(),history=[],recoveries=0,
            failures=0,reversals=0,binds=0,required=False)
    if k.get("owner")!=e.token or k.get("key")!=cp["camera_key"]:
        k.update(owner=e.token,key=cp["camera_key"],binds=k["binds"]+1,travel=0,streak=0)
    if k["history"] and serial==k["history"][-1]["serial"] and k["history"][-1]["owner"]==e.token:
        return
    row=dict(at=guard.now(),serial=serial,attempt=attempt,owner=e.token,camera=k["key"],
             paths=list(files),direction="down",motion=motion,kind=local,dy=dy,reverse=reverse,
             failure=stall,short=y-yy<=110,advance=progress)
    k["history"]=k["history"][-11:]+[row]
    k["reversals"]+=int(reverse)
    k["failures"]+=int(stall)
    if progress:
        k["travel"]-=dy
        k["streak"]+=1
        if k["streak"]>=2 and k["travel"]>=135:
            k.update(resolved=True,required=False)
            if verified:
                visit["progress"]=dict(at=row["at"],kind="fixed_ground_travel",
                    stage=key,laps=k["laps"],native_y=round(k["travel"],1),serial=serial)
                return dict(event="回營後有效推進",ack=visit["ack"],**visit["progress"])
            cp.pop(EVENT,None)
            return dict(event="同方向已有實際進展",stage=key,laps=k["laps"],native_y=round(k["travel"],1))
    else:
        k.update(streak=0,travel=0)
    # A short failed return following several contrary gestures, or
    # bounded oscillation with no net travel. Valid still/edge work is separate.
    tail=k["history"][-6:]
    if (len(tail)>=5 and k["reversals"]>=3 and k["failures"]>=3
            and any(t["short"] for t in tail) and reverse and tail[-2]["failure"]):
        k.update(required=True,reason="短拖後仍連續反向")
    elif (len(tail)==6 and all(t["dy"] is not None and t["camera"]==k["key"]
            and t["owner"]==e.token for t in tail) and abs(sum(t["dy"] for t in tail))<=60
            and min(sum(t["dy"]<-16 for t in tail),sum(t["dy"]>16 for t in tail))>=2 and stall
            and tail[-2]["failure"]):
        k.update(required=True,reason="六次拖曳反覆折返且無淨推進")


def recovery(run,cp,key,count,limit):
    k=cp.get(EVENT)
    if scope(run,cp,key) and _matches(k,run):
        k["recoveries"]+=1
        if (count>=limit or k["recoveries"]>=limit) and (k["reversals"]>=2 or k["failures"]>=4):
            k.update(required=True,reason="同方向重定位達上限仍受阻")
            return True
    return False


def due(run,cp):
    k=cp.get(EVENT)
    return bool(scope(run,cp,KEY) and _matches(k,run) and k.get("required")
                and not k.get("resolved") and not k.get("protected"))


def summary(k):
    return {a:k.get(a)for a in ("run","cycle","laps","stage","since","reason","recoveries",
                                 "reversals","failures","binds","key")}


def rows(e,run,cp,stamp):
    from sleep_skill_zoom import _elapsed
    if not due(run,cp) or cp.get("last_stage")!=KEY or not getattr(e,"token",None):
        return None
    k=cp[EVENT]
    tail=k["history"][-2:]
    if (len(tail)!=2 or k["key"]!=cp.get("camera_key") or k.get("owner")!=e.token
            or tail[-1]["attempt"]!=run.get("attempts",{}).get(KEY)
            or tail[-1]["serial"]!=e.io.input_serial or not 0<_elapsed(tail[0]["at"],tail[-1]["at"])<=65
            or not 0<=_elapsed(tail[-1]["at"],stamp)<=75 or not 0<=_elapsed(k["since"],stamp)<=900):
        return None
    if not getattr(e.io,"directory",None):
        return None
    image_dir=Path(e.io.directory)/"screenshots"
    out=[]
    for j,row in enumerate(tail):
        if (row["serial"]!=e.io.input_serial+j-1 or row["attempt"]!=tail[-1]["attempt"]+j-1
                or row["owner"]!=e.token or row["camera"]!=k["key"] or row["direction"]!="down"
                or not row["failure"] or len(row["paths"])!=2):
            return None
        for p in row["paths"]:
            if not _path(p) or Path(p).parent!=image_dir:
                return None
            out.append((row["serial"],row["dy"],p,row["at"]))
    return out if len({t[2]for t in out})==4 else None

def evidence(e,cp,tracks):
    """Re-read the two real before/after pairs. Numeric positions are local
    to these four pictures, and are used only to corroborate the obstacle.
    Never transform an old input position or assume absolute zoom.
    """
    from sleep_skill_zoom import _references
    if not tracks or len(tracks)!=4:
        return None
    k=cp[EVENT]
    cam=e.camera
    env=camera.environment(SCENE,e.io.profile)
    if (getattr(cam,"target",True) or cam.path.name!=k["key"]
            or getattr(cam,"base_environment",getattr(cam,"env",None))!=env):
        return None
    known=_references(env)
    if not known or len(set(known[0].get("hashes",())))!=2:
        return None
    pics=[]
    for _,_,path,_ in tracks:
        rec=field.image_record(path)
        if not rec or rec[0]!=Path(path) or rec[0].stem in known[0]["hashes"]:
            return None
        pic=camera.features(rec[1],wide=True)
        if not pic or pic[1] is None:
            return None
        pics.append(pic)
    links={}
    for i in range(4):
        for j in range(i+1,4):
            t=field._fixed_link(pics[i],pics[j])
            if (not t or abs(t["scale"]-1)>.004 or abs(t["dx"])>4 or
                    abs(t["dy"])>330 or t["inliers"]<50):
                return None
            links[i,j]=t
    for i,j,u in ((0,1,2),(0,1,3),(1,2,3),(0,2,3)):
        if not field._pan_agrees(field._pan_combine(links[i,j],links[j,u]),links[i,u]):
            return None
    # Fixed ground between attempts must also be stable. A real movement,
    # zoom, or an external pan cannot qualify on a mere missed swipe.
    if abs(links[1,2]["dy"])>6:
        return None
    for p,(i,j) in zip(k["history"][-2:],((0,1),(2,3))):
        delta=links[i,j]["dy"]
        if (p["dy"] is not None and abs(p["dy"]-delta)>6
                or p["reverse"] and not 7<delta<=165
                or not p["reverse"] and abs(delta)>8):
            return None
    if (not any(p["reverse"] for p in k["history"][-2:]) and
            (k["recoveries"]<2 or k["failures"]<4)):
        return None
    data=[]
    for i,((serial,_,path,_),pic) in enumerate(zip(tracks,pics)):
        delta=0. if not i else links[0,i]["dy"]
        data.append((dict(serial=serial,path=path,local=True,rebound=True,dy=delta,
                          obstructed=True),pic))
    data[0][0]["links"]=[dict(pair=list(k),fit=v)for k,v in links.items()]
    return known[0],data


def advance(e,run,cp,key,frame):
    """Do not issue more short probes after a proven unresolved episode."""
    if key!=KEY or not due(run,cp):
        return
    previous=cp.get("seek_zoom") or {}
    cause=getattr(e,"_lower_refusal",None) or previous.get("state") or "前景、穩定地形或優先工作待確認"
    with e._update() as (r,c,_,__):
        if not due(r,c):
            return
        k=c[EVENT]
        k.update(protected=True,block=str(cause),blocked_at=guard.now())
        info=summary(k)
    log(e,"校正未啟動",blocked=str(cause),**info)
    e._halt(frame,"BOUNDARY_UNCONFIRMED：下緣受阻，不再重拖，校正條件未核實 "+str(cause),"resume")


def refused(e,reason):
    e._lower_refusal=reason


def record_progress(e, cp, run, key):
    """A valid lower edge can end the search before two full movements."""
    visit=cp.get("seek_zoom") or {}
    if (key==KEY and visit.get("state")=="VERIFIED" and visit.get("run")==run.get("run_id")
            and not cp.get("seek") and not visit.get("progress")):
        visit["progress"]=dict(at=guard.now(),kind="separately_verified_lower_edge",
                               stage=key,laps=run.get("completed_laps"),serial=e.io.input_serial)
        log(e,"回營後另行核實下端",ack=visit["ack"],**visit["progress"])

def return_required(cp):
    z=cp.get("seek_zoom") or {}
    return z.get("state")=="RETURNED" and z.get("basis")=="repeated_blockage"


def verify_return(e,run,cp,a,frame,b,env):
    """An interrupted RETURNED receipt permits observation only. Require
    the signed layout and default pose again, even after process handover.
    Do not enter the optional local-binding or page-opening branches here.
    """
    from sleep_island import select_alternate
    visit=cp["seek_zoom"]
    ticket=e.read()["sessions"][e.session_id].get("skill_zoom_visit") or {}
    key=visit.get("ack")
    good=(key and ticket.get("state")=="RETURNED" and ticket.get("basis")=="seek"
          and visit.get("run")==ticket.get("run")==run.get("run_id")==e.cycle_id
          and visit.get("trigger_laps")==run["completed_laps"] and key==ticket.get("ack")
          and visit.get("env")==env and env.get("scene")==SCENE and visit.get("return_image")
          and not cp.get("pokemon_reload") and not e.io.manual_wait and e.io.owns_input
          and field.usable(a,b) and field.steady_sweep_ground(a,b))
    chosen=select_alternate(camera.Camera(env),a.image,e.io.native_for(frame)) if good else None
    if not chosen or not camera.aligned(chosen[1],True) or chosen[0].path.name!=(visit.get("binding")or{}).get("key"):
        e.recent_view=None
        n=visit.get("return_checks",0)+1
        with e._update() as (_,state,__,___):
            if return_required(state):
                state["seek_zoom"]["return_checks"]=n
        if n>=3:
            log(e,"回營未通過預設視角",ack=key,checks=n,cycle=run["trigger_count"],laps=run["completed_laps"])
            e._halt(frame,"CAMP_RETURN_UNCONFIRMED：等待原區域預設倍率與中心，保留切頁回執，不重開","resume")
        return "已回營，重取穩定雙幀核實預設視角，不採先前局部座標"
    e._confirm_seek_zoom=key
    e.camera=chosen[0]
    return e._release_camera(e.camera,"主動切頁回營，雙幀重驗預設倍率、水平中心及固定背景")
