"""FullScreen vertical stops. Coordinates are normalized reference pixels.
No menu input. Only the ordinary guarded swipe dispatcher performs movement.
"""
from __future__ import annotations
from pathlib import Path
import math
import time
import statistics
import json

import cv2
import numpy as np
import patrol_guard as guard
import sleep_camera as camera
import sleep_field as field
import sleep_geometry as geo
import sleep_rebound as recovery
from sleep_vision import native as virtual_point, reduced

CENTER,TOP,BOTTOM="CENTER","TOP","BOTTOM"
ROUTE=(CENTER,)+(TOP,CENTER,BOTTOM,CENTER)*4
UP,DOWN="up","down"
SIDE={TOP:UP,BOTTOM:DOWN}
# Native reference tolerances are smaller than a verified 24-virtual-pixel settle.
CENTER_LIMIT=18.
EDGE_LIMIT=8.
MIN_INLIERS=35
VERSION=1


def emit(e,tag,**details):
    e._record_screen("STATION "+json.dumps(dict(event=tag,**details),ensure_ascii=False,separators=(",",":"),allow_nan=False))


def _valid(m):
    return bool(m and camera.aligned(m) and m.get("inliers",0)>=MIN_INLIERS
                and all(math.isfinite(m[k]) for k in ("scale","dx","dy")))


def _profile(cam):
    return (cam.path.name,cam.env.get("scene"),cam.data.get("sha256"),cam.env.get("version"))


def _features(im):
    return camera.features(im,wide=True)


def reference(e,cp):
    """Only reconstruct spans from actual same-camera evidence, never from
    a previous cumulative position_y. Cache the immutable feature arrays."""
    cam=e.camera
    if (not cam or cam.path.name!=cp.get("camera_key") or cam.env.get("scene")!=cp.get("scene_key")
            or not getattr(cam,"wide_reference",None) or not cam.env.get("version")):
        return None
    data=cam.data.get("vertical",{})
    saved=cp.get("vertical_calibration") or {}
    refs={}
    for v,side in SIDE.items():
        info=saved.get(side) or data.get(side) or (cp.get("station_seeds") or {}).get(side)
        if not isinstance(info,dict) or info.get("camera_key")!=cam.path.name or not info.get("evidence"):
            continue
        f=guard.run_image(info["evidence"])
        if f is not None:
            st=f.stat()
            refs[v]=(f,st.st_size,st.st_mtime_ns)
    turns=getattr(cam,"turns",{})
    key=(_profile(cam),tuple(refs.items()),tuple(turns))
    cache=getattr(e,"_station_cache",None)
    if cache and cache[0]==key:
        return cache[1]
    out=dict(camera=cam.path.name,scene=cam.env["scene"],y={},support={},labels={})
    for v,(path,_,__) in refs.items():
        raw=field.image_record(str(path))
        if not raw:
            continue
        fit=cam.measure(raw[1])
        if not _valid(fit):
            continue
        out["support"][v]=_features(raw[1])
        out["labels"][v]=path.stem
        out["y"][v]=float(fit["dy"])
    if len(turns)==2:
        # _set_reference already checked the per-island manifest and both
        # calibrated images. Retain turn_proof on fresh pairs as well.
        for goal,side in SIDE.items():
            edge,_,path=turns[side]
            blob=Path(path).read_bytes()
            if guard.digest(blob)!=edge["sha256"]:
                return None
            image=cv2.imdecode(np.frombuffer(blob,np.uint8),1)
            match=cam.measure(image)
            if not _valid(match) or abs(match["dy"]-edge["match"]["dy"])>8:
                return None
            out["support"][goal]=_features(image)
            out["labels"][goal]=edge["sha256"]
            out["y"][goal]=float(match["dy"])
        out["turns"]=cam
    marks=out["y"]
    if len(marks)==2:
        span=marks[TOP]-marks[BOTTOM]
        if not 4*CENTER_LIMIT<span<2*geo.NATIVE_SCREEN[1] or len(set(out["labels"].values()))!=2:
            return None
        marks[CENTER]=(marks[TOP]+marks[BOTTOM])/2
    e._station_cache=key,out
    return out


def initial(run,cp):
    lap=run["completed_laps"]
    if not 0<=lap<=4 or len(run["lap_evidence"])!=lap:
        raise ValueError("圈數與原回執不符")
    done=[t for t in run["direction_stages"] if t["lap"]<=lap]
    if [(t["lap"],t["direction"])for t in done]!=[(i,d)for i in range(1,lap+1)for d in (UP,DOWN)]:
        raise ValueError("舊版已完成方向不完整")
    # Preserve the old partial lap as evidence. It contributes no new stop.
    previous=[t for t in run["direction_stages"] if t["lap"]>lap]
    route=dict(version=VERSION,run=run["run_id"],cycle=run["trigger_count"],base=lap,
               next=4*lap,visits=[],gains={},legacy_unfinished=previous,legacy_seek=cp.get("seek"),
               legacy_attempts=dict(run["attempts"]),at=guard.now(),moves=[],adjustments=0,
               corrections=0,blocked=0)
    run["direction_stages"]=done
    # Keep the previous budget with its own receipt. Never reset an open
    # incident's attempt count on a local rebind.
    if not cp.get("lower_obstruction"):
        route["legacy_rechecks"]=(cp.get("motion_recovery") or {}).pop(recovery.KEY,0)
        run["attempts"].pop(recovery.KEY,None)
    cp["station_route"]=route
    cp.update(last_start=None,still=0,unknown=0)
    cp.pop("target_origin",None)
    cp.pop("green_edge_link",None)
    cp.pop("green_motion_debt",None)
    return route


def validate(run,cp):
    r=cp["station_route"]
    begin=r["base"]*4
    n=r["next"]
    if (r["version"]!=VERSION or r["run"]!=run["run_id"] or r["cycle"]!=run["trigger_count"]
            or not 0<=begin<=n<=len(ROUTE) or len(r["visits"])!=n-begin
            or run["completed_laps"]!=max(r["base"],(n-1)//4)
            or len(run["lap_evidence"])!=run["completed_laps"]
            or [(t["lap"],t["direction"]) for t in run["direction_stages"]]!=[
                (i,d)for i in range(1,run["completed_laps"]+1)for d in (UP,DOWN)]):
        raise ValueError("定點進度與巡場不相符")
    photos=set()
    for i,s in enumerate(r["visits"],begin):
        if (s["index"]!=i or s["stop"]!=ROUTE[i] or not s["checked"]
                or len(s["proof"])!=2 or len(set(s["proof"]))!=2
                or photos.intersection(s["proof"]) or not all(map(recovery._path,s["proof"]))
                or not s["fixed"] or not s["camera"] or s.get("harvest")!="post_harvest_gate"):
            raise ValueError("停靠缺少獨立證據")
        photos.update(s["proof"])
        travel=s.get("travel")
        if i>begin and (not travel or travel.get("target")!=i or travel.get("camera")!=s["camera"]
                or not travel.get("actual") or not any(
                   (row.get("target")==i and row.get("serial")==travel.get("serial")
                    and row.get("camera")==s["camera"] and row.get("motion")=="MOVED"
                    and not row.get("discovery") and not row.get("reacquire")
                    and row.get("paths")==travel.get("images")
                    and (row.get("displacement")or{}).get("dy")==travel["actual"])
                   for row in r["moves"])):
            raise ValueError("停靠缺少可追溯的同段移動")
    return r


def stage(run,cp):
    r=cp["station_route"]
    n=r["next"]
    key=r.get("key")
    if key and r.get("direction") in (UP,DOWN):
        return key,r["direction"]
    goal=ROUTE[min(n,16)]
    if goal==BOTTOM:
        return recovery.KEY,DOWN
    direction=UP if goal==TOP or n%4==0 else DOWN
    return f"patrol:stop-{n}-{direction}",direction


def _location(e,first,last):
    if (not field.usable(first,last) or first is last or not e._collect_stationary(first,last)
            or not field.steady_sweep_ground(first,last)):
        return None
    a,b=(getattr(q,"_source_frame",lambda:None)()for q in (first,last))
    if a is None or b is None or a is b:
        return None
    native=[e.io.native_for(q) for q in (a,b)]
    if any(not isinstance(q,np.ndarray) or q.shape!=field.field.NATIVE for q in native):
        return None
    x,y=(e.camera.measure(q)for q in native)
    if not x or not y:
        fallback=field.confirmed_vertical_pose(e,e.camera,e._state()[1],first,b,last)
        if fallback and not x and not y:
            x,y=(e.camera.measure(q.image)for q in (first,last))
            if x is None and y is None:
                # Keep the two distinct endpoint estimates from the two
                # independently cross-checked intermediate ground routes.
                fits=fallback.get("fits")
                if fits and len(fits)==2 and all(len(q)==2 for q in fits):
                    x,y=fits[0]
    if not (_valid(x) and _valid(y) and field._pan_agrees(x,y)):
        return None
    return float(y["dy"]),[x,y],native


def confirmed(first,last,definition,goal,location):
    pos=definition["y"].get(goal)
    if pos is None:
        return None
    limit=CENTER_LIMIT if goal==CENTER else EDGE_LIMIT
    if any(abs(v["dy"]-pos)>limit for v in location[1]):
        return None
    if goal==CENTER:
        return dict(type="vertical_midpoint",mid=pos,views=location[1],edges=definition["labels"])
    if definition.get("turns") and not definition["turns"].turn_proof(
            SIDE[goal],*location[2],location[1][-1]):
        return None
    # Require an independent re-match of BOTH settled images to the
    # authenticated endpoint in addition to the current camera fits.
    import sleep_skill_identity as ident
    proofs=[]
    for v in (first,last):
        terrain=ident._sites(v,())
        fit=field._fixed_link(definition["support"][goal],terrain) if terrain else None
        if not fit or fit["inliers"]<MIN_INLIERS or abs(fit["dy"])>limit:
            return None
        proofs.append(fit)
    return dict(type="current_pair_at_recorded_edge",anchor=definition["labels"][goal],
                registered=proofs,views=location[1])


def accept(run,cp,position,goal,pics,fixed,model,serial):
    route=validate(run,cp)
    n=route["next"]
    if (n>=17 or ROUTE[n]!=goal or not fixed or len(pics)!=2 or len(set(pics))!=2
            or goal not in model["y"] or not math.isfinite(position)
            or abs(model["y"][goal]-position)>(CENTER_LIMIT if goal==CENTER else EDGE_LIMIT)
            or len(fixed.get("views",()))!=2 or not all(_valid(t) for t in fixed["views"])
            or not field._pan_agrees(*fixed["views"])
            or not all(recovery._path(p) for p in pics)
            or any(t in pics for s in route["visits"] for t in s["proof"])
            or cp.get("camera_key")!=model["camera"] or model["scene"]!=cp.get("scene_key")
            or any(cp.get(k)for k in ("intent","pending_sweep","pokemon_reload","zoom_required","game_reentry"))):
        raise ValueError("目前停靠未實證或另有待辦")
    prev=route["visits"][-1] if route["visits"] else None
    if prev and (not route.get("traversed") or route["traversed"]["target"]!=n
            or route["traversed"]["camera"]!=model["camera"] or not route["traversed"].get("actual")):
        raise ValueError("缺少該段真實背景前進證據")
    stop=dict(index=n,stop=goal,at=guard.now(),serial=serial,position_y=round(position,3),
              expected=model["y"][goal],proof=list(pics),fixed=fixed,camera=model["camera"],checked=True,
              harvest="post_harvest_gate",travel=route.get("traversed"))
    route["visits"].append(stop)
    route.update(next=n+1,blocked=0,adjustments=0,streak=0)
    for key in ("key","direction","traversed","last","recoil","previous_path"):
        route.pop(key,None)
    cp.update(still=0,unknown=0,last_start=None,seek=DOWN if n<16 and ROUTE[n+1]==BOTTOM else None,
              latest_evidence=pics[-1])
    if goal==BOTTOM:
        if cp.get("lower_obstruction"):
            event=cp.pop("lower_obstruction")
            route.setdefault("obstructions",[]).append(dict(recovery.summary(event),ended=guard.now(),stop=n))
        if recovery.KEY in run["attempts"]:
            run["attempts"][f"patrol:stop-{n}-down"]=run["attempts"].pop(recovery.KEY)
        cp.get("motion_recovery",{}).pop(recovery.KEY,None)
    if n and n%4==0 and n>4*route["base"]:
        lap=n//4
        chunk=route["visits"][-5:]
        if [t["stop"]for t in chunk]!=list(ROUTE[:5]) or lap!=run["completed_laps"]+1:
            raise ValueError("未依序完成上下端與中點")
        for d,s in ((UP,chunk[1]),(DOWN,chunk[3])):
            run["direction_stages"].append(dict(lap=lap,direction=d,help_checked=True,
                candy_checked=True,boundary_basis="verified_station",evidence=s["proof"],stop_index=s["index"]))
        run["lap_evidence"].append(dict(lap=lap,evidence=chunk[3]["proof"][-1],center=pics[-1],first=n-4,last=n))
        run["completed_laps"]=lap
    validate(run,cp)
    return stop

def ground_buffer(ground):
    """Keep only the safe flanks outside ACTION. This is a swipe-only mask.
    Called after floors, solids, erosion and live owner exclusions."""
    g=ground.copy()
    z=geo.SAFE_ZONE_NATIVE
    l,t,r,b=geo.work_box((z["x0"],z["y0"],z["x1"],z["y1"]))
    g[:t+3,:]=g[b-3:,:]=0
    g[:,:l+3]=g[:,r-3:]=0
    # Never extend the information column. Include a margin around all
    # HUD panels, including the bottom bar, even for an unbroken floor.
    l,t,r,b=geo.work_box((1240,geo.ACTION_NATIVE[1],2610,geo.ACTION_NATIVE[3]))
    g[:t+2,l:r]=g[b-2:,l:r]=0
    for rect in geo.HUD_NATIVE:
        l,t,r,b=geo.work_box(rect)
        cv2.rectangle(g,(l-9,t-9),(r+9,b+9),0,-1)
    g.setflags(write=False)
    return g


def permitted(points):
    """Second independent station-only dispatch gate, in reference coordinates."""
    if not points or len(points)!=2:
        return False
    a,b=points
    if a[0]!=b[0] or a[1]==b[1]:
        return False
    (x,y),(_,v)=[geo.to_native(p)for p in points]
    lo,hi=sorted((y,v))
    if x<0 or not all(geo.in_safe_zone_native(p) for p in ((x,lo),(x,hi))):
        return False
    if 1240<=x<=2610 and (lo<geo.ACTION_NATIVE[1] or hi>=geo.ACTION_NATIVE[3]):
        return False
    return not any(l-16<=x<=r+16 and lo<=b+16 and hi>=t-16 for l,t,r,b in geo.HUD_NATIVE)


def secure(vision,view,path):
    from sleep_loop import clear_path
    from sleep_vision import in_action
    if not permitted(path) or not getattr(view,"camp",False) or not getattr(view,"hud_verified",False):
        return False
    if all(in_action(p) for p in path):
        return clear_path(vision,view,path)
    terrain=getattr(view,"station_ground",None)
    if terrain is None or terrain.shape!=geo.WORK[::-1]:
        return False
    x,a=reduced(path[0])
    _,b=reduced(path[1])
    lo,hi=sorted((a,b))
    if not (0<=x<geo.WORK[0] and 0<=lo<hi<geo.WORK[1] and np.all(terrain[lo:hi+1,x])):
        return False
    # Interior portion must also pass the existing live mask.
    top,bottom=geo.work_box(geo.ACTION_NATIVE)[1::2]
    start,end=max(lo,top+2),min(hi,bottom-3)
    return bool(end<start or np.all(view.ground_mask[start:end+1,x]))


def _mask(v):
    a=getattr(v,"station_ground",None)
    return v.ground_mask if a is None else a


def gain(route,definition,direction,zoom):
    values=route.get("gains",{}).get(definition["camera"],{}).get(direction,())
    if values:
        return float(statistics.median(values[-5:])),"local_registered"
    # 527: 88 non-terminal movements, normalized ratios. A prior is a
    # distance suggestion, never proof. Other areas start with their own
    # evidence or a full, safe visibly overlapping probe.
    if definition["scene"]=="greengrass_isle" and zoom and .94<=zoom<=1.14:
        return (.502 if direction==UP else .4886),"527_greengrass"
    return None,"first_view_safe_span"


def distance(route,definition,goal,y,zoom):
    to_y=definition["y"].get(goal)
    direction=SIDE.get(goal) if to_y is None else (UP if y<to_y else DOWN)
    dx=None if to_y is None else abs(to_y-y)
    ratio,basis=gain(route,definition,direction,zoom)
    band=geo.NATIVE_SCREEN[1]
    # All lengths expressed in the scene reference grid until dispatch.
    # End targets can absorb a modest arrival margin; the center cannot.
    if ratio and dx is not None:
        span=dx/ratio
        if goal!=CENTER and span>.15*band:
            span*=1.055
    elif dx is not None and dx<.10*band:
        span=dx
    else:
        span=.72*band
    return dict(direction=direction,remaining=dx,gain=ratio,basis=basis,
                wanted=round(span*geo.VIRTUAL_SCALE[1]),goal=goal,origin=y,
                adjustment=bool(dx is not None and dx<.14*band),zoom=zoom)


def corridor(vision,a,b,plan,attempt,avoid=None):
    """Find the longest useful entirely navigable vertical run. No interpolation
    through a mask hole. Preserve landscape HUD/drag masks and Taupe veto."""
    if (not a.camp or not b.camp or a.ground_mask is None or b.ground_mask is None or
            a.ground_mask.shape!=b.ground_mask.shape or a.scene_key!=b.scene_key):
        return None
    mask=cv2.bitwise_and(_mask(a),_mask(b))
    rows,cols=mask.shape
    if (cols,rows)!=geo.WORK:
        return None
    # Work point -> virtual coordinates via the same mapping as Vision.drag.
    z=geo.SAFE_ZONE_NATIVE
    left,top,right,bottom=geo.virtual_box((z["x0"],z["y0"],z["x1"],z["y1"]))
    west=max(8,math.ceil(left*cols/geo.VIRTUAL[0]))
    east=min(cols-8,math.floor(right*cols/geo.VIRTUAL[0]))
    lo=max(8,math.ceil(top*rows/geo.VIRTUAL[1]))
    hi=min(rows-8,math.floor(bottom*rows/geo.VIRTUAL[1]))
    if a.scene_key=="taupe_hollow" and plan["direction"]==DOWN:
        east=min(east,cols//2)
    if hi<=lo or east<=west:
        return None
    # Check whole columns in vectorized runs. Retain four work pixels on
    # both ends and rank long corridors before tie-breaking by side.
    cut=np.ascontiguousarray(mask[lo:hi,west:east:2].T!=0)
    zones,start=np.nonzero(cut & ~np.pad(cut[:,:-1],((0,0),(1,0))))
    stop_z,end=np.nonzero(cut & ~np.pad(cut[:,1:],((0,0),(0,1))))
    if not np.array_equal(zones,stop_z):
        return None
    min_px=max(28,round(.025*rows))
    goal=max(min_px,round(plan["wanted"]*rows/geo.VIRTUAL[1]))
    lengths=np.minimum(goal,end-start-8)
    axes=west+zones*2
    pref=cols*(.76 if attempt%2 else .24)
    order=np.lexsort((np.abs(axes-pref),-lengths))
    for i in order[:96]:
        span=int(lengths[i])
        if span<min_px:
            break
        if not plan["adjustment"] and span<min(goal,round(rows*.18)):
            break
        x=int(axes[i])
        y=lo+(int(start[i])+int(end[i])-span)//2
        p,q=virtual_point(x,y),virtual_point(x,y+span)
        if plan["direction"]==DOWN:
            p,q=q,p
        if avoid and math.dist(p,avoid)<30:
            continue
        if all(left<=u<=right and top<=v<=bottom for u,v in (p,q)) and all(
                secure(vision,w,(p,q)) for w in (a,b)):
            return p,q
    return None

def _unlocate(cp):
    cp["home_position"]=None
    for t in cp["tracks"]+cp["pending_drops"]:
        if t["state"] in ("UNKNOWN","PENDING","PRESENT","SEEN"):
            t["unlocated"]=True
    for t in cp.get("feet_owners",{}).values():
        t["unlocated"]=True
    for t in cp.get("bubble_reframe",{}).get("sites",[]):
        t["unlocated"]=True


def _displacement(e,station,before,early,late,local,geometry,rebound):
    """Use real displacement in normalized native px. Only a settled pair,
    signed travel and a closed, local fixed-ground fit can confirm progress."""
    if not field.usable(early,late) or not field.steady_sweep_ground(early,late):
        return None
    m=station["match"]
    dy=recovery._motion(geometry)
    if dy is None:
        # A long pan can leave too little common ground for the original
        # local triplet. Anchor each end independently to the same camera.
        if local in ("INCONSISTENT","SCALE_CHANGED","REVERSED"):
            return None
        import sleep_skill_identity as ident
        src=ident._sites(before,())
        dst=ident._sites(late,())
        link=field._fixed_link(src,dst) if src and dst else None
        if link is not None:
            dy=link["dy"]
    a,b=(e.camera.measure(q.image)for q in (early,late))
    if not (_valid(a) and _valid(b) and field._pan_agrees(a,b)):
        return None
    delta=b["dy"]-m["dy"]
    if abs(m["dx"]-b["dx"])>6 or abs(m["scale"]-b["scale"])>.006:
        return None
    if dy is None:
        # Two distinct, stable pairs tied to an immutable camera. Require
        # substantial travel and repeat both post-fits on masked ground.
        if abs(delta)<.12*geo.NATIVE_SCREEN[1] or local not in ("INSUFFICIENT","UNREGISTERED",None):
            return None
        import sleep_skill_identity as ident
        for v,w in ((before,m),(early,a),(late,b)):
            p=ident._sites(v,())
            match=field._fixed_link(e.camera.wide_reference,p) if p else None
            if not match or not field._pan_agrees(match,w):
                return None
        dy=delta
    if abs(dy-delta)>7:
        return None
    return dict(dy=float(dy),dx=float(b["dx"]-m["dx"]),end=float(b["dy"]),
                early=float(a["dy"]),support=min(a["inliers"],b["inliers"]),rebound=rebound is not None)


def _classify(plan,delta,local,initial,rebound):
    if not delta or rebound or local in ("RETURNING","REVERSED","SCALE_CHANGED","MOVING","INCONSISTENT"):
        return "UNKNOWN"
    along=delta["dy"]*(1 if plan["direction"]==UP else -1)
    if along>6 and local!="STILL_OR_MISSED":
        return "MOVED"
    if (abs(along)<=4 and initial=="NO_MOVEMENT_CONFIRMED" and local=="STILL_OR_MISSED"):
        return "NO_MOVEMENT_CONFIRMED"
    return "UNKNOWN"


def _learn(r,row):
    # Do not learn gain from a clamped approach, recoil or an unverified
    # postcondition. Keep scene, camera and direction independent.
    delta=row.get("displacement")
    if not delta or row["motion"]!="MOVED" or row["adjustment"] or row.get("discovery"):
        return
    if row["goal"]!=CENTER and abs(delta["end"]-row["expected"])<25:
        return
    distance=row["finger_reference"]
    observed=abs(delta["dy"])/distance
    if .18<=observed<=2 and distance>=.1*geo.NATIVE_SCREEN[1]:
        table=r["gains"].setdefault(row["camera"],{})
        table[row["direction"]]=[*table.get(row["direction"],[])[-4:],round(observed,5)]


def _record_motion(cp,r,row,shift):
    """No stop is credited here. The next full harvest pass owns that decision."""
    r["recheck"]=0
    r["moves"].append(row)
    r["last"]=row
    kind=row["motion"]
    sign=1 if row["direction"]==UP else -1
    if row["adjustment"]:
        r["adjustments"]+=1
    d=row["displacement"]
    if kind=="MOVED":
        cp["position"]=[float(q+t) for q,t in zip(cp["position"],shift)]
        cp.update(still=0,unknown=0)
        cp.pop("home_helper_wait",None)
        r.pop("probe",None)
        remaining=row.get("remaining")
        if row["discovery"]:
            r["probe_advance"]=row["direction"]
        elif (remaining is not None and sign*d["dy"]>6
              and abs(row["expected"]-d["end"])<remaining):
            r["blocked"]=0
            r["streak"]=r.get("streak",0)+1
            if not row.get("reacquire"):
                r["traversed"]=dict(target=r["next"],camera=row["camera"],serial=row["serial"],
                        actual=d["dy"],origin=row["origin"],end=d["end"],images=row["paths"],at=row["at"])
        else:
            r["blocked"]+=1
        _learn(r,row)
    elif kind=="NO_MOVEMENT_CONFIRMED" and row["discovery"]:
        cp.update(still=1,unknown=0)
        r["blocked"]+=1
    else:
        cp.update(still=0,unknown=cp.get("unknown",0)+1)
        r["blocked"]+=1
        r["streak"]=0
        _unlocate(cp)
        r.pop("probe",None)
    cp.update(last_start=list(row["gesture"][0]),last_stage=row["key"],
              last_motion=kind,intent=None,last_vertical_path=row["gesture"],latest_evidence=row["paths"][1])


def moved(e,station,key,path,attempt,before_serial,swipe_mono,first,view,early,next_view,
          after,paths,local,geometry,original,rebound,reobserved):
    p=station["plan"]
    sign=1 if p["direction"]==UP else -1
    serial=e.io.input_serial
    if len(paths)!=2:
        paths=["unavailable","unavailable"]
    legit=(type(before_serial)is int and serial==before_serial+1 and len(paths)==2
           and all(recovery._path(t)for t in paths) and paths[0]!=paths[1]
           and (path[1][1]-path[0][1])*sign>0 and reobserved
           and field.usable(view,next_view) and station["camera"]==e.camera.path.name)
    delta=_displacement(e,station,view,early,next_view,local,geometry,rebound) if legit else None
    motion=_classify(p,delta,local,original,rebound)
    if motion=="NO_MOVEMENT_CONFIRMED" and not station["discovery"]:
        # A stationary attempt away from the archived goal cannot prove an edge.
        motion="UNKNOWN"
    shift=(delta["dx"]*geo.VIRTUAL_SCALE[0],delta["dy"]*geo.VIRTUAL_SCALE[1]) if delta else None
    size=e.io.adapter.actual
    mapped=[geo.device_point(geo.to_native(q),size)for q in path]
    row=dict(**p,key=key,serial=serial,at=guard.now(),owner=e.token,attempt=attempt,
        gesture=[list(q)for q in path],native=mapped,screen=size,paths=paths,
        finger_reference=round(math.dist(*path)/geo.VIRTUAL_SCALE[1],3),
        finger_device=abs(mapped[1][1]-mapped[0][1]),duration_ms=station["ms"],
        camera=station["camera"],expected=station["expected"],discovery=station["discovery"],
        reacquire=station.get("reacquire",False),target=station["target"],motion=motion,prior=original,
        valid_dispatch=bool(legit),local=local,displacement=delta,background_device=round(delta["dy"]*size[1]/geo.NATIVE_SCREEN[1],2) if delta else None)
    notice=None
    with e._update() as (run,cp,_,__):
        r=validate(run,cp)
        if (r["next"]!=row["target"] or (cp.get("intent")or {}).get("stage")!=key):
            raise ValueError("移動期間定點階段已變動")
        field.note_view(cp,view,station["match"],sid=serial,prior=first)
        field.motion_record(cp,key,serial,max(0.,e.captured_at-swipe_mono),reobserved,
                            e._field_measured_rebound,proof=paths)
        _record_motion(cp,r,row,shift)
        if motion=="UNKNOWN":
            cp["unresolved_motion"]=[*cp.get("unresolved_motion",[])[-1:],
                                    dict(stage=key,attempt=attempt,gesture=path,at=row["at"],
                                         before=paths[0],after=paths[1])]
        if legit:
            notice=recovery.observe(e,run,cp,key,attempt,local,geometry,motion,shift,path,paths,serial)
        unknown=cp["unknown"]
    emit(e,"drag",cycle=run["trigger_count"],laps=run["completed_laps"],**row)
    if notice:
        recovery.log(e,**notice)
    if not next_view.camp:
        return "定點拖曳後已非營地，保留原進度，重新辨識"
    e._remember_drops(after,next_view,source=paths[-1])
    if unknown>=2:
        return e._recover_unknown_motion(key,after)
    if motion!="UNKNOWN":
        e.recent_view=e.captured_at,after,next_view
    bg=row["background_device"]
    mode="校準" if row["discovery"] else ("微調" if row["adjustment"] else "定點")
    return (f"第 {run['trigger_count']} 循環・{mode}往 {row['goal']}・原生手勢 {row['finger_device']} px"
            f"・固定地形 {bg} px・{motion}・待新畫面收穫複核（{run['completed_laps']}/4 圈）")


def _binding(e):
    cam=getattr(e,"camera",None)
    return _profile(cam) if cam and cam.wide_reference else None


def _retry_view(e,frame,msg):
    e.recent_view=None
    with e._update() as (_,cp,__,___):
        r=cp["station_route"]
        count=r["recheck"]=1+r.get("recheck",0)
        if count==3:
            cp["zoom_required"]=True
            e.zoom_pending=True
    if count>=6:
        e._halt(frame,"BOUNDARY_UNCONFIRMED：定點複核不足 "+msg,"resume")
    return f"定點 {msg}，第 {count} 次重新取得營地雙幀，未移動或計圈"


def _station_pair(e,first,frame,view):
    a=getattr(first,"_source_frame",lambda:None)()
    if (a is None or a is frame or getattr(view,"_source_frame",lambda:None)() is not frame
            or e.io.manual_wait or not e.io.owns_input):
        return None
    pics=[e.io.evidence(q,"station-settled") for q in (a,frame)]
    return pics if all(map(recovery._path,pics)) and len(set(pics))==2 else None


def _route_camera(r,cp,name):
    if r.get("camera")!=name:
        r["camera"]=name
        for k in ("last","traversed","probe","probe_advance","reacquire","recoil"):
            r.pop(k,None)
        r["adjustments"]=0
        cp.update(still=0,last_start=None)


def _seed_proof(e,cp,r,pair,loc,definition,goal):
    """Bootstrap only when no calibrated endpoint exists. Require stable,
    separate, non-rebounding gestures from different clear paths. No stop."""
    if goal in definition["y"]:
        return False
    last=r.get("last") or {}
    if (last.get("motion")!="NO_MOVEMENT_CONFIRMED" or last.get("goal")!=goal
            or not last.get("discovery") or last["serial"]!=e.io.input_serial
            or last["owner"]!=e.token or last["camera"]!=definition["camera"]
            or abs(last["displacement"]["end"]-loc[0])>4):
        return False
    prior=r.get("probe")
    if not prior or prior["serial"]==last["serial"] or prior["goal"]!=goal:
        return False
    side=SIDE[goal]
    other=definition["y"].get(TOP if goal==BOTTOM else BOTTOM)
    if (last["serial"]!=prior["serial"]+1 or last["owner"]!=prior["owner"]
            or last["camera"]!=prior["camera"] or abs(last["gesture"][0][0]-prior["gesture"][0][0])<30
            or len(set([*last["paths"],*prior["paths"]]))!=4
            or abs(prior["displacement"]["end"]-loc[0])>6
            or other is not None and (loc[0]-other)*(1 if side==UP else -1)<=4*CENTER_LIMIT
            or other is not None and r.get("probe_advance")!=side):
        return False
    from sleep_vertical_evidence import opposite_evidence
    if cp.get("scene_key")=="greengrass_isle" and opposite_evidence(cp,e.camera,loc[1][1],side):
        return False
    return True


def _save_anchor(e,cp,side,view,pics,loc,source):
    # Never replace a known extent merely because a new stop is within its
    # tolerance. An anchor may be contributed only by independent probes.
    cp.setdefault("edge_evidence",{})[side]=pics[-1]
    cp.setdefault("edges",{})[side]=cp["position"][1]
    cp.pop("edge_realignments",None)
    cp.pop("zoom_realignments",None)
    if source!="probe":
        return
    cam=e.camera
    saved=cp.setdefault("vertical_calibration",{})
    for d,val in cam.data.get("vertical",{}).items():
        if d in (UP,DOWN) and isinstance(val,dict) and val.get("camera_key")==cam.path.name:
            saved.setdefault(d,val)
    saved[side]=dict(camera_key=cam.path.name,evidence=pics[-1],pair=pics,at=guard.now(),
                     position_y=cp["position"][1],fit=loc[1][-1],basis="two_registered_stationary_paths")
    cam.boundary(saved)
    e._station_cache=None


def _span_request(model):
    # Find missing extents before claiming a first midpoint.
    return next((p for p in (BOTTOM,TOP) if p not in model["y"]),None)


def _station_key(target,direction,goal,discovery):
    if goal==BOTTOM and direction==DOWN:
        return recovery.KEY
    return f"patrol:{'probe' if discovery else 'stop'}-{target}-{direction}"



def _settled_motion(e,r,model,goal,loc):
    """After an uncertain swipe, only independent, signed ground travel can
    link the old receipt to an already verified new station. No new input."""
    row=r.get("last") or {}
    if (not r["moves"] or row!=r["moves"][-1] or row.get("motion")!="UNKNOWN"
            or row["serial"]!=e.io.input_serial or row.get("owner")!=e.token
            or row.get("target")!=r["next"] or row.get("goal")!=goal
            or row["camera"]!=model["camera"] or row["discovery"] or row["reacquire"]
            or not row.get("valid_dispatch") or row.get("local") in ("SCALE_CHANGED","INCONSISTENT")
            or len(set(row["paths"]))!=2 or not all(map(recovery._path,row["paths"]))):
        return None
    images=[field.image_record(p) for p in row["paths"]]
    if not all(images):
        return None
    a,b=[e.camera.measure(raw[1]) for raw in images]
    if (not _valid(a) or not _valid(b) or abs(a["dy"]-row["origin"])>6
            or not all(field._pan_agrees(b,q)for q in loc[1])):
        return None
    direction=1 if row["direction"]==UP else -1
    dy=float(b["dy"]-a["dy"])
    if dy*direction<=2*CENTER_LIMIT or abs(b["dy"]-row["expected"])>=abs(a["dy"]-row["expected"]):
        return None
    link=field._fixed_link(*[_features(v[1])for v in images])
    if (not link or link["inliers"]<50 or abs(link["dx"])>4 or abs(link["scale"]-1)>.004
            or abs(link["dy"]-dy)>6):
        return None
    return dict(dy=dy,dx=float(b["dx"]-a["dx"]),end=float(b["dy"]),origin=float(a["dy"]),
                verified=guard.now(),via="post_settle_registered",link=link)


def _append_settled(cp,info):
    r=cp["station_route"]
    row=r["moves"][-1]
    row.update(displacement=info,motion="MOVED",initial_result="UNKNOWN",
               background_device=round(info["dy"]*row["screen"][1]/geo.NATIVE_SCREEN[1],2))
    r["last"]=row
    r["traversed"]=dict(target=r["next"],camera=row["camera"],serial=row["serial"],
                        actual=info["dy"],origin=row["origin"],end=info["end"],images=row["paths"],at=row["at"])
    cp.update(unknown=0,still=0,last_motion="MOVED")

def _travel_ok(route,model):
    t=route.get("traversed") or {}
    return bool(t.get("actual") and t.get("target")==route["next"] and t.get("camera")==model["camera"])


def _activate(e,run,cp):
    if "station_route" not in cp:
        with e._update() as (x,c,_,__):
            r=initial(x,c)
            if not c.get("camera_key") and _binding(e) and e.camera.env.get("scene")==c.get("scene_key"):
                c["camera_key"]=e.camera.path.name
            if not recovery.due(x,c):
                c["seek"]=None
        emit(e,"start",cycle=x["trigger_count"],base=r["base"],next=r["next"],
             archived=len(r["legacy_unfinished"]),target=CENTER)
        return e._state()[:2]
    validate(run,cp)
    return run,cp


def _zoom_return(e,run,cp,first,frame,view,cause):
    """v35e-03 (F.70). Only where this route would stop anyway: a skill-zoomed
    local view of 萌綠之島 may first book the existing verified page return."""
    import sleep_station_zoom as zoomfix
    return zoomfix.request(e,run,cp,first,frame,view,cause)


def patrol(e,first,frame,view,run,cp):
    from sleep_loop import EngineBlocked
    try:
        run,cp=_activate(e,run,cp)
    except (ValueError,KeyError,TypeError) as exc:
        raise EngineBlocked("定點巡場檢查點無法核實，禁止推進") from exc
    if any(cp.get(k) for k in ("intent","pending_sweep","pokemon_reload","game_reentry","zoom_required")):
        return e._bounded_wait(frame,"station-priority","先複核巡場待辦")
    if getattr(e,"pending_sweep",None) or e.io.manual_wait or not e.io.owns_input:
        return e._bounded_wait(frame,"station-control","定點巡場保留控制與待辦")
    if (cp.get("seek_zoom")or {}).get("state") in ("UNVERIFIED","RETURNED"):
        return _retry_view(e,frame,"切頁回營尚未通過預設倍率與水平中心核對")
    if (not field.usable(first,view) or view.scene_key!=cp.get("scene_key") or not _binding(e)
            or getattr(view,"_source_frame",lambda:None)() is not frame):
        return _retry_view(e,frame,"區域或有效畫面不足")
    model=reference(e,cp)
    loc=_location(e,first,view) if model else None
    if not loc:
        if recovery.due(run,cp):
            note=_zoom_return(e,run,cp,first,frame,view,"下緣受阻且尚無可靠地形")
            if note:
                return note
            recovery.advance(e,run,cp,recovery.KEY,frame)
        if cp["station_route"].get("recheck",0)>=2:
            # v35e-06 (F.70): the third re-check rebuilds the local view, which
            # resets the count (12-19 04:22 to 04:47: a new view every three
            # re-checks, the sixth never came). Ask before that rebuild; the
            # sixth still stops the route as before.
            note=_zoom_return(e,run,cp,first,frame,view,"定點複核不足，尚無可靠地形與水平中心")
            if note:
                return note
        return _retry_view(e,frame,"尚無可靠地形與水平中心")
    r=cp["station_route"]
    if r.get("camera")!=model["camera"]:
        with e._update() as (_,c,__,___):
            _route_camera(c["station_route"],c,model["camera"])
            c["station_route"]["recheck"]=0
        run,cp,_=e._state()
        r=cp["station_route"]
    n=r["next"]
    if r.get("blocked",0)>=6:
        note=_zoom_return(e,run,cp,first,frame,view,"定點受阻")
        if note:
            return note
        # Cooldown recovery retains the obstruction history and verified visits.
        if recovery.due(run,cp):
            recovery.advance(e,run,cp,recovery.KEY,frame)
        e._halt(frame,"BOUNDARY_UNCONFIRMED：定點受阻，停止同一位置微調","resume")
    missing=_span_request(model)
    goal=missing or ROUTE[min(n,16)]
    if not missing and r.get("reacquire"):
        goal=r["visits"][-1]["stop"]
    if missing:
        last=r.get("last") or {}
        if _seed_proof(e,cp,r,(first,view),loc,model,goal):
            pics=_station_pair(e,first,frame,view)
            if not pics:
                return _retry_view(e,frame,"缺少端點新雙幀")
            with e._update() as (x,c,_,__):
                active=validate(x,c)
                _save_anchor(e,c,SIDE[goal],view,pics,loc,"probe")
                active.setdefault("calibration",[]).append(dict(stop=goal,first=active.pop("probe"),
                    second=active.pop("last"),proof=pics,camera=model["camera"],at=guard.now()))
                active.update(blocked=0,adjustments=0)
                active.pop("probe_advance",None)
                c.update(still=0,last_start=None,unknown=0,seek=None)
                if goal==BOTTOM:
                    recovery.record_progress(e,c,x,recovery.KEY)
                    c.pop(recovery.EVENT,None)
                    if recovery.KEY in x["attempts"]:
                        x["attempts"][f"patrol:probe-{n}-down"]=x["attempts"].pop(recovery.KEY)
                    c.get("motion_recovery",{}).pop(recovery.KEY,None)
            emit(e,"anchor",stop=goal,camera=model["camera"],fit=loc[0],proof=pics)
            return f"已用兩條固定地形無位移路徑校準 {goal}，不新增停靠或圈數"
        if last.get("motion")=="NO_MOVEMENT_CONFIRMED" and last.get("goal")==goal:
            with e._update() as (_,c,__,___):
                c["station_route"]["probe"]=last
    else:
        fixed=confirmed(first,view,model,goal,loc)
        if fixed:
            if n==17:
                return e._complete(frame,view)
            pics=_station_pair(e,first,frame,view)
            if not pics:
                return _retry_view(e,frame,"無法保存兩張獨立原圖")
            if r.get("reacquire"):
                with e._update() as (_,c,__,___):
                    active=c["station_route"]
                    active.pop("reacquire",None)
                    active.update(blocked=0,adjustments=0)
                    active.setdefault("restored",[]).append(dict(index=n-1,proof=pics,at=guard.now()))
                emit(e,"restored",index=n-1,stop=goal,at=guard.now())
                return f"重建 {goal} 出發位置，未重複登記停靠"
            if r["visits"] and not _travel_ok(r,model):
                travel=_settled_motion(e,r,model,goal,loc)
                if travel:
                    with e._update() as (_,c,__,___):
                        _append_settled(c,travel)
                    emit(e,"settled",cycle=run["trigger_count"],target=n,serial=e.io.input_serial,fit=travel)
                    run,cp,_=e._state()
                    r=cp["station_route"]
            if r["visits"] and not _travel_ok(r,model):
                # A menu or a manual reset may land on the next stop. It
                # cannot finish that leg. Re-establish its true departure.
                with e._update() as (_,c,__,___):
                    c["station_route"]["reacquire"]=True
                return "鏡頭重設後未具該段有效移動，先重新核實前站，不計圈"
            with e._update() as (x,c,_,__):
                stop=accept(x,c,loc[0],goal,pics,fixed,model,e.io.input_serial)
                if goal in SIDE:
                    _save_anchor(e,c,SIDE[goal],view,pics,loc,"verified")
                    if goal==BOTTOM:
                        recovery.record_progress(e,c,x,recovery.KEY)
                c["station_route"]["recheck"]=0
                c["wait_stage"]={}
            emit(e,"stop",cycle=x["trigger_count"],laps=x["completed_laps"],**stop)
            if n==16:
                return e._complete(frame,view)
            run,cp,_=e._state()
            r=cp["station_route"]
            n=r["next"]
            goal=ROUTE[n]
        elif abs(model["y"][goal]-loc[0])<=(CENTER_LIMIT if goal==CENTER else EDGE_LIMIT):
            return _retry_view(e,frame,"近目標但未通過固定背景複核")
    if recovery.due(run,cp):
        note=_zoom_return(e,run,cp,first,frame,view,"下緣受阻")
        if note:
            return note
        recovery.advance(e,run,cp,recovery.KEY,frame)
    if n>=17 and goal!=CENTER:
        e._halt(frame,"BOUNDARY_UNCONFIRMED：完成後等待核實中央","resume")
    zoom=None
    # Consume a current camera measurement, not an object-specific cached
    # scalar and not an assumption based on party or screen resolution.
    for q in (view,first):
        z,proof=getattr(q,"_field_camera",None) or (None,None)
        if (isinstance(z,(float,int)) and math.isfinite(z) and .66<=z<=1.35
                and isinstance(proof,dict) and proof.get("anchor")==e.camera.data.get("sha256")
                and field._pan_agrees(proof.get("relative"),loc[1][1])):
            zoom=float(z)
            break
    if zoom is None:
        if e.camera.data.get("source")=="pokemon-return":
            zoom=loc[1][-1]["scale"]
        elif e.camera.data.get("source")=="target-calibration":
            z=e.camera.data.get("target",{}).get("scale_vs_default")
            if isinstance(z,(float,int)) and .66<=z<=1.35:
                zoom=round(float(z)*loc[1][-1]["scale"],6)
    plan=distance(r,model,goal,loc[0],zoom)
    direction=plan["direction"]
    key=_station_key(n,direction,goal,bool(missing))
    if (goal in SIDE and direction!=SIDE[goal]
            or plan["adjustment"] and r.get("adjustments",0)>=3
            or r.get("last",{}).get("motion")=="UNKNOWN" and r.get("blocked",0)>=4):
        note=_zoom_return(e,run,cp,first,frame,view,"端點出現矛盾或持續無推進")
        if note:
            return note
        e._halt(frame,"BOUNDARY_UNCONFIRMED：端點出現矛盾或持續無推進","resume")
    if r.get("key")!=key or cp.get("seek")!=(DOWN if key==recovery.KEY else None):
        with e._update() as (_,c,__,___):
            c["station_route"].update(key=key,direction=direction)
            c.update(seek=DOWN if key==recovery.KEY else None)
        run,cp,_=e._state()
    params=dict(plan=plan,match=loc[1][1],target=n,camera=model["camera"],expected=model["y"].get(goal),
                discovery=bool(missing),reacquire=bool(r.get("reacquire")),
                ms=1050 if direction==DOWN and model["scene"]=="taupe_hollow" else 700)
    return e._move(first,frame,view,run,cp,key,direction,station=params)

def discard_positions(cp):
    r=cp.get("station_route")
    if not r:
        return
    for key in ("last","probe","probe_advance","traversed","reacquire","camera"):
        r.pop(key,None)
    r["corrections"]+=1
    cp.update(last_start=None,still=0)
    _unlocate(cp)


def cooldown(cp,record):
    """Only on the worker's protected resume. Evidence survives.
    Authorize a fresh observation, never a page retry."""
    r=cp["station_route"]
    record["station"]=dict(next=r["next"],blocked=r["blocked"],adjustments=r["adjustments"],
                           rechecks=r.get("recheck",0),camera=r.get("camera"))
    r.update(blocked=0,adjustments=0,recheck=0)
    cp.update(unknown=0,still=0,last_start=None)
    r.pop("probe",None)
    if cp.get(recovery.EVENT,{}).get("protected"):
        cp[recovery.EVENT]["required"]=False
