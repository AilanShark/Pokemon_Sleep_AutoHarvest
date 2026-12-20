"""DEC-53. Offline evidence review only. No deployment or game input."""
import json
import math
import sys


def efficiency(seconds, laps, **breakdown):
    """Only compare a complete four-lap cycle. Categories must not overlap."""
    if any(not math.isfinite(v) or v<0 for v in (seconds,*breakdown.values())) or sum(breakdown.values())>seconds:
        raise ValueError("invalid durations")
    return dict(reference_seconds=1200, elapsed=seconds, causes=breakdown,
                unclassified=seconds-sum(breakdown.values()),
                result="INCOMPLETE" if laps!=4 else "FAIL" if seconds>=1800 else "ACCEPTABLE")


def evidence(item, *, affected, observed=False, fault=False, triggered=None, history=None):
    if fault:
        return "FAULT"
    if observed:
        return "CURRENT_VERIFIED"
    if affected is not False:
        return "PENDING_AFFECTED"
    if history and all(history.get(k) for k in ("version","proof","change_scope","dependencies","reason")):
        return "INHERITED"
    if item in ("E","I") and triggered is False:
        return "PASS_NOT_TRIGGERED"
    return "EVIDENCE_INSUFFICIENT"


def review(segments, minutes=120):
    """Ordered, non-overlapping monitored segments in monotonic seconds.
    Explicit P is excluded and preserved. Breaks cannot bridge unknown time.
    A duration outcome alone never qualifies the A-N matrix.
    """
    if minutes not in (60,120):
        raise ValueError("60 or 120 minutes only")
    valid=paused=wait=0
    last=None
    flags=[]
    for s in segments:
        a,b,kind=s["start"],s["end"],s["kind"]
        if not math.isfinite(a) or not math.isfinite(b) or b<a or last is not None and a<last:
            raise ValueError("time sequence")
        if last is not None and a!=last:
            valid=0
            flags.append("GAP")
        last=b
        if kind=="P":
            paused+=b-a
            continue
        if kind in ("GAP","RESTART","VERSION_CHANGE","STOP","SAFETY","CORE"):
            valid=0
            flags.append(kind)
            continue
        if kind=="PROTECTION":
            wait+=b-a
            if not all(s.get(k) is True for k in ("safe","resumed","progress","no_loop")):
                flags.append("CHECK_RECOVERY")
                continue
        elif kind not in ("ACTIVE","MANUAL","MINOR","RECOVERED_WINDOW","PARTIAL","LOCAL_EVIDENCE"):
            raise ValueError(kind)
        if kind!="ACTIVE":
            flags.append(kind)
        valid+=b-a
    return dict(effective=valid, paused=paused, protection=wait, flags=flags,
                duration_met=valid>=60*minutes, blocked=any(k in flags for k in ("SAFETY","CORE","CHECK_RECOVERY")))


def harvest(*, recovered=None, safe=True, stalled=False, repeated_loss=False,
            occasional_loss=False, sent=None, planned=None):
    result=("SAFETY" if not safe else "CORE" if stalled or repeated_loss else
            "RECOVERED" if recovered is True else "MINOR" if occasional_loss else "LOCAL_EVIDENCE")
    return dict(result=result,sent=sent,planned=planned)


def station_cycle(run, *, verify_image=None):
    """Validate a whole cycle or a migrated suffix, without crediting its timer.
    A photo verifier receives the absolute evidence path and must authenticate it.
    """
    cp=run.get("cmd_checkpoint",{})
    route=cp.get("station_route") or {}
    expected=["CENTER"]+["TOP","CENTER","BOTTOM","CENTER"]*4
    visits=route.get("visits",[])
    errors=[]
    base=route.get("base")
    if (type(base) is not int or base<0 or base>3 or route.get("version")!=1
            or not run.get("run_id") or route.get("run")!=run["run_id"]
            or route.get("cycle")!=run.get("trigger_count")):
        return {"result":"INVALID","errors":["missing_or_invalid_origin"]}
    start=4*base
    seen=set()
    arrivals=[]
    moves=route.get("moves",[])
    receipts=set()
    samples=[]
    for row in moves:
        if (row.get("motion")!="MOVED" or row.get("discovery") or row.get("reacquire")
                or not row.get("displacement")):
            continue
        d=row["displacement"]["dy"]
        if not math.isfinite(d) or d*(1 if row.get("direction")=="up" else -1)<=6:
            errors.append("travel_sign")
            continue
        if not row.get("paths") or len(set(row["paths"]))!=2:
            errors.append("missing_travel_pair")
            continue
        if verify_image and not all(verify_image(q) for q in row["paths"]):
            errors.append("travel_evidence")
        token=(row["target"],row["camera"],row["serial"],d,tuple(row["paths"]))
        if token in receipts:
            errors.append("duplicate_travel")
        receipts.add(token)
        if not row.get("adjustment"):
            samples.append([row.get("finger_device"),row.get("background_device")])
    if route.get("next")!=start+len(visits) or len(visits)>17-start:
        errors.append("count")
    for index,v in enumerate(visits,start):
        stop=v.get("stop")
        arrivals.append(stop)
        paths=v.get("proof") or []
        fixed=v.get("fixed") or {}
        if index>=17 or v.get("index")!=index or stop!=expected[index]:
            errors.append("sequence")
        if len(set(paths))!=2 or len(paths)!=2 or seen.intersection(paths):
            errors.append("duplicate_or_missing_image")
        seen.update(paths)
        if verify_image and not all(verify_image(q)for q in paths):
            errors.append("stop_evidence")
        if v.get("checked") is not True or v.get("harvest")!="post_harvest_gate":
            errors.append("harvest_check")
        tol=18 if stop=="CENTER" else 8
        fits=fixed.get("views") or []
        goal=v.get("expected")
        if (not isinstance(goal,(float,int)) or not math.isfinite(goal) or len(fits)!=2
                or not all(isinstance(t,dict) and abs(t.get("dy",math.inf)-goal)<=tol
                           and abs(t.get("dx",math.inf))<=22 and abs(t.get("scale",math.inf)-1)<=.015
                           and t.get("inliers",0)>=35 for t in fits)):
            errors.append("camera")
        if stop=="CENTER":
            if (fixed.get("type")!="vertical_midpoint" or fixed.get("mid")!=goal
                    or len(set((fixed.get("edges") or {}).values()))!=2):
                errors.append("midpoint")
        elif (fixed.get("type")!="current_pair_at_recorded_edge" or not fixed.get("anchor")
                or len(fixed.get("registered",[]))!=2 or any(
                    t.get("inliers",0)<35 or abs(t.get("dy",math.inf))>tol for t in fixed["registered"])):
            errors.append("edge")
        if index>start:
            t=v.get("travel") or {}
            token=(index,v.get("camera"),t.get("serial"),t.get("actual"),tuple(t.get("images",())))
            if token not in receipts or t.get("target")!=index or t.get("camera")!=v.get("camera"):
                errors.append("movement")
    laps=max(base,(route.get("next",start)-1)//4)
    if run.get("completed_laps")!=laps or len(run.get("lap_evidence",()))!=laps:
        errors.append("laps")
    if [(t.get("lap"),t.get("direction"))for t in run.get("direction_stages",())]!=[
            (n,d)for n in range(1,laps+1)for d in ("up","down")]:
        errors.append("directions")
    complete=arrivals==expected[start:] and laps==4 and run.get("status")=="COMPLETED"
    result=("INVALID" if errors else "INCOMPLETE" if not complete else "UNVERIFIED_IMAGES" if not verify_image
            else "MIGRATED_SUFFIX" if base else "VERIFIED_ROUTE")
    return dict(result=result,errors=sorted(set(errors)),base=base,arrivals=arrivals,
                stops={k:arrivals.count(k)for k in ("TOP","CENTER","BOTTOM")},
                attempts=len(moves),large_gestures=len(samples),native_finger_background=samples,
                micro=sum(bool(m.get("adjustment"))for m in moves),
                probes=sum(bool(m.get("discovery"))for m in moves),
                target_gestures=16-start,independent_harvest_review_required=True)


if __name__=="__main__":
    request=json.load(sys.stdin)
    print(json.dumps(dict(time=review(**request["time"]),
        cycles=[efficiency(**v) for v in request.get("cycles",[])],
        routes=[station_cycle(r) for r in request.get("runs",[])],
        features={k:evidence(k,**v) for k,v in request.get("features",{}).items()},
        harvest=[harvest(**v) for v in request.get("harvest",[])]),indent=2))
