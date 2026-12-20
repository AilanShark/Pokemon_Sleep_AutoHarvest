"""Read-only FullScreen island initialization and camera diagnostics.

This module plans and measures. Only the existing guarded patrol engine can
send inputs or publish a camera checkpoint. An unlabelled frame may be
measured, but it can never certify the HUD, a safe route or a touch target.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math

import cv2
import numpy as np

import patrol_guard as guard
import sleep_camera as camera
import sleep_geometry as geo

NATIVE = (2400,3840,3)
WORK = (1166,1866,3)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_original(path, expected=None):
    raw = path.read_bytes()
    key = digest(raw)
    if expected is not None and expected != key:
        raise ValueError("原圖雜湊不符")
    image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("影像解碼失敗")
    return key,image


def transform(a,b):
    """Fit a view change in native units. Verify both flanks and inverse.

    Use mutual matches and RANSAC independently of the patrol's motion
    estimate. No centre, scale or motion is inferred on a failed match.
    """
    if (not all(isinstance(im,np.ndarray) and im.dtype == np.uint8 and im.shape in (NATIVE,WORK)
                for im in (a,b)) or a is b or np.shares_memory(a,b)):
        return None
    x,da = camera.features(a,wide=True)
    y,db = camera.features(b,wide=True)
    if da is None or db is None or min(len(da),len(db))<24:
        return None
    def accepted(d,e):
        return camera.accepted_pairs(d,e,.76)
    rev={(t,s) for s,t in accepted(db,da)}
    links=np.asarray([xy for xy in accepted(da,db) if xy in rev],np.int32)
    if len(links)<24:
        return None
    u,v=x[links[:,0]],y[links[:,1]]
    forward,mask=cv2.estimateAffinePartial2D(u,v,ransacReprojThreshold=2)
    inverse,back=cv2.estimateAffinePartial2D(v,u,ransacReprojThreshold=2)
    if forward is None or inverse is None or mask is None or back is None or max(abs(forward[1,0]),abs(inverse[1,0]))>.012:
        return None
    common = mask.ravel().astype(bool)&back.ravel().astype(bool)
    p,q=u[common],v[common]
    if len(p)<24 or any(not camera._green_distributed(s) or np.ptp(s[:,1])<55 for s in (p,q)):
        return None
    # Reject a spatially narrow actor cluster or inconsistent local estimates.
    center=np.array([480.,300.])
    fit=p@forward[:,:2].T+forward[:,2]
    residuals=np.linalg.norm(q-fit,axis=1)*4
    residual=float(np.quantile(residuals,.80))
    middle=forward@np.r_[center,1]
    closure=float(np.linalg.norm(inverse@np.r_[middle,1]-center)*4)
    if (not np.isfinite([*middle,forward[0,0],residual,closure]).all() or residual>6 or closure>3
            or abs(forward[0,0]*inverse[0,0]-1)>.005):
        return None
    dx,dy=(middle-center)*4
    return dict(scale=round(float(forward[0,0]),6),dx=round(float(dx),2),dy=round(float(dy),2),
                inliers=len(p),p80=round(residual,3),closure=round(closure,3),
                sites=[len(np.unique(np.rint(p[flt]),axis=0)) for flt in (p[:,0]<400,p[:,0]>575)])


def stable(m):
    return bool(m and m["inliers"]>=24 and abs(m["scale"]-1)<=.006
                and abs(m["dx"])<=5 and abs(m["dy"])<=7)


def stationary_views(a,b):
    return bool(a is not b and a.camp and b.camp and a.hud_verified and b.hud_verified
                and a.scene_key and a.scene_key==b.scene_key and not a.top_overlay and not b.top_overlay
                and all(v.scene_status=="CAMP_READY" for v in (a,b)) and stable(transform(a.image,b.image)))


def ground_signature(image):
    """Independent chroma + texture support on both sides, never an input mask."""
    if not isinstance(image,np.ndarray) or image.shape not in (NATIVE,WORK) or image.dtype!=np.uint8:
        return None
    img=cv2.resize(image,(480,300),interpolation=cv2.INTER_AREA)
    mask=np.zeros((300,480),np.uint8)
    mask[60:228,:183]=1
    mask[60:228,294:]=1
    for x,y,r,b in geo.HUD_NATIVE:
        mask[max(0,y//8-4):b//8+5,max(0,x//8-4):r//8+5]=0
    lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    centers=lab[mask>0,1:].astype(np.int32)//6
    cells=np.bincount(centers[:,0]*48+centers[:,1],minlength=48**2)
    xy=np.array(divmod(int(cells.argmax()),48))*6+3
    near=(np.linalg.norm(lab[:,:,1:].astype(np.int32)-xy,axis=2)<11)&(mask>0)
    bands=[]
    for cut in (slice(0,183),slice(294,None)):
        area=near[:,cut]
        vals=gray[:,cut][area]
        grad=cv2.goodFeaturesToTrack(gray[:,cut],80,.018,4,mask=area.astype(np.uint8))
        bands.append(dict(pixels=len(vals),texture=round(float(np.std(vals)),2) if len(vals) else 0.,
                          sites=len(grad) if grad is not None else 0))
    return dict(chroma=xy.tolist(),bands=bands,
                supported=all(x['pixels']>=3000 and x['texture']>=3 and x['sites']>=10 for x in bands))


def ground_agrees(a,b):
    return bool(a and b and a["supported"] and b["supported"] and math.dist(a["chroma"],b["chroma"])<=10)


def vertical_coverage(offsets, height):
    """Union of observed *vertical* intervals. Never a full-map proof."""
    if not offsets or not math.isfinite(height) or height<=0 or not all(math.isfinite(v) for v in offsets):
        return None
    windows=sorted((-float(d),height-float(d)) for d in offsets)
    start,end=windows[0]
    gap=0.
    for x,y in windows[1:]:
        gap+=max(0.,x-end)
        end=max(end,y)
    return dict(span_px=round(end-start,1),unseen_px=round(gap,1),overlap_complete=gap==0.)


def rebound(before,peak,settled,direction):
    """Signed, along-track rebound only. Any lateral/scale ambiguity stays unknown."""
    if not all([before,peak,settled]) or direction not in ("up","down"):
        return None
    if any(abs(v["scale"]-1)>.01 or abs(v["dx"])>6 for v in [before,peak,settled]):
        return None
    sign=1 if direction=="up" else -1
    forward=sign*(peak["dy"]-before["dy"])
    residual=sign*(settled["dy"]-before["dy"])
    if forward<0 or residual < -7:
        return None
    return dict(travel=round(residual,2),return_px=round(max(0.,forward-residual),2))


def view_summary(view):
    if not (view.camp and view.hud_verified and view.image is not None):
        return dict(camp=False,scene=getattr(view,"scene_key",None),reason=getattr(view,"scene_status",None))
    pts=[(str(name),tuple(map(int,point))) for name,point in view.helpers]
    boxes=list(view.feet_regions)
    seen={tuple(t.point) for t in view.observed_drops}
    actionable={tuple(t.point) for t in view.targets if t.kind in ("berry","ingredient")}
    near_edge=sum(1 for _,(x,y) in pts if x<135 or x>geo.VIRTUAL[0]-135)
    margin=sum(1 for _,_,(x,y,r,b) in boxes if x<24 or r>geo.VIRTUAL[0]-24)
    return dict(camp=True,scene=view.scene_key,helper_centres=pts,
                edge_centres=near_edge,edge_feet=margin,feet=list(view.feet_checks),
                observed_drops=len(seen|actionable),actionable_drops=len(actionable),not_targetable=len(seen-actionable),
                withheld_for_safety=len(getattr(view,"blocked_sightings",())),
                unassigned_bubbles=len(view.unresolved_bubble_points),
                help_targets=sum(1 for t in view.targets if t.kind=="help"),
                ground_pixels=int(cv2.countNonZero(view.ground_mask)) if view.ground_mask is not None else 0,
                hud_checked=True,overlay=bool(view.top_overlay))


def describe_pair(a,b):
    m=transform(a,b)
    g,h=ground_signature(a),ground_signature(b)
    return dict(geometry=m,ground=[g,h],stable=stable(m),ground_agrees=ground_agrees(g,h),
                input_authority=False)


def _local(root,path):
    p=(root/path).resolve()
    if not p.is_relative_to(root):
        raise ValueError("影像超出專案")
    return p


def inventory(root):
    """Offline, labelled panorama checks. Crops are not Android screenshots."""
    m=root/"patrol_data/datasets/island_db/manifest.json"
    records=json.loads(m.read_bytes())["images"]
    for row in records:
        source=_local(root,row["path"])
        h,im=load_original(source,row["sha256"])
        hh,ww=im.shape[:2]
        # Two distinct overlapping 16:10 windows extracted at source scale.
        w=min(ww,(hh*16)//10)
        height=(w*10)//16
        delta=min(max(0,hh-height),max(1,round(height*.12)))
        x=(ww-w)//2
        y=(hh-height-delta)//2
        info=dict(source=row["path"],sha256=h,source_size=[ww,hh],label=row["island"],
                  name=row["island_zh"],shot=row["shot"],lighting=row["time_of_day"],
                  synthetic_windows=True,claim="OFFLINE_ONLY",device_input=False)
        if delta<2:
            yield dict(info,reason="insufficient_overlap")
            continue
        a,b=(cv2.resize(im[k:k+height,x:x+w],geo.WORK,interpolation=cv2.INTER_AREA) for k in (y,y+delta))
        fit=transform(a,b)
        actual=-delta*2400/height
        g=ground_signature(a)
        matched=bool(fit and abs(fit["dy"]-actual)<=5 and abs(fit["dx"])<4 and abs(fit["scale"]-1)<.005)
        yield dict(info,expected_dy=round(actual,3),measured=fit,within_tolerance=matched,ground=g)


def analyze(root,images,inspect_views):
    import sleep_vision as sv
    vision=sv.Vision(root) if inspect_views else None
    last=None
    recent=[]
    for path in images:
        source=_local(root,path)
        actual,im=load_original(source)
        original_size=im.shape[1::-1]
        im=geo.reference_frame(im)
        obs=dict(original_size=original_size,source=str(source.relative_to(root)),sha256=actual,device_input=False)
        if last is not None:
            if actual==last[0]:
                obs.update(stable=False,ground_agrees=False,reason="repeated_bytes")
            else:
                obs.update(describe_pair(last[1],im))
        recent=[*recent[-2:],cv2.resize(im,geo.WORK,interpolation=cv2.INTER_AREA)]
        if len(recent)==3:
            obs['current_only']=scene_probe(recent)
        if vision is not None:
            obs["observations"]=view_summary(vision.inspect(sv.as_canvas(im)))
        last=(actual,im)
        yield obs
    if vision is not None:
        vision._pool.shutdown()


def scene_probe(images):
    """Assess a previously unseen background. Neither names nor presets required."""
    if len(images)<3:
        return dict(status="insufficient_frames",input_authority=False)
    views=images[-3:]
    if (any(not isinstance(im,np.ndarray) or im.shape not in (NATIVE,WORK) or im.dtype!=np.uint8 for im in views)
            or any(np.array_equal(views[i],views[j]) or np.shares_memory(views[i],views[j])
                   for i,j in ((0,1),(0,2),(1,2)))):
        return dict(status="reused_or_invalid",input_authority=False)
    signatures=[ground_signature(im) for im in views]
    fits=[transform(views[i],views[j]) for i,j in ((0,1),(1,2),(0,2))]
    terrain=all(ground_agrees(signatures[i],signatures[j]) for i,j in ((0,1),(1,2),(0,2)))
    ok=terrain and all(stable(x) for x in fits)
    return dict(status="stable_local_geometry" if ok else "inconclusive",ground=signatures,
                fits=fits,absolute_default_known=False,input_authority=False)


def snapshot(root,path,cycle):
    """Read an exported run or backup. Never keep a handle on live runtime.json."""
    p=_local(root,path)
    if (p.suffix.lower()!=".json" or p.is_relative_to(root/"patrol_data"/"state")
            or p.stat().st_size>96*1024**2):
        raise ValueError("使用已匯出的單一循環或唯讀備份，不直接開啟現行帳本")
    raw=p.read_bytes()
    data=json.loads(raw)
    if not isinstance(data,dict):
        raise ValueError("快照格式應為循環物件或狀態物件")
    runs=list(data["runs"].values()) if "runs" in data else [data.get("run",data)]
    hits=[r for r in runs if "cmd_checkpoint" in r and (cycle is None or r.get("trigger_count")==cycle)]
    if len(hits)!=1:
        raise ValueError("請指定唯一的循環編號")
    import sleep_field
    run=hits[0]
    info=sleep_field.report(run)
    # Reading one archived run does not establish that a newer cycle succeeded.
    info.update(sha256=digest(raw),cycle=run.get("trigger_count"),input_authority=False,
                source=str(p.relative_to(root)),mode="offline_snapshot")
    return info


def summarize_views(rows):
    views=[row.get("observations") or {} for row in rows]
    camps=[v for v in views if v.get("camp")]
    return dict(frames=len(rows),distinct_hashes=len({r["sha256"] for r in rows}),
                adjacent_stable=sum(bool(r.get("stable") and r.get("ground_agrees")) for r in rows),
                vision_camp_frames=len(camps),scene_support=dict(Counter(v["scene"] for v in camps)),
                visible_helper_peak=max((len(v["helper_centres"]) for v in camps),default=None),
                visible_drops=sum(v["observed_drops"] for v in camps),
                targetable_sightings=sum(v["actionable_drops"] for v in camps),
                unassigned_sightings=sum(v["unassigned_bubbles"] for v in camps),
                blocked_or_clipped=sum(v["edge_feet"]+v["not_targetable"]+v["withheld_for_safety"] for v in camps),
                whole_island_proven=False,absolute_default_known=False,
                units="native pixels; helper centres in virtual coordinates")


def main():
    parser=argparse.ArgumentParser(description="橫向研究區域初始化診斷。離線讀圖，不發送裝置命令。")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--catalog",action="store_true",help="檢查島嶼清冊及各圖的幾何配準")
    group.add_argument("--frames",type=Path,nargs="+",help="按先後指定專案內原生畫面")
    group.add_argument("--snapshot",type=Path,help="從已匯出循環或備份核對進度、覆蓋與回收")
    parser.add_argument("--cycle",type=int,help="選取快照內指定的循環")
    parser.add_argument("--vision",action="store_true",help="附上實際收穫辨識器的離線結果")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    root=guard.ROOT.resolve()
    if (args.cycle is not None and not args.snapshot) or (args.vision and not args.frames):
        parser.error("--cycle 搭配 --snapshot，--vision 搭配 --frames")
    if args.snapshot:
        rows=[]
        summary=snapshot(root,args.snapshot,args.cycle)
    elif args.catalog:
        rows=list(inventory(root))
        summary=dict(assets=len(rows),per_island=dict(Counter(r["label"] for r in rows)),
                     correct_geometry=sum(bool(r.get("within_tolerance")) for r in rows))
    else:
        rows=list(analyze(root,args.frames,args.vision))
        summary=summarize_views(rows)
    print(json.dumps(dict(at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                          summary=summary,rows=rows,source_sha256=digest(Path(__file__).read_bytes()),
                          evidence="offline",input_authority=False),ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
