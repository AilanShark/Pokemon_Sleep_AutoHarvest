"""FullScreen event panel. A partial sprite can request a zoom, never a tap."""
import math
import cv2
import numpy as np
import patrol_guard as guard
import sleep_geometry as geo
from sleep_camera import (Camera, environment, target_environment, target_aligned,
                          target_pinch, TARGET_TRAVEL)
def landscape_zoom_veto(vision, native):
    from sleep_zoom import landscape_zoom_veto as veto
    return veto(vision, native)

PANEL = geo.HUD_NATIVE[0]
DROP = ("ingredient", "berry")
# Visible painted panel is inside the larger protected rectangle. Ignore its
# entire painted area even when looking for a clipped outline.
PAINT = (1310, 1667, 1874, 1813)


def nearby(t):
    x, y = geo.to_native(t.point)
    l, a, r, b = PANEL
    return t.kind in DROP and l-115 <= x <= r+115 and a-165 <= y <= b+90


def blocked_sprites(vision, view):
    """Search outward from each side. No panel pixel contributes a match.
    Demand colour, rim, interior texture and a centre near the veto. A
    second current frame must independently agree before opening a job.
    """
    image = getattr(view, "image", None)
    if image is None or image.shape[:2] != geo.WORK[::-1] or not view.camp:
        return []
    l,t,r,b = geo.work_box(PAINT)
    # Leave the button row below the horizontal strip out of the source image.
    strips = [(l-24,t-50,r+24,t,0),(l-24,b,r+24,b+22,1),
              (l-50,t,l,b,2),(r,t,r+50,b,3)]
    for x0,y0,x1,y1,side in strips:
        im = image[y0:y1,x0:x1]
        brown = cv2.inRange(cv2.cvtColor(im,cv2.COLOR_BGR2HSV),(1,115,38),(20,255,171))
        band = (brown[-16:],brown[:16],brown[:,-16:],brown[:,:16])[side]
        if cv2.countNonZero(band)<9:
            continue
        for kind,label,anchor,centre,bank,shade in vision.drop_templates:
            raw = cv2.LUT(im,vision.shade_lut) if shade else im
            if cv2.countNonZero(cv2.inRange(raw,tuple(map(int,anchor-30)),tuple(map(int,anchor+30))))<8:
                continue
            for sprite,mask,edge in bank:
                h,w = mask.shape
                if max(h,w)<19 or max(h,w)>48:
                    continue
                for frac in (1.,.80,.65,.52):
                    rows,cols = round(h*frac),round(w*frac)
                    roi = (np.s_[:rows,:],np.s_[h-rows:,:],np.s_[:,:cols],np.s_[:,w-cols:])[side]
                    tpl,inside,rim = sprite[roi],mask[roi].copy(),edge[roi]
                    th,tw = inside.shape
                    if th>raw.shape[0] or tw>raw.shape[1] or rim.sum()<8 or cv2.countNonZero(inside)<70:
                        continue
                    diff = cv2.matchTemplate(raw,tpl,cv2.TM_SQDIFF_NORMED,mask=inside)
                    low,_,(x,y),_=cv2.minMaxLoc(diff)
                    if not 0<=low<.040:
                        continue
                    ox,oy = x-(w-cols if side==3 else 0),y-(h-rows if side==1 else 0)
                    p=(round((x0+ox+w/2)*3840/geo.WORK[0]),round((y0+oy+h/2)*2400/geo.WORK[1]))
                    if not (PANEL[0]-14<=p[0]<=PANEL[2]+14 and PANEL[1]-14<=p[1]<=PANEL[3]+14):
                        continue
                    match=raw[y:y+th,x:x+tw]
                    if (np.abs(match[rim].astype(float)-tpl[rim]).max(1)<56).mean()<.60:
                        continue
                    a,c = (u[inside!=0].astype(float) for u in (match,tpl))
                    if np.abs(a-c).mean()>26:
                        continue
                    a-=a.mean(0);c-=c.mean(0)
                    if (a*c).sum()/max(1.,np.linalg.norm(a)*np.linalg.norm(c))<.72:
                        continue
                    return [dict(kind=kind,label=label,point=list(p),visible=frac)]
    return []


def same(a,b):
    return (a["label"]==b["label"] and a["kind"]==b["kind"]
            and math.dist(a["point"],b["point"])<=16)


def projected(job, m):
    # Only a search window. Never used to send a tap.
    base=job["base"]
    return [(x-c-base[axis])*m["scale"]/base["scale"]+c+m[axis]
            for x,c,axis in zip(job["point"],(1920,1200),("dx","dy"))]


def located(job,m,first,view):
    centre=projected(job,m)
    def hits(v):
        return [t for t in v.targets if (t.kind,t.label)==(job["kind"],job["label"])
                and math.dist(geo.to_native(t.point),centre)<58
                and not geo.in_hud_native(geo.to_native(t.point),margin=12)]
    a,b=hits(first),hits(view)
    if len(a)==len(b)==1 and math.dist(a[0].point,b[0].point)<=16:
        return a[0],b[0]
    return None


def save(e, **values):
    with e._update() as (_,cp,account,__):
        account["banner_recovery"].update(values,updated=guard.now())


def clear_geometry(e,cp):
    cp.update(still=0,unknown=0,last_start=None,position=[0,0],edges={},home_position=None)
    for rec in (cp.get("tracks",[])+cp.get("pending_drops",[])+list(cp.get("feet_owners",{}).values())
                +cp.get("bubble_reframe",{}).get("sites",[])):
        rec["unlocated"]=True
    e.recent_view=e.walking_target=None
    e.registrations.clear()
    if hasattr(e,"boundary_views"):
        e.boundary_views.clear()


def gesture(e,frame,plan):
    e.io.native_pinch(frame,*plan)
    e.own_transition_pending=True
    e.recent_view=e.observation_baseline=None
    e.io.wait(1.2)


def plan_for(e,f1,f2,travel,expand):
    masks=[]
    for f in (f1,f2):
        native=e.io.native_for(f)
        if native is None or native.shape[:2]!=(2400,3840):
            return None
        masks.append(landscape_zoom_veto(e.vision,native))
    p=target_pinch(cv2.bitwise_or(*masks),travel=travel)
    return p[::-1] if p and expand else p


def fixed_panel_pair(first,view,panels=None):
    # Expand only a calibrated map, not the HUD. Upper strips remain
    # uncalibrated and are deliberately not enabled by default.
    if panels is None:
        panels=geo.HUD_NATIVE[4:6]
    def candidates(v):
        for t in getattr(v,"blocked_sightings",()):
            if t.kind not in DROP or not t.label:
                continue
            x,y=geo.to_native(t.point)
            if any(l<=x<=r and top<=y<=bottom for l,top,r,bottom in panels):
                yield dict(kind=t.kind,label=t.label,point=[x,y],visible="paired_hud")
    pairs=[b for a in candidates(first) for b in candidates(view) if same(a,b)]
    return pairs[0] if len(pairs)==1 else None


def begin(e,run,cp,account,f1,first,frame,view):
    cam=getattr(e,"camera",None)
    if (not getattr(cam,"target",False) or getattr(cam,"reference",None) is None
            or run["completed_laps"]>=4 or account.get("banner_recovery")
            or account.get("active_bag_event_id") or account.get("cmd_ingredient_blocked")
            or cp.get("pending_sweep") or getattr(e.io,"manual_wait",False)
            or not (first.camp and view.camp) or e._scene_key(first)!=e._scene_key(view)
            or e._scene_key(view)!=cam.env["scene"]):
        return
    forced=cp.get("banner_mistap")
    if not forced and any(nearby(t) for t in view.targets):
        return  # the ordinary two-frame harvest path owns every clear drop
    if forced:
        pairs=[(x,y) for x in first.targets for y in view.targets if nearby(y) and
               y.label==forced["label"] and x.label==y.label and x.kind==y.kind==forced["kind"]
               and math.dist(x.point,y.point)<=16 and math.dist(geo.to_native(y.point),forced["point"])<48]
        if len(pairs)!=1:
            return
        candidate=dict(forced,point=list(geo.to_native(pairs[0][1].point)))
    else:
        found=blocked_sprites(e.vision,view)
        if found and any(same(found[0],x) for x in blocked_sprites(e.vision,first)):
            candidate=found[0]
        elif cam.env["scene"]=="taupe_hollow" and cp.get("edges",{}).get("down") is not None and (
                abs(cp["position"][1]-cp["edges"]["down"])<=16):
            candidate=fixed_panel_pair(first,view)
            if not candidate:
                return
        else:
            return
    if not e._collect_stationary(first,view):
        return
    native=e.io.native_for(frame)
    if native is None:
        return
    m=cam.measure(native)
    if not target_aligned(m):
        return
    # One attempt per world site per cycle, including blocked/uncertain taps.
    world=[round((x-c-m[k])/m["scale"]) for x,c,k in zip(candidate["point"],(1920,1200),("dx","dy"))]
    if any(j["label"]==candidate["label"] and math.dist(j["world"],world)<60
           for j in cp.get("banner_attempts",[])):
        return
    plan=plan_for(e,f1,frame,TARGET_TRAVEL,True)
    if not plan:
        return
    proof=e.io.evidence(frame,"banner-baseline")
    job=dict(candidate,scale_mode="harvest",base=m,env=cam.env,reference=cam.data["sha256"],cycle=e.cycle_id,
             world=world,laps=run["completed_laps"],stage=e._stage(run,cp)[0],before=proof,
             phase="LOCATE",restore_due=True,started=guard.now(),result="UNCONFIRMED",expand=plan,
             display=getattr(e.io.adapter,"android_display",None),serial=guard.SERIAL)
    with e._update() as (_,state,owner,__):
        if owner.get("banner_recovery"):
            return
        owner["banner_recovery"]=job
        state.setdefault("banner_attempts",[]).append(dict(world=world,label=job["label"]))
        clear_geometry(e,state)
    gesture(e,frame,plan)
    return f"活動框阻擋 {job['label']}，已保存原倍率與進度，雙指放大後重新辨識 {plan} {proof}"


def resume(e,run,cp,account,f1,first,frame,view):
    """The account journal outlives a new-cycle start. Never touch on unwind."""
    j=account["banner_recovery"]
    if (not first.camp or not view.camp or getattr(e.io,"manual_wait",False) or
            account.get("active_bag_event_id") or account.get("cmd_ingredient_blocked")):
        return "活動框回收暫停，等待營地與既有事件核實"
    env=target_environment(environment(e._scene_key(view),e.io.profile))
    if (env!=j["env"] or e._scene_key(first)!=e._scene_key(view) or guard.SERIAL!=j["serial"]):
        return e._bounded_wait(frame,"banner-env","活動框回收環境不符，保留還原待辦")
    cam=getattr(e,"camera",None)
    if getattr(cam,"env",None)!=env:
        cam=e.camera=Camera(env)
    if cam.data.get("sha256")!=j["reference"] or not e._collect_stationary(first,view):
        return e._bounded_wait(frame,"banner-stable","局部鏡頭等待校正及雙幀穩定")
    m=cam.measure(e.io.native_for(frame))
    # PAGE re-establishes the same calibrated reference independently.
    # Both observations can lie on opposite sides of its allowed tolerance.
    if target_aligned(m) and (j["phase"]=="PAGE" or abs(m["scale"]-j["base"]["scale"])<=.015):
        proof=e.io.evidence(frame,"banner-restored")
        # A normal page return can restore scale at a different vertical
        # position. Use its actual registration, never the old screen points.
        with e._update() as (_,state,owner,__):
            clear_geometry(e,state)
            done=owner.pop("banner_recovery")
            done.update(phase="RESTORED",after=proof,match=m,restore_due=False,ended=guard.now())
            state.setdefault("banner_history",[]).append(done)
            state.pop("banner_mistap",None)
            state.pop("zoom_required",None)
            state.pop("camera_attempts",None)
            state.update(camera_key=cam.path.name,wait_stage={},
                         target_camera={"tag":env["camera"],"match":m,"at":guard.now()})
        e.zoom_pending=False
        return f"活動框回收 {j['result']}，雙幀核實原巡場倍率及現位置 {m}，沿用合法方向"
    # After interruption, including a sale, only restore. Never repeat a tap
    # based on a saved address or a submitted but unresolved action.
    if j["phase"]=="PAGE":
        return e._confirm_camp_zoom(first,frame,view)
    ratio=m["scale"]/j["base"]["scale"] if m else 0
    if j["phase"]=="LOCATE" and j["cycle"]==e.cycle_id and not (e.zoom_pending or cp.get("zoom_required")):
        # Mark restoration owed before entering the existing guarded harvest.
        save(e,phase="RESTORE",enlarged=m)
        pair=located(j,m,first,view) if ratio>1.02 and abs(m["dx"])<=22 else None
        if pair and e._eligible(pair[1],run,cp,account,view):
            message=e._harvest(frame,pair[1],view,pair[0])
            _,current,_=e._state()
            last=current.get("last_target",{})
            track=next((t for t in current.get("tracks",[]) if t["id"]==last.get("track")),{})
            result="HUD_VERIFIED" if track.get("hud_verified") else "UNCONFIRMED"
            save(e,result=result,observation=track.get("state"),track=last.get("track"),
                 drop_after=track.get("after"))
            return f"活動框放大後雙幀重新定位，{message}，收取證據 {result}"
        return "活動框放大後未取得唯一安全目標，保留未確認結果，準備還原"
    if j["phase"]=="RESTORE" and ratio>1.02 and abs(m["dx"])<=22 and not cp.get("zoom_required"):
        # v26 calibration: about .00202 default-scale units per finger pixel.
        # Undershoot conservatively. Never issue a second blind adjustment.
        travel=min(TARGET_TRAVEL,max(1,int((m["scale"]-j["base"]["scale"])*.87/.00202)))
        plan=plan_for(e,f1,frame,travel,False)
        if plan:
            save(e,phase="CHECK",restore=plan,pre_restore=m)
            gesture(e,frame,plan)
            return f"活動框回收後依實測倍率縮回，待雙幀核實 {plan}"
    save(e,phase="PAGE")
    return e._request_center(frame,"活動框倍率或位置未能核實，回營重新校正")


def remember_exit(e,event):
    last=getattr(e,"banner_tap",None)
    if (last and last[0] is not None and event.result=="GAME_NOTICE" and "活動說明" in event.reason and
            e.io.input_serial==last[0]+1 and e.cycle_id):
        with e._update() as (_,state,__,___):
            state["banner_mistap"]=last[1]
        e.banner_tap=None
        e._record_screen("活動框誤開已關閉，停用同點直接重試，回營重新定位")
