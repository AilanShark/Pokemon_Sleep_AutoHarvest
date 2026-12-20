"""Read-only scene observations. Identity is never a touch authorization.

v34 owns all actions, tracks, deduplication and reservations. This module
describes current work pixels, including actors without bubbles. The sole
control-facing result is a suggestion to the already bound row planner.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

import sleep_gallery as gallery
import sleep_geometry as geo
import sleep_pose as poses
import sleep_reference as reference

AXES = tuple(a/b for a,b in zip(geo.NATIVE_SCREEN,geo.WORK))
BODY = ("help","candy")


def _ref(p):
    return [round(v*AXES[j%2]) for j,v in enumerate(p)]


def _raw(p,size):
    return [round(v*size[j%2]/geo.NATIVE_SCREEN[j%2],2) for j,v in enumerate(p)]


def _overlap(a,b):
    l,t,r,h=a
    x,y,u,v=b
    return (max(0,min(r,u)-max(l,x))*max(0,min(h,v)-max(t,y))/
            max(1,min((r-l)*(h-t),(u-x)*(v-y))))


def _join(fast,extra):
    """Use actual visible intersection, never suppress two actors by name."""
    out=[]
    for q in [*fast,*extra]:
        x,y,u,v=q['box']
        for p in out:
            if _overlap(q['box'],p['box'])<.52:
                continue
            l,t,r,b=p['box']
            a,c,z,h=max(x,l),max(y,t),min(u,r),min(v,b)
            first=p["mask"][c-t:h-t,a-l:z-l]
            second=q["mask"][c-y:h-y,a-x:z-x]
            support=cv2.countNonZero(cv2.bitwise_and(first,second))
            if support<.19*min(cv2.countNonZero(p["mask"]),cv2.countNonZero(q["mask"])):
                continue
            if q['species_id']!=p['species_id']:
                p['candidates']=(p['candidates']+q['candidates'])[:5]
                p.update(status="unknown",reason="重疊輪廓的外觀證據衝突",species_id=None,form_id=None,name_zh=None,variant=None)
            elif q.get('form_id') and p.get('form_id') and q['form_id']!=p['form_id']:
                p.update(form_id=None,variant=None,reason="物種相符，型態證據衝突")
            break
        else:
            out.append(q)
    return out


def find(image,ppu=None,*,full=True,roi=None,display_extras=True):
    """Detect on actual BGR pixels. ppu always belongs to *this* image."""
    if (not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3
            or image.dtype!=np.uint8 or min(image.shape[:2])<24):
        return []
    if ppu is not None and (not math.isfinite(ppu) or ppu<=0):
        ppu=None
    windows = [] if (full and roi is None and display_extras and
                     image.shape[:2] == geo.WORK[::-1]) else None
    if full and not roi:
        from sleep_texture import separate
        isolated=separate(image,ppu)
        if isolated:
            # A uniform rim can isolate one body while grass still joins
            # another. Never let the supplementary observation grant control.
            if windows is not None:
                from sleep_terrain_tint import recover
                isolated.extend(recover(image,isolated,ppu))
            return isolated
    fast=poses.detect(image,ppu,roi=roi)
    if full and roi is None:
        # The same body can be split into two isolated fragments by a
        # control. Suppress only matching fragments with shared body pixels.
        visible=poses.interrupted_by_hud(image,fast,ppu)
        fast=[*visible,*fast]
    if roi:
        x,y,r,b=roi
        left,top=max(0,x),max(0,y)
        patch=image[top:b,left:r]
        if min(patch.shape[:2])<24:
            return fast
    else:
        left=top=0
        patch=image
    slow=gallery.detect(patch,expected_ppu=ppu,live_only=not full)
    if full:
        from sleep_patterns import detect
        slow=[*detect(patch,ppu,fast if roi is None else (),unresolved=windows),*slow]
    if left or top:
        for d in slow:
            l,t,r,b=d['box']
            d['box']=d['mask_box']=(l+left,t+top,r+left,b+top)
            d['point']=(d['point'][0]+left,d['point'][1]+top)
    chosen = _join(fast,slow)
    if full and roi is None:
        from sleep_fragments import detect as fragments
        chosen.extend(fragments(image,chosen,ppu))
        chosen=gallery._recover_single_light(image,chosen,ppu)
        chosen.extend(gallery.warm_field(image,chosen,ppu))
        chosen=gallery._single_shell(image,chosen)
        # Only the combined result of every preceding detector is sufficient
        # to exclude an already resolved body behind the lower controls.
        from sleep_partial import full_view
        chosen=full_view(image,chosen,ppu)
        if display_extras:
            from sleep_neighbors import separate as plate_pairs
            chosen=plate_pairs(image,chosen,ppu)
            from sleep_sceptile import supplemental as seeds
            chosen.extend(seeds(image,chosen,ppu))
            if windows:
                from sleep_terrain_tint import recover
                chosen.extend(recover(image,chosen,ppu,windows))
    return chosen


def _contains(hit,p):
    x,y=p
    l,t,r,b=hit["box"]
    if not (l<=x<r and t<=y<b):
        return False
    return bool(np.any(hit['mask'][max(0,y-t-3):y-t+4,max(0,x-l-3):x-l+4]))


def _work(virtual):
    return tuple(round(x*w/v) for x,w,v in zip(virtual,geo.WORK,geo.VIRTUAL))


def _camera_shape(sid,form,pose,z,viewport):
    if not sid or not z:
        return None,None
    forms=[d for d in reference.index().values() if d['species_id']==sid and (not form or d['form_id']==form)]
    if not form and len(forms)>1:
        # Agreement must hold across ALL plausible forms. The envelope is
        # descriptive and never resolves a sex, costume or regional variant.
        def envelope(size):
            options=[reference.prediction(key,pose,z,size)
                     for key,row in reference.index().items() if row["species_id"]==sid]
            if any(not p or p["source"] in ("COUNTERPART_L4P","UNAVAILABLE") for p in options):
                return None
            ranges={}
            for field in ("width","height"):
                values=[p.get("pose",p)[field] for p in options]
                if min(values)<max(values)*.8:
                    return None
                ranges[field]=[min(values),max(values)]
            return dict(source="form_envelope",ranges=ranges,contour=None,
                        width=sum(ranges["width"])/2,height=sum(ranges["height"])/2)
        return envelope(geo.NATIVE_SCREEN),envelope(viewport)
    if len(forms)!=1:
        return None,None
    key=next(k for k,d in reference.index().items() if d is forms[0])
    return (reference.prediction(key,pose,z,geo.NATIVE_SCREEN),
            reference.prediction(key,pose,z,viewport))


def _measurement(hit,z,viewport):
    sid=hit.get('species_id')
    form=hit.get('form_id')
    box=_ref(hit['box'])
    l,t,r,b=box
    core=_ref(hit['point'])
    pose=hit['evidence'].get('pose') or 'unknown'
    if 'calibration' not in hit['evidence'] and pose!='standing':
        ratio=(r-l)/max(1,b-t)
        if sid=='214' and .98<ratio<1.40 and hit['evidence'].get("silhouette_iou",0)>.68:
            pose="front"
        elif sid=='214' and .48<ratio<.79:
            pose="side"
        elif sid in ('254','697'):
            pose='side' if hit['evidence'].get('pose_source_sha256') else 'unknown'
        elif sid=='389':
            pose='front_low' if hit['evidence'].get('pose_source_sha256') else 'unknown'
        else:
            pose='unknown'
    size_pose='front' if pose=='front_floating' else pose
    pred,raw_pred=_camera_shape(sid,form,size_pose,z,viewport)
    contour=cv2.countNonZero(hit['mask'])
    area=round(contour*AXES[0]*AXES[1],2)
    clipped=(min(l,t)<4 or r>=geo.NATIVE_SCREEN[0]-4 or b>=geo.NATIVE_SCREEN[1]-4)
    partial=bool(hit['evidence'].get('split_banner') or hit['evidence'].get('partial_hud') or
                 hit['mask_status']=='visible_core_only')
    scale=None
    if pred:
        expected=pred.get('pose',pred)
        scale=[round((r-l)/expected['width'],3),round((b-t)/expected['height'],3)]
    mask_iou=hit['evidence'].get('silhouette_iou',0)
    complete=bool(sid and scale and .77<=scale[0]<=1.25 and .81<=scale[1]<=1.21
                  and not clipped and not partial and mask_iou>=.55
                  and pred['source'] not in ('COUNTERPART_L4P','UNAVAILABLE'))
    if hit["evidence"].get("display_only"):
        complete=False
    if complete and pred.get("ranges"):
        width,height=pred['ranges']['width'],pred['ranges']['height']
        complete=(.77*max(width)<=r-l<=1.25*min(width)
                  and .81*max(height)<=b-t<=1.21*min(height))
    # A screen control cannot be counted as part of the body, even if its
    # colour coincides with the white skirt of a partially hidden helper.
    hud_overlap=any(_overlap(box,q)>.045 for q in (*geo.HUD_NATIVE[2:],))
    if hud_overlap and (mask_iou<.78 or not scale or not all(.86<=v<=1.12 for v in scale)):
        partial=True
        complete=False
    name=hit.get('name_zh')
    if sid and form:
        entry=next((d for d in reference.index().values() if d['species_id']==sid and d['form_id']==form),None)
        if entry:
            name=entry["name_zh_tw"]
        else:
            form=None
    return dict(role="helper",species_id=sid,form_id=form,name_zh_tw=name,variant=hit.get('variant'),
        status=hit['status'],score=hit['score'],reason=hit['reason'],candidates=hit['candidates'],
        evidence=hit['evidence'],box_work=list(map(int,hit['box'])),contour_work=contour,
        bbox_reference=box,bbox_native=_raw(box,viewport),width=r-l,height=b-t,center_x=(l+r)/2,
        model_bottom_y=b,core_reference=core,contour_reference_est=area,mask_status=hit['mask_status'],
        contour_native_est=round(area*viewport[0]*viewport[1]/math.prod(geo.NATIVE_SCREEN),2),
        bbox_area=(r-l)*(b-t),zoom=z,predicted_reference=pred,predicted_native=raw_pred,
        size_ratio=scale,geometry_verified=complete,pose=pose,occluded=partial,clipped=clipped,
        floating=bool(sid=="151"),ground_reference=_ref(hit['ground']) if hit.get('ground')else None,
        bubble=None,bubble_owner=None,safe_body_virtual=None)


def _unknown(point,z,reason,candidates,box=None):
    return dict(role="helper",species_id=None,form_id=None,name_zh_tw=None,variant=None,
                status="unknown",score=None,reason=reason,candidates=candidates[:5],evidence={},
                bbox_reference=None,box_work=None,bbox_native=None,contour_work=None,
                width=None,height=None,center_x=None,model_bottom_y=None,contour_reference_est=None,
                contour_native_est=None,bbox_area=None,zoom=z,predicted_reference=None,predicted_native=None,
                pose="unknown",geometry_verified=False,occluded=None,clipped=None,core_reference=None,
                association_virtual=list(point),v34_box_virtual=list(box) if box else None,
                bubble=None,bubble_owner=None,safe_body_virtual=None)


def _candidates(image,point,box):
    """Fallback for names only. Shape and palette support from the current ROI."""
    rows=gallery._library()[0]
    x,y=_work(point)
    h,w=image.shape[:2]
    if not (0<=x<w and 0<=y<h):
        return []
    l,t,r,b=(*_work(box[:2]),*_work(box[2:])) if box else (x-28,y-28,x+28,y+28)
    img=image[max(t,y-36,0):min(b,y+37),max(l,x-36,0):min(r,x+37)]
    if not img.size:
        return []
    pixels=img[::4,::4].reshape(-1,3).astype(np.float32)
    color=np.median(pixels,axis=0)
    probes=gallery._library()[3].reshape(len(rows),-1,3)
    distance=np.sqrt(((probes-color)**2).sum(axis=2).min(axis=1))
    ranked=[]
    for i in np.argsort(distance)[:15]:
        if distance[i]>34:
            break
        row=rows[i]
        dist=cv2.batchDistance(pixels,row['colors'],cv2.CV_32F,normType=cv2.NORM_L2,K=1)[0]
        coverage=round(float((dist<37).mean()),3)
        if coverage>.12:
            ranked.append(dict(species_id=row["species_id"],form_id=row["form_id"],name_zh=row["name_zh"],
                               palette_distance=round(float(distance[i]),2),local_support=coverage))
    return sorted(ranked,key=lambda x:-x['local_support'])[:4]


def describe(view,z,viewport,*,full=True,hits=None):
    """Describe each visible actor once. Do not mutate any existing targets."""
    im=view.image
    if not view.camp or not view.hud_verified or im is None or im.shape[:2]!=geo.WORK[::-1]:
        return []
    if hits is None:
        hits=find(im,z*geo.WORK[1]/36 if z else None,full=full)
    result=[_measurement(hit,z,viewport) for hit in hits]
    bound=[]
    for t in view.targets:
        if t.kind not in BODY:
            continue
        candidates=[i for i,m in enumerate(hits) if _contains(m,_work(t.point))]
        saved=getattr(t,"owner_box",None)
        if len(candidates)==1 and result[candidates[0]].get("safe_body_virtual") is None:
            a=result[candidates[0]]
        else:
            reason="同點附近有多個身體" if candidates else "缺獨立身體外觀或姿態佐證"
            possibles=([q for i in candidates for q in result[i]['candidates']] or _candidates(im,t.point,saved))
            a=_unknown(t.point,z,reason,possibles,saved)
            result.append(a)
        # The v34 preflight owns this point, not the appearance model.
        a.update(bubble_owner=t.kind,bubble=list(t.bubble) if t.bubble else None,
                 safe_body_virtual=list(t.point),v34_box_virtual=list(saved) if saved else None)
        bound.append(t.point)
    for label,p in view.helpers:
        if any(math.dist(p,q)<28 for q in bound) or any(_contains(m,_work(p)) for m in hits):
            continue
        if any(m['box'][0]<=_work(p)[0]<m['box'][2] and m['box'][1]<=_work(p)[1]<m['box'][3] for m in hits):
            continue
        result.append(_unknown(p,z,"保留原定位，外觀未確認",_candidates(im,p,None)))
        bound.append(p)
    return result


def name(actor,default="物種未確認"):
    if not actor or not actor.get("species_id"):
        return default
    text=actor["name_zh_tw"]
    if actor.get("form_id"):
        spec=next((d for d in reference.index().values() if d["species_id"]==actor["species_id"] and
                   d['form_id']==actor['form_id']),None)
        if spec and spec['form_name'] not in ("","一般",text):
            text+="（"+spec["form_name"]+"）"
        if spec and spec['gender']=='female' and "雌" not in text:
            text+="（雌性）"
    if actor.get('variant')=="shiny":
        text+='（異色）'
    return text
