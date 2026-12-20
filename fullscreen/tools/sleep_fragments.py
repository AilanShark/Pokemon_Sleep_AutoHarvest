"""Recognition only. A visible fragment can never supply action geometry."""
from __future__ import annotations

import cv2
import numpy as np

import sleep_geometry as geo
import sleep_pose as pose
import sleep_reference as reference


def _align(obs, valid, parts, j, rect, sid, raised=False):
    """Align visible foreground with measured, upright in-game poses.

    The bottom of the dress, or the height of a narrow floating body, sets
    only search scale. Never add occluded area to the output measurement.
    """
    left, top, width, height = rect
    dress = sid == '282'
    nominal = width / 4.86 if dress else height / 3.33
    pad = 3 if dress else 6
    best = None
    for scale in (.93, .98, 1.02, 1.07):
        unit = nominal*scale
        w, h = round(unit*(4.86 if dress else 2.88)), round(unit*(6.81 if dress else 3.33))
        x = max(0, round(left+(width-w)*.5)-pad)
        y = max(0, top+height-h-4)
        roi = np.s_[y:top+height+5, x:x+w+pad*2+1]
        vis, body = valid[roi].copy(), obs[roi].copy()
        if vis.shape[0] < h or vis.shape[1] < w:
            continue
        if not dress:
            # The tail may pass behind a banner, another object, or a leaf.
            # Compare only the connected head/torso/feet, with floor proof below.
            vis[:, :max(0,left-x)] = 0
            vis[:, left-x+width:] = 0
            body[parts[roi] != j] = 0
        counts = cv2.matchTemplate(body,np.ones((h,w),np.uint8),cv2.TM_CCORR)
        for template in pose.library()[0]:
            if template['species_id'] != sid or template['pose'] != 'front':
                continue
            base = cv2.resize(template['mask'],(w,h),interpolation=cv2.INTER_NEAREST)
            for model in (base,cv2.flip(base,1)):
                expected = cv2.matchTemplate(vis,model,cv2.TM_CCORR)
                same = cv2.matchTemplate(body,model,cv2.TM_CCORR)
                iou = same / np.maximum(1,expected+counts-same)
                _,score,_,(dx,dy) = cv2.minMaxLoc(iou)
                visible = float(expected[dy,dx]/model.sum())
                purity = float(same[dy,dx]/max(1,counts[dy,dx]))
                if not (.49 if dress else .66) <= visible <= (1.001 if raised else .96):
                    continue
                if (score<(.78 if dress else .57) or purity<(.86 if dress else .808)
                        or (best and score<=best[0])):
                    continue
                best=(score,visible,purity,template)
    return best


def _raised_tail(mask,score,purity,detail):
    """A tapered tip above the round head, trailing feet and a dense torso."""
    h,w=mask.shape
    if (score<.60 or purity<.82 or detail["warm_core"]<.91 or detail["pink_support"]<.92):
        return False
    def region(a,b):
        return mask[round(a*h):round(b*h)]
    tip=region(0,.16)
    head=region(.16,.50)
    if min(tip.shape)<4:
        return False
    area=cv2.countNonZero(mask)
    depth,mid,_=pose._depth(head)
    tip_moments=cv2.moments(tip,binaryImage=True)
    amount=tip_moments["m00"]
    if not (.022*area<=amount<=.17*area and depth>.111*h
            and abs(tip_moments["m10"]/amount-mid)>.26*w):
        return False
    if pose._depth(region(.43,.70))[0]<.078*h:
        return False
    # Two separate, visible lower limbs; no credit for a dark ground shadow.
    low=region(.775,1.)
    n,_,stats,centers=cv2.connectedComponentsWithStats(low)
    legs=[i for i in range(1,n) if stats[i,4]>.017*area]
    return len(legs)==2 and abs(centers[legs[0],0]-centers[legs[1],0])>.18*w


def _fragment(frame, im, sid, origin, support, matched):
    score, visible, purity, template = matched
    x,y = origin
    mask = pose.plane(pose.codes(im),sid)
    mask[support==0] = 0
    a,b,w,h = cv2.boundingRect(mask)
    if min(w,h)<22 or cv2.countNonZero(mask)<.17*w*h:
        return
    x,y = x+a,y+b
    image = im[b:b+h,a:a+w]
    mask = mask[b:b+h,a:a+w].copy()
    good, detail = pose._local(sid,image,mask)
    strength,face,other = pose._relative_support(sid,image,mask)
    depth,cx,cy = pose._depth(mask)
    if depth<6 or face is None:
        return
    ground = None
    if sid=='282':
        # Partial gown at the rank panel. Both light fabric and remaining
        # green arm pixels must agree, including when the head is hidden.
        blue,green,red = [v.astype(np.int16) for v in cv2.split(image)]
        mint = (green>blue+9)&(green>=red-3)&(mask!=0)
        arm = np.count_nonzero(mint[:max(1,round(.52*h))])/cv2.countNonZero(mask)
        if (arm<.012 or detail['dress']<.39 or strength<.71 or face<.79
                or not .58<w/h<2.24):
            return
        detail['visible_mint'] = round(arm,4)
    else:
        lifted=.66<=w/h<=.87 and _raised_tail(mask,score,purity,detail)
        if not (good and (.27<w/h<.68 or lifted) and strength>.93 and face>.86
                and detail['pink_support']>.86 and detail['warm_core']>.85
                and pose._depth(mask[:round(.45*h)])[0]>.075*h):
            return
        # An independent separated ground shadow is required in this branch.
        # Its centre is never counted as part of the foreground.
        mid = x+cx
        half = round(.43*h)
        ground = pose._floating_floor(frame,(mid-half,y,mid+half,y+h),(mid,y+cy))
        if not ground:
            return
    box=(x,y,x+w,y+h)
    name=reference.index()[sid+'|standard']['name_zh_tw']
    proof=dict(partial_hud=True,pose='partial',silhouette_iou=round(score,4),
               visible_fraction=round(visible,4),observed_precision=round(purity,4),
               calibration=template['source'],pose_source_sha256=template['sha256'],
               body_palette=strength,face_palette=face,shiny_palette=other,local=detail,
               shape_constraint='gown_below_rank' if sid=='282' else ('raised_tail_and_separate_ground' if lifted else 'floating_core_and_separate_ground'))
    return dict(species_id=sid,name_zh=name,form_id=None,variant=None,status='confirmed',
                score=round(score,4),reason='僅已核可見區域，姿態不完整，禁用於連點幾何',evidence=proof,
                candidates=[dict(species_id=sid,name_zh=name,score=round(score,4))],ground=ground,
                box=box,mask=mask,mask_box=box,point=(x+cx,y+cy),mask_status='visible_core_only')


def _separated(image, sid, region, ppu):
    """A high-consensus second look when an adjoining object joined a mask."""
    l,t,r,b=region
    patch=image[t:b,l:r]
    mask=pose.plane(pose.codes(patch),sid)
    if sid=='151':
        # Snorlax's pale claws can be connected to the thin pink tail.
        blue,green,red=[p.astype(np.int16) for p in cv2.split(patch)]
        mask[(red<=200)|(red<=green+10)|(red<=blue+4)]=0
        kind='detached_pink'
    else:
        # Do not use yellow notification badges as part of a helper outline.
        for rect in geo.HUD_NATIVE[2:]:
            x,y,u,v=geo.work_box(rect)
            cv2.rectangle(mask,(x-l,y-t),(u-l,v-t),0,-1)
        kind='shell_above_controls'
    body=pose._component(mask,bridge=3 if sid=='151' else 7)
    if body is None:
        return
    x,y,w,h=cv2.boundingRect(body)
    scale=h/(3.33 if sid=='151' else 3.90)
    if (w<46 or h<62 or not 21<=scale<=43
            or (ppu and not .79*ppu<=scale<=1.2*ppu)
            or (sid=='151' and not .68<=w/h<=1.02)
            or (sid=='213' and not .93<=w/h<=1.47)):
        return
    start=(l+x,t+y)
    hit=pose._choose(patch[y:y+h,x:x+w],body[y:y+h,x:x+w].copy(),sid,start,ppu)
    if not hit:
        return
    e=hit['evidence']
    if (e['pose']!='front' or e.get("partial_hud") or e['margin']<.15
            or e['silhouette_iou']<.76 or e['body_palette']<.83 or (e['face_palette'] or 0)<.8):
        return
    if sid=='151':
        if e['local']['pink_support']<.77:
            return
        hit["ground"]=pose._floating_floor(image,hit["box"],hit["point"])
    e.update(partial_hud=True,shape_constraint=kind)
    hit.update(form_id=None,variant=None,mask_status="visible_core_only",
               reason="排除鄰接物後可見輪廓相符，僅記錄名稱")
    return hit



def _forehead(mask, head, depth):
    """Compare a visible head with the head in calibrated field silhouettes."""
    width = round(2.8*depth)
    a,b = head
    left,top = a-round(1.38*depth), b-round(1.18*depth)
    piece = np.zeros((round(2.10*depth),width),np.uint8)
    x,y = max(0,left),max(0,top)
    cut = mask[y:top+piece.shape[0],x:left+width]
    if not cut.size:
        return None
    piece[y-top:y-top+cut.shape[0],x-left:x-left+cut.shape[1]] = cut
    observed = cv2.resize(piece,(26,21),interpolation=cv2.INTER_AREA)>112
    best = None
    for ref in pose.library()[0]:
        if ref["species_id"]!="151" or ref["pose"]!="front":
            continue
        face = ref["mask"][:21]
        x,_,u,_ = cv2.boundingRect(face)
        if not u:
            continue
        face = cv2.resize(face[:,x:x+u],(26,21),interpolation=cv2.INTER_NEAREST)>0
        for f in (face,face[:,::-1]):
            iou = np.count_nonzero(observed&f)/max(1,np.count_nonzero(observed|f))
            if best is None or iou>best[0]:
                best = iou,ref
    return best


def _facial_pair(patch,mask,depth,cx,cy):
    b,g,r = [ch.astype(np.int16) for ch in cv2.split(patch)]
    near = cv2.dilate(mask,np.ones((5,5),np.uint8))!=0
    ink = ((g<163)&(b>g+7)&(r>g+7)&(np.abs(b-r)<48)&near).astype(np.uint8)
    _,_,stats,centres = cv2.connectedComponentsWithStats(ink)
    marks = sorted((x,y) for (_,_,dx,dy,n),(x,y) in zip(stats[1:],centres[1:])
                   if .13*depth<dx<.78*depth and .09*depth<dy<.51*depth
                   and .013*depth*depth<n<.12*depth*depth
                   and (x-cx)**2+(y-cy)**2 < (1.47*depth)**2)
    if len(marks)!=2:
        return False
    (x,y),(u,v) = marks
    return (1.12*depth < u-x < 1.9*depth and abs(y-v)<.73*depth
            and abs((x+u)*.5-cx)<.49*depth)


def _narrow_hover(image, box, ppu):
    """Eyes, split feet and a detached shadow for a turned floating body.

    This second look depends on the narrow foreground already proposed
    by detect. It never joins the shadow to the actor or supplies row geometry.
    """
    l,t,r,b = box
    left,top = max(0,l-10),max(0,t-10)
    patch = image[top:b+12,left:r+12]
    mask = pose._component(pose.plane(pose.codes(patch),"151"),(l-left,t-top,r-l,b-t),7)
    if mask is None:
        return
    u,v,w,h = cv2.boundingRect(mask)
    x,y = left+u,top+v
    if (not 81<=h<=174 or not .36<w/h<.75 or x<2 or x+w>=image.shape[1]-2
            or ppu and not .77*3.33<=h/ppu<=1.26*3.33):
        return
    body = mask[v:v+h,u:u+w].copy()
    cut = image[y:y+h,x:x+w]
    box = (x,y,x+w,y+h)
    for rect in geo.HUD_NATIVE[2:]:
        a,c,j,k = geo.work_box(rect)
        if min(x+w,j)>max(x,a) and min(y+h,k)>max(y,c):
            return
    ok,local = pose._local("151",cut,body)
    depth,cx,cy = pose._depth(body[:round(h*.51)])
    torso,tx,_ = pose._depth(body[round(.46*h):round(.82*h)])
    if (not ok or min(local["pink_support"],local["warm_core"])<.86
            or not .11*h<depth<.19*h or torso<.084*h or abs(tx-cx)>.19*h
            or not _facial_pair(cut,body,depth,cx,cy)):
        return
    # Slanted feet need not end on the same row. Each extends from the
    # trunk into the lower quarter and has its own visible terminal lobe.
    feet = body[round(.75*h):]
    _,_,rects,centres = cv2.connectedComponentsWithStats(feet)
    ends = [p for p,(_,v,dx,dy,n) in zip(centres[1:],rects[1:])
            if v<3 and .065*h<dx<.34*h and dy>.047*h and .006*h*h<n<.036*h*h]
    if len(ends)!=2 or not .13*h<abs(ends[0][0]-ends[1][0])<.39*h:
        return
    ground = pose._floating_floor(image,box,(x+cx,y+cy))
    if (not ground or ground[1]<=y+h or abs(ground[0]-x-cx)>.28*w):
        return
    strength,face,other = pose._relative_support("151",cut,body)
    if strength<.89 or not face or face<.87:
        return
    shape = _forehead(body,(cx,cy),depth)
    if not shape or shape[0]<.71:
        return
    score,tpl = shape
    name = reference.index()["151|standard"]["name_zh_tw"]
    local = {k:float(v) for k,v in local.items()}
    local.update(eyes=2,feet=2,head_iou=round(score,4))
    info = dict(shape_constraint="hovering_face_feet_ground",pose="turning",
                calibration=tpl["source"],pose_source_sha256=tpl["sha256"],
                body_palette=strength,face_palette=face,shiny_palette=other,local=local)
    score = round(.68*score+.32*strength,4)
    return dict(species_id="151",name_zh=name,form_id=None,variant=None,status="confirmed",
                score=score,reason="浮空轉身，核對雙眼、頭部、軀幹、雙足與分離地影，僅辨識物種",
                candidates=[dict(species_id="151",name_zh=name,score=score)],evidence=info,
                mask=body,box=box,mask_box=box,point=(x+cx,y+cy),ground=ground,
                mask_status="visible_core_only")


def detect(image,hits,ppu=None):
    if image.shape[:2] != geo.WORK[::-1]:
        return []
    found=[]
    turned=[]
    step=3
    rank=geo.work_box(geo.HUD_NATIVE[3])
    bits=pose.codes(image[::step,::step])
    valid=np.ones(bits.shape,np.uint8)
    for rect in geo.HUD_NATIVE[2:]:
        l,t,r,b=geo.work_box(rect)
        cv2.rectangle(valid,(l//step,t//step),(r//step,b//step),0,-1)
    for sid in ('282','151','213'):
        gown=sid=='282'
        obs=pose.plane(bits,sid)&valid
        linked=cv2.morphologyEx(obs,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        _,parts,stats,_=cv2.connectedComponentsWithStats(linked)
        for j,(l,t,w,h,n) in enumerate(stats.tolist()):
            if not j or n<160:
                continue
            tasks=geo.work_box(geo.HUD_NATIVE[4])
            if sid=='213' or (sid=='151' and .88<=w/h<1.68):
                if sid=='213':
                    if not (26<=w<=70 and 23<=h<=53 and n>295
                            and abs((t+h)*step-tasks[1])<=9
                            and l*step<tasks[2] and (l+w)*step>tasks[0]):
                        continue
                elif not (21<=w<=63 and 23<=h<=50 and .16<n/w/h<.59):
                    continue
                box=l*step,t*step,(l+w)*step,(t+h)*step
                if any(pose._seen_overlap(box,p['box'])>.38 for p in hits+found):
                    continue
                region=(max(0,box[0]-4),max(0,box[1]-4),box[2]+4,box[3]+4)
                hit=_separated(image,sid,region,ppu)
                if hit:
                    found.append(hit)
                continue
            if (sid=='151' and 26<=h<=59 and .35<w/h<.76 and .26<n/w/h<.70):
                turned.append((l*step,t*step,(l+w)*step,(t+h)*step))
            if gown:
                if not (t==rank[3]//step+1 and rank[0] < (l+w*.62)*step
                        and (l+w*.38)*step<rank[2] and 34<=w<=76
                        and .4*w<=h<=1.42*w and n>450):
                    continue
            elif not (9<=w<=29 and 27<=h<=48 and t>0 and (.28<w/h<=.66 or (.66<w/h<.88 and .27<n/w/h<.5)) and .27<n/w/h<.89):
                continue
            estimated_unit = (w/4.86 if gown else h/3.33)*step
            if ppu and not .80*ppu<=estimated_unit<=1.24*ppu:
                continue
            x,y,u,v=l*step,t*step,(l+w)*step,(t+h)*step
            box=(x,y,u,v)
            if any(pose._seen_overlap(box,p['box'])>.38 for p in hits+found):
                continue
            match=_align(obs,valid,parts,j,(l,t,w,h),sid,raised=(not gown and w/h>.66))
            if not match:
                continue
            im=image[y:v,x:u]
            body=((parts[t:t+h,l:l+w]==j)&(valid[t:t+h,l:l+w]>0)).astype('uint8')
            support=cv2.resize(body,im.shape[1::-1],interpolation=cv2.INTER_NEAREST)
            q=_fragment(image,im,sid,(x,y),support,match)
            if q:
                found.append(q)
    for box in turned:
        if any(pose._seen_overlap(box,p["box"])>.25 for p in hits+found):
            continue
        q=_narrow_hover(image,box,ppu)
        if q and all(pose._seen_overlap(q["box"],p["box"])<=.25 for p in hits+found):
            found.append(q)
    return found
