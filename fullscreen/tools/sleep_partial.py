"""Display-only visible contours at the lower controls and upper screen edge."""
import cv2
import numpy as np
import sleep_geometry as geo
import sleep_pose as pose
import sleep_reference as reference

def _valid(image, top):
    """Recognise the three circular controls only with their white and orange pixels.
    This can only suppress foreground for display, not change any input mask.
    """
    h,w=image.shape[:2]
    mask=np.ones((h-top,w),np.uint8)
    for rect in geo.HUD_NATIVE[5:]:
        l,t,r,b=geo.work_box(rect)
        cv2.rectangle(mask,(l,t-top),(r,b-top),0,-1)
    sx,sy=w/geo.NATIVE_SCREEN[0],h/geo.NATIVE_SCREEN[1]
    cy=round(1960*sy)
    radius=round(76*sy)
    for center in (1390,1590,1790):
        cx=round(center*sx)
        cut=image[cy-radius:cy+radius,cx-radius:cx+radius]
        if min(cut.shape[:2])<radius:
            return
        white=cv2.inRange(cut,(232,232,232),(255,255,255))
        orange=cv2.inRange(cut,(0,71,160),(157,224,255))
        if cv2.countNonZero(white)<.22*white.size or cv2.countNonZero(orange)<.016*white.size:
            return
        cv2.circle(mask,(cx,cy-top),round(84*sy),0,-1)
        dx=round((78 if center==1590 else 44)*sx)
        cv2.rectangle(mask,(cx-dx,round(2010*sy)-top),(cx+dx,round(2058*sy)-top),0,-1)
    cv2.circle(mask,(round(1329*sx),round(1893*sy)-top),round(48*sy),0,-1)
    return mask

def _parts(frame):
    b,g,r=[ch.astype(np.int16) for ch in cv2.split(frame)]
    yellow=(r-b>100)&(r>167)&(g>122)&(r-g<84)&(g-b>55)
    red=(r>=147)&(r-g>94)&(g<117)&(b<122)
    ivory=(r>154)&(g>133)&(b>109)&(r-b>26)&(g-b>=10)
    mint=(b>95)&(b<191)&(g>132)&(r>102)&(g-r>=-2)&(g-r<45)&(g-b>11)&(g-b<68)&(r>b-12)&(r-b<62)
    cloth=(b>=149)&(g>125)&(r>=144)&(b-r>=-3)&(b-r<47)&(b-g>6)&(b-g<59)&(r-g>=0)&(r-g<39)
    return {'213':(red,yellow,ivory),'282':(mint,cloth,None)}

def _proposals(bits,sid,valid,region,known,ppu,*,near_badge=False):
    left,top=region
    key,accent,pale=bits
    keep=valid!=0
    obj=key | accent
    if pale is not None:
        obj|=pale
    obj=(obj&keep).astype(np.uint8)
    anchors=cv2.morphologyEx((key&keep).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,means=cv2.connectedComponentsWithStats(anchors)
    for i in np.argsort(-stats[:,4])[:12]:
        if not i:
            continue
        l,t,w,h,area=stats[i].tolist()
        if area<25 or w<5 or h<3 or w>31 or h>37:
            continue
        cx,cy=means[i]
        if any(a['box'][0]-10<left+4*cx<a['box'][2]+10 and a['box'][1]-10<top+4*cy<a['box'][3]+10 for a in known):
            continue
        unit=ppu/4 if ppu else geo.WORK[1]/144
        if sid=='213':
            u,v=4.55,3.90
            anchor=.65
        else:
            u,v=4.86,6.81
            anchor=.125
        x,y=round(cx),round(cy)
        if np.count_nonzero(accent[max(y-19,0):y+39,max(x-21,0):x+21]&keep[max(y-19,0):y+39,max(x-21,0):x+21])<27:
            continue
        best=None
        for gain in ((.92,1.,1.08) if ppu else (.72,.82,.91,1.,1.09,1.18)):
            width,height=round(u*unit*gain),round(v*unit*gain)
            ax,ay=round(x-width/2),round(y-anchor*height)
            if top+(ay+height)*4<geo.work_box(geo.HUD_NATIVE[4])[1]-5:continue
            x0,y0=max(0,ax-8),max(0,ay-6)
            pad=max(0,ay+height+7-obj.shape[0])
            part=np.s_[y0:ay+height+7,x0:ax+width+9]
            visible=np.pad(valid[part],((0,pad),(0,0)))
            body=np.pad(obj[part],((0,pad),(0,0)))
            if body.shape[1]<width or body.shape[0]<height:continue
            counts=cv2.matchTemplate(body,np.ones((height,width),np.uint8),cv2.TM_CCORR)
            for ref in pose.library()[0]:
                if ref["species_id"]!=sid or (ref["pose"]!="front" and sid!='213'):continue
                model=cv2.resize(ref["mask"],(width,height),interpolation=cv2.INTER_NEAREST)
                # Upright and reflected calibrated silhouettes.
                for template in (model,cv2.flip(model,1)):
                    possible=cv2.matchTemplate(visible,template,cv2.TM_CCORR)
                    same=cv2.matchTemplate(body,template,cv2.TM_CCORR)
                    purity=same/np.maximum(1,counts)
                    ratio=possible/max(1,template.sum())
                    score=same/np.maximum(1.,counts+possible-same)
                    if near_badge:
                        score[(ratio<=.90)|(ratio>1.001)|(purity<.90)]=0
                    else:
                        score[(ratio<.30)|(ratio>.96)|(purity<.55)]=0
                    _,peak,_,(dx,dy)=cv2.minMaxLoc(score)
                    if peak<.42 or (best and best[0]>=peak):continue
                    best=(peak,x0+dx,y0+dy,template,ref,float(ratio[dy,dx]),float(purity[dy,dx]))
        if best:yield best

def _shell_parts(yellow,foreground,approx,good,score,purity,body,face):
    """Verify exposed shell anatomy when an alert splits a narrow neck.

    The three physical regions must be separate. Reject an isolated yellow
    alert, an adjacent flower or a complete body away from the control.
    """
    if score<.83 or purity<.90 or body<.88 or face is None or face<.84:
        return
    h,w=approx.shape
    covered=cv2.countNonZero(cv2.bitwise_and(approx,1-good))
    if covered<.002*w*h:
        return
    components=(yellow & (foreground!=0)).astype(np.uint8)
    _,_,stats,centres=cv2.connectedComponentsWithStats(components)
    arms=[]
    neck=[]
    for (left,top,width,height,area),(x,y) in zip(stats[1:],centres[1:]):
        if .29*w<x<.71*w and y<.52*h and height>=.11*h and width>=.05*w and area>=.005*w*h:
            neck.append(int(area))
        if y>.6*h and abs(x-.50*w)>.21*w and area>=.018*w*h and min(width,height)>.10*h:
            arms.append((float(x/w),float(y/h)))
    if (len(neck)!=1 or len(arms)!=2 or abs(arms[0][0]-arms[1][0])<.55
            or abs(arms[0][1]-arms[1][1])>.19):
        return
    return dict(neck_pixels=neck[0],paired_limbs=arms,covered_model_pixels=int(covered))


def _accept(image,sid,best,region,valid):
    left,top=region
    score,x,y,template,tpl,fraction,purity=best
    h,w=template.shape
    x=left+4*x; y=top+4*y
    v,u=min(y+4*h,top+valid.shape[0]),min(x+4*w,left+valid.shape[1])
    patch=image[y:v,x:u]
    good=valid[y-top:v-top,x-left:u-left]
    approx=cv2.resize(template,(4*w,4*h),interpolation=cv2.INTER_NEAREST)[:v-y,:u-x]
    a,b,c=_parts(patch)[sid]
    chroma=a|b if c is None else a|b|c
    foreground=(chroma & (good!=0)&(cv2.dilate(approx,np.ones((9,9),np.uint8))!=0)).astype(np.uint8)
    area=cv2.countNonZero(foreground)
    if area<340:return
    yy=np.arange(v-y)[:,None]/(4*h)
    xx=np.arange(u-x)[None,:]/(4*w)
    def rate(part):
        return round(float(np.count_nonzero(part&(foreground>0))/area),4)
    body,face,other=pose._relative_support(sid,patch,foreground)
    if sid=='213':
        features=dict(shell=rate(a&(yy>.42)),yellow=rate(b),ivory=rate(c),neck=rate(b&(yy<.57)),legs=rate(b&(yy>.55)&(abs(xx-.5)>.19)))
    else:
        features=dict(head=rate(a&(yy<.28)),hem=rate(b&(yy>.4)),upper=rate(b&(yy<.51)),arm=rate(a&(yy>.3)))

    if (face is None or body<.77 or face<.70 or not .78<=score<=1.001
            or purity<.85 or not .30<=fraction<=1.001 or area<max(420,w*h*.54)):
        return
    if fraction>.90 and sid!='213':
        return
    if sid=='213':
        if not (.075<=features['shell']<.55 and features['ivory']>.06 and features['yellow']>.14
                and features['legs']>.045):
            return
        if fraction>.90 or features['neck']<=.045:
            parts=_shell_parts(b,foreground,approx,good,score,purity,body,face)
            if not parts:
                return
            features.update(parts)
    elif not (features['head']>.14 and features['hem']>.21 and features['upper']>.02
              and features['arm']>.019):
        return
    # Do not infer the hidden parts. Use only colour support outside the HUD,
    # including disjoint visible fragments of one template.
    l,t,width,height=cv2.boundingRect(foreground)
    if min(width,height)<32:
        return
    mask=foreground[t:t+height,l:l+width].copy()
    depth,cx,cy=pose._depth(mask)
    if depth<7:
        return
    box=(x+l,y+t,x+l+width,y+t+height)
    key=sid+"|standard"
    name=reference.index()[key]["name_zh_tw"]
    proof=dict(partial_hud=True,pose="partial",silhouette_iou=round(score,4),
               visible_fraction=round(fraction,4),observed_precision=round(purity,4),
               calibration=tpl["source"],pose_source_sha256=tpl["sha256"],
               body_palette=body,face_palette=face,shiny_palette=other,local=features,
               shape_constraint="split_lower_controls")
    return dict(species_id=sid,name_zh=name,form_id=None,variant=None,status="confirmed",
                score=round(score,4),reason="下方按鈕或邊界遮住部分輪廓，僅記錄可見身體與物種",evidence=proof,
                candidates=[dict(species_id=sid,name_zh=name,score=round(score,4))],ground=None,
                box=box,mask=mask,mask_box=box,point=(x+l+cx,y+t+cy),mask_status="visible_core_only")


def _clipped_shell(image, known, ppu):
    """Identify visible lower shell, sockets and limbs without claiming a head.

    No image completion. Remove the magnifier and the status bar before
    computing support. Do not use the result for control or camera recovery.
    """
    if not any(mask.any() for mask in _parts(image[:2])["213"][:2]):
        return []
    band=image[:152]
    valid=np.ones(band.shape[:2],np.uint8)
    for rect in geo.HUD_NATIVE[2:]:
        x,y,r,b=geo.work_box(rect)
        cv2.rectangle(valid,(x,y),(r,b),0,-1)
    red,yellow,white=_parts(band)["213"]
    if not red[:2].any() and not yellow[:2].any():
        return []
    obscured=np.zeros_like(valid)
    bubbles=cv2.inRange(band,(230,230,230),(255,255,255))
    for x,y,w,h,n in cv2.connectedComponentsWithStats(bubbles)[2][1:]:
        if 25<=w<=74 and .9*w<h<1.35*w and n>.32*w*h:
            cv2.circle(obscured,(round(x+w*.5),round(y+w*.5)),round(w*.58),1,-1)
    valid[obscured>0]=0
    red&=valid!=0
    white&=valid!=0
    yellow&=valid!=0
    out=[]
    for x,t,w,h,n in cv2.connectedComponentsWithStats(red.astype(np.uint8))[2][1:].tolist():
        if t>24 or not (49<=w<=132 and .29*w<h<1.06*w and n>.24*w*h):
            continue
        # The measured shell width constrains search. Pose names and the
        # hidden upper part of the body are never inferred from it.
        if ppu and not 1.93<=w/ppu<=3.14:
            continue
        if t>1:
            _,neck,neck_stats,_=cv2.connectedComponentsWithStats(yellow[:t+h,x:x+w].astype(np.uint8))
            if not any(top<=1 and dy>t and .09*w<dx<.43*w and area>.018*w*w
                       and .15*w<left+dx*.5<.85*w for left,top,dx,dy,area in neck_stats[1:]):
                continue
        x0,x1=max(0,x-round(.62*w)),min(band.shape[1],x+round(1.62*w))
        y1=min(band.shape[0],t+h+round(.50*w))
        if any(pose._seen_overlap((x,0,x+w,h),q["box"])>.23 for q in known+out):
            continue
        window=np.s_[:y1,x0:x1]
        legs=yellow[window].astype(np.uint8)
        ivory=white[window].astype(np.uint8)
        def sites(plane, size):
            _,_,stats,centres=cv2.connectedComponentsWithStats(plane)
            return [((x0+u-x)/w,v/w,int(total)) for (u,v),(_,_,bw,bh,total)
                    in zip(centres[1:],stats[1:]) if total>size*w*w and min(bw,bh)>.10*w]
        sockets=sites(ivory,.022)
        arms=sites(legs,.027)
        ends=[(u,v,n) for u,v,n in sockets if .16<=v<=1.00 and -.11<=u<=1.11]
        pair=any(a[0]<.5<b[0] and .31<b[0]-a[0]<.87 and abs(a[1]-b[1])<.21
                 for a in ends for b in ends)
        # One socket can fall behind a magnifier. Require the opposite
        # socket, two other cream patches and bilateral exposed legs.
        split=False
        if not pair and len(sockets)>=3 and len(ends)>=2:
            for u,v,area in ends:
                opposite=x+round((1-u)*w)
                if (.15<abs(u-.5)<.39 and v>.23 and area>.043*w*w
                        and any(k[1]<.16 and k[2]>.038*w*w for k in sockets)
                        and cv2.countNonZero(obscured[:h,max(0,opposite-w//5):opposite+w//5])>.027*w*w):
                    split=True
        if (not (pair or split)
                or not any(a[0]<.43 and b[0]>.57 and b[0]-a[0]>.47 and min(a[1],b[1])>.13
                           for a in arms for b in arms)):
            continue
        obs=(red[window]|(ivory>0)|(legs>0)).astype(np.uint8)
        crop=valid[window]
        body=pose._relative_support("213",band[window],obs)
        if body[0]<.85 or (body[2] is not None and body[2]>=body[0]-.21):
            continue
        best=None
        step=3
        obj=obs[::step,::step]
        vis=crop[::step,::step]
        for factor in (1.59,1.73,1.85,1.97,2.07):
            width=round(w*factor/step)
            if width>obj.shape[1]:
                continue
            for ref in pose.library()[0]:
                if ref["species_id"]!="213":
                    continue
                height=round(width/ref["aspect"])
                top=height-round((t+h+.10*w)/step)
                if not 2<=top<height:continue
                padded=np.pad(obj,((top,0),(0,0)))
                if padded.shape[0]<height:continue
                dst=np.pad(vis,((top,0),(0,0)))
                template=cv2.resize(ref["mask"],(width,height),interpolation=cv2.INTER_NEAREST)
                count=cv2.matchTemplate(padded,np.ones_like(template),cv2.TM_CCORR)
                for model in (template,cv2.flip(template,1)):
                    area=cv2.matchTemplate(dst,model,cv2.TM_CCORR)
                    covered=cv2.matchTemplate(padded,model,cv2.TM_CCORR)
                    ratio=covered/np.maximum(1,count)
                    frac=area/max(1,model.sum())
                    score=covered/np.maximum(1,area+count-covered)
                    score[(ratio<.73)|(frac<.30)|(frac>.87)]=0
                    _,peak,_,(u,v)=cv2.minMaxLoc(score)
                    if peak and (not best or peak>best[0]):
                        best=(peak,ref,model,step*u,step*(v-top),float(frac[v,u]),float(ratio[v,u]))
        if not best or best[0]<(.81 if split else .78) or best[6]<.88:
            continue
        peak,tpl,model,u,v,fraction,purity=best
        if v>=0:
            continue
        base=np.zeros_like(obs)
        m=cv2.resize(model,None,fx=step,fy=step,interpolation=cv2.INTER_NEAREST)
        height=min(base.shape[0],m.shape[0]+v)
        width=min(base.shape[1]-u,m.shape[1])
        if height<=0 or width<=0:
            continue
        base[:height,u:u+width]=m[-v:height-v,:width]
        visible=obs&cv2.dilate(base,np.ones((7,7),np.uint8))
        l,y,dx,dy=cv2.boundingRect(visible)
        mask=visible[y:y+dy,l:l+dx].copy()
        if y>1 or dx<1.17*w or dy<.41*w:
            continue
        depth,cx,cy=pose._depth(mask)
        if depth<7:
            continue
        box=(x0+l,y,x0+l+dx,y+dy)
        if any(pose._seen_overlap(box,q["box"])>.23 for q in known+out):
            continue
        name=reference.index()["213|standard"]["name_zh_tw"]
        proof=dict(partial_hud=True,shape_constraint="clipped_upper_shell",pose="partial",
                   silhouette_iou=round(peak,4),visible_fraction=round(fraction,4),
                   observed_precision=round(purity,4),calibration=tpl["source"],
                   pose_source_sha256=tpl["sha256"],body_palette=body[0],face_palette=None,
                   shiny_palette=body[2],local=dict(paired_sockets=pair,masked_socket=split,
                       cream_regions=len(sockets),limb_regions=len(arms)))
        out.append(dict(species_id="213",form_id=None,variant=None,status="confirmed",name_zh=name,
                        reason="畫面頂緣裁切，僅確認可見甲殼、孔緣及肢體",evidence=proof,score=round(peak,4),
                        candidates=[dict(species_id="213",name_zh=name,score=round(peak,4))],
                        box=box,mask_box=box,mask=mask,point=(x0+l+cx,y+cy),ground=None,
                        mask_status="visible_core_only"))
    return out



def _edge_parts(im,sid,lower):
    edge=geo.work_box(geo.HUD_NATIVE[-1])[1] if lower else 0
    top=edge-152 if lower else 0
    a=im[top:top+152]
    X=pose.plane(pose.codes(a),sid)
    for rect in geo.HUD_NATIVE[2:]:
        l,t,u,v=geo.work_box(rect)
        cv2.rectangle(X,(l,t-top),(u,v-top),0,-1)
    _,labels,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(X,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    for i,(x,y,w,h,n) in enumerate(stats.tolist()):
        if not i or x<1 or x+w>im.shape[1]-2 or n<570 or (y+h<151 if lower else y>1):
            continue
        if sid=="151":
            if not (42<=w<=128 and 24<=h<=110 and .20<n/w/h<.94):
                continue
        elif not (110<=w<=226 and .42<h/w<=1.11):
            continue
        mask=(X[y:y+h,x:x+w] & (labels[y:y+h,x:x+w]==i)).astype(np.uint8)
        yield x,top+y,w,h,mask

def _edge_shape(obs,sid,lower):
    """Compare only the visible slice of each standing field silhouette."""
    step=2 if sid=="151" else 3
    obj=obs[::step,::step]
    h,w=obj.shape
    best=None
    for ref in pose.library()[0]:
        if ref["species_id"]!=sid or ref["pose"]!="front":
            continue
        for f in ((1.51,1.66,1.85,2.00) if lower else (.95,1.,1.05,1.10)):
            width=round(w*f)
            height=round(width/ref["aspect"])
            if height<h:
                continue
            base=cv2.resize(ref["mask"],(width,height),interpolation=cv2.INTER_NEAREST)
            for model in (base,cv2.flip(base,1)):
                seg=model[:h] if lower else model[-h:]
                margin=width-w+4 if lower else 4
                source=np.pad(obj,((0,0),(margin,margin)))
                _,peak,_,(x,_)=cv2.minMaxLoc(cv2.matchTemplate(source,seg,cv2.TM_CCORR))
                hit=float(peak/max(1,int(seg.sum())+int(obj.sum())-peak))
                frac=float(seg.sum()/model.sum())
                ratio=float(peak/max(1,int(obj.sum())))
                if not best or hit>best[0]:
                    best=(hit,frac,ratio,ref,width*step)
    return best


def _pink_eyes(image,mask):
    b,g,r=[ch.astype(np.int16) for ch in cv2.split(image)]
    # Require two separate high-contrast strokes within the visible face.
    keep=cv2.dilate(mask,np.ones((5,5),np.uint8))
    inside=((g<164)&(b>g+8)&(r>g+7)&(np.abs(b-r)<47)&(keep>0)).astype(np.uint8)
    _,_,stats,centres=cv2.connectedComponentsWithStats(inside)
    w=mask.shape[1]
    selected=sorted([(x,y) for (_,_,dx,dy,area),(x,y) in zip(stats[1:],centres[1:])
                      if .06*w<=dx<=.22*w and 2<=dy<=.13*w and .001*w*w<=area<=.016*w*w])
    if len(selected)!=2:
        return False
    (x,y),(u,v)=selected
    return (abs(y-v)<.06*w and .31*w<u-x<.61*w and .30*w<y<.68*w
            and min(x,w-u)>.045*w and abs((x+u)-w)<.54*w)


def _edge_actor(image,known,sid,lower,ppu):
    results=[]
    for x,y,w,h,mask in _edge_parts(image,sid,lower):
        box=(x,y,x+w,y+h)
        if any(pose._seen_overlap(box,p["box"])>.25 for p in known+results):
            continue
        patch=image[y:y+h,x:x+w]
        colour,face,other=pose._relative_support(sid,patch,mask)
        depth,cx,cy=pose._depth(mask)
        if colour<.93 or depth<6 or not face or face<.91:
            continue
        ground=None
        if sid=="282":
            # The skirt flares to a split hem. Both upper arms must remain
            # visible beside it. A patch of pale sky or a banner is not enough.
            a,b,_=_parts(image[:h,max(0,x-12):x+w+12])["282"]
            cut=round(h*.38)
            if (h<69 or max(0,x-12)==0 or a.shape[1]!=w+24
                    or min(a[:cut,:round(.33*w)].sum(),a[:cut,-round(.33*w):].sum())<.004*w*h
                    or a[:cut].sum()<.017*w*h
                    or b.sum()<.26*h*w or mask[:h//5].mean()>=.52
                    or mask[round(h*.59):round(h*.84)].mean()<.52):
                continue
            tag="upper_hem"
        elif lower:
            if h<.52*w or h>1.18*w or not _pink_eyes(patch,mask):
                continue
            tag="lower_visible_face"
        else:
            feet=cv2.connectedComponentsWithStats(mask[round(.82*h):])[2][1:]
            ends=[(i+u*.5) for i,j,u,v,a in feet if .06*w<u<.2*w and a>.003*w*w]
            if len(ends)!=2 or not .23*w<abs(ends[1]-ends[0])<.45*w:
                continue
            ground=pose._floating_floor(image,(x,y+h-round(w*1.17),x+w,y+h),(x+w//2,y))
            if not ground or ground[1]<=y+h or abs(ground[0]-x-w*.5)>.24*w:
                continue
            tag="upper_legs_separate_ground"
        shape=_edge_shape(mask,sid,lower)
        if not shape:
            continue
        score,frac,purity,tpl,width=shape
        units=4.86 if sid=="282" else 2.88
        if (not .30<frac<.82 or score<(.805 if lower or sid=="282" else .73)
                or purity<.87 or ppu and not .78*units<=width/ppu<=1.27*units):
            continue
        name=reference.index()[sid+"|standard"]["name_zh_tw"]
        info=dict(partial_hud=True,shape_constraint=tag,pose="partial",
                  silhouette_iou=round(score,4),visible_fraction=round(frac,4),
                  observed_precision=round(purity,4),calibration=tpl["source"],
                  pose_source_sha256=tpl["sha256"],body_palette=colour,
                  face_palette=face if lower else None,shiny_palette=other,
                  local=dict(eyes=lower,arms=sid=="282",feet=ground is not None))
        results.append(dict(species_id=sid,form_id=None,variant=None,status="confirmed",name_zh=name,
                            reason="邊界裁切，依可見輪廓和局部特徵確認物種",evidence=info,
                            candidates=[dict(species_id=sid,name_zh=name,score=round(score,4))],
                            mask=mask,box=box,mask_box=box,point=(x+cx,y+cy),ground=ground,
                            score=round(score,4),mask_status="visible_core_only"))
    return results




def _arm_pair(mint):
    """Narrow outward mint strips on either side of the chest.

    A clipped upper edge can disconnect one or both arms from the visible
    fabric. Do not bridge them with background pixels in the contour.
    """
    h,w = mint.shape
    cut = mint[:round(.54*h)].astype(np.uint8)
    n,parts,rects,_ = cv2.connectedComponentsWithStats(cut)
    arms = [[],[]]
    for j in range(1,n):
        x,y,u,v,total = rects[j]
        if (y>.045*h or not .28*h<=v<=.54*h or not .12*w<=u<=.36*w
                or not .009*w*h<=total<=.044*w*h):
            continue
        ys,xs = np.where(parts==j)
        first = float(np.mean(xs[ys<y+v*.25]))/w
        last = float(np.mean(xs[ys>=y+v*.75]))/w
        if .18<first<.50 and .035<last<.36 and first-last>.09:
            arms[0].append(j)
        if .50<first<.82 and .64<last<.965 and last-first>.09:
            arms[1].append(j)
    if any(len(a)!=1 for a in arms):
        return
    result = np.zeros((h,w),np.uint8)
    result[:cut.shape[0]] = (parts==arms[0][0]) | (parts==arms[1][0])
    return result


def _tall_gown(image, known, ppu):
    """A cropped head with the chest, arms and a full forked hem in view.

    The short edge probe deliberately stops after 152 work pixels. A taller
    subject needs its real hem, never the bottom of that probe, for alignment.
    Only log the visible portion. No name/geometry inference from a skirt tip.
    """
    band = image[:270]
    raw = pose.plane(pose.codes(band), "282")
    for rect in geo.HUD_NATIVE[2:]:
        l, t, r, b = geo.work_box(rect)
        cv2.rectangle(raw, (l,t), (r,b), 0, -1)
    joined = cv2.morphologyEx(raw, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7)))
    _, parts, stats, _ = cv2.connectedComponentsWithStats(joined)
    result = []
    for j,(x,y,w,h,count) in enumerate(stats.tolist()):
        if (not j or y>1 or x<3 or x+w>=image.shape[1]-3 or not 152<h<260
                or not 126<=w<=247 or not .80<h/w<1.22 or not .32<count/(w*h)<.64):
            continue
        box = (x,y,x+w,y+h)
        if (any(pose._seen_overlap(box,p["box"])>.25 for p in known+result)
                or ppu and not .80*4.86<=w/ppu<=1.23*4.86):
            continue
        mask = ((raw[y:y+h,x:x+w]!=0)&(parts[y:y+h,x:x+w]==j)).astype(np.uint8)
        cut = band[y:y+h,x:x+w]
        mint, cloth, _ = _parts(cut)["282"]
        isolated = _arm_pair(mint)
        if isolated is None:
            continue
        mask |= isolated & (raw[y:y+h,x:x+w]!=0)
        a = mint[:round(.49*h)] & (mask[:round(.49*h)]!=0)
        arms = [int(a[:,s].sum()) for s in (slice(None,round(w*.43)),slice(round(w*.57),None))]
        # The tips of the two arms must be outside the central fabric,
        # and the red chest plate must still have a distinct visible edge.
        blue,green,red = [u.astype(np.int16) for u in cv2.split(cut[:round(.20*h)])]
        chest = ((red-green>46)&(red-blue>24)&(blue-green>1)&(red>151)&(green>66))
        chest_count = int(chest[:,round(.35*w):round(.65*w)].sum())
        if (min(arms)<.009*w*h or min(arms)<.37*max(arms) or chest_count<.00086*w*h
                or (cloth&(mask!=0)).sum()<.30*w*h or mask[:h//5].mean()>.48):
            continue
        depth,cx,cy = pose._depth(mask)
        colour,_,other = pose._relative_support("282",cut,mask)
        if depth<.10*w or colour<.76:
            continue
        shape = _edge_shape(mask,"282",False)
        if not shape:
            continue
        score, fraction, purity, tpl, _ = shape
        if not (.66<fraction<.88 and score>=.86 and purity>=.91):
            continue
        name = reference.index()["282|standard"]["name_zh_tw"]
        info = dict(partial_hud=True,shape_constraint="upper_chest_and_hem",pose="partial",
                    silhouette_iou=round(score,4),visible_fraction=round(fraction,4),
                    observed_precision=round(purity,4),calibration=tpl["source"],
                    pose_source_sha256=tpl["sha256"],body_palette=colour,face_palette=None,
                    shiny_palette=other,local=dict(arms=arms,chest=chest_count))
        result.append(dict(species_id="282",form_id=None,variant=None,status="confirmed",
                      name_zh=name,reason="頭部裁切，核對雙臂、胸部與可見裙襬，僅辨識物種",
                      evidence=info,candidates=[dict(species_id="282",name_zh=name,score=round(score,4))],
                      mask=mask,box=box,mask_box=box,point=(x+cx,y+cy),ground=None,
                      score=round(score,4),mask_status="visible_core_only"))
    return result


def _edge_diagnostics(image,known,ppu):
    """Display only. No location here is passed to an actuator."""
    result=_clipped_shell(image,known,ppu)
    bottom=geo.work_box(geo.HUD_NATIVE[-1])[1]
    for sid,lower in (("151",True),("151",False),("282",False)):
        end=image[bottom-2:bottom] if lower else image[:2]
        if cv2.countNonZero(pose.plane(pose.codes(end),sid))<8:
            continue
        result.extend(_edge_actor(image,known+result,sid,lower,ppu))
        if sid=="282":
            result.extend(_tall_gown(image,known+result,ppu))
    return result


def detect(image,known,ppu=None):
    if image.shape[:2]!=geo.WORK[::-1]:
        return []
    top=geo.work_box(geo.HUD_NATIVE[4])[1]-260
    valid=_valid(image,top)
    if valid is None:
        return _edge_diagnostics(image,known,ppu)
    bits=_parts(image[top::4,::4])
    result=[]
    for sid,near in (('282',False),('213',False),('213',True)):
        colors=bits[sid]
        if near and not np.any(colors[0]):
            continue
        for best in _proposals(colors,sid,valid[::4,::4],(0,top),known+result,ppu,near_badge=near):
            hit=_accept(image,sid,best,(0,top),valid)
            if hit and all(pose._seen_overlap(hit["box"],o["box"])<.33 for o in known+result):
                result.append(hit)
    result.extend(_edge_diagnostics(image,known+result,ppu))
    return result


def _band_features(patch, sid):
    b,g,r=[ch.astype(np.int16) for ch in cv2.split(patch)]
    if sid=="38":
        coat=(r>190)&(r-b>44)&(g-b>29)&(g>169)&(b>70)&(b<212)
        fur=coat & (pose.plane(pose.codes(patch),"38")>0)
        return fur,fur&(r-b>65)&(g-b>48),fur&(r>218)&(b>150)&(g>220)
    if sid=="214":
        plate=(b>r+42)&(g>r+20)&(b-g<58)&(b>g+15)&(g-r<=60)&(r>29)&(b<192)
        return plate,plate&(r<75),plate&(r>80)
    leaf=(g-r>29)&(g-b>30)&(abs(b-r)<27)&(b>30)&(r>28)
    seed=(r>150)&(g>124)&(r-g>22)&(g-b>68)&(b<126)
    red=(b>45)&(r-b>65)&(r-g>75)&(b-g>3)
    return leaf|seed|red,seed,red


def _band_landmarks(data,valid,fg,sid,flip,w,h,score,area):
    """Check independent structures on both sides of the proposed centre."""
    xx=np.arange(fg.shape[1])[None,:]/w
    yy=np.arange(fg.shape[0])[:,None]/h
    def rate(test):
        return round(float(np.count_nonzero(test&(fg>0)))/area,4)
    _,a,b=_band_features(data,sid)
    if sid=="38":
        head=rate((1-xx if flip else xx)<.45)
        tail=rate((1-xx if flip else xx)>.60)
        deep=rate(a)
        cream=rate(b)
        if (score>=.82 and area>3140 and min(head,tail)>.105 and
                rate(yy<.33)>.11 and rate((yy>.33)&(yy<.67))>.27
                and deep>.08 and cream>.51):
            return dict(head=head,tails=tail,deep=deep,cream=cream)
        return
    if sid=="254":
        if flip:
            xx=1.-xx
        lips=rate(b&(xx>.12)&(xx<.35)&(yy<.48))
        head=rate((xx<.30)&(yy<.36))
        tail=rate(xx>.60)
        seed_mask=(a&(fg>0)&(xx>.26)&(xx<.68)&(yy<.63)).astype(np.uint8)
        _,_,stats,centres=cv2.connectedComponentsWithStats(seed_mask)
        seeds=[]
        for (_,_,sw,sh,n),(x,y) in zip(stats[1:],centres[1:]):
            if (.0016*w*h<n<.012*w*h and .62<sw/sh<1.48 and n>.47*sw*sh):
                seeds.append(((w-1-x if flip else x)/w,y/h))
        paired=any(.035<x2-x1<.145 and .019<y2-y1<.15
                   for x1,y1 in seeds for x2,y2 in seeds)
        if lips>.004 and head>.16 and tail>.15 and paired:
            return dict(lips=lips,head=head,tail=tail,seeds=len(seeds),pair=True)
        # An intervening button can occlude one or more seeds. Look for
        # additional independent evidence on the belly and both thighs.
        chest=rate(b&(yy>.47)&(yy<.76)&(xx>.17)&(xx<.62))
        feet=[rate((yy>.65)&(xx<.30)),rate((yy>.65)&(xx>.34)&(xx<.65))]
        seed=rate(a&(xx>.25)&(xx<.68)&(yy<.57))
        if (score>.79 and lips>.002 and head>.072 and tail>.16 and chest>.017
                and min(feet)>.032 and seed>.004 and (paired or chest>.028)):
            return dict(lips=lips,head=head,tail=tail,pair=paired,
                        seed_fraction=seed,chest=chest,legs=feet)
        return

    crown=rate((abs(xx-.5)<.17)&(yy<.24))
    left=rate((yy>.78)&(yy<.99)&(xx<.40))
    right=rate((yy>.78)&(yy<.99)&(xx>.60))
    arm=rate((yy>.48)&(yy<.77)&(abs(xx-.5)>.25))
    shadow=rate(a&(yy<.50)&(abs(xx-.5)<.09))
    shell=rate(b&(yy<.50)&(abs(xx-.5)<.15))
    if score>.90 and arm>.14 and shell>.08:
        spacing=_open_eye_pair(data,valid,fg,w,h)
        if spacing is not None:
            return dict(open_eyes=spacing,arm=arm,shell=shell)
    if shadow<.018 or shell<.08:
        return
    if min(left,right)>.055 and (crown>.22 or (crown>.032 and arm>.09)):
        return dict(crown=crown,feet=[left,right],arm=arm,shadow=shadow,shell=shell)
    # A face in the narrow gap below the camera target has to retain two
    # short dark eye strokes and the central horn marking. The closed region
    # bounds the feature search only. It is never returned in the mask.
    if score<.89 or shadow<.06 or shell<.37:
        return
    blue,green,red=[ch.astype(np.int16) for ch in cv2.split(data)]
    dark=(blue<127)&(green<=106)&(red<86)&(blue-red<47)
    inside=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))&valid
    _,_,stats,centres=cv2.connectedComponentsWithStats((inside&(dark>0)).astype(np.uint8))
    eyes=[]
    for (_,_,ew,eh,n),(x,y) in zip(stats[1:],centres[1:]):
        if (.30<x/w<.69 and .31<y/h<.50 and 6<=n<=w*h*.002
                and eh>=h*.035 and .2<=ew/eh<=1.7 and n<.57*ew*eh):
            eyes.append((x/w,y/h,n))
    if len(eyes)!=2:
        return
    (x1,y1,n1),(x2,y2,n2)=sorted(eyes)
    if (.11<x2-x1<.22 and abs(y2-y1)<.033 and abs(x1+x2-1.)<.12
            and .4<n1/n2<2.5):
        return dict(eye_spacing=round(float(x2-x1),4),shadow=shadow,shell=shell)



def _oversize_cream(image,box,mask,w,h):
    """A fragment of the large belly can look like a tail between controls.

    Check the connected component in the *uncropped* scene. Pixels outside
    the visibility mask may veto a fragment, never confirm a body or a tap.
    """
    x,y,r,b=box
    left,top=max(0,x-w),max(0,y-2*h)
    raw=image[top:min(image.shape[0],b+h//4),left:min(r+w,image.shape[1])]
    fur=_band_features(raw,"38")[0].astype(np.uint8)
    count,components,stats,_=cv2.connectedComponentsWithStats(fur,connectivity=8)
    if count<2:
        return True
    votes=components[y-top:b-top,x-left:r-left][mask!=0]
    sizes=np.bincount(votes,minlength=count)
    component=1+int(np.argmax(sizes[1:]))
    if sizes[component]<.86*len(votes):
        return False
    _,yy,sw,sh,pixels=map(int,stats[component])
    whole=(sw>1.35*w and sh>1.28*h and pixels>1.16*w*h and y-top-yy>.65*h)
    # A thin strip under the buttons cannot independently show a head and
    # a tail when the connected foreground is wider than the entire fit.
    strip=(sw>1.20*w and sh<.48*h and b-y<.32*h)
    return whole or strip


def _band_match(image, visibility, top, sid, peak, *, edge=False):
    """Re-score the unmasked pixels at work resolution against other poses."""
    score,fraction,purity,x,y,w,h,tpl,flip=peak
    data=image[y:y+h,max(0,x):x+w]
    valid=visibility[y-top:y-top+h,max(0,x):x+w]
    clipped=x<0 or x+w>image.shape[1]
    if clipped:
        left=max(0,-x)
        right=max(0,x+w-image.shape[1])
        data=cv2.copyMakeBorder(data,0,0,left,right,cv2.BORDER_CONSTANT,value=0)
        valid=cv2.copyMakeBorder(valid,0,0,left,right,cv2.BORDER_CONSTANT,value=0)
    observed=valid&_band_features(data,sid)[0]
    def model(row):
        return cv2.resize(row["mask"],(w,h),interpolation=cv2.INTER_NEAREST)[:len(data)]
    def similarity(pattern):
        pixels=pattern&valid
        return cv2.countNonZero(pixels&observed)/max(1,cv2.countNonZero(pixels|observed))
    approx=model(tpl)
    if flip:
        approx=cv2.flip(approx,1)
    overlap=similarity(approx)
    if overlap<.72:
        return
    fg=observed&cv2.dilate(approx,np.ones((9,9),np.uint8))
    area=cv2.countNonZero(fg)
    if area<max(800,.039*w*h):
        return
    if edge:
        features=_blue_parts(data,valid,fg,tpl["pose"]=="side",flip,w,h,area,overlap,clipped)
    else:
        features=_band_landmarks(data,valid,fg,sid,flip,w,h,score,area)
    if not features:
        return
    palette,face,other=pose._relative_support(sid,data,fg)
    if (palette<.83 or face is None or face<(.77 if sid=="214" else .54)
            or other is None or palette-other<.38):
        return
    rivals=[]
    for row in pose.library()[0]:
        if row["species_id"]!=sid and .72<=row["aspect"]*h/w<=1.35:
            competitor=model(row)
            sim=max(similarity(competitor),similarity(cv2.flip(competitor,1)))
            rivals.append((sim,row["species_id"]))
    if not rivals:
        return
    rival,alternative=max(rivals)
    if overlap-rival<.11:
        return
    if sid=="38" and (overlap<.86 or overlap-rival<.17 or min(palette,face)<.80):
        return
    l,t,width,height=cv2.boundingRect(fg)
    if min(width,height)<29:
        return
    mask=fg[t:t+height,l:l+width].copy()
    depth,cx,cy=pose._depth(mask)
    if depth<6.5:
        return
    box=x+l,y+t,x+l+width,y+t+height
    if sid=="38" and _oversize_cream(image,box,mask,w,h):
        return
    name=reference.index()[sid+"|standard"]["name_zh_tw"]
    value=round(overlap,4)
    constraint="visible_plate_at_edge" if edge else "visible_lower_parts"
    proof=dict(partial_hud=True,pose="partial",shape_constraint=constraint,display_only=True,
               silhouette_iou=value,visible_fraction=round(fraction,4),
               observed_precision=round(purity,4),calibration=tpl["source"],
               pose_source_sha256=tpl["sha256"],margin=round(overlap-rival,4),
               alternative=alternative,body_palette=palette,face_palette=face,
               shiny_palette=other,local=features)
    return dict(species_id=sid,form_id=None,name_zh=name,variant=None,status="confirmed",
                score=value,reason="邊緣或介面遮擋，僅以可見的多處特徵及實景輪廓確認物種",
                evidence=proof,candidates=[dict(species_id=sid,name_zh=name,score=value)],
                box=box,mask_box=box,mask=mask,ground=None,point=(x+l+cx,y+t+cy),
                mask_status="visible_core_only")



def _band_peaks(image, valid, top, sid, ppu, known):
    # Work grid only. Use the calibrated pose units for the search, never as
    # species evidence or as the extent of the reported visible body.
    step=4
    left=440
    part=np.s_[::step,left:1480:step]
    visible=valid[part].copy()
    pixels,primary,secondary=_band_features(image[top:][part],sid)
    seeds=(visible&pixels).copy()
    for hit in known:
        if hit.get('species_id')!=sid:
            continue
        if (not hit.get("form_id") and not hit.get("variant") and
                hit["evidence"].get("source_sha256") and hit["evidence"].get("silhouette_iou",1.)<=.45):
            continue
        x,y,r,b=hit["box"]
        cv2.rectangle(seeds,((x-left)//step,(y-top)//step),((r-left)//step,(b-top)//step),0,-1)
    start=(geo.work_box(geo.HUD_NATIVE[0])[1]-44-top)//step
    seeds[:start]=0
    seeds[:,:28]=0
    seeds[:,218:]=0
    count=cv2.countNonZero(seeds)
    if not 64<=count<=3000:
        return
    if sid=="214":
        if min(cv2.countNonZero(seeds&primary),cv2.countNonZero(seeds&secondary))<15:
            return
        anchors=seeds&primary
        neighbours=cv2.boxFilter(seeds&secondary,cv2.CV_16U,(9,9),normalize=False)
        anchors&=(neighbours>=8)
        group,key="front","214|standard_female"
    else:
        if cv2.countNonZero(seeds&primary)<12 or cv2.countNonZero(seeds&secondary)<2:
            return
        anchors=seeds&primary
        group,key="side","254|standard"
    metrics=reference.prediction(key,group,1.)
    if not metrics or not metrics.get("pose"):
        return
    refs=[r for r in pose.library()[0] if r["species_id"]==sid and r["pose"]==group]
    board=visible&pixels
    # Restrict template search to columns occupied by colour candidates.
    if cv2.countNonZero(anchors)<5:
        return
    ax,ay,span,rise=cv2.boundingRect(anchors)
    peaks=[]
    scales=(ppu*.96,ppu,ppu*1.04) if ppu else (23.,26.,28.,30.,32.,34.,37.,40.)
    for unit in scales:
        w,h=(round(metrics["pose"][d]*unit/(metrics["ppu"]*step)) for d in ("width","height"))
        if not (24<=w<=min(90,board.shape[1]) and 22<=h<=min(84,board.shape[0])):
            continue
        # A visible crest has to lie near the head. Keep a wider bound
        # for a pair of seeds on a reflected or turned side.
        dx=round(w*(.64 if sid=="214" else .80))+1
        l=max(0,ax-dx)
        r=min(board.shape[1],ax+span+dx)
        t=max(0,ay-round(h*.65)-1)
        b=min(board.shape[0],ay+rise+h+1)
        if r-l<w or b-t<h:
            continue
        sub=board[t:b,l:r]
        amount=cv2.matchTemplate(sub,np.ones((h,w),np.uint8),cv2.TM_CCORR)
        for ref in refs:
            model=cv2.resize(ref["mask"],(w,h),interpolation=cv2.INTER_NEAREST)
            for flip,tpl in enumerate((model,cv2.flip(model,1))):
                seen=cv2.matchTemplate(visible[t:b,l:r],tpl,cv2.TM_CCORR)
                same=cv2.matchTemplate(sub,tpl,cv2.TM_CCORR)
                score=same/np.maximum(1,seen+amount-same)
                purity=same/np.maximum(1,amount)
                fraction=seen/max(1,cv2.countNonZero(tpl))
                score[(fraction<.14)|(fraction>.62)|(purity<.84)]=0
                for _ in range(2):
                    _,peak,_,(x,y)=cv2.minMaxLoc(score)
                    if peak<.76:
                        break
                    peaks.append((peak,float(fraction[y,x]),float(purity[y,x]),
                                  left+step*(x+l),top+step*(y+t),w*step,h*step,ref,flip))
                    cv2.rectangle(score,(x-w//2,y-h//2),(x+w//2,y+h//2),0,-1)
    selected=[]
    for peak in sorted(peaks,key=lambda p:-p[0]):
        _,_,_,x,y,w,h,_,_=peak
        box=(x,y,x+w,y+h)
        if any(pose._seen_overlap(box,b)>.44 for b in selected):
            continue
        selected.append(box)
        yield peak
        if len(selected)>=4:
            break



def _single_fragment(first, candidate):
    """Only a shared patch of the very same, unresolved small part may merge."""
    if (first.get("species_id")!=candidate["species_id"] or first.get("form_id")
            or first.get("variant") or first.get("status")!="confirmed"
            or first["evidence"].get("calibration") or first.get("ground")
            or not first["evidence"].get("source_sha256")
            or first["evidence"].get("silhouette_iou",1.)>.45
            or pose._seen_overlap(first["box"],candidate["box"])<.88):
        return False
    l,t,r,b=first["box"]
    x,y,u,v=candidate["box"]
    a,c,z,d=max(l,x),max(t,y),min(r,u),min(b,v)
    first_mask=first["mask"][c-t:d-t,a-l:z-l]
    candidate_mask=candidate["mask"][c-y:d-y,a-x:z-x]
    size=cv2.countNonZero(first["mask"])
    return bool(size>0 and 2*size<cv2.countNonZero(candidate["mask"])
                and cv2.countNonZero(first_mask&candidate_mask)>.70*size)


def full_view(image,known,ppu=None):
    """Final display-only association after all body detectors. No target writes."""
    out=[*known,*detect(image,known,ppu)]
    if (image.shape[:2]!=geo.WORK[::-1] or
            (ppu is not None and not 20<=ppu<=45)):
        return out
    top=geo.work_box(geo.HUD_NATIVE[4])[1]-260
    valid=_valid(image,top)
    if valid is None:
        return out
    l,t,r,b=geo.work_box(geo.HUD_NATIVE[0])
    valid[t-top:b-top+1,l:r+1]=0
    for sid in ("214","254"):
        for peak in _band_peaks(image,valid,top,sid,ppu,out):
            hit=_band_match(image,valid,top,sid,peak)
            if not hit:
                continue
            indices=[i for i,item in enumerate(out)
                     if pose._seen_overlap(hit["box"],item["box"])>.18]
            if not indices:
                out.append(hit)
            elif len(indices)==1 and _single_fragment(out[indices[0]],hit):
                hit["evidence"]["shared_fragment_box"]=list(out[indices[0]]["box"])
                out[indices[0]]=hit
    for hit in _leaf_edge(image,valid,top,ppu,out):
        out.append(hit)
    for hit in _leaf_field(image,out,ppu):
        out.append(hit)
    for hit in _cream_edge(image,out,ppu):
        out.append(hit)
    for peak in _tail_peaks(image,valid,top,out,ppu):
        hit=_band_match(image,valid,top,"38",peak)
        if hit and all(pose._seen_overlap(hit['box'],o['box'])<.18 for o in out):
            out.append(hit)
    all_visible=np.ones(image.shape[:2],np.uint8)
    all_visible[top:]=valid
    for rect in geo.HUD_NATIVE[:4]:
        l,t,r,b=geo.work_box(rect)
        cv2.rectangle(all_visible,(l,t),(r,b),0,-1)
    for hit in _blue_fits(image,all_visible,out,ppu):
        out.append(hit)
    return out


def _open_eye_pair(data,valid,fg,w,h):
    # The fixed block around the white control includes a safety margin.
    # Inspect markings just below its actual white edge; no part inside that
    # margin can be added to the body, used for geometry, or marked safe.
    b,g,r=[p.astype(np.int16) for p in cv2.split(data)]
    iris=(r>161)&(g>122)&(g-b>67)&(r-g>16)
    white=cv2.inRange(data,(228,228,228),(255,255,255))!=0
    dark=(r<92)&(g<93)&(b<100)&(abs(r-b)<25)
    _,_,stats,centers=cv2.connectedComponentsWithStats(iris.astype(np.uint8))
    eyes=[]
    for (x,y,u,v,n),(cx,cy) in zip(stats[1:],centers[1:]):
        if not (.27<cx/w<.73 and .26<cy/h<.54 and .026<u/w<.10 and .026<v/h<.11
                and .00062*w*h<n<.0055*w*h and .2<n/(u*v)<.84):
            continue
        if (y<3 or y+v+5>len(fg) or not white[y-3:y,x:x+u].any()
                or np.count_nonzero(dark[y:y+v,x:x+u])<.051*u*v
                or np.mean(fg[y+v:y+v+5,x:x+u])<.52
                or np.any(valid[y-3:y,x:x+u])):
            continue
        eyes.append((float(cx/w),float(cy/h),int(n)))
    if len(eyes)!=2:
        return
    (x1,y1,n1),(x2,y2,n2)=sorted(eyes)
    if .103<x2-x1<.217 and abs(y1-y2)<.035 and abs(x1+x2-1)<.125 and .42<n1/n2<2.4:
        return round(x2-x1,4)


def _leaf_anchors(data,visibility,leaf,seed,red):
    seed=seed&visibility
    if cv2.countNonZero(seed)<22:
        return
    green=(leaf&~(seed>0)&~red)&visibility
    _,_,stats,centers=cv2.connectedComponentsWithStats(seed)
    for i in np.argsort(-stats[:,4])[:24]:
        if i==0:
            continue
        x,y,w,h,n=stats[i].tolist()
        if not (6<=w<=24 and 3<=h<=17 and 15<=n<=132 and .8<=w/h<=3.5
                and .20<n/(w*h)<.83):
            continue
        cx,cy=centers[i]
        y0,x0=max(0,y-h),max(0,x-w)
        area=np.s_[y0:y+3*h+10,x0:x+2*w]
        if (cv2.countNonZero(green[area])<2*n or
                np.count_nonzero(red[area]&(visibility[area]>0))<.22*n):
            continue
        b,g,r=[ch.astype(np.int16)for ch in cv2.split(data[y:y+h,x:x+w])]
        pupil=(g<146)&(r<164)&(b<115)&(g-b<90)
        if np.count_nonzero(pupil)<2:
            continue
        yield float(cx),float(cy),w,h



def _seed_marks(seed,red,visible):
    _,_,stats,centres=cv2.connectedComponentsWithStats(seed&visible)
    for i in np.argsort(-stats[:,4])[:18]:
        if not i:
            continue
        x,y,w,h,n=stats[i].tolist()
        if not (11<=w<=27 and 11<=h<=27 and .65<w/h<1.48 and n>.48*w*h):
            continue
        # A covered eye can only be replaced by a red mouth, a round seed
        # and matching, physically separated foliage on the other side.
        p=np.s_[max(0,y-2*h):y+2*h,max(0,x-3*w):x+4*w]
        if cv2.countNonZero(visible[p]&red[p])<22:
            continue
        cx,cy=centres[i]
        yield float(cx),float(cy),w,h


def _leaf_pose(data,visible,paint,seed,red,anchor,ppu,*,from_seed=False):
    import base64
    cx,cy,ew,eh=anchor
    best=None
    for ref in reference.pack()["gallery.json"]["edge_evidence"]["heads"]:
        rw,rh=ref["size"]
        source=np.unpackbits(np.frombuffer(base64.b64decode(ref["mask"],validate=True),np.uint8))
        template=source[:rw*rh].reshape(rh,rw)
        ax,ay=ref["eye"]
        sx,sy=ref["seed"]
        if from_seed and ref["stance"]!="front":
            continue
        for scale in (.76,.84,.91,.94,.96,.97,.98,1.,1.06,1.10,1.14,1.18,1.22,1.29,1.34):
            # World height is only a consistency check with the current
            # camera. It must never establish the species or the true floor.
            if ppu and not .78<=ref["height_work"]*scale/(7.29*ppu)<=1.24:
                continue
            if from_seed:
                if not (12.<ew/scale<23. and 12.<eh/scale<23.):
                    continue
            elif not 7.<ew/scale<17. or not 3.<eh/scale<14.:
                continue
            width,height=round(rw*scale),round(rh*scale)
            y=round(cy-(sy if from_seed else ay)*scale)
            v=min(len(paint),y+height)
            if y<0 or v-y<29:
                continue
            for flip in (False,True):
                guide=sx if from_seed else ax
                x=round(cx-(rw-1-guide if flip else guide)*scale)
                u=x+width
                if x<0 or u>paint.shape[1]:
                    continue
                sx0=x+round((rw-1-sx if flip else sx)*scale)
                sy0=y+round(sy*scale)
                area=np.s_[max(y,sy0-11):min(v,sy0+12),max(x,sx0-11):min(u,sx0+12)]
                gold=cv2.countNonZero(seed[area]&paint[area])
                if gold<max(34,ew*eh*.32):
                    continue
                model=cv2.resize(template,(width,height),interpolation=cv2.INTER_NEAREST)
                if flip:
                    model=cv2.flip(model,1)
                seen=model[:v-y]&visible[y:v,x:u]
                sample=paint[y:v,x:u]
                shared=seen&sample
                count=cv2.countNonZero(shared)
                if count<1350 or count<.805*cv2.countNonZero(sample):
                    continue
                score=count/max(1,cv2.countNonZero(seen|sample))
                if score<.72 or (best and score<=best[0]):
                    continue
                if from_seed:
                    eye_x,eye_y=round((rw-1-ax if flip else ax)*scale),round(ay*scale)
                else:
                    eye_x,eye_y=round(cx-x),round(cy-y)
                cut=np.s_[max(0,eye_y-55):eye_y+20,max(0,eye_x-38):eye_x+38]
                face=cv2.countNonZero(shared[cut])/max(1,cv2.countNonZero(seen[cut]|sample[cut]))
                if face<.78:
                    continue
                if score<.75 and (face<.90 or count<(5500 if from_seed else 8000) or gold<145):
                    continue
                fg=sample&cv2.dilate(model[:v-y],np.ones((9,9),np.uint8))
                lips=np.s_[eye_y+2:eye_y+32,max(0,eye_x-30):eye_x+30]
                mouth=cv2.countNonZero(red[y:v,x:u][lips]&fg[lips])
                if from_seed:
                    tail=fg[:, :round(width*.36)] if flip else fg[:,round(width*.64):]
                    if mouth<26 or count<3800 or score<.72 or cv2.countNonZero(tail)<.15*count:
                        continue
                elif mouth<max(18,.14*ew*eh):
                    continue
                best=(score,ref,x,y,sample,fg,width,height,face,gold,mouth)
    if not best:
        return
    score,ref,x,y,sample,fg,width,height,face_score,n_seed,n_red=best
    patch=data[y:y+len(sample),x:x+width]
    body,face,shiny=pose._relative_support("254",patch,fg)
    if body<.82 or face is None or shiny is None or body-shiny<.38:
        return
    if from_seed and (body<.88 or face<.59 or face_score<.79):
        return
    if not from_seed and face<.68 and not (face>=.58 and face_score>.81 and body>.94
                         and n_seed>155 and cv2.countNonZero(fg)>8500):
        return
    rivals=[]
    for row in pose.library()[0]:
        if row["species_id"]=="254":
            continue
        shape=cv2.resize(row["mask"],(width,height),interpolation=cv2.INTER_NEAREST)[:len(sample)]
        for option in (shape,cv2.flip(shape,1)):
            other=option&visible[y:y+len(sample),x:x+width]
            sim=cv2.countNonZero(other&sample)/max(1,cv2.countNonZero(other|sample))
            rivals.append((sim,row["species_id"]))
    if not rivals:
        return
    rival,alternative=max(rivals)
    if score-rival<.15:
        return
    detail=dict(eye_size=[ew,eh],mouth=n_red,seed=n_seed,face_overlap=round(face_score,4))
    branch="mouth_seed_and_tail" if from_seed else "crest_eye_and_seed"
    if from_seed:
        detail["seed_size"]=detail.pop("eye_size")
    evidence=dict(partial_hud=True,display_only=True,shape_constraint=branch,
                  pose="partial",calibration=ref["stance"],pose_source_sha256=ref["source"],
                  local=detail,body_palette=body,face_palette=face,shiny_palette=shiny,
                  silhouette_iou=round(score,4),margin=round(score-rival,4),alternative=alternative)
    return x,y,fg,evidence


def _leaf_edge(image,valid,top,ppu,known):
    # A partial face can occur between controls with its seed and only
    # the very tips of the tail visible. A tip by itself is insufficient.
    start=geo.work_box(geo.HUD_NATIVE[0])[3]-2
    end=geo.work_box(geo.HUD_NATIVE[-1])[1]
    data=image[start:end]
    visible=valid[start-top:end-top]
    # Coarse rejection avoids a full work-band scan on most scenes.
    rough,seed,red=_band_features(data[::4,::4],"254")
    active=visible[::4,::4].copy()
    for h in known:
        if h.get("species_id")=="254":
            l,t,r,b=h["box"]
            cv2.rectangle(active,(l//4,(t-start)//4),(r//4,(b-start)//4),0,-1)
    if (cv2.countNonZero(seed&active)<5 or cv2.countNonZero(red&active)==0 or
            cv2.countNonZero(rough&active)<70):
        return
    yield from _leaf_hits(data,visible,known,ppu,0,start)


def _leaf_hits(data,visible,known,ppu,left,start):
    paint,seed,red=_band_features(data,"254")
    paint=paint&visible
    anchors=[(a,False) for a in _leaf_anchors(data,visible,paint,seed,red)]
    anchors.extend((a,True) for a in _seed_marks(seed,red,visible))
    for anchor,from_seed in anchors:
        x0,y0=anchor[:2]
        if any(l-4<=x0+left<=r+4 and t-4<=y0+start<=b+4 for l,t,r,b in (q["box"] for q in known)):
            continue
        matched=_leaf_pose(data,visible,paint,seed,red,anchor,ppu,from_seed=from_seed)
        if matched is None:
            continue
        x,y,fg,evidence=matched
        l,t,w,h=cv2.boundingRect(fg)
        mask=fg[t:t+h,l:l+w].copy()
        depth,px,py=pose._depth(mask)
        if depth<6. or min(w,h)<28:
            continue
        x,y=x+l+left,y+t+start
        box=(x,y,x+w,y+h)
        if any(pose._seen_overlap(box,q["box"])>.18 for q in known):
            continue
        name=reference.index()["254|standard"]["name_zh_tw"]
        score=evidence["silhouette_iou"]
        yield dict(species_id="254",form_id=None,variant=None,status="confirmed",name_zh=name,
                   score=score,box=box,mask_box=box,point=(x+px,y+py),ground=None,
                   mask=mask,mask_status="visible_core_only",evidence=evidence,
                   reason=("可見嘴部、種子、尾葉及頭部輪廓相符，僅辨識物種" if from_seed
                           else "可見眼部、嘴、種子與頭部輪廓相符，僅辨識物種"),
                   candidates=[dict(species_id="254",name_zh=name,score=score)])



def _leaf_windows(image,known):
    # Cold path for an unobstructed iris whose body was not identified by
    # the original colour bands. Work at 1:4 until a green cluster appears.
    step=4
    sample=np.ascontiguousarray(image[::step,::step])
    seeds=cv2.inRange(sample,(92,181,101),(127,225,135))
    if cv2.countNonZero(seeds)<48:
        return
    for item in known:
        if item["species_id"]=="254":
            x,y,u,v=item["box"]
            cv2.rectangle(seeds,(x//step,y//step),(u//step,v//step),0,-1)
    _,_,stats,_=cv2.connectedComponentsWithStats(seeds)
    searched=[]
    for i in np.argsort(-stats[:,4])[:9]:
        if not i:
            continue
        x,y,w,h,n=stats[i].tolist()
        if n<34 or min(w,h)<5 or max(w,h)>94:
            continue
        x,y=step*x,step*y
        if any(l+80<x<r-80 and t+60<y<b-60 for l,t,r,b in searched):
            continue
        window=(max(x-294,0),max(0,y-160),min(image.shape[1],x+step*w+294),
                min(image.shape[0],y+step*h+274))
        searched.append(window)
        yield window


def _leaf_field(image,known,ppu):
    for l,t,r,b in _leaf_windows(image,known):
        data=image[t:b,l:r]
        visible=np.ones(data.shape[:2],np.uint8)
        for rect in geo.HUD_NATIVE:
            x,y,u,v=geo.work_box(rect)
            cv2.rectangle(visible,(x-l,y-t),(u-l,v-t),0,-1)
        yield from _leaf_hits(data,visible,known,ppu,l,t)


def _cream_edge(image,known,ppu):
    # A cream-coloured body next to the white task icon is often connected
    # to it in the general cream palette. Remove the whole control first.
    l=340
    r=1220
    top=geo.work_box(geo.HUD_NATIVE[4])[1]-232
    bottom=geo.work_box(geo.HUD_NATIVE[-1])[1]
    patch=image[top:bottom,l:r]
    seeds=cv2.inRange(np.ascontiguousarray(patch[::4,::4]),(103,169,193),(200,245,255))
    if cv2.countNonZero(seeds)<105:
        return
    for item in known:
        if item["species_id"]=="38":
            x,y,u,v=item["box"]
            cv2.rectangle(seeds,((x-l)//4,(y-top)//4),((u-l)//4,(v-top)//4),0,-1)
    if cv2.countNonZero(seeds)<105:
        return
    keep=_valid(image,top)
    if keep is None:
        return
    vis=keep[:bottom-top,l:r]
    a,t,z,b=geo.work_box(geo.HUD_NATIVE[0])
    vis[t-top:b-top+1,a-l:z-l+1]=0
    tiny=patch[::4,::4]
    bright=_band_features(tiny,"38")[0]
    if cv2.countNonZero(bright&vis[::4,::4]&(seeds!=0))<185:
        return
    blue,g,red=[p.astype(np.int16)for p in cv2.split(patch)]
    body=(red>191)&(red-blue>54)&(g-blue>31)&(g>169)&(blue>70)&(blue<201)
    fg=body&vis&pose.plane(pose.codes(patch),"38")
    closed=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,ids,stats,_=cv2.connectedComponentsWithStats(closed)
    for j,(x,y,w,h,n) in enumerate(stats.tolist()):
        if (not j or n<2200 or min(w,h)<63 or not .68<w/h<1.18
                or y+top+h<geo.work_box(geo.HUD_NATIVE[4])[1]):
            continue
        box=l+x,top+y,l+x+w,top+y+h
        if any(pose._seen_overlap(box,q['box'])>.18 for q in known):
            continue
        region=np.s_[y:y+h,x:x+w]
        mask=255*(fg[region]&(ids[region]==j))
        hit=pose._choose(patch[region],mask,"38",box[:2],ppu)
        if not hit:
            continue
        e=hit["evidence"]
        if (e["silhouette_iou"]<.75 or e["margin"]<.12 or
                min(e["body_palette"],e["face_palette"] or 0)<.84):
            continue
        e.update(partial_hud=True,shape_constraint="cream_edge",display_only=True)
        hit.update(form_id=None,variant=None,mask_status="visible_core_only",
                   reason="排除下緣按鈕後，多處毛色及輪廓確認，型態未知")
        yield hit


def _blue_intervals(channels,valid,known,top):
    # Crop-local candidates only. Do not infer an entire actor from a
    # lone foot, a claw, a solid blue area or a drop along the screen edge.
    body,dark,light=channels
    bits=valid[::4,::4]&body
    for item in known:
        x,y,r,b=item["box"]
        cv2.rectangle(bits,(x//4-1,(y-top)//4-1),(r//4+1,(b-top)//4+1),0,-1)
    wd=bits.shape[1]
    _,_,stats,centres=cv2.connectedComponentsWithStats(bits)
    visited=[]
    for n in np.argsort(-stats[:,4])[:16]:
        if not n:
            continue
        x,y,w,h,count=stats[n].tolist()
        if count<17 or count>1250 or max(w,h)>82:
            continue
        cx,cy=map(round,centres[n])
        is_side=(x<=1 or x+w>=wd-1) and cy*4+top>195
        under=cy*4+top>682 and (530<cx*4<1310 or cy*4+top>928)
        if not (is_side or under):
            continue
        if any(abs(cx-p)<32 and abs(cy-q)<28 for p,q in visited):
            continue
        region=np.s_[max(cy-33,0):cy+34,max(cx-39,0):cx+40]
        part=bits[region]
        if not (52<=cv2.countNonZero(part)<=1440 and cv2.countNonZero(dark[region]&part)>10
                and cv2.countNonZero(light[region]&part)>25):
            continue
        visited.append((cx,cy))
        yield cx,cy,is_side
        if len(visited)>=4:
            break


def _blue_fits(image,seen,known,ppu):
    step=4
    # Clip matching, including a possible partial silhouette beyond the
    # physical boundary. Evidence and the exported area always stop there.
    sampled=image[::step,::step]
    channels=_band_features(sampled,"214")
    keep=seen[::step,::step]
    observed=keep&channels[0]
    gains=(23.,24.,27.,28.,30.,32.,35.,39.) if not ppu else (ppu*.96,ppu,ppu*1.04)
    for cx,cy,_ in _blue_intervals(channels,seen,known,0):
        base_x,base_y=cx-76,cy-70
        x0,y0=max(0,base_x),max(0,base_y)
        x1,y1=min(cx+76,keep.shape[1]),min(cy+70,keep.shape[0])
        pads=((y0-base_y,cy+70-y1),(x0-base_x,cx+76-x1))
        local=np.pad(observed[y0:y1,x0:x1],pads)
        mask=np.pad(keep[y0:y1,x0:x1],pads)
        peaks=[]
        for view in ('front','side'):
            metric=reference.prediction("214|standard_female",view,1.)
            if not metric or 'pose' not in metric:
                continue
            templates=[r for r in pose.library()[0]if r['species_id']=='214'and r['pose']==view]
            for unit in gains:
                w,h=(round(metric["pose"][k]*unit/(metric["ppu"]*step)) for k in ("width","height"))
                if min(w,h)<16 or max(w,h)>86:
                    continue
                # Only test positions containing the visible seed.
                ax,ay=76-w+1,70-h+1
                roi=np.s_[ay:70+h,ax:76+w]
                vis=mask[roi]
                obs=local[roi]
                amount=cv2.matchTemplate(obs,np.ones((h,w),np.uint8),cv2.TM_CCORR)
                for ref in templates:
                    model=cv2.resize(ref['mask'],(w,h),interpolation=cv2.INTER_NEAREST)
                    for flip,tpl in enumerate((model,cv2.flip(model,1))):
                        count=cv2.matchTemplate(vis,tpl,cv2.TM_CCORR)
                        same=cv2.matchTemplate(obs,tpl,cv2.TM_CCORR)
                        quality=same/np.maximum(1,count+amount-same)
                        portion=count/max(1,cv2.countNonZero(tpl))
                        quality[(same<amount*.81)|(portion<.145)|(portion>.85)]=0
                        _,value,_,(dx,dy)=cv2.minMaxLoc(quality)
                        if value<.69:
                            continue
                        px,py=base_x+ax+dx,base_y+ay+dy
                        purity=float(same[dy,dx]/max(1,amount[dy,dx]))
                        peaks.append((value,float(portion[dy,dx]),purity,px*step,py*step,
                                      w*step,h*step,ref,flip))
        for p in sorted(peaks,key=lambda z:-z[0])[:8]:
            _,_,_,x,y,w,h,_,_=p
            if y<0 or any(pose._seen_overlap((x,y,x+w,y+h),z["box"])>.22 for z in known):
                continue
            candidate=_band_match(image,seen,0,"214",p,edge=True)
            if candidate and all(pose._seen_overlap(candidate['box'],z['box'])<.18 for z in known):
                yield candidate
                break


def _blue_parts(data,visible,fg,side,flip,w,h,area,overlap,clipped):
    b,g,r=[p.astype(np.int16) for p in cv2.split(data)]
    xx=np.arange(fg.shape[1])[None,:]/w
    yy=np.arange(fg.shape[0])[:,None]/h
    if flip:
        xx=1.-xx
    def fraction(region):
        return round(float(np.count_nonzero((fg>0)&region))/area,4)
    mid=fraction((yy>.26)&(yy<.64))
    upper=fraction(yy<.26)
    lower=fraction(yy>.78)
    arm=fraction((abs(xx-.5)>.25)&(yy>.48))
    dark=fraction(r<75)
    light=fraction(r>80)
    if mid<.10 or dark<.07 or light<.23:
        return
    blue=cv2.dilate(fg,np.ones((17,17),np.uint8))&visible
    def marks(condition):
        _,_,stats,centres=cv2.connectedComponentsWithStats(condition&blue)
        for stat,(cx,cy) in zip(stats[1:],centres[1:]):
            if 7<=stat[4]<=.006*w*h:
                yield ((w-1-cx if flip else cx)/w,cy/h)
    irises=[(u,v) for u,v in marks((r>159)&(g>110)&(r-g>10)&(g-b>65))
            if .22<u<.72 and .30<v<.51]
    ivory=list(marks((g>178)&(b>157)&(r>152)&(abs(r-b)<40)&(yy>.42)))
    # A divided side view requires a real crest and a separate plate,
    # plus either the visible eye or a claw below the banner.
    if side:
        eye=any(.23<x<.50 for x,_ in irises)
        claw=any(.12<x<.65 and .56<y<.86 for x,y in ivory)
        if (upper>.10 and mid>.31 and ((eye and overlap>.75) or
                (claw and overlap>.81 and np.count_nonzero(fg[int(.17*h):int(.53*h)])<.2*area))):
            return dict(side_crest=upper,plate=mid,side_eye=eye,side_claw=claw)
        return
    pair=any(.105<u2-u1<.20 and abs(v1-v2)<.042 for u1,v1 in irises for u2,v2 in irises)
    fingers=[(u,v) for u,v in ivory if .68<v<.88 and abs(u-.5)>.32]
    toe=any(v>.87 and .10<u<.90 for u,v in ivory)
    if pair and arm>.095 and overlap>.78 and (upper>.085 or (len(fingers)>=2 and mid>.50)):
        return dict(crest=upper,eyes=len(irises),arm=arm,claws=len(fingers))
    if upper>.39 and arm>.105 and len(fingers)>=2 and mid>.16 and overlap>.75:
        return dict(crest=upper,arm=arm,claws=len(fingers))
    if upper<.01 and mid>.50 and arm>.20 and overlap>.86:
        # Only a very small mouth may remain between the button and bar.
        # Require both distinct upper arms and the red centre at its rim.
        left=fraction((xx<.26)&(yy>.42))
        right=fraction((xx>.74)&(yy>.42))
        mouth=[(x,y)for x,y in marks((r-g>37)&(r-b>38)&(r>165)&(g>68))
               if abs(x-.5)<.055 and .33<y<.55]
        if min(left,right)>.064 and len(mouth)==1:
            return dict(upper_arms=[left,right],mouth=True)
    if (lower>.095 and arm>.14 and len(fingers)>=2 and toe and
            ((clipped and overlap>.81 and mid>.28) or (upper>.16 and overlap>.72))):
        return dict(crest=upper,leg=lower,claws=len(fingers),toe=True,side_clipped=clipped)


def _tail_peaks(image,valid,top,known,ppu):
    # Only unresolved cream foreground at the actual lower controls.
    step=4
    left=400
    keep=valid[::step,left:1440:step]
    patch=image[top::step,left:1440:step]
    if cv2.countNonZero(cv2.inRange(patch,(105,171,193),(211,255,255)))<142:
        return
    a,b,c=_band_features(patch,"38")
    seeds=keep&a
    for q in known:
        x,y,u,v=q["box"]
        cv2.rectangle(seeds,((x-left)//step,(y-top)//step),((u-left)//step,(v-top)//step),0,-1)
    if cv2.countNonZero(seeds&b)<24 or cv2.countNonZero(seeds&c)<110:
        return
    rect=cv2.boundingRect(seeds)
    l=max(0,rect[0]-48)
    r=min(seeds.shape[1],rect[0]+rect[2]+48)
    obs=seeds[:,l:r]
    visible=keep[:,l:r]
    sizes=reference.prediction("38|standard","tail_turn",1.)
    if not sizes:
        return
    models=[q for q in pose.library()[0] if q["species_id"]=="38" and q["pose"]=="tail_turn"]
    candidates=[]
    for scale in ((ppu*.93,ppu,ppu*1.07)if ppu else (22.,23.,25.,28.,31.,34.,37.,40.)):
        w,h=(round(sizes[k]*scale/(sizes['ppu']*step)) for k in ("width","height"))
        if not 18<=w<obs.shape[1] or not 18<=h<obs.shape[0]:
            continue
        count=cv2.matchTemplate(obs,np.ones((h,w),np.uint8),cv2.TM_CCORR)
        for ref in models:
            model=cv2.resize(ref['mask'],(w,h),interpolation=cv2.INTER_NEAREST)
            for flip,tpl in enumerate((model,cv2.flip(model,1))):
                seen=cv2.matchTemplate(visible,tpl,cv2.TM_CCORR)
                shared=cv2.matchTemplate(obs,tpl,cv2.TM_CCORR)
                score=shared/np.maximum(1,count+seen-shared)
                vis=seen/max(1,cv2.countNonZero(tpl))
                score[(vis<.30)|(vis>.97)|(shared<count*.83)]=0
                _,value,_,(x,y)=cv2.minMaxLoc(score)
                if value>=.82:
                    candidates.append((value,float(vis[y,x]),float(shared[y,x]/max(1,count[y,x])),
                                       left+step*(l+x),top+step*y,w*step,h*step,ref,flip))
    yield from sorted(candidates,key=lambda q:-q[0])[:5]
