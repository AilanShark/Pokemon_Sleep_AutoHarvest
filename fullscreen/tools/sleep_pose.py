"""Field pose evidence independent of the existing bubble and harvest tracks.

Input pixels are in the FullScreen work grid. Colour bands generate proposals
only. A proposal needs a coherent pose, separate local details and a margin.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import math

import cv2
import numpy as np

import sleep_reference as reference


POSE_IDS = ("214","213","151","282","38","254")
N = 48


@lru_cache(1)
def _banks():
    # Quantized chroma tests across daylight, warm light and cloud shadow.
    # Each bit is only a seed. Neighbouring bodies are separated below.
    b,g,r = [q.ravel()*4+2 for q in np.indices((64,)*3,dtype=np.int16)]
    shell = ((b>=80)&(b<=194)&(b>r+22)&(b>g+4)&(r>=26)&(g>r-4)&(g>=47)&(b-g<87))
    yellow = (r>=154)&(g>=127)&(b<103)&(r-b>=91)&(r-g<89)&(r>=g-10)
    red = (r>=148)&(g<=119)&(b<=124)&(r-g>=80)&(r-b>=65)
    ivory = (r>=165)&(g>=139)&(r-b>=26)&(g-b>=8)&(b>=117)&(r>=g-4)
    pink = ((r>=141)&(g>=110)&(b>=121)&(r>=g+9)&(r<=g+77)&(r>=b+1)&(r-b<=65)
            &(b>=g-30)&(b<=g+44)&((b>g+1)|(r>=g+13)))
    pink |= (g>=161)&(r>=g+5)&(r>=b+4)&(b>=g-13)&(b<g+13)&(r<g+55)
    mint = ((b>87)&(b<200)&(g>115)&(r>77)&(r<=232)&(g>b+9)&(g>=r-1)
            &(g-b<92)&(g-r<90)&(r-b<84)&(b-r<44))
    dress = ((g>135)&(b>=139)&(r>=136)&(r-b<55)&(b-r<51)&(g-b<53)&(b-g<51)&(r-g<53)&(g-r<36))
    cream = (r>141)&(g>125)&(b>78)&(r>b+21)&(g>b+11)&(r>=g-10)&(g-b<95)
    leaves = (g-b>=23)&(g-r>=24)&(abs(b-r)<=23)&(b>=39)&(r>43)&(g-r<113)&(g-b<118)
    seeds = (b<142)&(r>138)&(g>105)&(r-g>=20)&(g-b>32)
    band = (r>150)&(r-b>59)&(r-g>65)&(b-g>=8)&(b>=51)
    layers = [shell,yellow|red|ivory,pink,mint|dress,cream,leaves|seeds|band]
    out = np.zeros(b.shape,np.uint8)
    for i,mask in enumerate(layers):
        out[mask] |= 1<<i
    out.setflags(write=False)
    return out


def codes(img):
    b,g,r=cv2.split(img)
    k=(b.astype(np.int32)>>2)<<12
    k|=(g.astype(np.int32)>>2)<<6
    k|=r>>2
    return _banks()[k]


def plane(values,sid):
    return cv2.inRange(cv2.bitwise_and(values,1<<POSE_IDS.index(sid)),1,255)


def _component(mask,center=None,bridge=5):
    linked=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(bridge,bridge)))
    n,labels,stats,_=cv2.connectedComponentsWithStats(linked)
    if n<=1:
        return None
    if center is None:
        i=int(np.argmax(stats[1:,4]))+1
    else:
        x,y,w,h=center
        ids=labels[y:y+h,x:x+w]
        hist=np.bincount(ids.ravel(),minlength=n)
        hist[0]=0
        i=hist.argmax()
        if not i or hist[i]<w*h*.07:
            return None
    raw=mask.copy()
    raw[labels!=i]=0
    return raw


def _signature(mask):
    return (cv2.resize(mask,(N,N),interpolation=cv2.INTER_AREA)>112).astype(np.uint8)


def _local(sid, image, mask):
    """Additional local appearance tests. Shadows and particle colours are not features."""
    h,w=mask.shape
    b,g,r=[p.astype(np.int16)for p in cv2.split(image)]
    m=mask>0
    def area(part):
        return round(np.count_nonzero(m&part)/max(1,np.count_nonzero(m)),4)
    yy=np.arange(h)[:,None]
    if sid=="213":
        red=area((r-g>85)&(g<128)&(yy>h*.25))
        body=area((r-b>=96)&(g>=130))
        neck=area((r-b>=90)&(g>=125)&(yy<h*.46))
        return (.068<red<.57 and body>.21 and neck>.039),dict(red_shell=red,yellow=body,neck=neck)
    if sid=="151":
        warm=area((r-g>11)&(r-b>3))
        tissue=area((r-g>12)&(b-g>=-22)&(b-g<=33))
        return (warm>.27 and tissue>.19),dict(warm_core=warm,pink_support=tissue)
    if sid=="282":
        head=area((g>b+13)&(g>=r-3)&(yy<h*.48))
        skirt=area((b>161)&(r>168)&(g>157)&(yy>=h*.45))
        return (head>.045 and skirt>.245),dict(mint_head=head,dress=skirt)
    if sid=="214":
        shell=area((b-r>24)&(g-r>6))
        ventral=area((b-g>=17)&(b-r>40)&(yy>h*.32))
        return (shell>.57 and ventral>.046),dict(shell=shell,lower_plate=ventral)
    if sid=="254":
        green=area((g-b>=30)&(g-r>30)&(abs(b-r)<24))
        yellow=area((b<136)&(r>143)&(g>107)&(r-g>18)&(g-b>35)&(yy<h*.68))
        red=area((r-b>60)&(r-g>65)&(b-g>8)&(b>52)&(yy>h*.33))
        return (green>.43 and yellow>.009 and red>.003),dict(leaves=green,seeds=yellow,belly=red)
    if sid=="38":
        fur=area((r-b>31)&(g-b>=20))
        return fur>.55,dict(cream_coat=fur)
    return False,{}


def _shape(mask,templates):
    tiny=_signature(mask)
    overlap=np.maximum(np.sum(templates&tiny,axis=(1,2)),np.sum(templates&tiny[:,::-1],axis=(1,2)))
    return overlap/np.maximum(1,templates.sum(axis=(1,2))+tiny.sum()-overlap)


def _horn(mask, shapes):
    tiny=_signature(mask)[:10,15:33]
    scores={}
    for name,m in shapes.items():
        q=m[:10,15:33]
        scores[name]=max(round(float((tiny&z).sum()/max(1,(tiny|z).sum())),4) for z in (q,q[:,::-1]))
    a,b=sorted(scores,key=scores.get,reverse=True)[:2]
    return (a if scores[a]>.64 and scores[a]-scores[b]>.12 else None),scores


def _depth(mask):
    d=cv2.distanceTransform(cv2.copyMakeBorder(mask,1,1,1,1,cv2.BORDER_CONSTANT,value=0),cv2.DIST_L2,3)[1:-1,1:-1]
    _,depth,_,(x,y)=cv2.minMaxLoc(d)
    return depth,x,y


@lru_cache(1)
def library():
    import sleep_gallery as gallery
    groups=gallery._library()[1]
    rows=[]
    for x in reference.pack()["poses.json"]:
        q=np.unpackbits(np.frombuffer(base64.b64decode(x["pattern"]),np.uint8)).reshape(N,N)
        l,t,r,b=x["box_reference"]
        rows.append(dict(x,aspect=(r-l)/(b-t),mask=q))
    shapes=np.stack([e['mask']for e in rows])
    horns={e["form_id"]:e['shape']for e in groups['214'] if e['variant']=='normal'}
    return rows,shapes,horns


def _relative_support(sid,im,mask):
    """Compare independent colour modes and the neutral face palette.

    Palette agreement is supporting evidence. Neither it nor the model size
    can substitute for a pose/shape and occupation test.
    """
    import sleep_gallery as gallery
    rows=gallery._library()[1][sid]
    r=next(x for x in rows if x['variant']=='normal' and x['form_id']=='standard')
    pixels=im[::3,::3][mask[::3,::3]!=0].astype(np.float32)
    if not pixels.size:
        return 0.,None,None
    if len(pixels)>300:
        pixels=pixels[::int(math.ceil(len(pixels)/300))]
    # A compact set of colour transforms includes warm and cool field lighting.
    gains=np.array([[1,1,1],[.94,.95,.98],[.84,.96,1.12],[.95,.87,.97],
                    [.86,.9,.89],[.77,.79,.82],[.8,.72,.79],[.69,.76,.91],
                    [.65,.77,.93],[.94,.84,.92],[.82,.88,.93]],np.float32)
    plate=r['colors'][:8]
    choices=np.clip(plate[None,:,:]*gains[:,None,:],0,255)
    # Prefer corroboration of multiple dominant colours over a few outliers.
    sample=pixels[::max(1,len(pixels)//36)]
    dist=((sample[:,None,None,:]-choices[None,:,:,:])**2).sum(axis=-1).min(axis=-1)
    gain=gains[int(np.argmin(np.minimum(dist,1600.).mean(axis=0)))]
    def colour_score(values,limit,query):
        if not len(query):
            return None
        d=cv2.batchDistance(query,np.ascontiguousarray(np.clip(values*gain,0,255),dtype=np.float32),
                            cv2.CV_32F,normType=cv2.NORM_L2,K=1)[0]
        return round(float(np.mean(d<=limit)),4)
    support=colour_score(r['colors'],29,pixels)
    face=r.get('face')
    face_match=None
    if face:
        head_h=max(2,round(mask.shape[0]*.47))
        face_pixels=im[:head_h:3,::3][mask[:head_h:3,::3]!=0].astype(np.float32)
        face_match=colour_score(np.float32(face['colors'])[:,:3],34,face_pixels)
    alt=next((x for x in rows if x['variant']=='shiny' and x['form_id']=='standard'),None)
    other=colour_score(alt['colors'],29,pixels) if alt else None
    return support,face_match,other


def _floating_floor(image,box,core):
    """A separate dark terrain projection may adjust the *gap* only."""
    l,t,r,b=box
    w,h=r-l,b-t
    x=int(core[0])
    left=max(0,x-round(.65*w))
    right=min(image.shape[1],x+round(.65*w))
    y1=min(image.shape[0],b+round(h*.8))
    if y1-b<12 or right-left<28:
        return
    bgr=image[b:y1,left:right]
    blue,green,red=[p.astype(np.int16)for p in cv2.split(bgr)]
    vegetation=(green>red+23)&(green>blue+22)
    if np.count_nonzero(vegetation)<vegetation.size*.32:
        return
    level=float(np.percentile(green[vegetation],76))
    dark=((green<level*.74)&(green>level*.25)&vegetation).astype('uint8')
    n,lab,stats,means=cv2.connectedComponentsWithStats(cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)))
    found=[]
    for k in range(1,n):
        a,c,u,v,total=stats[k]
        if not (.17*w<u<1.04*w and .08*h<v<.64*h and .035*w*h<total<.36*w*h):
            continue
        xx,yy=means[k]
        if abs(xx+left-core[0])<.37*w and yy<h*.58 and c+v<y1-b-1 and a>0 and a+u<right-left:
            found.append((int(left+round(xx)),int(b+round(yy))))
    if len(found)==1:
        return found[0]


def _visible_gown(im,mask,origin,ppu,templates,shapes):
    """Treat OCR panels as missing data, never as the skirt or a touch area."""
    import sleep_geometry as geo
    if not ppu:
        return None
    x,y=origin
    h,w=mask.shape
    if not 3.62*ppu <= w <= 6.57*ppu:
        return None
    valid=np.ones_like(mask)
    for rect in (geo.HUD_NATIVE[2],geo.HUD_NATIVE[3],*geo.HUD_NATIVE[4:]):
        l,t,r,b=geo.work_box(rect)
        cv2.rectangle(valid,(l-x,t-y),(r-x,b-y),0,-1)
    if valid.mean()>.96 or valid.mean()<.46:
        return None
    trimmed=mask.copy()
    trimmed[valid==0]=0
    x0,y0,w0,h0=cv2.boundingRect(trimmed)
    if y0>5 or h0<ppu*3.8 or cv2.countNonZero(trimmed)<ppu**2*4:
        return None
    top=trimmed[:max(5,round(1.52*ppu))]
    moments=cv2.moments(top,binaryImage=True)
    if moments['m00']<.55*ppu**2:
        return None
    mid=round(moments['m10']/moments['m00'])
    pairs=[]
    # Infer the template origin from the visible head. Do not recenter on
    # the adjacent white control. Only observed body pixels survive.
    for uw in (4.85,5.5):
        dest_w=round(uw*ppu)
        origin_x=mid-dest_w//2
        for n in [round(ppu*k) for k in (6.6,6.85,7.1)]:
            if h>n*1.35 or h<n*.61:
                continue
            area=np.zeros((n,dest_w),np.uint8)
            vis=np.zeros_like(area)
            lo,hi=max(0,origin_x),min(w,origin_x+dest_w)
            if lo>=hi:
                continue
            region=np.s_[:min(h,n),lo-origin_x:hi-origin_x]
            area[region]=trimmed[:min(h,n),lo:hi]
            vis[region]=valid[:min(h,n),lo:hi]
            tiny=_signature(area)
            visible=cv2.resize(vis,(N,N),interpolation=cv2.INTER_NEAREST)
            for bank in [shapes,shapes[:,:,::-1]]:
                known=bank&visible[None,:,:]
                overlap=np.sum(known&tiny,axis=(1,2))
                union=known.sum(axis=(1,2))+tiny.sum()-overlap
                scores=overlap/np.maximum(1,union)
                for j,row in enumerate(templates):
                    if row['species_id']!='282':
                        continue
                    diff=abs(math.log((dest_w/n)/row['aspect']))
                    pairs.append((float(scores[j])-.26*diff,float(scores[j]),j))
    if not pairs:
        return None
    best=max(pairs)
    if best[0]<.62:
        return None
    return trimmed,(best[0],best[1],templates[best[2]])


def _choose(im,mask,sid,origin,ppu):
    templates,shapes,horns=library()
    h,w=mask.shape
    if min(w,h)<19 or not .23<w/h<3.2 or not .13<cv2.countNonZero(mask)/(w*h)<.94:
        return
    valid,local=_local(sid,im,mask)
    if not valid:
        return
    overlaps=_shape(mask,shapes)
    ranked=[]
    for q,sim in zip(templates,overlaps):
        aspect=abs(math.log((w/h)/q['aspect']))
        ranked.append((float(sim)-min(.26,.28*aspect),float(sim),q))
    ranked.sort(key=lambda x:-x[0])
    best,sim,match=next(x for x in ranked if x[2]['species_id']==sid)
    rival=next(x for x in ranked if x[2]['species_id']!=sid)
    clipped=False
    if sid=='151' and .48<w/h<.81 and best<.58 and local["pink_support"]>.63:
        # A translucent leaf can cut off the tail. Align the visible head
        # and torso instead of fabricating its missing tip or a larger box.
        head=mask[:round(.47*h)]
        depth,xh,yh=_depth(head)
        if depth>.11*h:
            u=round(h*.86)
            alignment=[]
            for x0 in (round(xh-u*.5),round(xh-u*.44),round(xh-u*.56)):
                padded=np.zeros((h,u),np.uint8)
                a,z=max(0,x0),min(w,x0+u)
                if z<=a:
                    continue
                padded[:,a-x0:z-x0]=mask[:,a:z]
                for j,s in enumerate(_shape(padded,shapes)):
                    if templates[j]['species_id']=='151' and templates[j]['pose']=='front':
                        alignment.append((float(s),j))
            if alignment:
                s,j=max(alignment)
                if s>.68 and s>best:
                    best,sim,match=s-.04,s,templates[j]
                    clipped=True
    if sid=='282' and (best<.64 or best-rival[0]<.08):
        result=_visible_gown(im,mask,origin,ppu,templates,shapes)
        if result:
            mask,(best,sim,match)=result
            clipped=True
            valid,local=_local(sid,im,mask)
            if not valid:
                return
    if best<({'151':.45,'213':.57,'214':.48,'282':.49,'38':.69,'254':.52}[sid]) or best-rival[0]<.04:
        return
    pose=match['pose']
    expected=reference.prediction(sid+'|'+match['form_id'],pose,1.)
    size_ratio=None
    if ppu and expected:
        pred=expected.get('pose',expected)
        a=w*expected['ppu']/(pred['width']*ppu)
        d=h*expected['ppu']/(pred['height']*ppu)
        if not (.42<a<1.67 and .48<d<1.55):
            return
        size_ratio=(round(a,4),round(d,4))
    support,face,other=_relative_support(sid,im,mask)
    if support<.48:
        return
    if sid=='151' and (support<.67 or face is None or face<.39):
        return
    if sid=='38' and (support<.78 or other is None or support-other<.15):
        return
    depth,cx,cy=_depth(mask)
    if depth<3.5:
        return
    form=match['form_id']
    if sid=='214':
        form,horn=_horn(mask,horns) if pose=='front' else (None,None)
        local["horn_iou"]=horn
    variant="normal" if support>.77 and other is not None and support-other>.35 else None
    x,y=map(int,origin)
    if clipped:
        l,t,w,h=cv2.boundingRect(mask)
        mask=mask[t:t+h,l:l+w].copy()
        x,y=x+l,y+t
        cx,cy=cx-l,cy-t
    box=(x,y,x+w,y+h)
    name=reference.index()[sid+'|standard']['name_zh_tw']
    evidence=dict(pose_source_sha256=match['sha256'],calibration=match['source'],pose=pose,partial_hud=clipped,
                  silhouette_iou=round(sim,4),alternative=rival[2]['species_id'],
                  margin=round(best-rival[0],4),body_palette=support,face_palette=face,
                  shiny_palette=other,local=local,scale_ratio_xy=size_ratio)
    score=round(.68*best+.32*support,4)
    return dict(species_id=sid,name_zh=name,form_id=form,variant=variant,status="confirmed",score=score,
                reason="實景姿態、局部特徵、輪廓與配色相符",candidates=[dict(species_id=sid,name_zh=name,score=score)],
                evidence=evidence,box=box,mask=mask,mask_box=box,point=(x+cx,y+cy),mask_status="visible_color_support")


def detect(image,ppu=None,roi=None):
    """Whole-field candidate search or a local repeat on the current work image."""
    if roi is not None:
        x0,y0,x1,y1=roi
        x0,y0=max(0,x0),max(0,y0)
        frame=image[y0:y1,x0:x1]
    else:
        x0=y0=0
        frame=image
    if min(frame.shape[:2])<26:
        return []
    stride=2 if roi else 3
    coarse=codes(frame[::stride,::stride])
    hits=[]
    for sid in POSE_IDS:
        mask=plane(coarse,sid)
        if cv2.countNonZero(mask)<75:
            continue
        linked=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        _,_,stats,_=cv2.connectedComponentsWithStats(linked)
        for xx,yy,ww,hh,total in stats[1:].tolist():
            if (total<65 or min(ww,hh)<7 or not .29<ww/hh<2.98 or total/(ww*hh)>.98
                    or max(ww,hh)*stride>550 or min(ww,hh)*stride<30):
                continue
            x,y,w,h=(a*stride for a in (xx,yy,ww,hh))
            # Exclude tiny confetti and oversized surfaces before pixel work.
            # Wide tolerances keep walking poses and partial bodies available.
            scale=ppu if ppu is not None and ppu>0 else 31.
            low_x,low_y,high_x,high_y={
                "214":(1.9,2.1,10.,9.4), "213":(2.1,1.9,7.,6.),
                "151":(1.1,1.4,8.,5.7), "282":(1.5,3.0,8.5,10.5),
                "38":(2.4,3.,9.,10.), "254":(3.,3.,12.,11.)}[sid]
            if not (low_x*scale<=w<=high_x*scale and low_y*scale<=h<=high_y*scale):
                continue
            if not (.115<=total/(ww*hh)<=.965):
                continue
            if sid=="282" and w>h*1.24:
                continue
            if sid=="38" and not .57<w/h<1.5:
                continue
            pad=max(9,round(max(w,h)*.15))
            l,t=max(0,x-pad),max(0,y-pad)
            im=frame[t:y+h+pad,l:x+w+pad]
            m=_component(plane(codes(im),sid),(x-l,y-t,w,h),9 if sid=="254" else (7 if sid in ("213","282","214","151") else 5))
            if m is None:
                continue
            a,b,u,v=cv2.boundingRect(m)
            hit=_choose(im[b:b+v,a:a+u],m[b:b+v,a:a+u].copy(),sid,(x0+l+a,y0+t+b),ppu)
            if hit is None and sid=="214" and w>=95 and h>=90:
                narrow=_component(plane(codes(im),sid),(x-l,y-t,w,h),3)
                if narrow is not None:
                    a,b,u,v=cv2.boundingRect(narrow)
                    hit=_choose(im[b:b+v,a:a+u],narrow[b:b+v,a:a+u].copy(),sid,(x0+l+a,y0+t+b),ppu)
            if hit:
                if sid=="151":
                    hit['ground']=_floating_floor(image,hit['box'],hit['point'])
                hits.append(hit)
    return hits


def _seen_overlap(a,b):
    l,t,r,z=a
    x,y,u,v=b
    return max(0,min(r,u)-max(x,l))*max(0,min(z,v)-max(t,y))/max(1,min((r-l)*(z-t),(u-x)*(v-y)))


def interrupted_by_hud(image,hits,ppu):
    """Additional masked pose comparison for partly visible bodies.

    Only real foreground outside the fixed panels contributes. Neither the
    projected template nor the hidden portion is reported as body geometry.
    """
    import sleep_geometry as geo
    if image.shape[:2]!=geo.WORK[::-1]:
        return []
    templates,shapes,_=library()
    step=4
    sample=image[::step,::step]
    bits=codes(sample)
    mask=np.ones(sample.shape[:2],np.uint8)
    for rect in geo.HUD_NATIVE[2:]:
        x,y,u,v=geo.work_box(rect)
        cv2.rectangle(mask,(x//step,y//step),(u//step,v//step),0,-1)
    output=[]
    # Localize from chroma anchors, then require multiple local colours and
    # similarity to the actual visible head, arms or legs.
    for sid,landmark in (("282","front"),("214","front")):
        if sid=='282':
            b,g,r=[v.astype(np.int16)for v in cv2.split(sample)]
            seeds=(((g-b>9)&(g-r>=-1)&(g-r<87)&(b>87)&(b<200)&(g>114)
                    &(r>77)&(r-b<84)&(b-r<44))&(mask>0)).astype(np.uint8)
        else:
            seeds=plane(bits,sid)&mask
        n,lab,stats,_=cv2.connectedComponentsWithStats(seeds)
        models=[(k,q)for k,q in enumerate(templates) if q['species_id']==sid and q['pose']==landmark]
        for j in np.argsort(-stats[:,4])[1:15]:
            a,c,nw,nh,area=map(int,stats[j])
            if area<42 or min(nw,nh)<4 or max(nw,nh)>75:
                continue
            left,top,sw,sh=a*step,c*step,nw*step,nh*step
            if not 440<=left<=1310 or (top>258 and top<667):
                continue
            inside=(left,top,left+sw,top+sh)
            if any(q['species_id']==sid and _seen_overlap(inside,q['box'])>.72 and
                   not q['evidence'].get('partial_hud') and q['evidence'].get("silhouette_iou",0)>.76
                   for q in hits+output):
                continue
            if sid=='282':
                if top<605 or nh<8 or area<70:
                    continue
                yy,xx=np.where(lab[c:c+min(nh,11),a:a+nw]==j)
                if len(xx)<26:
                    continue
                center=round(a+np.median(xx))
            else:
                center=a+nw//2
            best=None
            scales=(float(ppu),)if ppu else (23.3,28.2,32.4,36.45)
            if sid=='282' and ppu is None:
                scales=(32.4,28.2,36.45)
            observed=(plane(bits,sid)&mask)
            for unit in scales:
                width,height=(4.86,6.81)if sid=='282' else (6.81,5.52)
                w,h=round(width*unit/step),round(height*unit/step)
                if not .12*w<=nw<=1.35*w or nh>h*1.12:
                    continue
                pad=5 if sid=='282'else 9
                x=max(0,center-w//2-pad)
                y=max(0,c-(3 if sid=='282'else round(.69*h)))
                u=min(mask.shape[1],center+(w+1)//2+pad)
                v=min(mask.shape[0],c+h+3)
                visible=mask[y:v,x:u]
                crop=observed[y:v,x:u]
                if u-x<w or v-y<h or int(np.sum(visible==0))<=30:
                    continue
                counts=cv2.matchTemplate(crop,np.ones((h,w),np.uint8),cv2.TM_CCORR)
                for k,template in models[:3]:
                    base=cv2.resize(shapes[k],(w,h),interpolation=cv2.INTER_NEAREST)
                    for flip in (False,True):
                        model=cv2.flip(base,1) if flip else base
                        seen=cv2.matchTemplate(visible,model,cv2.TM_CCORR)
                        intersection=cv2.matchTemplate(crop,model,cv2.TM_CCORR)
                        iou=intersection/np.maximum(1,counts+seen-intersection)
                        fraction=seen/max(1,float(model.sum()))
                        iou[(fraction<.42)|(fraction>.982)]=0
                        _,score,_,(dx,dy)=cv2.minMaxLoc(iou)
                        if score>.52 and (best is None or score>best[0]):
                            best=(score,x+dx,y+dy,w,h,model,template)
            if not best:
                continue
            score,x,y,w,h,model,ref=best
            l,t=x*step,y*step
            patch=image[t:t+h*step,l:l+w*step]
            valid=cv2.resize(mask[y:y+h,x:x+w],patch.shape[1::-1],interpolation=cv2.INTER_NEAREST)
            contour=cv2.resize(model,patch.shape[1::-1],interpolation=cv2.INTER_NEAREST)
            actual=plane(codes(patch),sid)
            actual[(valid==0)|(cv2.dilate(contour,np.ones((7,7),np.uint8))==0)]=0
            good,detail=_local(sid,patch,actual)
            if not good:
                continue
            support,face,alt=_relative_support(sid,patch,actual)
            if support<.7 or (face is not None and face<.48):
                continue
            # Low-overlap blue silhouettes also occur at the HUD edge in
            # rock and plant clusters. Check the independent face colours
            # when exposed, even if the overall shell palette was plausible.
            if sid=="214" and score<.74:
                blue,green,red=[ch.astype(np.int16) for ch in cv2.split(patch)]
                plate=((blue>125)&(green>92)&(red>50)&(blue-red>49)&(green-red>20)
                       &(blue-green>12)&(blue<208))
                lit=np.count_nonzero(plate&(actual!=0))/max(1,cv2.countNonZero(actual))
                # A floor gradient can resemble the average shell palette
                # after masking. Require real plate pixels before accepting.
                if lit<.26 or support<.94 or (face is not None and face<.89):
                    continue
                detail["plate_support"]=round(float(lit),4)
            dx,dy,w0,h0=cv2.boundingRect(actual)
            if w0<w*step*.35 or h0<h*step*.33:
                continue
            box=(l+dx,t+dy,l+dx+w0,t+dy+h0)
            if any(_seen_overlap(box,e['box'])>.51 for e in output):
                continue
            depth,cx,cy=_depth(actual)
            if depth<4:
                continue
            name=reference.index()[sid+'|standard']['name_zh_tw']
            evidence=dict(silhouette_iou=round(score,4),calibration=ref['source'],pose=landmark,
                          pose_source_sha256=ref['sha256'],partial_hud=True,body_palette=support,
                          face_palette=face,shiny_palette=alt,local=detail)
            output.append(dict(species_id=sid,name_zh=name,form_id=None,variant=None,status="confirmed",
                score=round(score,4),reason="遮擋外的實景輪廓、局部色群與結構核對",evidence=evidence,
                candidates=[dict(species_id=sid,name_zh=name,score=round(score,4))],
                mask=actual[dy:dy+h0,dx:dx+w0].copy(),mask_box=box,box=box,point=(l+cx,t+cy),
                mask_status="visible_core_only"))
    return output
