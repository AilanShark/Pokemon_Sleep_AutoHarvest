"""Appearance comparison on separated foreground, including near-duplicate forms.

The search index is the alpha silhouette of the standing variant. The final
comparison uses visible interior colours on both mirror hypotheses, and
competing forms. Bounding-box size alone never enters the score.
"""
from __future__ import annotations

from functools import lru_cache
import base64
import math
import zlib

import cv2
import numpy as np

import sleep_reference as reference
import sleep_gallery as gallery


@lru_cache(1)
def bank():
    source=reference.pack()['textures.json']
    if source['order']!=reference.SHA256['gallery.json']:
        raise ValueError("輪廓索引與配色順序不一致")
    frames=source['items']
    arr=np.stack([np.frombuffer(zlib.decompress(base64.b64decode(f['rgba'])),np.uint8).reshape(40,40,4)
                  for f in frames])
    shapes=arr[:,:,:,3]>=128
    return (frames,arr,shapes,np.array([x['aspect']for x in frames]),shapes.sum(axis=(1,2)))


@lru_cache(1)
def _packed():
    shapes=bank()[2]
    return np.packbits(shapes.reshape(len(shapes),-1),axis=1)


def _intersections(inside,areas):
    # Exact intersection counts via |A xor B|. Keep both orientations and
    # all competing forms, including those with indistinguishable outlines.
    bank_mask=_packed()
    samples=np.packbits(np.stack([inside.ravel(),inside[:,::-1].ravel()]),axis=1)
    # 40×40 bits fit exactly in 25 uint64 words per pose. Count the
    # intersection itself; no nearest-neighbour sort can discard a tied form.
    if hasattr(np, "bitwise_count") and bank_mask.shape[1] % 8 == 0:
        overlap = samples.view(np.uint64)[:, None, :] & bank_mask.view(np.uint64)[None, :, :]
        return np.bitwise_count(overlap).sum(axis=2, dtype=np.int32)
    dist,ix=cv2.batchDistance(samples,bank_mask,cv2.CV_32S,normType=cv2.NORM_HAMMING,K=len(areas))
    xor=np.empty_like(dist)
    np.put_along_axis(xor,ix,dist,1)
    return (areas.astype(np.int32)+int(inside.sum())-xor)//2


def _plausible(tiny,inside,templates):
    # Cheap negative gate on a subsample. Never accepts a candidate or
    # removes a rival from the subsequent full comparison.
    if not len(templates):
        return False
    for image in (templates,templates[:,:,::-1]):
        sub=image[:,2::5,2::5]
        keep=(sub[:,:,:,3]>=238)&inside[None,2::5,2::5]
        a=sub[:,:,:,:3].astype(np.float32)
        b=tiny[None,2::5,2::5]
        area=keep.sum(axis=(1,2))
        gain=np.clip(np.sum(a*b*keep[:,:,:,None],axis=(1,2)) /
                     np.maximum(1.,np.sum(a*a*keep[:,:,:,None],axis=(1,2))),.75,1.12)
        residual=np.abs(a*gain[:,None,None,:]-b)
        similar=(residual.max(axis=3)<42)&keep
        err=(np.minimum(60,residual).mean(axis=3)*keep).sum(axis=(1,2))
        if ((area<8)|((similar.sum(axis=(1,2))>=area*.47)&(err<=area*26))).any():
            return True
    return False


@lru_cache(1)
def _forms():
    table={}
    for i,r in enumerate(gallery._library()[0]):
        key=(r['species_id'],r['variant'])
        table.setdefault(key,[]).append(i)
    return table


def _form_detail(j,tiny,inside,mirror,gain):
    """Require positive evidence on the distinguishing part of an outline.

    An appendage disappearing into the ground is not a female characteristic.
    Compare interior colours or clearly visible protrusions on the same scale.
    """
    rows=gallery._library()[0]
    _,arr,_,aspects,_=bank()
    row=rows[j]
    ref=arr[j]
    observed=tiny[:,::-1] if mirror else tiny
    support=inside[:,::-1] if mirror else inside
    actual=ref[:,:,:3].astype(np.float32)*gain
    ok=support&(ref[:,:,3]>=220)&(np.abs(actual-observed).max(axis=2)<27)
    tests=[]
    for i in _forms()[(row['species_id'],row['variant'])]:
        if i==j:
            continue
        alt=arr[i]
        # Align the interior to prevent a short whisker changing the
        # apparent position of every stripe in the normalized silhouette.
        ratio=aspects[i]/aspects[j]
        if .82<ratio<1.22 and abs(ratio-1)>.025:
            alt=cv2.warpAffine(alt,np.float32([[ratio,0,19.5*(1-ratio)],[0,1,0]]),(40,40))
        other=alt[:,:,:3].astype(np.float32)*gain
        diff=np.abs(actual-other).max(axis=2)
        # Exclude boundary jitter if a single pixel dilation restores it.
        wide=cv2.dilate(alt[:,:,3],np.ones((3,3),np.uint8))
        features=(ref[:,:,3]>=220)&((wide<90)|((alt[:,:,3]>=220)&(diff>=50)))
        distinct=ok&features&((wide<90)|(np.abs(observed-other).max(axis=2)>36))
        positive=int(distinct.sum())
        count=int(features.sum())
        tests.append({"rival_form":rows[i]["form_id"],"visible":positive,"distinct":count})
        # At 40 x 40, a few anti-aliased whiskers or thin gills
        # cannot reliably distinguish a sex. Require a larger visible part.
        if positive<max(26,count*.78):
            return False,tests
    return True,tests


def _assess(img,mask,ppu):
    frames,arr,shapes,aspects,areas=bank()
    rows=gallery._library()[0]
    h,w=mask.shape
    tiny=cv2.resize(img,(40,40),interpolation=cv2.INTER_AREA).astype(np.float32)
    inside=cv2.resize(mask,(40,40),interpolation=cv2.INTER_AREA)>=116
    phase=np.flatnonzero(abs(np.log(aspects/(w/h)))<.31)
    if not len(phase):
        return
    direct,mirror=_intersections(inside,areas)[:,phase]
    match=np.maximum(direct,mirror)
    sim=match/np.maximum(1,areas[phase]+inside.sum()-match)
    order=sim.argsort()[::-1][:30]
    viable=order[sim[order]>=.65]
    if not _plausible(tiny,inside,arr[phase[viable]]):
        return
    ranked=[]
    for i in order:
        if sim[i]<.58:
            break
        j=int(phase[i])
        row=rows[j]
        if ppu and row['width_u'] and row['height_u']:
            ratio=math.hypot(w,h)/(math.hypot(row['width_u'],row['height_u'])*ppu)
            if not .54<=ratio<=1.55:
                continue
        choices=[bool(mirror[i]>direct[i])]
        if abs(float(mirror[i])-float(direct[i]))<areas[j]*.08:
            choices=[False,True]
        best=None
        for flip in choices:
            f=arr[j,:,::-1] if flip else arr[j]
            use=(f[:,:,3]>=238)&inside
            if np.count_nonzero(use)<max(60,areas[j]*(.22 if row['species_id'] in ('738','742','743') else .47)):
                continue
            a=f[:,:,:3][use].astype(np.float32)
            b=tiny[use]
            gain=np.clip((a*b).sum(axis=0)/np.maximum(1.,(a*a).sum(axis=0)),.75,1.12)
            residual=np.abs(b-a*gain)
            support=float(np.mean(np.max(residual,axis=1)<37))
            error=float(residual.mean())
            signal=float(np.mean(np.clip(residual,0,69)))
            score=.52*sim[i]+.24*support+.24*max(0,1-signal/52)
            result=(float(score),j,flip,float(sim[i]),support,error,gain)
            if best is None or best[0]<score:
                best=result
        if best:
            ranked.append(best)
    if not ranked:
        return
    ranked.sort(key=lambda r:-r[0])
    score,j,flip,similarity,support,mae,gain=ranked[0]
    row=rows[j]
    if score<.77 or similarity<.65 or support<.69 or mae>30:
        return
    sid=row['species_id']
    other_sid=next((q for q in ranked if rows[q[1]]['species_id']!=sid),None)
    if other_sid and score-other_sid[0]<.077:
        return
    same=[v for v in ranked if rows[v[1]]['species_id']==sid]
    form=row['form_id']
    alt=next((v for v in same if rows[v[1]]['form_id']!=form),None)
    if similarity<.79 or (alt and score-alt[0]<.039):
        form=None
    known=gallery._library()[1][sid]
    if sid in ('710','711'):
        # The four size forms cannot be named by size alone.
        form=None
    if any(v['form_id']!=row['form_id'] and v['sha256']==row['sha256'] for v in known):
        form=None
    details=[]
    if form and sid!='214' and len({v['form_id']for v in known})>1:
        resolved,details=_form_detail(j,tiny,inside,flip,gain)
        if not resolved or similarity<.86 or mae>13:
            form=None
    if sid=='214':
        from sleep_pose import _horn,library
        form,horn=_horn(mask,library()[2])
    else:
        horn=None
    variant=None
    rivals=[v for v in same if rows[v[1]]['form_id']==row['form_id'] and rows[v[1]]['variant']!=row['variant']]
    if rivals and score>=.83 and support>=.8 and mae<=17:
        alt_score=rivals[0][0]
        v=rivals[0]
        # Per-channel gains can absorb a colour change. Require actual
        # supporting interior evidence and a clearly inferior alternative.
        if score-alt_score>=.037 and v[5]-mae>=6:
            variant=row['variant']
    candidates=[dict(species_id=rows[q[1]]['species_id'],form_id=rows[q[1]]['form_id'],
                 name_zh=rows[q[1]]['name_zh'],score=round(q[0],4))for q in ranked[:5]]
    return dict(status="confirmed",species_id=sid,form_id=form,variant=variant,name_zh=row['name_zh'],
                score=round(score,4),reason='獨立前景、雙向輪廓、內部配色與競爭外觀核對',candidates=candidates,
                evidence=dict(silhouette_iou=round(similarity,4),pose='standing',interior_mae=round(mae,3),
                     support=round(support,4),mirror=flip,gain=np.round(gain,4).tolist(),source_sha256=row['sha256'],horn_iou=horn,form_parts=details,
                     form_gap=round(score-alt[0],4) if alt else None,
                     rival_gap=round(score-other_sid[0],4) if other_sid else None,
                     source_image=row['source'],source_index=j))


def separate(image,ppu=None):
    """Require a visibly uniform periphery and an isolated body before scoring."""
    if min(image.shape[:2])<36:
        return []
    rim=np.concatenate((image[0,::2],image[-1,::2],image[::2,0],image[::2,-1]))
    bg=np.median(rim,axis=0)
    if np.mean(np.max(np.abs(rim-bg),axis=1)<8)<.68:
        return []
    shadow=(bg*110+71*145)/255
    matte=gallery._range(image,bg,25)|gallery._range(image,shadow,13)
    if np.count_nonzero(matte)<matte.size*.35:
        return []
    fg=cv2.bitwise_not(matte)
    bands=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(bands)
    groups=[i for i in range(1,n) if stats[i,4]>=120]
    if not groups:
        return []
    if len(groups)>=1:
        largest=max(int(stats[i,4])for i in groups)
        # Rejoin thin separated appendages only on an otherwise empty crop.
        if sum(int(stats[i,4])>.24*largest for i in groups)==1 and len(groups)<=5:
            groups.append(0)
    output=[]
    for j in sorted(groups,key=lambda k:0 if not k else int(stats[k,4]),reverse=True)[:9]:
        if j==0:
            if output:
                continue
            clean=cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
            x,y,w,h=cv2.boundingRect(clean)
        else:
            x,y,w,h,_=map(int,stats[j])
        if min(w,h)<24 or not (x>0 and y>0 and x+w<fg.shape[1] and y+h<fg.shape[0]):
            continue
        mask=fg[y:y+h,x:x+w].copy()
        if j:
            mask[labels[y:y+h,x:x+w]!=j]=0
        hit=_assess(image[y:y+h,x:x+w],mask,ppu)
        if not hit:
            continue
        hit=_finish(hit,mask,x,y)
        if hit:
            output.append(hit)
    return output


def _finish(hit,mask,x,y):
    h,w=mask.shape
    idx=hit['evidence']['source_index']
    # Independent crop using the solid support. The outer silhouette used
    # to propose a variant is not a model of its shadow, glow or feet.
    defmask=gallery._library()[0][idx]['shape']
    left,top,width,height=bank()[0][idx]['solid_frac']
    if hit['evidence']['mirror']:
        defmask=defmask[:,::-1]
        left=1-left-width
    l,t=max(0,round(left*w)),max(0,round(top*h))
    r,b=min(w,round((left+width)*w)),min(h,round((top+height)*h))
    if min(r-l,b-t)<12:
        return
    support=cv2.resize(defmask,(r-l,b-t),interpolation=cv2.INTER_NEAREST)
    mask=cv2.bitwise_and(mask[t:b,l:r],cv2.dilate(support,np.ones((3,3),np.uint8))*255)
    from sleep_pose import _depth
    depth,cx,cy=_depth(mask)
    if depth<3:
        return
    box=(x+l,y+t,x+r,y+b)
    hit.update(box=box,mask_box=box,point=(x+l+cx,y+t+cy),mask=mask,mask_status="visible_foreground_estimate")
    return hit
