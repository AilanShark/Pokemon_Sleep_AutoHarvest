"""Contour and interior evidence on cluttered terrain, independent of bubbles."""
from __future__ import annotations
import cv2
import numpy as np
import sleep_texture as texture
import sleep_gallery as gallery


def contours(img, threshold=26):
    # Suppress gradients, not colours. Animated actors have connected
    # outlines and internal boundaries. A forest or a control does too,
    # so a contour alone never resolves a visual identity.
    g=cv2.morphologyEx(img,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    b,g,r=cv2.split(g)
    edges=cv2.inRange(cv2.max(b,cv2.max(g,r)),threshold,255)
    mask=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    components,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in components:
        x,y,w,h=cv2.boundingRect(contour)
        if (min(w,h)<31 or max(w,h)>440 or not .24<w/h<3.8
                or min(x,y)<1 or x+w>=img.shape[1] or y+h>=img.shape[0]):
            continue
        box_size=w*h
        if not .22<abs(cv2.contourArea(contour))/box_size<.93:
            continue
        count=cv2.countNonZero(edges[y:y+h,x:x+w])
        if not .046<count/box_size<.72:
            continue
        support=np.zeros((h,w),np.uint8)
        cv2.drawContours(support,[contour],-1,255,-1,offset=(-x,-y))
        # Estimate the contribution of antialiasing and the edge filter.
        body=cv2.erode(support,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        l,t,u,v=cv2.boundingRect(body)
        if min(u,v)>=20:
            yield x+l,y+t,body[t:t+v,l:l+u]


def _palette(img):
    h,w=img.shape[:2]
    border=np.vstack([a.reshape(-1,3)for a in (img[0:7:2,::3],img[-7::2,::3],img[::3,:7:2],img[::3,-7::2])])
    bg=np.int32(np.median(border,axis=0))
    pal=[bg]
    lo=border.astype('int16')
    residual=np.max(abs(lo-bg),axis=1)
    for j in range(7):
        free=lo[residual>15]
        if len(free)<max(25,len(lo)*.035):
            break
        q=(free[:,0]>>4)*256+(free[:,1]>>4)*16+(free[:,2]>>4)
        common=np.bincount(q).argmax()
        color=np.int32(np.median(free[q==common],axis=0))
        near=np.max(abs(lo-color),axis=1)
        if np.count_nonzero(near<16)<len(lo)*.032:break
        pal.append(color)
        residual=np.minimum(residual,near)
    return pal


def segment(img,pal=None,fine=False):
    h,w=img.shape[:2]
    matte=np.zeros((h,w),np.uint8)
    for color in pal or _palette(img):
        bg=gallery._range(img,color,15 if fine else 20)
        shadow=gallery._range(img,color*.431+37,13 if fine else 14)
        matte|=bg|shadow
    # Visible silhouette prior to template comparison.
    solid=cv2.bitwise_not(matte)
    if not fine:
        solid=cv2.morphologyEx(solid,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    fill=cv2.morphologyEx(solid,cv2.MORPH_CLOSE,np.ones((3,3)if fine else (5,5),np.uint8))
    n,components,rects,_=cv2.connectedComponentsWithStats(fill)
    for k in (np.argsort(-rects[1:,4])+1)[:10]:
        x,y,u,v,a=map(int,rects[k])
        if a<395 or min(u,v)<22 or max(u,v)>390 or a/(u*v)>.945 or min(x,y)<3 or x+u>=w-3 or y+v>=h-3:
            continue
        region=solid[y:y+v,x:x+u].copy()
        region[components[y:y+v,x:x+u]!=k]=0
        yield x,y,region

def _proposals(img):
    """Connected outlines propose windows. Rims estimate *local* terrain."""
    height,width=img.shape[:2]
    if max(height,width)<=500:
        # The same path is used for a preflight owner's crop.
        yield 0,0,img,None
        return
    for x,y,m in contours(img):
        h,w=m.shape
        if min(h,w)<32 or w*h<2160:
            continue
        pad=max(23,min(70,round(max(w,h)*.33)))
        l,t=max(0,x-pad),max(0,y-pad)
        yield l,t,img[t:y+h+pad,l:x+w+pad],(x-l,y-t,w,h)


def _controls(rect):
    from sleep_geometry import HUD_NATIVE,work_box
    x,y,w,h=rect
    for l,t,r,b in map(work_box,HUD_NATIVE[2:]):
        if max(0,min(r,x+w)-max(l,x))*max(0,min(b,y+h)-max(t,y))>.82*w*h:
            return True
    return False


def _known(hits,x,y,w,h):
    # Already identified interior. Adjacent actors and intersecting
    # outlines with separate centres still need their own comparison.
    for q in hits:
        if not q.get("species_id") or q.get("score",0)<.8:
            continue
        l,t,r,b=q["box"]
        if (max(0,min(r,x+w)-max(l,x))*max(0,min(b,y+h)-max(t,y))>=.75*max(w*h,(r-l)*(b-t))
                and x<=q['point'][0]<x+w and y<=q['point'][1]<y+h):
            return True
    return False


def _edge_recovery(img,ppu,prior,world):
    """A higher contrast outline may separate a thin limb from noisy ground.

    Only retain actual colour support. This secondary observation can name
    the helper but cannot authorize complete geometry for the row planner.
    """
    for x,y,m in contours(img,58):
        h,w=m.shape
        if (min(h,w)<28 or w*h<1250 or (world and _controls((x,y,w,h)))
                or _known(prior,x,y,w,h)):
            continue
        crop=img[y:y+h,x:x+w]
        q=texture._assess(crop,m,ppu)
        if not q or q["score"]<.81 or q["evidence"]["interior_mae"]>16:
            continue
        evidence=q["evidence"]
        source=texture.bank()[1][evidence["source_index"]]
        patch=cv2.resize(source[:,::-1] if evidence["mirror"] else source,(w,h))
        delta=np.abs(crop.astype(np.float32)-patch[:,:,:3]*np.float32(evidence["gain"]))
        m[(patch[:,:,3]<110)|(delta.max(axis=2)>43)]=0
        hit=texture._finish(q,m,x,y)
        if hit:
            evidence["ground"]="edge_recovery"
            hit["mask_status"]="visible_core_only"
            hit["reason"]="局部邊緣、內部配色及其他物種比對，僅確認可見部分"
            yield hit


def detect(img,ppu=None,prior=(),*,unresolved=None):
    from sleep_geometry import WORK
    world=img.shape[:2]==WORK[::-1]
    hits=[]
    for l,t,patch,proposal in _proposals(img):
        if proposal:
            x,y,w,h=proposal
            if ((world and _controls((x+l,y+t,w,h))) or _known(prior,x+l,y+t,w,h)):
                continue
        pal=_palette(patch)
        primary=list(_window(patch,pal,proposal,ppu,l,t,False))
        hits.extend(primary)
        if not primary or proposal is None:
            secondary=list(_window(patch,pal,proposal,ppu,l,t,True))
            hits.extend(secondary)
            if (unresolved is not None and proposal and not primary and not secondary):
                # Reuse the transient window and rim already measured here.
                # Only a separate whole-field observation consumes these.
                unresolved.append((l,t,patch,proposal,pal[0]))
    hits.extend(_edge_recovery(img,ppu,[*prior,*hits],world))
    return sorted(hits,key=lambda q:-q['score'])


def _window(patch,pal,proposal,ppu,l,t,fine):
    for x,y,mask in segment(patch,pal,fine):
        h,w=mask.shape
        if proposal:
            u,v,b,c=proposal
            inter=max(0,min(u+b,x+w)-max(x,u))*max(0,min(v+c,y+h)-max(y,v))
            if inter<.29*max(w*h,b*c):
                continue
        hit=texture._assess(patch[y:y+h,x:x+w],mask,ppu)
        if not hit or hit['score']<.80 or hit['evidence']['interior_mae']>17:
            continue
        hit=texture._finish(hit,mask,x+l,y+t)
        if hit:
            hit["evidence"]["ground"]="local_rim"
            hit["evidence"]["fine"]=fine
            yield hit
