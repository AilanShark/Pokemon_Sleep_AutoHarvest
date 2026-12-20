"""Resolve a wobbling foreground on an already identified Pure Oil bottle.

Only the active final harvest preflight may request this cross-check. Both
positions were accepted independently. No catalogue, mask, sale or search
threshold changes, and the return value is always an existing fresh target.
"""
import math

import numpy as np

import sleep_vision as sv


def _read(view,owner):
    if (not owner or not getattr(view,"camp",False) or view.scene_key!="greengrass_isle"
            or view.scene_status!="CAMP_READY" or not view.hud_verified or view.top_overlay
            or getattr(view,"_verified_by",None) is not owner or view.illumination
            or getattr(view,"_historical_view",False) or not getattr(view,"_preflight_static",None)
            or (view.stage_timing or {}).get("fast_preflight")
            or getattr(view,"_stationary_ref_id",None) is not None
            or view.image is None or view.image.flags.writeable
            or view.image.shape!=(*sv.WORK[::-1],3)):
        return None
    # This field is transferred just once by a full new observation.
    data=getattr(view,"_oil_inspection",None)
    if not data or data[0]!=id(view.image):
        return None
    drops=data[1]
    bottles=[o for o in drops if o.role=="ingredient" and o.label=="pureoil"]
    targets=[t for t in view.targets if t.kind=="ingredient" and t.label=="pureoil"]
    if len(bottles)!=1 or len(targets)!=1:
        return None
    obj,point=bottles[0],targets[0]
    x,y,r,b=obj.box
    w,h=r-x,b-y
    if (not (0<x<r<sv.WORK[0] and 0<y<b<sv.WORK[1]) or not np.isfinite(obj.score) or obj.score<.55
            or not 31<=h<=52 or not .55<=w/h<=.66
            or not x<=obj.point[0]<r or not y<=obj.point[1]<b
            or abs(obj.point[0]-(x+r)/2)>.12*w
            or tuple(sv.native(*obj.point))!=point.point or not sv.tappable(point.point,8)
            or point.alternate or point.bubble
            or not sv.clear_drop_point(view._preflight_static[5],point.point)
            or any(o is not obj and math.dist(o.point,obj.point)<2*h for o in drops)
            or any(t is not point and math.dist(t.point,point.point)<5*h
                   for t in (*view.targets,*view.observed_drops,*view.blocked_sightings))):
        return None
    return point,obj,(obj.point[1]-y)/h


def verify(vision,old,new,target,delta):
    if (target.kind!="ingredient" or target.label!="pureoil" or old is new
            or delta is None or not math.hypot(*delta)<=2):
        return None
    owner=getattr(vision,"_view_owner",None)
    a,b=(_read(v,owner) for v in (old,new))
    if (not a or not b or a[0]!=target or np.shares_memory(old.image,new.image)
            or a[1].box!=b[1].box or abs(a[1].point[0]-b[1].point[0])>1):
        return None
    top,low=sorted((a[2],b[2]))
    if not (.07<=top<=.205 and .54<=low<=.67):
        return None
    x,y,r,bottom=a[1].box
    old_pixels=old.image[y:bottom,x:r]
    new_pixels=new.image[y:bottom,x:r]
    agree=np.max(np.abs(old_pixels.astype(np.int16)-new_pixels),axis=2)<14
    half=(r-x)//2
    # The left glass, rim and cap stay fixed. The narrow moving grass enters
    # from the right. A height match, a single colour or a free nearby slot
    # is insufficient. Never project or average the two input coordinates.
    if (agree.mean()<.70 or agree[:,:half].mean()<.96
            or agree[:,half:].mean()>.92 or agree[:(bottom-y)//5,:].mean()<.73
            or np.ptp(old_pixels[:,:half].astype(np.int16),axis=(0,1)).max()<90):
        return None
    return b[0]
