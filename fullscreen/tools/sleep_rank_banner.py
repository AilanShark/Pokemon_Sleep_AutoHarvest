"""Native FullScreen rank-up banner. Only a fully verified, unique OK is actionable."""
from functools import lru_cache
import hashlib
import cv2
import numpy as np
import patrol_guard as guard

ASSETS = guard.DATA / "datasets" / "fs_v25a"
ROI = {
    "text": (1680,1225,2160,1310,"28c157a227146aced3a3bb1477a0a175a141466afc41a48bbd407fe5fba47449"),
    "diamonds": (1070,1045,1508,1174,"df428370ee6422f244c74c10d79a774a2883c6a68ae248943a358b27910f19b4"),
    "ok": (1865,1630,1975,1710,"c5b608282a5b2b3da2cce62db60b9be7fcd6e834b7ec608d6851180d903cf78f"),
}


@lru_cache(maxsize=3)
def template(key):
    raw = (ASSETS / ("rank_"+key+".png")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROI[key][-1]:
        raise guard.GuardError("RULES_CHANGED：升級橫幅辨識素材雜湊不符")
    return cv2.imdecode(np.frombuffer(raw, np.uint8), 1)


def measure(n):
    """Return (page candidate, safe point or None, diagnostics). No OCR or frame cache."""
    if not isinstance(n, np.ndarray) or n.shape != (2400,3840,3):
        return False, None, {}
    # Uniform orange on BOTH sides. Never fall through to generic OK on partial match.
    band = n[835:1425:8,::8]
    orange = cv2.inRange(band,(65,98,235),(108,146,255))
    sides = [float(np.mean(m>0)) for m in (orange[:,:120],orange[:,-120:])]
    stats = {"orange": [round(v,4) for v in sides]}
    if max(sides) < .80:
        return False, None, stats
    for key,(x,y,r,b,_) in ROI.items():
        patch = n[y:b,x:r]
        ref = template(key)
        stats[key] = round(float(cv2.matchTemplate(patch,ref,cv2.TM_CCOEFF_NORMED)[0,0]),5)
        stats[key+"_diff"] = round(float(cv2.absdiff(patch,ref).mean()),3)
    # The upper and lower game are darkened. Reject sheets and bright overlays,
    # a missing ball crest, an obstructed label, or multiple possible actions.
    shade = np.vstack((n[:540:8,::8],n[1810::8,::8]))
    stats["bright"] = round(float(np.mean(shade.max(axis=2)>165)),5)
    crest = n[688:905,1820:2020]
    stats["crest"] = round(float(np.mean(crest.min(axis=2)>200)),4)
    green = cv2.inRange(n[1490:],(40,135,0),(180,255,115))
    contours,_ = cv2.findContours(green,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes = [(x,y+1490,w,h) for x,y,w,h in map(cv2.boundingRect,contours) if w>=200 and h>=60]
    stats["buttons"] = boxes
    if (min(sides)<.975 or stats["bright"]>.025 or not .25 <= stats["crest"] <= .88
            or any(stats[k]<.965 or stats[k+"_diff"]>6 for k in ROI) or len(boxes)!=1):
        return True, None, stats
    x,y,w,h=boxes[0]
    if (abs(x-1622)>5 or abs(y-1592)>5 or abs(w-596)>6 or abs(h-151)>5
            or np.mean(green[y-1490+18:y-1490+h-18,x+40:x+w-40]>0)<.94):
        return True, None, stats
    return True,(x+w//2,y+h//2),stats

