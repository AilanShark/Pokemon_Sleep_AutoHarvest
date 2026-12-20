"""Visible standing poses on lit grass or cool stone, without any tap authority."""
from __future__ import annotations

import cv2
import numpy as np

import sleep_gallery as gallery
import sleep_geometry as geo
import sleep_patterns as patterns
import sleep_pose as pose
import sleep_texture as texture


def _support(image, color):
    c = np.float32(color)
    if c.max()-c.min() < 44 or c.max() < 134:
        terrain = gallery._range(image, c, 10)
        shade = gallery._range(image, c*.431+32, 8)
    else:
        # Brighter tips and darker blades often have the same tint. A
        # threshold around one absolute colour leaves thin bridges.
        index = int(np.argmax(c))
        channels = cv2.split(image)
        high = channels[index]
        terrain = cv2.inRange(high, round(.56*c[index]), min(255, round(1.14*c[index])))
        for i, channel in enumerate(channels):
            if i != index:
                expected = cv2.convertScaleAbs(high, alpha=float(c[i]/c[index]))
                terrain &= cv2.inRange(cv2.absdiff(channel, expected), 0, 30)
        shade = gallery._range(image, c*.431+36, 13)
    matte = terrain | shade
    if cv2.countNonZero(matte) >= .30*matte.size:
        return cv2.bitwise_not(matte)


def _parts(mask):
    # Morphology only proposes a component. Its filled-in pixels are
    # not counted as visible anatomy.
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    fill = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(fill)
    for i in (np.argsort(-stats[1:,4])+1)[:3]:
        x,y,w,h,area = map(int, stats[i])
        if (min(w,h) < 26 or area < 610 or area > .965*w*h or min(x,y) < 3
                or x+w >= fill.shape[1]-3 or y+h >= fill.shape[0]-3):
            continue
        support = mask[y:y+h,x:x+w].copy()
        support[labels[y:y+h,x:x+w] != i] = 0
        yield x, y, support


def _uncovered(box, prior, controls):
    return (not any(pose._seen_overlap(box,b) for b in controls)
            and not any(pose._seen_overlap(box,h["box"]) > .14 for h in prior))


def recover(image, prior, ppu, windows=None):
    if image.shape[:2] != geo.WORK[::-1]:
        return []
    hits = []
    controls = tuple(map(geo.work_box, geo.HUD_NATIVE))
    if windows is None:
        windows = ((l,t,img,p,None) for l,t,img,p in patterns._proposals(image))
    for l,t,patch,proposal,background in windows:
        if not proposal:
            continue
        x,y,w,h = proposal
        proposed = (x+l,y+t,x+l+w,y+t+h)
        if (min(w,h)<34 or w*h<2080 or max(w,h)>435 or
                not _uncovered(proposed, [*prior,*hits], controls)):
            continue
        if background is None:
            background = patterns._palette(patch)[0]
        mask = _support(patch, background)
        if mask is None:
            continue
        for u,v,area in _parts(mask):
            hh,ww = area.shape
            box = (l+u,t+v,l+u+ww,t+v+hh)
            # A fragment or a separate helper outside this proposal
            # must not be treated as a match by the extra pass.
            common = max(0,min(x+w,u+ww)-max(x,u))*max(0,min(y+h,v+hh)-max(y,v))
            if (common < .32*max(w*h,ww*hh) or
                    not _uncovered(box,[*prior,*hits],controls)):
                continue
            crop = patch[v:v+hh,u:u+ww]
            result = texture._assess(crop, area, ppu)
            if not result or result["score"] < .81:
                continue
            ev = result["evidence"]
            if (ev["support"] < .78 or ev["interior_mae"] > 16 or ev["silhouette_iou"] < .70):
                continue
            # Verify colour on the actual visible support. Neither an
            # area estimate nor the reference silhouette completes a body.
            source = texture.bank()[1][ev["source_index"]]
            template = cv2.resize(source[:,::-1] if ev["mirror"] else source,(ww,hh))
            delta = np.abs(crop.astype(np.float32) - template[:,:,:3]*np.float32(ev["gain"]))
            area[(template[:,:,3] < 110) | (delta.max(axis=2) > 43)] = 0
            estimate = texture._finish(result, area, l+u, t+v)
            if estimate is None or not _uncovered(estimate["box"], [*prior,*hits], controls):
                continue
            ev.update(shape_constraint="terrain_tint", display_only=True, ground="local_tint",
                      terrain_bgr=[int(q) for q in background])
            estimate.update(reason="已排除地面明暗和陰影，並核實局部配色、身體輪廓與競爭候選",
                            mask_status="visible_core_only")
            hits.append(estimate)
    return hits
