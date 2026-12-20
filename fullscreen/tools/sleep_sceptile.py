"""Display evidence for a moving Sceptile on similarly coloured grass."""
from __future__ import annotations

import base64
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

import sleep_gallery as gallery
import sleep_geometry as geo
import sleep_pose as pose
import sleep_reference as reference


@lru_cache(2)
def _outline(stance):
    example, = [r for r in reference.pack()["gallery.json"]["edge_evidence"]["heads"]
                if r["stance"] == stance and r["species_id"] == "254"]
    w, h = example["size"]
    data = np.unpackbits(np.frombuffer(base64.b64decode(example["mask"], validate=True), np.uint8))
    return data[:w*h].reshape(h, w), example["source"]


def _evidence(patch, support, row, gain):
    # Work with separate observed body, dark foliage, seeds, lips and belly.
    # Exclude shadows, flowers outside the body and any removed UI pixels.
    pal = gallery._palette(row, gain, True)
    h, w = support.shape
    area = cv2.countNonZero(support)
    if not (.22*w*h < area < .66*w*h):
        return
    def hue(index):
        return gallery._range(patch, pal[index], 10) & support
    def center(bit):
        raw = cv2.moments(bit, binaryImage=True)
        n = max(1., raw["m00"])
        return raw["m10"]/(w*n), raw["m01"]/(h*n)
    green, tail, gold, belt = (hue(i) for i in (0, 1, 4, 5))
    if (cv2.countNonZero(green) < .22*area or cv2.countNonZero(tail) < .12*area
            or cv2.countNonZero(gold) < .012*area):
        return
    gx, gy = center(green)
    tx, ty = center(tail)
    if abs(tx-gx) < .24 or not .29 < gy < .72 or not .26 < ty < .8:
        return
    # Orient the local tests from the observed dark tail, not by team slot.
    def toward_tail(x):
        return x if tx > gx else 1.-x
    _, _, bounds, centers = cv2.connectedComponentsWithStats(gold)
    marks = []
    for (_, _, u, v, n), (x, y) in zip(bounds[1:].tolist(), centers[1:].tolist()):
        if (.04*w < u < .095*w and .035*h < v < .14*h
                and .43*u*v < n < .94*u*v and .0026*area < n < .019*area):
            marks.append((toward_tail(x/w), y/h))
    if not 3 <= len(marks) <= 6:
        return
    from sleep_partial import _band_features
    _, iris, red = _band_features(patch, "254")
    red = red & (cv2.dilate(support, np.ones((9,9), np.uint8)) != 0)
    _, _, lips, points = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    mouths = []
    for (x,y,u,v,n), (cx,cy) in zip(lips[1:].tolist(), points[1:].tolist()):
        if (.042*w < u < .145*w and .016*h < v < .095*h and
                .0017*area < n < .013*area and .19 < cy/h < .35):
            mouths.append((toward_tail(cx/w), x,y,u,v,n))
    if len(mouths) != 1:
        return
    xpos, x, y, u, v, n = mouths[0]
    side = xpos < .16
    if side:
        # A side profile needs an actual narrow eye directly over the
        # coloured lip and a dark pupil, independently of the dorsal seeds.
        start = max(0, y-round(.055*h))
        eye = iris[start:y, x:x+u]
        data = patch[start:y, x:x+u]
        if not data.size or u < 2.05*v or not .08*eye.size < eye.sum() < .36*eye.size:
            return
        b, g, r = (ch.astype(np.int16) for ch in cv2.split(data))
        if np.count_nonzero((g < 146) & (r < 164) & (b < 115) & (g-b < 90)) < 2:
            return
    else:
        bx, by = center(belt)
        if (not .16 < xpos < .46 or not .23 < toward_tail(bx) < .57 or
                not .51 < by < .78 or cv2.countNonZero(belt) < .013*area):
            return
    # A diagonal three-seed row must agree with the head orientation.
    for (x0,y0),(x1,y1),(x2,y2) in combinations(sorted(marks, key=lambda p:p[1]), 3):
        if (.2 < x0 < .55 and .20 < y0 < .41 and .36 < y2 < .68
                and .018 < x1-x0 < .136 and .015 < x2-x1 < .14
                and .038 < y1-y0 < .195 and .038 < y2-y1 < .195
                and .11 < y2-y0 < .36 and .042 < x0-xpos < .31):
            break
    else:
        return
    stance = "side" if side else "front"
    model, source = _outline(stance)
    template = cv2.resize(model, (w,h), interpolation=cv2.INTER_NEAREST)
    obs = support > 0
    iou = max(float(np.count_nonzero(obs & m)/max(1,np.count_nonzero(obs | m)))
              for m in (template, np.fliplr(template)))
    if iou < .405:
        return
    body, face, shiny = pose._relative_support("254",patch,support)
    if (body < .90 or shiny is None or body-shiny < .6 or face is None
            or face < (.82 if side else .48)):
        return
    contest = gallery._colour_rivals(patch, support, row, "254", gain)
    if not contest:
        return
    palette, score, margin, rival, standing = contest
    if palette < .88 or margin < (.03 if side else .074) or not rival:
        return
    detail = dict(mouth=n, eye_above_mouth=side, seeds=len(marks),
                  belt=round(cv2.countNonZero(belt)/area,4), tail=round(cv2.countNonZero(tail)/area,4))
    return score, dict(shape_constraint="seed_row_and_tail", display_only=True, calibration=stance,
        pose_source_sha256=source, pose=stance, local=detail, standing_iou=standing,
        silhouette_iou=round(iou,4), margin=margin, margin_lower_bound=True, alternative=rival,
        body_palette=body, face_palette=face, shiny_palette=shiny, form_basis=None)

def supplemental(image, known, ppu):
    if image.shape[:2] != geo.WORK[::-1] or (ppu is not None and not 20 <= ppu <= 46):
        return []
    row = gallery._library()[2]["254"]
    step = 3
    sample = np.ascontiguousarray(image[::step,::step])
    # Reuse a gain from the existing calibrated palette grid. Verify the
    # actual frame mode before considering the costlier local comparisons.
    probe = row["colors"][0] * np.float32([.95,.87,.97])
    seed = gallery._range(sample, probe, 3)
    for item in known:
        if item.get("species_id") == "254":
            x,y,u,v=item["box"]
            cv2.rectangle(seed, (x//step,y//step), (u//step,v//step), 0, -1)
    if cv2.countNonZero(seed) < 90:
        return []
    _, lab, stats, _ = cv2.connectedComponentsWithStats(seed)
    if len(stats)<2:
        return []
    k = int(np.argmax(stats[1:,4]))+1
    if stats[k,4] < 55:
        return []
    mode = np.median(sample[lab == k],axis=0).astype(np.float32)
    gain = mode/row["colors"][0]
    hits = []
    source = _outline("front")[1]
    for box, colors in gallery._contours(sample, row, gain, source):
        l,t,w,h = [q*step for q in box]
        if (not .84 < w/h < 1.48 or
                any(pose._seen_overlap((l,t,l+w,t+h),a['box'])>.16 for a in [*known,*hits])):
            continue
        found = gallery._refine(image, row, gain, source, box, step, ppu)
        if not found:
            continue
        x,y,u,v = found["box"]
        if not .86 < (u-x)/(v-y) < 1.42 or not 116 < v-y < 387:
            continue
        if ppu and not .78 < (v-y)/(7.29*ppu) < 1.24:
            continue
        if any(pose._seen_overlap(found["box"],h["box"])>.16 for h in [*known,*hits]):
            continue
        patch = image[y:v,x:u].copy()
        mask = found["mask"]
        visible = np.ones(mask.shape,np.uint8)
        for x0,y0,x1,y1 in map(geo.work_box,geo.HUD_NATIVE):
            cv2.rectangle(visible,(x0-x,y0-y),(x1-x,y1-y),0,-1)
        before = cv2.countNonZero(mask)
        mask[visible == 0] = 0
        patch[visible == 0] = (160,160,160)
        if not before or cv2.countNonZero(mask)<.83*before:
            continue
        measured = _evidence(patch, mask, row, gain)
        if measured is None:
            continue
        score, evidence = measured
        a,b,w,h = cv2.boundingRect(mask)
        mask = mask[b:b+h,a:a+w].copy()
        primary = gallery._range(patch[b:b+h,a:a+w], mode, 10) & mask
        depth, cx, cy = pose._depth(primary)
        if depth < .043*h:
            continue
        rect = (x+a,y+b,x+a+w,y+b+h)
        found.update(form_id=None, variant=None, score=score, box=rect, mask_box=rect, mask=mask,
                     mask_status="visible_core_only",point=(x+a+cx,y+b+cy),
                     reason="已核對蜥蜴王的三顆背部種子、嘴、葉尾、姿態及其他相似物種")
        found['candidates'][0]['score']=score
        found['evidence'].update(evidence, color_samples=colors, partial_hud=before!=cv2.countNonZero(mask))
        hits.append(found)
    return hits
