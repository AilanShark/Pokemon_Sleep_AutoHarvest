"""Separate touching field silhouettes for display, never for control.

Work pixels only. Closing nominates a region. Only the original visible
foreground, with ambiguous pixels removed, can contribute to a report.
"""
from __future__ import annotations
import math
import cv2
import numpy as np
import sleep_geometry as geo
import sleep_pose as pose
import sleep_reference as reference


def _clusters(image, ppu):
    # Use the same coarse search as the ordinary front-pose detector. A
    # broad envelope by itself is not evidence that there are two bodies.
    step = 3
    layer = pose.plane(pose.codes(image[::step, ::step]), "214")
    linked = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(linked)[2]
    for x, y, w, h, area in stats[1:].tolist():
        if not (1.48 < w / h < 2.90 and .19 < area / (w*h) < .63):
            continue
        x, y, w, h = [n*step for n in (x, y, w, h)]
        unit = ppu or min(44., max(21., h / 5.8))
        if not (8.75*unit <= w <= 16.3*unit and 4.35*unit <= h <= 8.2*unit):
            continue
        yield (x, y, x+w, y+h), unit


def _window(image, box, unit):
    a, b, r, z = box
    pad = math.ceil(1.5*unit)
    l, t = max(0, a-pad), max(0, b-pad)
    im = image[t:z+pad, l:r+pad]
    fg = pose.plane(pose.codes(im), "214")
    # No inferred foreground behind a button or the banner.
    for rect in geo.HUD_NATIVE:
        x, y, u, v = geo.work_box(rect)
        cv2.rectangle(fg, (x-l, y-t), (u-l, v-t), 0, -1)
    return im, fg, l, t


def _cores(fg, unit):
    # Two broad plate interiors must survive erosion separately. Thin
    # connections (e.g. forearms) cannot be used as a third seed.
    depth = cv2.distanceTransform(cv2.copyMakeBorder(fg, 1, 1, 1, 1, 0, value=0),
                                  cv2.DIST_L2, 3)[1:-1, 1:-1]
    count, lab, bounds, centers = cv2.connectedComponentsWithStats((depth > unit*.45).astype(np.uint8))
    seeds = []
    for k in range(1, count):
        x, y, w, h, area = bounds[k].tolist()
        if area < .54*unit*unit:
            continue
        if not (.7*unit <= w < 4.5*unit and .53*unit <= h < 4.3*unit):
            return
        cx, cy = map(round, centers[k])
        # A centroid can fall on the thin seam between two actual plates.
        # Keep it local and select a pixel of this same eroded interior.
        if lab[cy, cx] != k:
            if fg[cy, cx] == 0:
                return
            yy, xx = np.nonzero(lab[y:y+h, x:x+w] == k)
            distances = (xx+x-cx)**2 + (yy+y-cy)**2
            nearest = int(np.argmin(distances))
            if distances[nearest] > (.18*unit)**2:
                return
            cx, cy = x+int(xx[nearest]), y+int(yy[nearest])
        if not .62*unit <= depth[lab == k].max() <= 1.54*unit:
            return
        seeds.append((cx, cy))
    if len(seeds) != 2:
        return
    left, right = sorted(seeds)
    if (4.3*unit < right[0]-left[0] < 8.8*unit and abs(right[1]-left[1]) < 2.35*unit):
        return left, right


def _crest(fg, center, unit):
    # Locate each horn independently, without extrapolating from its peer.
    cx, cy = center
    span = round(1.08*unit)
    x, top = cx-span, max(0, cy-round(4.6*unit))
    if x < 0 or cx+span > fg.shape[1]:
        return
    strip = fg[top:cy, x:cx+span]
    rows = np.flatnonzero(np.count_nonzero(strip, axis=1) >= .11 * unit)
    if not rows.size:
        return
    y = int(rows[0])
    head = strip[y:y+round(.7*unit)]
    l, _, w, _ = cv2.boundingRect(head)
    if not (.66*unit < w < 1.64*unit and 2.35*unit < cy-top-y < 4.2*unit):
        return
    mid = x+l+w//2
    # A detached blue surface cannot replace an exposed horn and neck.
    region = fg[top+y:cy, mid-round(.35*unit):mid+round(.35*unit)+1]
    if np.count_nonzero(np.any(region, axis=1)) < .93*len(region):
        return
    # The horn leans when the model turns. Align the pose with both the
    # observed crest and the torso axis, without assuming a fixed offset.
    return round((2*mid+cx)/3), top+y


def _supported(hit, mask, patch):
    if not hit or hit.get("status") != "confirmed":
        return False
    ev = hit["evidence"]
    horn = ev.get("local", {}).get("horn_iou")
    if (ev.get("pose") != "front" or (ev.get("margin") or 0) < .074
            or ev["silhouette_iou"] < .56 or ev["body_palette"] < .78
            or not horn or max(horn.values()) < .53):
        return False
    from sleep_partial import _band_features
    plate, dark, light = _band_features(patch, "214")
    body = mask > 0
    count = max(1, cv2.countNonZero(mask))
    if (np.count_nonzero(plate & body) < .72*count
            or np.count_nonzero(dark & body) < .07*count
            or np.count_nonzero(light & body) < .29*count):
        return False
    h, w = body.shape
    # Visible central body and a real limb outside the shell on both sides.
    mid = body[int(.31*h):int(.70*h), int(.40*w):int(.60*w)]
    arms = body[int(.39*h):int(.86*h)]
    return bool(mid.size and mid.mean() > .62 and
                min(np.count_nonzero(arms[:, :int(.29*w)]),
                    np.count_nonzero(arms[:, int(.71*w):])) > .022*count)

def _actor(im, support, unit, anchor, seed, offset, ppu, dimensions):
    cx, cy = seed
    mid, top = anchor
    l, t = offset
    possible = []
    for w, h in dimensions:
        x = mid - w//2
        if x < 0 or x+w > im.shape[1] or top+h > im.shape[0]:
            continue
        if not (.42*h < cy-top < .76*h and abs(cx-mid) < .17*w):
            continue
        part = np.s_[top:top+h, x:x+w]
        # Alignment rectangle is used only to compare calibrated silhouettes.
        # Report the bounds of the actual observed pixels below.
        mask = support[part].copy()
        if not mask[cy-top, cx-x]:
            continue
        hit = pose._choose(im[part], mask, "214", (x+l, top+t), ppu)
        if not _supported(hit, mask, im[part]):
            continue
        local = hit["evidence"]["local"]
        if not (.61 < local["shell"] and .28 < local["lower_plate"]):
            continue
        possible.append((hit, mask, x))
    if not possible:
        return
    result, mask, x = max(possible, key=lambda m: m[0]["score"])
    fit_h, fit_w = mask.shape
    a, b, w, h = cv2.boundingRect(mask)
    mask = mask[b:b+h, a:a+w].copy()
    depth, u, v = pose._depth(mask)
    x0, y0 = l+x+a, t+top+b
    if (not .75 < w/h < 1.73 or depth < .58*unit or
            math.hypot(x0+u-l-cx, y0+v-t-cy) > 1.26*unit):
        return
    form = result["form_id"]
    confirmed = [r[0]["form_id"] for r in possible if r[0]["form_id"]]
    if not form or len(confirmed) < 2 or any(k != form for k in confirmed):
        form = None
    box = (x0, y0, x0+w, y0+h)
    result.update(box=box, mask_box=box, point=(x0+u, y0+v), mask=mask, form_id=form,
                  variant=None, mask_status="visible_core_only",
                  reason="兩個可分開的胸甲與角部，各自核實可見輪廓及局部配色")
    # Keep the reason for missing pixels distinct from the overall
    # observation-only status. A seam alone does not imply HUD occlusion.
    aligned = (l+x, t+top, l+x+fit_w,
               t+top+fit_h)
    hud = any(pose._seen_overlap(aligned, geo.work_box(rect)) > 0 for rect in geo.HUD_NATIVE)
    result["evidence"].update(shape_constraint="separate_plates", display_only=True,
                              core_work=[l+cx, t+cy], crest_work=[l+mid, t+top],
                              scale_trials=len(possible),
                              form_agreements=len(confirmed) if form else 0,
                              partial_hud=hud)
    return result


def _split(image, box, unit, ppu):
    im, fg, l, t = _window(image, box, unit)
    seeds = _cores(fg, unit)
    if not seeds:
        return
    anchors = [_crest(fg, p, unit) for p in seeds]
    if not all(anchors):
        return
    pred = reference.prediction("214|standard_female", "front", 1.)
    if not pred or not pred.get("pose"):
        return
    # The shape table is a sizing prior. The fitting step cannot infer sex.
    scale = ppu
    if not scale:
        rise = sum(s[1]-p[1] for p, s in zip(anchors, seeds)) * .5
        scale = rise * pred['ppu'] / (.61 * pred['pose']['height'])
        if not 20 <= scale <= 46:
            return
    dims = [(round(scale*f*pred["pose"]["width"]/pred["ppu"]),
             round(scale*f*pred["pose"]["height"]/pred["ppu"])) for f in (.95, 1., 1.05)]
    if not .58*dims[1][0] < anchors[1][0]-anchors[0][0] < 1.32*dims[1][0]:
        return
    # Do not assign an arm twice. Preserve disjoint raw components. For a
    # real contact, retain only separate support on either side of the seam.
    _, components = cv2.connectedComponents(fg)
    groups = [components[y,x] for x,y in seeds]
    if 0 in groups:
        return
    shared = groups[0] == groups[1]
    hits = []
    for i, (seed, anchor) in enumerate(zip(seeds, anchors)):
        support = np.where(components == groups[i], fg, 0).astype(np.uint8)
        if shared:
            seam = sum(s[0] for s in seeds)//2
            gap = max(2, round(.12*scale))
            if i == 0:
                support[:, seam-gap:] = 0
            else:
                support[:, :seam+gap] = 0
            # Detached pixels on the wrong side of an arm crossing are not
            # evidence of this individual's shape.
            _, ids = cv2.connectedComponents(support)
            key = ids[seed[1], seed[0]]
            if not key:
                return
            support[ids != key] = 0
        hit = _actor(im, support, unit, anchor, seed, (l,t), ppu, dims)
        if not hit:
            return
        hit["evidence"]["shared_component"] = bool(shared)
        hits.append(hit)
    if (pose._seen_overlap(hits[0]["box"], hits[1]["box"]) > .18 or
            abs(hits[1]["point"][0] - hits[0]["point"][0]) < 3.8*scale):
        return
    return hits


def _replace(hits, close, pair):
    if not close:
        return [*hits, *pair]
    i, = close
    old = hits[i]
    if old.get("species_id") != "214" or old.get("status") != "confirmed":
        return hits
    x, y, u, v = old['box']
    inside = []
    for k, new in enumerate(pair):
        cx, cy = new["point"]
        if x <= cx < u and y <= cy < v and old["mask"][cy-y, cx-x]:
            inside.append(k)
    if len(inside) == 1:
        # Already recognised one separately. Keep it untouched and require
        # disjoint pixels for the missing neighbour.
        k = inside[0]
        other = pair[1-k]
        if (pose._seen_overlap(old['box'], pair[k]['box']) < .72 or
                pose._seen_overlap(old['box'], other['box']) > .12):
            return hits
        l, t, r, b = other['box']
        a, c, z, h = max(l,x), max(t,y), min(r,u), min(b,v)
        if z > a and h > c and np.any((old["mask"][c-y:h-y, a-x:z-x] != 0) &
                                    (other["mask"][c-t:h-t, a-l:z-l] != 0)):
            return hits
        return [*hits, other]
    if (len(inside) != 2 or old.get("form_id") or old.get("variant")
            or old["evidence"].get("shape_constraint")
            or old["evidence"].get("silhouette_iou", 1.) >= .50
            or old["mask_status"] != "visible_color_support" or (u-x) < 1.48*(v-y)):
        return hits
    return [*hits[:i], *pair, *hits[i+1:]]


def separate(image, hits, ppu):
    if image.shape[:2] != geo.WORK[::-1] or (ppu is not None and not 20 <= ppu <= 46):
        return hits
    out = hits
    for box, unit in _clusters(image, ppu):
        close = [i for i, h in enumerate(out) if pose._seen_overlap(h['box'], box) > .15]
        if len(close) >= 2 or (close and out[close[0]]['species_id'] != '214'):
            continue
        pair = _split(image, box, unit, ppu)
        if pair:
            out = _replace(out, close, pair)
    return out
