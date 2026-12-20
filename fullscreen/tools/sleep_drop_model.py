"""Geometric candidates only. No control, model selection cannot authorize an input.

All body/drop measurements here use the FullScreen normalized reference grid.
Conversion to the recognition canvas occurs at a single boundary. The guard,
dynamic vetoes, ownership proof, TTL and actual input mapping live upstream.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import sleep_geometry as geo


@dataclass(frozen=True)
class Grid:
    points: tuple
    details: dict


def _inside(value, bounds):
    return bounds[0] <= value <= bounds[1]


def _eligible(rule, pose, zoom, width, height):
    return (rule and pose in rule["poses"] and _inside(zoom, rule["zoom"])
            and _inside(width / zoom, rule["width"]) and _inside(height / zoom, rule["height"]))


def _parameters(data, actor, z, w, h, skill):
    if skill:
        return None, "geometry", "no_independent_skill_fit"
    sid = actor.get("species_id")
    if not sid:
        return None, "geometry", "unconfirmed_species"
    key = sid + "|" + (actor.get("form_id") or "")
    family = data["species"].get(key)
    pose = actor.get("pose")
    if _eligible(family, pose, z, w, h):
        return family, "form", key
    general = data["common"]
    if _eligible(general["eligible"].get(sid), pose, z, w, h):
        # Generic species only if every visually relevant variant is represented.
        if actor.get("form_id") == "standard" or (sid == "214" and actor.get("form_id") is None):
            return general, "common", "no_matching_form_fit"
    return None, "geometry", data["withheld"].get(sid, "outside_validated_support")


def propose(data, actor, zoom, *, skill=False, drops=()):
    """A body-verified candidate in the existing F.15 envelope or explicit fallback.

    Caller must independently re-bind the body and re-check the camera. Never
    penalize an unknown *name* when the body has independent reliable evidence.
    """
    from sleep_vision import SWEEP_SPACING, SWEEP_HALF_MAX
    if not actor or not actor.get("geometry_verified") or actor.get("occluded"):
        return Grid((), {"source":"v34", "reason":"no_complete_verified_contour"})
    if (isinstance(zoom, bool) or not isinstance(zoom, (int, float))
            or not math.isfinite(zoom) or not .66 <= zoom <= 1.35):
        return Grid((), {"source":"v34", "reason":"uncertain_camera"})
    box = actor.get("bbox_reference")
    if not box or len(box) != 4 or not all(isinstance(v, (int,float)) and math.isfinite(v) for v in box):
        return Grid((), {"source":"v34", "reason":"invalid_body"})
    l,t,r,b = box
    w,h = r-l,b-t
    if not (0 < l < r < geo.NATIVE_SCREEN[0] and 0 < t < b < geo.NATIVE_SCREEN[1]
            and 55 < w < 1250 and 60 < h < 1260):
        return Grid((), {"source":"v34", "reason":"clipped_or_invalid_extent"})
    z = float(zoom)
    rule, source, reason = _parameters(data, actor, z, w, h, skill)
    center = (l+r)/2
    x_shift = 0
    floor_gap = 0
    if rule:
        x_shift = round(rule["offset"]*z)
        half = round(rule["half"]*z*geo.VIRTUAL_SCALE[0])
        offsets = [round(z*d) for d in rule["rows"]]
    else:
        # Scale the F.15 two-row backup in camera space. A detached shadow
        # can confirm a separate floor plane only AFTER the actual airborne
        # body has been confirmed. It contributes no body, species or touch.
        core = actor.get("core_reference")
        if actor.get("floating") and core and l <= core[0] < r and t <= core[1] < b:
            x_shift = round(max(-w*.32, min(w*.32, core[0]-center)))
            floor = actor.get("ground_reference")
            if floor and abs(floor[0]-core[0]) <= w*.48 and 10*z <= floor[1]-b <= 110*z:
                floor_gap = round(floor[1]-b)
        half = round(w*geo.VIRTUAL_SCALE[0]*.43)
        offsets = [round(d*z+floor_gap) for d in (40,110)]
    cx, bottom = geo.to_virtual((round(center+x_shift),round(b)))
    # Visible extras may extend this existing row only, never create one.
    extra = [abs(x-cx)+25 for x,y in drops
             if bottom < y <= bottom+round(165*geo.VIRTUAL_SCALE[1])
             and abs(x-cx) <= SWEEP_HALF_MAX]
    limit = SWEEP_HALF_MAX
    base = min(limit,max(110,half))
    half = min(limit,max([base]+extra))
    spacing = max(48,min(SWEEP_SPACING,round(SWEEP_SPACING*min(1.,z)**.5)))
    steps = max(1,math.ceil(2*half/spacing))
    xs = [round(cx-half+2*half*k/steps) for k in range(steps+1)]
    rows = [geo.to_virtual((0,round(b)+d))[1] for d in offsets]
    details = dict(source=source,reason=reason,zoom=round(z,6),
                   center_x=round(center+x_shift),bottom_y=round(b),offset_x=x_shift,
                   row_offsets=offsets,floor_gap=floor_gap,half_virtual=half,
                   base_half_virtual=base,extra_extension=half-base,
                   spacing_bound_virtual=spacing,rows_virtual=rows,
                   left_right_reference=[geo.to_native((x,0))[0] for x in (xs[0],xs[-1])],
                   proposed=2*len(xs))
    return Grid(tuple((x,y) for y in rows for x in xs),details)


def return_grid(view, source, actor, pending, grid):
    """Place the zoomed-in, forward-facing beetle grid inside its live span.

    A small movement of the outer arms can change the number of equal
    subdivisions. Anchor columns on the virtual spacing lattice, rebuilding
    them from only this frame. Extra margin can only remove edge columns.
    """
    from sleep_vision import reduced
    if (not grid.points or not pending.get("skill") or pending.get("redo_count")
            or pending.get("needs_new_owner") or pending.get("declared_skill")
            or pending.get("skill_only") or pending.get("skill_identity_conflict")
            or pending.get("owner_checks") or pending.get("full_bag_failure")
            or pending.get("unverified_delivery") or pending.get("completed_native")
            or view.scene_key != "greengrass_isle" or getattr(view,"top_overlay",False)
            or view.sweep_block is None or view.sweep_block.shape != geo.WORK[::-1]
            or grid.details.get("source") != "geometry"
            or grid.details.get("reason") != "no_independent_skill_fit"
            or not pending.get("track") or not pending.get("tap_ack")
            or source.get("bubble_owner") != "help" or source.get("bubble") != list(pending.get("bubble") or ())
            or pending.get("label") != "heracross"
            or not all(a.get("species_id")=="214" and a.get("form_id")=="standard_female"
                       and a.get("variant")=="normal" and a.get("pose")=="front"
                       and a.get("status")=="confirmed" and a.get("geometry_verified")
                       and a.get("target_id")==pending["track"] and not a.get("clipped")
                       and not a.get("occluded") for a in (source,actor))):
        return grid
    z = grid.details["zoom"]
    if (not 1.04 <= z <= 1.065 or not .99 <= (source.get("zoom") or 0) <= 1.01
            or not math.isclose(actor.get("zoom") or 0,z,abs_tol=.0001)):
        return grid
    xs = sorted({p[0] for p in grid.points})
    rows = list(dict.fromkeys(q[1] for q in grid.points))
    step = grid.details["spacing_bound_virtual"]
    if len(rows)!=2 or len(xs)<5 or step<=0 or len(grid.points)!=2*len(xs):
        return grid
    cols=[]
    for x in range(((xs[0]+step-1)//step)*step,xs[-1]+1,step):
        def clear(y):
            u,v = reduced((x,y))
            return (8 <= u < geo.WORK[0]-8 and 8 <= v < geo.WORK[1]-8 and
                    not view.sweep_block[v-8:v+9,u-8:u+9].any())
        if all(clear(y) for y in rows):
            cols.append(x)
    if (len(cols)<3 or len(cols)>len(xs) or any(b-a!=step for a,b in zip(cols,cols[1:]))
            or not cols[0] < (xs[0]+xs[-1])/2 < cols[-1]):
        return grid
    points=tuple((x,y) for y in rows for x in cols)
    return Grid(points,dict(grid.details,original_proposed=len(grid.points),proposed=len(points),
                 column_basis="fresh_inner_columns",margin_work=8,
                 left_right_reference=[geo.to_native((x,0))[0] for x in (cols[0],cols[-1])]))


def delivery_order(points, grid, audit=None):
    """Only change the order of two *already safe*, equally supported rows."""
    if (not points or not grid or grid.details.get("source")!="form"
            or grid.details.get("reason")!="214|standard_female"):
        return points
    rows=list(dict.fromkeys(y for _,y in points))
    if len(rows)!=2 or rows!=grid.details.get("rows_virtual") or rows[0]>=rows[1]:
        return points
    upper,lower=([t for t in points if t[1]==row] for row in rows)
    if (len(upper)<2 or [x for x,y in upper]!=[x for x,y in lower]
            or len(set(points))!=len(points) or points!=upper+lower):
        return points
    if audit is not None:
        audit["ordered_by"]="front_female_214_fit_first_row_coverage"
        audit["dispatch_rows_virtual"]=list(reversed(rows))
    return lower+upper
