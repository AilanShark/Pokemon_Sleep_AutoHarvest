"""FullScreen page-return camera. No input primitives, only world registration."""
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import cv2
import numpy as np
import patrol_guard as guard
import sleep_geometry as geo

BASE = guard.DATA / "datasets" / "fs_v25"
STORE = guard.DATA / "state" / "camera_v25"

# v26 (2026-12-07 21:08-21:42 live calibration, Claude; docs/FullScreen_v26_防回彈鏡頭校正.md):
# from the page-return default camera (level 0) a centred two-finger pinch with
# a fixed finger travel zooms out by a repeatable amount (travel 65 native px
# per finger -> 0.86997 / 0.87022 of the default, dx -135.4 / -135.1).
# Measured ends: level 1.000 and 0.920 overscroll springs back (~120-130 px)
# AND shifts the camera sideways (-310 / -167); 0.896, 0.870 and 0.824 clamp
# hard (no spring-back, no lateral shift, horizontal position locked). 0.870 is
# the nearer of the two adjacent passing levels whose whole +-1.5 % camera
# tolerance stays clear of the failing 0.920 level (0.896's band reaches 0.909).
# Only taupe_hollow is calibrated; other areas keep the v25 default camera.
TARGET_TAG = "v26-target-0870"
TARGET_SCENES = frozenset({"taupe_hollow"})
TARGET_FOLDER = guard.DATA / "datasets" / "fs_v26" / "target"
TARGET_BOUNDS_SHA256 = "62a178255d238d9130ba638bbb52414fed66b093df7fdb50bdc03ca223e2db73"
TARGET_TRAVEL = 65                 # native px per finger (zoom out)
TARGET_CENTER_X = 1920             # the game zooms about the finger midpoint
TARGET_ROWS = (1350, 1150, 1520, 950, 620, 740, 1680, 1780, 540)
TARGET_SPANS = (1750, 1600, 1450, 1300, 1150, 1000)
TARGET_CENTER_DY = 160             # native px; a pinch off the calibrated row moves dy


def environment(scene, profile):
    return dict(scene=scene, profile=guard.PROFILE, model=profile.get("model"),
                version=profile.get("game_version", {}).get("name"), native=list(geo.NATIVE_SCREEN),
                virtual=list(geo.VIRTUAL), work=list(geo.WORK), rotation=90)


def target_environment(env):
    """Environment of the calibrated anti-rebound camera, or None (pending)."""
    if not env or env.get("scene") not in TARGET_SCENES:
        return None
    return dict(env, camera=TARGET_TAG)


def target_aligned(m, center=False):
    return bool(m and abs(m["scale"]-1) <= .015 and abs(m["dx"]) <= 22
                and (not center or abs(m["dy"]) <= TARGET_CENTER_DY))


def target_pinch(veto, native_shape=(2400, 3840), travel=TARGET_TRAVEL):
    """(start, end) native finger points of the calibrated zoom-out pinch:
    two segments mirrored about x=1920 on one row, both clear of the landscape
    zoom veto (work-size mask, 255 = forbidden), or None."""
    h, w = native_shape[:2]
    sx, sy = veto.shape[1] / w, veto.shape[0] / h
    for d0 in TARGET_SPANS:
        d1 = d0 - travel
        for y in TARGET_ROWS:
            r0, r1 = max(0, round((y - 34) * sy)), min(veto.shape[0], round((y + 34) * sy))
            ok = r1 > r0
            for a, b in ((TARGET_CENTER_X - d0, TARGET_CENTER_X - d1), (TARGET_CENTER_X + d1, TARGET_CENTER_X + d0)):
                c0, c1 = max(0, round((a - 30) * sx)), min(veto.shape[1], round((b + 30) * sx))
                if a < 60 or b > w - 60 or c1 <= c0 or (veto[r0:r1, c0:c1] > 0).any():
                    ok = False
                    break
            if ok:
                return ([(TARGET_CENTER_X - d0, y), (TARGET_CENTER_X + d0, y)],
                        [(TARGET_CENTER_X - d1, y), (TARGET_CENTER_X + d1, y)])
    return None


def features(image, *, wide=False):
    small = cv2.resize(image, (960, 600), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sites,desc = _features(gray.tobytes(),wide,tuple(tuple(r) for r in geo.HUD_NATIVE))
    return sites.copy(), None if desc is None else desc.copy()


@lru_cache(maxsize=8)
def _features(pixels, wide, panels):
    # Exact grayscale pixels and mask parameters only. No ID-based reuse,
    # no match, location, camera, decision or mutable view in this cache.
    gray = np.frombuffer(pixels,np.uint8).reshape(600,960)
    mask = np.full(gray.shape, 255, np.uint8)
    for x, y, r, b in panels:
        cv2.rectangle(mask, (x//4-6, y//4-6), (r//4+6, b//4+6), 0, -1)
    # The original mask can remove both flanks of the lower terrain.
    # A second pass can retain nearer scenery but never the central axis/HUD.
    if wide:
        mask[:, 400:575] = 0
        for x,y,r,b in panels:
            cv2.rectangle(mask,(x//4-8,y//4-8),(r//4+8,b//4+8),0,-1)
    else:
        mask[:, 320:640] = 0
    points, desc = cv2.SIFT_create(nfeatures=3400 if wide else 1700, contrastThreshold=.009 if wide else .018).detectAndCompute(gray, mask)
    return np.float32([p.pt for p in points]), desc


@lru_cache(maxsize=6)
def _matches(source, destination):
    a=np.frombuffer(source,np.float32).reshape(-1,128)
    b=np.frombuffer(destination,np.float32).reshape(-1,128)
    return tuple((m.queryIdx,m.trainIdx,m.distance,n.distance)
                 for m,n in cv2.BFMatcher().knnMatch(a,b,k=2))


def accepted_pairs(a,b,ratio):
    """Cache neighbours keyed by both descriptor matrices, never a transform."""
    if (isinstance(a,np.ndarray) and isinstance(b,np.ndarray)
            and a.dtype==b.dtype==np.float32 and a.shape[1:]==b.shape[1:]==(128,)
            and 2<=len(a)<=3500 and 2<=len(b)<=3500):
        return [(i,j) for i,j,d,s in _matches(a.tobytes(),b.tobytes()) if d<ratio*s]
    return [(m.queryIdx,m.trainIdx) for m,n in cv2.BFMatcher().knnMatch(a,b,k=2) if m.distance<ratio*n.distance]


def _green_distributed(points):
    """Reject drift supported by just one compact actor on either side."""
    if len(points) < 24 or np.ptp(points[:, 0]) < 480:
        return False
    for side in (points[points[:, 0] < 400], points[points[:, 0] > 575]):
        # SIFT can return several orientations for the same location. Remove
        # duplicates and trim a lone outlier at both ends before measuring
        # support. 120 units in the 960-wide image is 480 native pixels.
        sites = np.unique(np.rint(side), axis=0)
        if len(sites) < 6:
            return False
        axes = np.sort(sites, axis=0)
        if np.max(axes[-2] - axes[1]) < 120:
            return False
    return True


def register(ref, cur, *, wide=False, green_camera=False):
    p, a = ref
    q, b = cur
    if a is None or b is None or min(len(a), len(b)) < 12:
        return None
    pairs = accepted_pairs(a,b,.76 if wide else .72)
    if len(pairs) < 12:
        return None
    x = p[[i for i,j in pairs]]
    y = q[[j for i,j in pairs]]
    mat, valid = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=2)
    if mat is None or valid.sum() < 12 or abs(mat[1, 0]) > .012:
        return None
    matched = x[valid.ravel().astype(bool)]
    if np.ptp(matched[:, 0]) < 370 or np.ptp(matched[:, 1]) < 55:
        return None
    if wide:
        # Require independent support on both sides, not one helper or label.
        if (valid.sum() < 24 or sum(matched[:,0]<400)<6 or sum(matched[:,0]>575)<6
                or np.ptp(matched[:,0])<480):
            return None
    dx, dy = (mat @ [480, 300, 1] - [480, 300])*4
    result = dict(scale=round(float(mat[0, 0]), 5), dx=round(float(dx), 1),
                  dy=round(float(dy), 1), inliers=int(valid.sum()))
    # A weak estimate outside the default pose is not a valid terrain fit.
    # Reject it before the normal F.25 fallback. Apply the same veto to a
    # proposed drift from the fallback, never infer a unit scale.
    if green_camera and not aligned(result):
        if not (_green_distributed(matched) and _green_distributed(y[valid.ravel().astype(bool)])):
            return None
    return result


def greengrass_edge_match(camera, evidence, current, direction):
    """Confirm a proposed *same-side* match, never establish a new edge.

    A repeated clump of grass can pass a horizontal patch test between two
    distant vertical views. Compare both flanks in the native coordinate
    system, directly and via the verified centre of this camera.
    """
    if (direction not in ("up", "down") or getattr(camera, "target", True)
            or getattr(camera, "env", {}).get("scene") != "greengrass_isle"
            or getattr(camera, "wide_reference", None) is None or not evidence
            or not isinstance(current, np.ndarray) or current.shape != (2400,3840,3)
            or current.dtype != np.uint8):
        return False
    try:
        path = guard.run_image(evidence)
        if path is None:
            return False
        raw = path.read_bytes()
        if guard.digest(raw) != path.stem:
            return False
        source = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if source is None or source.shape != current.shape:
            return False
        a, b = (features(im, wide=True) for im in (source, current))
        relative = register(a, b, wide=True)
        if not aligned(relative) or abs(relative["scale"]-1) > .01:
            return False
        # The existing threshold is virtual, not native pixels.
        sx, sy = geo.VIRTUAL_SCALE
        if np.hypot(relative["dx"]*sx, relative["dy"]*sy) > 24:
            return False
        x, y = (register(camera.wide_reference, f, wide=True) for f in (a, b))
    except (OSError, ValueError, TypeError, cv2.error):
        return False
    sign = 1 if direction == "up" else -1
    if any(not aligned(m) or abs(m["scale"]-1) > .01 or abs(m["dx"]) > 6
           or sign*m["dy"] <= 26 for m in (x, y)):
        return False
    dx, dy = y["dx"]-x["dx"], y["dy"]-x["dy"]
    return bool(np.hypot(dx*sx, dy*sy) <= 24 and abs(relative["dx"]) <= 6
                and abs(dx-relative["dx"]) <= 5 and abs(dy-relative["dy"]) <= 6)


def greengrass_offset(camera, evidence, first, second):
    """Register the proven stage origin to two fresh views, in native pixels."""
    if (getattr(camera, "target", True) or camera.env.get("scene") != "greengrass_isle"
            or camera.wide_reference is None or first is second):
        return None
    path = guard.run_image(evidence)
    if path is None:
        return None
    try:
        data = path.read_bytes()
        if guard.digest(data) != path.stem:
            return None
        source = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
        if any(not isinstance(im, np.ndarray) or im.shape != (2400,3840,3)
               or im.dtype != np.uint8 for im in (source,first,second)):
            return None
        origin, a, b = (features(im, wide=True) for im in (source,first,second))
        center = [register(camera.wide_reference, f, wide=True) for f in (origin,a,b)]
        relative = [register(origin, f, wide=True) for f in (a,b)]
    except (OSError, cv2.error):
        return None
    # Fixed terrain on both sides must support each transform. The two
    # independent routes via the centre and directly from the edge must agree.
    if any(not aligned(m) or abs(m["scale"]-1) > .01 or abs(m["dx"]) > 6
           for m in center + relative):
        return None
    for matches in (center[1:], relative):
        x, y = matches
        if (abs(x["dy"]-y["dy"]) > 4 or abs(x["dx"]-y["dx"]) > 3
                or abs(x["scale"]-y["scale"]) > .004):
            return None
    for fit, local in zip(center[1:], relative):
        if (abs(fit["dy"]-center[0]["dy"]-local["dy"]) > 6
                or abs(fit["dx"]-center[0]["dx"]-local["dx"]) > 5):
            return None
    return dict(dy=relative[1]["dy"], center=center, relative=relative)


def aligned(m, center=False):
    return bool(m and abs(m["scale"]-1) <= .015 and abs(m["dx"]) <= 22
                and (not center or abs(m["dy"]) <= 26))


class Camera:
    def __init__(self, env):
        self.env = env
        key = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()[:16]
        self.path = STORE / (key+".json")
        self.data, self.reference, self.wide_reference = {}, None, None
        self.turns = {}
        self.target = env.get("camera") == TARGET_TAG
        if self.target:
            self._load_target()
            return
        if self.path.is_file():
            data = guard.read_json(self.path)
            source = guard.run_image(data["center"])
            if data["environment"] == env and source is not None and guard.digest(source.read_bytes()) == data["sha256"]:
                self.data = data
                self._set_reference(cv2.imdecode(np.fromfile(source, np.uint8), 1))

    def save(self, path, checks):
        path = Path(path).resolve()
        self.data = dict(environment=self.env, center=str(path.relative_to(guard.ROOT)),
                         sha256=guard.digest(path.read_bytes()), at=guard.now(), version="v25",
                         checks=checks, safe=geo.SAFE_ZONE_NATIVE, exclusions=geo.HUD_NATIVE,
                         source="pokemon-return", units="native px; vertical checkpoint uses virtual px")
        self._set_reference(cv2.imdecode(np.fromfile(path, np.uint8), 1))
        STORE.mkdir(parents=True, exist_ok=True)
        guard.atomic_json(self.path, self.data)

    def _load_target(self):
        """v26: the anti-rebound target camera is a versioned, hash-checked
        calibration asset (centre + both measured hard-clamp ends)."""
        spec = TARGET_FOLDER / "bounds.json"
        if not spec.is_file():
            return
        raw = spec.read_bytes()
        if guard.digest(raw) != TARGET_BOUNDS_SHA256:
            raise guard.GuardError("RULES_CHANGED：目標鏡頭校正檔雜湊不符")
        config = json.loads(raw)
        if config.get("environment") != self.env:
            return
        source = TARGET_FOLDER / config["center"]["file"]
        image = source.read_bytes()
        if guard.digest(image) != config["center"]["sha256"]:
            raise guard.GuardError("RULES_CHANGED：目標鏡頭中央參考圖雜湊不符")
        self.data = dict(environment=self.env, center=str(source.relative_to(guard.ROOT)),
                         sha256=config["center"]["sha256"], version="v26", source="target-calibration",
                         target=config.get("target"), at=config.get("at"))
        if self.path.is_file():
            try:
                stored = guard.read_json(self.path)
                if stored.get("environment") == self.env and stored.get("sha256") == self.data["sha256"]:
                    self.data["vertical"] = stored.get("vertical", {})
            except (OSError, ValueError, guard.GuardError):
                pass
        self._set_reference(cv2.imdecode(np.frombuffer(image, np.uint8), 1))

    def _green_default(self):
        return (not getattr(self, "target", False)
                and getattr(self, "env", {}).get("scene") == "greengrass_isle")

    def fit(self, image):
        """Registration that, in target mode, falls back to the wide pass when
        the primary fit is implausible (bottom-end perspective gave 0.979)."""
        primary = register(self.reference, features(image), green_camera=self._green_default())
        if not getattr(self, "target", False) or aligned(primary):
            return primary
        wide = register(self.wide_reference, features(image, wide=True), wide=True)
        if wide and aligned(wide):
            return dict(wide, method="wide")
        return primary

    def _set_reference(self, image):
        self.reference = features(image)
        self.wide_reference = features(image, wide=True)
        self.turns = {}
        if getattr(self, "target", False):
            folder, expected = TARGET_FOLDER, TARGET_BOUNDS_SHA256
        else:
            folder, expected = BASE.parent / "fs_v25c", "bbfb29df27a7fb3444f80017770dd879f659f429e4c93b696617f1af697168ff"
        spec = folder / "bounds.json"
        if not spec.exists() or not getattr(self,"data",None):
            return
        raw = spec.read_bytes()
        if guard.digest(raw) != expected:
            raise guard.GuardError("RULES_CHANGED：巡場端點校正檔雜湊不符")
        config = json.loads(raw)
        if config["environment"] != self.env:
            return
        for side,edge in config["edges"].items():
            raw = (folder / edge["file"]).read_bytes()
            if guard.digest(raw) != edge["sha256"]:
                raise guard.GuardError("RULES_CHANGED：巡場端點參考圖雜湊不符")
            sample = cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            # A newly validated centre may differ in lighting. Only reuse
            # after independently fitting both measured edges to that centre.
            check = self.fit(sample)
            if not aligned(check) or abs(check["dy"]-edge["match"]["dy"])>8:
                self.turns.clear()
                return
            self.turns[side] = (edge,features(sample),str(folder/edge["file"]))
        if len(self.turns)!=2:
            self.turns.clear()

    def remaining(self, side, match):
        if not aligned(match) or side not in self.turns:
            return None
        sign = 1 if side=="up" else -1
        edge = self.turns[side][0]
        return sign*(edge["rebound"]["dy"]-match["dy"])

    def turn_proof(self, side, first, current, match):
        # Compare against BOTH the centre and the last centred frame before
        # overscroll. The rebounded, laterally shifted frame never authorizes a turn.
        distance = self.remaining(side, match)
        if distance is None or distance>16 or first is None:
            return None
        edge,ref,path = self.turns[side]
        values = []
        for image in (first,current):
            local = register(ref,features(image))
            if not aligned(local) or local["inliers"]<24:
                return None
            y = edge["match"]["dy"] + local["dy"]
            if abs(y-match["dy"])>9 or self.remaining(side,dict(local,dy=y))>16:
                return None
            values.append(y)
        if abs(values[0]-values[1])>5:
            return None
        return path


    def measure(self, image):
        if self.reference is None or image is None:
            return None
        primary = self.fit(image)
        if primary is not None:
            if (getattr(self, "target", False) and self.env.get("scene") == "taupe_hollow"
                    and not primary.get("method") and aligned(primary)):
                for side, (edge, ref, _) in self.turns.items():
                    # At a hard clamp a small centre-fit bias can cross the
                    # 16 px threshold. Only correct AWAY from a turn, and
                    # only within turn_proof's existing 9 px fit tolerance.
                    distance = self.remaining(side, primary)
                    if not 16 - 9 < distance <= 16:
                        continue
                    local = register(ref, features(image))
                    if not aligned(local) or local["inliers"] < 24:
                        break
                    projected = dict(local, dy=edge["match"]["dy"] + local["dy"])
                    if (self.remaining(side, projected) <= 16
                            or abs(projected["dy"] - primary["dy"]) > 9):
                        break
                    # wide=True independently requires both flanks and a
                    # spread of 480 px. Both fits must call for a short drag.
                    wide = register(self.wide_reference, features(image, wide=True), wide=True)
                    if (aligned(wide) and wide["inliers"] >= 24 and self.remaining(side, wide) > 16
                            and abs(wide["dy"] - primary["dy"]) <= 9
                            and abs(wide["dy"] - projected["dy"]) <= 1
                            and abs(wide["dx"] - edge["match"]["dx"] - local["dx"]) <= 2
                            and abs(wide["scale"] - local["scale"]) <= .006):
                        return dict(wide, method="wide", edge_check=side)
                    break
            return primary
        fallback = register(self.wide_reference, features(image, wide=True), wide=True,
                            green_camera=self._green_default())
        if fallback:
            return dict(fallback, method="wide")
        # Large vertical displacements may leave little common scenery with
        # the centre. Match the individually verified endpoint, never a HUD.
        for edge,ref,_ in self.turns.values():
            local = register(ref, features(image))
            if (local and local["inliers"]>=35 and abs(local["dy"])<230
                    and abs(local["scale"]-1)<.01):
                return dict(local, method="edge",dx=local["dx"]+edge["match"]["dx"],
                            dy=local["dy"]+edge["match"]["dy"])
        return None


    def boundary(self, measured):
        if self.reference is not None:
            self.data["vertical"] = measured
            guard.atomic_json(self.path, self.data)

