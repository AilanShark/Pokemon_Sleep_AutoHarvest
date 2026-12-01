"""Verify camp camera scale using static background landmarks on the USB phone."""
import cv2
import numpy as np

from sleep_loop import EngineBlocked, FrameChanged, HumanIntervention, clear_path
from sleep_vision import FLOOR_SCENES, WORK
import patrol_guard as guard
import re
from dataclasses import replace
from pathlib import Path


# Fraction of the drag corridor each finger travels inward when zooming out
# from the close view after a 選單 return (normal step 0.32).
GENTLE_ZOOM_STEP = .16


def _scale_landmarks(view):
    # At the closest view the full Snorlax exclusion can cover the entire
    # central square. The scenery above the HUD and beside the event banner
    # still moves with the camera. These bands are observation-only.
    mask = view.motion_mask.copy()
    if not np.any(mask):
        return mask
    if getattr(view, "scene_key", None) in FLOOR_SCENES:
        # The old canyon-only lower scenery strip contains moving helpers at
        # Lapis. Keep all current object exclusions for its scale measurement.
        return mask
    mask[:62,:] = 255
    mask[782:845,274:482] = 255
    return mask


def scale_change(vision, a, b):
    if not a.camp or not b.camp:
        return None
    detector = cv2.SIFT_create(nfeatures=2200,contrastThreshold=.012)
    masks = [_scale_landmarks(v) for v in (a,b)]
    if any(not m.any() for m in masks):
        return None
    grays = [cv2.cvtColor(v.image,cv2.COLOR_BGR2GRAY) for v in (a,b)]
    scale = _fit_scale(detector,grays,masks)
    if scale is not None:
        return scale
    # A close view centered on Snorlax has very little overlapping scenery
    # when the game recenters during a pinch. Use the bed, paws and face as
    # additional scale cues only for a positively located, screen-filling body.
    if (getattr(a,"scene_key",None) not in FLOOR_SCENES and getattr(b,"scene_key",None) not in FLOOR_SCENES
            and any(o.role=="snorlax" and o.box[2]-o.box[0] > 400 for o in vision._objects(a.image))):
        for mask in masks:
            mask[253:775] = 255
        return _fit_scale(detector,grays,masks,close=True)
    return None


# v13g (2026-11-26 MuMu live): from the closest camera one outward pinch can
# reach the far limit; the change is too large for landmark matching (scale
# None), so the earlier loop never recorded the zoom-out, treated the next two
# 1.000 readings as "no response" and zoomed back in with its check gesture.
# A coarse multi-scale template match of the central world view measures such
# large changes (live pair closest->far: 0.525, score 0.98; pan-only pairs
# 0.9-1.11), so only clear results count.
COARSE_OUT_MAX = .80
COARSE_IN_MIN = 1.25
COARSE_MIN_SCORE = .75
WORLD_ROWS = (590, 1937)


def coarse_scale(before, after):
    """(size ratio after/before, score) of the central world view; ratio None if unclear."""
    def prep(image):
        band = image[WORLD_ROWS[0]:WORLD_ROWS[1]] if image.shape[0] > WORLD_ROWS[1] else image
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (180, max(8, int(180 * gray.shape[0] / gray.shape[1]))),
                          interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray, (3, 3), 0)
    a, b = prep(before), prep(after)
    best = (None, -1.0)
    for src, dst, invert in ((a, b, False), (b, a, True)):
        h, w = src.shape
        crop = src[int(h*.30):int(h*.70), int(w*.25):int(w*.75)]
        for s in np.linspace(.25, 1.0, 31):
            t = cv2.resize(crop, (max(8, int(crop.shape[1]*s)), max(8, int(crop.shape[0]*s))),
                           interpolation=cv2.INTER_AREA)
            if t.shape[0] >= dst.shape[0] or t.shape[1] >= dst.shape[1] or float(t.std()) < 1:
                continue
            score = float(cv2.minMaxLoc(cv2.matchTemplate(dst, t, cv2.TM_CCOEFF_NORMED))[1])
            if score > best[1]:
                best = ((1/s) if invert else float(s), score)
    return best if best[1] >= COARSE_MIN_SCORE else (None, best[1])


def _fit_scale(detector, grays, masks, close=False):
    pairs = [detector.detectAndCompute(gray,mask) for gray,mask in zip(grays,masks)]
    if any(d is None or len(d)<12 for _,d in pairs):
        return None
    matches = cv2.BFMatcher().knnMatch(pairs[0][1],pairs[1][1],k=2)
    good = [m[0] for m in matches if len(m)==2 and m[0].distance < .72*m[1].distance]
    if len(good)<12:
        return None
    src = np.float32([pairs[0][0][m.queryIdx].pt for m in good])
    dst = np.float32([pairs[1][0][m.trainIdx].pt for m in good])
    mat,mask = cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.0)
    if mat is None or mask.sum()<(15 if close else 10) or mask.mean()<(.40 if close else .48):
        return None
    accepted=mask.ravel().astype(bool)
    if min(np.ptp(src[accepted],axis=0))<70 or min(np.ptp(dst[accepted],axis=0))<65:
        return None
    if close and (len(np.unique(src[accepted]//30,axis=0))<8 or np.ptp(src[accepted,1])<260):
        return None
    scale=float(np.hypot(mat[0,0],mat[1,0]))
    return scale if .30<scale<3.5 and abs(mat[1,0])<.065*scale else None


def verified_transport(profile):
    source = profile.get("zoom_calibration", {})
    if (source.get("game_version") != profile["game_version"]["name"] or source.get("geometry") != [1220,2712]
            or not .30 < source.get("observed_scale",1) < .985):
        return False
    for key in ("before","after"):
        digest = source.get(key,"")
        if not re.fullmatch("[0-9a-f]{64}",digest):
            return False
        path = guard.DATA/"datasets"/"zoom_samples"/(digest+".png")
        if not path.is_file() or guard.digest(path.read_bytes()) != digest:
            return False
    return True


# v17 (2026-11-30): zoom without a floor corridor. After a game restart the
# camera sits at the closest view and Snorlax covers the whole virtual world
# band, so no two-finger corridor exists (19:17 and 23:12 stops, 3 Resets each).
# The native rows above the HUD-side world band (native y 620-782) are hidden
# from the virtual screen and show only ground above Snorlax's head; the user
# allows zooming there even outside the red line.
STRIP_Y = 700
STRIP_ROWS = (660, 745)
STRIP_OUTER = (150, 1290)
STRIP_INNER = (560, 880)
STRIP_GENTLE_INNER = (400, 1040)
STRIP_MAX_DIFF = 8.0
STRIP_PATH_HALF = 30
STRIP_MIN_FLOOR = .85
# v17o: analysis band, candidate finger rows (native y) and allowed blocked share
STRIP_BAND = (560, 840)
STRIP_CANDIDATE_Y = (720, 700, 750, 770, 790, 660)
STRIP_MAX_BLOCKED = .02
# v17r: candidate bands (native rows, candidate finger rows). The top strip
# above Snorlax first, then the hidden native rows below the world band
# (2372-2630; zoom gestures may leave the red line, user rule 2026-11-30).
STRIP_BANDS = ((STRIP_BAND, STRIP_CANDIDATE_Y), ((2380, 2620), (2500, 2460, 2540, 2420, 2580)))
STRIP_EDGE = 40            # native px kept clear of the screen edge
STRIP_RUN_INSET = 20       # native px between a finger and the end of a clear run
STRIP_SHORT_MIN = 330      # shortest clear run (native px) for a short pinch
STRIP_SHORT_KEEP = 0.25    # inner finger spread / run length (zoom out)
STRIP_SHORT_GENTLE_KEEP = 0.45
# v17v: login closest-view safe ellipses (native cx, cy, semi-axes) measured on
# patrol_data/datasets/login_zoom_20261201/圖片1.png (image y -> native
# 142 + (y - 102) * 1.3897, x * 1.39): above the head and below the feet.
LOGIN_ZOOM_ELLIPSES = ((756, 802, 627, 158), (557, 2703, 499, 158))
LOGIN_ZOOM_OUTER = 0.85
# Ctrl+wheel: MuMu turns the wheel into a two-finger gesture around the
# cursor, so the cursor must sit on floor with this much clearance (work px,
# ~2.5 virtual px each) from any facility, helper or Snorlax.
WHEEL_MIN_CLEARANCE = 45
HOST_WHEEL_RETRY_SECONDS = 60.0
# PMS_NO_HOST_WHEEL=1 (diagnostics only) forces the pinch fallbacks.
ENABLE_HOST_WHEEL = __import__("os").environ.get("PMS_NO_HOST_WHEEL") != "1"


def wheel_point(view):
    """Virtual point on open floor for the Ctrl+wheel cursor, or None."""
    from sleep_vision import native as to_virtual, TOP, BOTTOM
    mask = getattr(view, "ground_mask", None)
    if mask is None or not getattr(view, "camp", False):
        return None
    clear = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    clear[:TOP + 10] = clear[BOTTOM - 10:] = 0
    y, x = np.unravel_index(int(np.argmax(clear)), clear.shape)
    if clear[y, x] < WHEEL_MIN_CLEARANCE:
        return None
    return to_virtual(int(x), int(y))


def _host_wheel(engine, zoom_in=False, view=None, fallback=False):
    """Ctrl + wheel when allowed now; False (caller falls back) otherwise.
    v17x: with ``fallback`` (alignment rescue) the light-blue login areas are
    examples of open floor, not the only ones: when no open-floor point is
    found the ellipse below Snorlax's feet is tried if it is veto-free."""
    import time
    phone = engine.io
    if not callable(getattr(type(phone), "host_wheel_zoom", None)) or not ENABLE_HOST_WHEEL:
        return False
    point = wheel_point(view)
    if point is None and fallback:
        point = _ellipse_wheel_point(engine)
    if point is None:
        return False
    if time.monotonic() < getattr(engine, "host_wheel_retry_at", 0.0):
        return False
    try:
        import sleep_hostzoom
    except ImportError:
        return False
    try:
        phone.host_wheel_zoom(direction=1 if zoom_in else -1, notches=2 if zoom_in else 6, point=point)
        return True
    except sleep_hostzoom.HostZoomUnavailable as why:
        engine.host_wheel_retry_at = time.monotonic() + HOST_WHEEL_RETRY_SECONDS
        if str(why) != getattr(engine, "host_wheel_last_reason", None):
            engine.host_wheel_last_reason = str(why)
            phone.record(f"Ctrl＋滾輪暫不使用（{why}），改用雙指縮放；{HOST_WHEEL_RETRY_SECONDS:.0f} 秒後再檢查")
        return False


def _ellipse_wheel_point(engine):
    """Virtual point at the centre of the lower login ellipse (native rows
    2630+ are shown below virtual 1937), only if no hard exclusion is there."""
    phone = engine.io
    latest = getattr(engine, "latest_observation", None)
    native = phone.native_for(latest[0]) if latest and hasattr(phone, "native_for") else None
    veto_fn = getattr(engine.vision, "_native_tap_veto", None)
    if native is None or veto_fn is None:
        return None
    cx, cy, ax, ay = LOGIN_ZOOM_ELLIPSES[1]
    top, bottom = cy - ay // 2, cy + ay // 2
    scale = WORK[0] / native.shape[1]
    band = native[top:bottom]
    veto = veto_fn(cv2.resize(band, (WORK[0], max(8, round(band.shape[0] * scale))), interpolation=cv2.INTER_AREA),
                   panels=True)
    if veto[:, round((cx - ax // 2) * scale):round((cx + ax // 2) * scale)].any():
        return None
    width = native.shape[1]
    return (round(cx * 1220 / width), 1937 + round((cy - 2630) * 1220 / width))


def _strip_pinch(engine, frame, *, zoom_in=False, gentle=False, allow_unsupported=False):
    """(None, frame, view) after sending the strip pinch on a re-verified
    frame, or (reason, None, None) when it is not usable now (no input sent)."""
    phone = engine.io
    adapter = getattr(phone, "adapter", None)
    if getattr(adapter, "virtual", False) is not True or not callable(getattr(phone, "native_pinch", None)):
        return "此裝置沒有隱藏的上方草地列", None, None
    before = phone.native_for(frame) if hasattr(phone, "native_for") else None
    phone.wait(.30)
    current, observed = engine._capture()
    if not observed.camp and not (allow_unsupported and getattr(observed, "hud_verified", False)
                                  and getattr(observed, "scene_status", None) == "UNSUPPORTED_CAMP_SCENE"):
        return "畫面不是營地", None, None
    after = phone.native_for(current) if hasattr(phone, "native_for") else None
    if before is None or after is None or before.shape != after.shape:
        return "缺少原生畫面", None, None
    # v17o (20:12 live): the floor-colour gate refused every strip after a
    # return from the title (closest view read as 'canyon': floor 0%), and at
    # this view Snorlax's 「晚餐」 cooking tag reaches native y ~700. The strip
    # row is now chosen where the hard exclusions (facility name tags incl. the
    # cooking tag, tent, Snorlax body / mat, facility templates) leave both
    # finger paths clear; rocks and scenery are harmless.
    veto_fn = getattr(engine.vision, "_native_tap_veto", None)
    if veto_fn is None:
        return "沒有禁點區辨識", None, None
    scale = WORK[0] / after.shape[1]
    def ellipse_pinch():
        # v17v (user 2026-12-01 12:08, patrol_data/datasets/login_zoom_20261201/
        # 圖片1.png); v17w (12:16): every island. The closest view leaves two
        # open floor areas, above Snorlax's head and below its feet. Pinch along
        # the middle of either light-blue ellipse (fingers never on Snorlax,
        # facilities, name tags, balloons or the HUD; the path must be static).
        for cx, cy, ax, ay in LOGIN_ZOOM_ELLIPSES:
            for dy in (0, -ay // 3, ay // 3):
                y = cy + dy
                reach = ax * (1 - (dy / ay) ** 2) ** .5
                left, right = round(cx - reach * LOGIN_ZOOM_OUTER), round(cx + reach * LOGIN_ZOOM_OUTER)
                top, bottom = max(0, y - STRIP_PATH_HALF), min(after.shape[0], y + STRIP_PATH_HALF)
                band = after[top:bottom]
                veto = veto_fn(cv2.resize(band, (WORK[0], max(8, round(band.shape[0] * scale))),
                                          interpolation=cv2.INTER_AREA), panels=True)
                if np.mean(veto[:, round(left * scale):round(right * scale)] > 0) > STRIP_MAX_BLOCKED:
                    continue
                if float(np.mean(cv2.absdiff(before[top:bottom, left:right], after[top:bottom, left:right]))) > STRIP_MAX_DIFF:
                    continue
                keep = (right - left) * (STRIP_SHORT_GENTLE_KEEP if gentle else STRIP_SHORT_KEEP) / 2
                outer = [(left, y), (right, y)]
                close = [(round(cx - keep), y), (round(cx + keep), y)]
                start, end = (close, outer) if zoom_in else (outer, close)
                phone.native_pinch(current, start, end)
                return True
        return False
    if allow_unsupported and ellipse_pinch():
        return None, current, observed
    vetoes = []
    for band_rows, candidates in STRIP_BANDS:
        if band_rows[1] > after.shape[0]:
            continue
        band = after[band_rows[0]:band_rows[1]]
        strip = cv2.resize(band, (WORK[0], max(8, round(band.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        vetoes.append((band_rows, candidates, veto_fn(strip, panels=True)))
    chosen = None
    x0, x1 = round((STRIP_OUTER[0] - 30) * scale), round((STRIP_OUTER[1] + 30) * scale)
    # Whole-width rows first (unchanged behaviour), in band order.
    for band_rows, candidates, veto in vetoes:
        for y in candidates:
            r0 = max(0, round((y - STRIP_PATH_HALF - band_rows[0]) * scale))
            r1 = round((y + STRIP_PATH_HALF - band_rows[0]) * scale)
            rows = np.s_[y - STRIP_PATH_HALF:y + STRIP_PATH_HALF, STRIP_OUTER[0] - 40:STRIP_OUTER[1] + 40]
            if (float(np.mean(veto[r0:r1, x0:x1] > 0)) <= STRIP_MAX_BLOCKED
                    and float(np.mean(cv2.absdiff(before[rows], after[rows]))) <= STRIP_MAX_DIFF):
                chosen = (y, STRIP_OUTER[0], STRIP_OUTER[1])
                break
        if chosen:
            break
    if not chosen and not allow_unsupported and ellipse_pinch():
        return None, current, observed
    # v17r (2026-12-01 00:50 live): after a title return the closest view put
    # Snorlax's head across the whole strip (ZOOM_UNCONFIRMED, Reset). A shorter
    # pinch on the longest clear run of a row (fingers never on a facility,
    # Snorlax, its mat, a name tag or a balloon) zooms out just as well.
    for band_rows, candidates, veto in ([] if chosen else vetoes):
        for y in candidates:
            r0 = max(0, round((y - STRIP_PATH_HALF - band_rows[0]) * scale))
            r1 = round((y + STRIP_PATH_HALF - band_rows[0]) * scale)
            clear = ~np.any(veto[r0:r1] > 0, axis=0)
            clear[:max(0, round(STRIP_EDGE * scale))] = False
            clear[round((after.shape[1] - STRIP_EDGE) * scale):] = False
            best, run_start = None, None
            for column, free in enumerate(list(clear) + [False]):
                if free and run_start is None:
                    run_start = column
                elif not free and run_start is not None:
                    if best is None or column - run_start > best[1] - best[0]:
                        best = (run_start, column)
                    run_start = None
            if best is None:
                continue
            left, right = round(best[0] / scale) + STRIP_RUN_INSET, round(best[1] / scale) - STRIP_RUN_INSET
            if right - left < STRIP_SHORT_MIN:
                continue
            rows = np.s_[y - STRIP_PATH_HALF:y + STRIP_PATH_HALF, left:right]
            if float(np.mean(cv2.absdiff(before[rows], after[rows]))) <= STRIP_MAX_DIFF:
                chosen = (y, left, right)
                break
        if chosen:
            break
    if chosen is None:
        return "上方草地與下方隱藏列都有設施、名牌或移動物", None, None
    y, left, right = chosen
    if (left, right) == STRIP_OUTER:
        inner = STRIP_GENTLE_INNER if gentle else STRIP_INNER
    else:
        span = right - left
        keep = STRIP_SHORT_GENTLE_KEEP if gentle else STRIP_SHORT_KEEP
        middle = (left + right) / 2
        inner = (round(middle - span * keep / 2), round(middle + span * keep / 2))
    outer = [(left, y), (right, y)]
    close = [(inner[0], y), (inner[1], y)]
    start, end = (close, outer) if zoom_in else (outer, close)
    phone.native_pinch(current, start, end)
    return None, current, observed


# v17 (2026-11-30, user rule): at the start of every lap check, without any
# input, that the camera is still at the farthest view. Every lap starts at
# the bottom-left start point, so the frame saved at the first lap start is a
# same-place reference; a landmark scale above this limit means zoomed in.
LAP_FAR_SCALE_MAX = 1.04


def lap_far_status(engine, frame, view, reference):
    """('FAR'|'NOT_FAR'|'UNKNOWN', scale or None) against the lap reference."""
    vision = engine.vision
    if not reference:
        return "UNKNOWN", None
    from sleep_vision import read_image
    path = guard.local_path(reference)
    if not path.is_file():
        return "UNKNOWN", None
    ref_image = read_image(path)
    scale = scale_change(vision, vision.inspect(ref_image), view)
    if scale is None:
        scale, _ = coarse_scale(ref_image, frame)
    if scale is None:
        return "UNKNOWN", None
    return ("NOT_FAR" if scale > LAP_FAR_SCALE_MAX else "FAR"), float(scale)


def set_far(engine, first, frame, view):
    phone,vision = engine.io,engine.vision

    def observe_camp(*, after_pinch=False):
        captured, observed = engine._capture()
        if not observed.camp:
            # The regular loop classifies the notice/title on two independent
            # frames. Preserve the first one and leave zoom_pending outstanding.
            engine.recent_view = engine.captured_at,captured,observed
            reason = "雙指手勢後出現其他畫面，倍率待核對" if after_pinch else "尋找縮放路徑時出現其他畫面"
            changed = FrameChanged(reason)
            changed.input_not_sent = not after_pinch
            changed.camp_preflight = True
            raise changed
        return captured,observed

    profile = engine.read()["devices"][engine.profile]
    previous = profile.get("cmd_zoom") or {}
    try:
        gentle = bool(engine._state()[1].get("zoom_required"))
    except Exception:
        gentle = False
    scene = getattr(view,"scene_key",None)
    prior_response = (previous.get("game_version") == phone.profile["game_version"]["name"]
                      and previous.get("method") == "two_pointer" and previous.get("response_verified"))
    same_scene = bool(scene and previous.get("scene_key") == scene)
    if prior_response and same_scene and previous.get("evidence"):
        from sleep_vision import read_image
        file = guard.local_path(previous["evidence"]).resolve()
        if (file.is_relative_to((guard.DATA/"runs").resolve()) and file.is_file()
                and guard.digest(file.read_bytes())==file.stem):
            reference = vision.inspect(read_image(file))
            # A paused console can resume on the same camera view. Preserve
            # the current framing when landmarks already confirm the limit.
            if (reference.camp and getattr(reference,"scene_key",None) == scene
                    and vision.register(reference,view) is not None):
                sizes = [scale_change(vision,reference,v) for v in (first,view)]
                if all(size is not None and abs(size-1)<.005 for size in sizes):
                    return "已用最遠視角原圖核對當前地標，開始巡場"
    # A historical successful transport allows bounded observation recovery.
    # It does not prove this gesture worked, or this scene is at its zoom limit.
    transport_verified = prior_response or verified_transport(phone.profile)
    still = 0
    responded_out = False
    responded_in = False
    check_gesture = False
    recentered = 0
    path_waits = 0
    local_cancellations = 0
    strip_failures = 0
    for _ in range(14 if gentle else 9):
        # v17 (2026-11-30, user rule): Ctrl + mouse wheel on the MuMu window
        # first, when it is allowed right now (visible, current virtual desktop,
        # nobody using the computer); otherwise the floor-corridor pinch, and
        # when Snorlax leaves no corridor, the native strip above Snorlax.
        # v17c: the zoom-in check and the far-limit evidence always use a
        # pinch; a Ctrl+wheel that changes nothing is not limit evidence
        # (08:56 live: two unchanged wheel readings "confirmed" a camera that
        # was 1.5x closer than the real farthest view).
        gesture = "wheel" if not check_gesture and _host_wheel(engine, zoom_in=False, view=view) else None
        start = end = None
        if gesture is None:
            path = None
            corridor = view
            if view.ground_mask is not None and first.ground_mask is not None:
                corridor = replace(view,ground_mask=cv2.bitwise_and(first.ground_mask,view.ground_mask))
            for direction in ("right","up"):
                for alternate in range(5):
                    line = vision.drag(corridor,direction,alternate)
                    if line and np.linalg.norm(np.subtract(line[0],line[1])) >= 155 and clear_path(vision,first,line):
                        path = line
                        break
                if path:
                    break
            if not path:
                if not first.camp or not view.camp:
                    raise EngineBlocked("ZOOM_UNCONFIRMED：找不到兩指均可避開設施的連續地面")
                reason, strip_frame, strip_view = _strip_pinch(engine, frame, zoom_in=check_gesture, gentle=gentle)
                if reason is None:
                    # Sent on the re-verified frame; the response check below
                    # compares against that pre-gesture frame.
                    gesture, frame, view = "strip", strip_frame, strip_view
                elif strip_failures < 3 and getattr(getattr(phone, "adapter", None), "virtual", False) is True:
                    strip_failures += 1
                    phone.record(f"上方草地縮放暫不可用（{reason}），重新觀察")
                    phone.wait(.45)
                    first = view
                    frame,view = observe_camp()
                    continue
                else:
                    if path_waits >= 4:
                        raise EngineBlocked("ZOOM_UNCONFIRMED：找不到兩指均可避開設施的連續地面")
                    path_waits += 1
                    phone.wait(.45)
                    first = view
                    frame,view = observe_camp()
                    continue
            if path:
                a,b = map(np.asarray,path)
                # Short enough to keep substantial overlap between camera views.
                # v12: after a 選單 return the game sits at its closest zoom; the full
                # step changed the view so much (2026-11-26 03:30 live) that landmarks
                # could no longer be matched. Use a gentler step there so every
                # gesture's response stays measurable; the limit test is unchanged.
                step = GENTLE_ZOOM_STEP if gentle else .32
                inner = [tuple(np.rint(p).astype(int)) for p in (a*(1-step)+b*step, a*step+b*(1-step))]
                start, end = (inner,path) if check_gesture else (path,inner)
                gesture = "corridor"
        try:
            if gesture == "corridor":
                phone.pinch(frame,start,end,vision)
        except FrameChanged as changed:
            if not getattr(changed,"input_not_sent",False):
                raise
            local_cancellations += 1
            if local_cancellations >= 3:
                raise EngineBlocked("ZOOM_UNCONFIRMED：三次縮放路徑重新定位仍未能安全送出手勢") from changed
            # An unsent gesture does not erase an already observed zoom
            # response. Refresh both corridor frames locally instead of
            # restarting set_far and mistakenly requesting another zoom-in.
            # The previous plateau sequence is no longer consecutive here.
            still = 0
            _,first = observe_camp()
            reader = getattr(vision,"background_change",None)
            if reader and reader(view,first).get("kind") in ("TRANSLATED","SCALE_CHANGED"):
                raise HumanIntervention("縮放重新定位期間出現新的鏡頭操作")
            phone.wait(.20)
            frame,view = observe_camp()
            if reader and reader(first,view).get("kind") in ("TRANSLATED","SCALE_CHANGED"):
                raise HumanIntervention("縮放重新定位期間鏡頭仍在變動")
            phone.record(f"縮放輸入前路徑已變動（{changed}），重新核對雙幀，保留本次已確認的倍率反應")
            continue
        phone.wait(.52)
        f2,v2 = observe_camp(after_pinch=True)
        scale = scale_change(vision,view,v2)
        if scale is None:
            coarse, score = coarse_scale(frame, f2)
            if coarse is not None and ((not check_gesture and coarse <= COARSE_OUT_MAX)
                                       or (check_gesture and coarse >= COARSE_IN_MIN)):
                # A large, clearly measured response. It proves the gesture
                # worked; the far limit itself still needs two stationary
                # readings below.
                if check_gesture:
                    responded_in = True
                else:
                    responded_out = True
                still = 0
                phone.evidence(f2,"zoom-coarse-response")
                phone.record(f"雙指{'放大校準' if check_gesture else '縮遠'}變化過大、地標無法逐點對應；"
                             f"整體畫面比例約 {coarse:.2f}（相似度 {score:.2f}），確認手勢有效，從新視角繼續核對")
                check_gesture = False
                first,frame,view=v2,f2,v2
                continue
            phone.evidence(frame,"zoom-before-unconfirmed")
            phone.evidence(f2,"zoom-after-unconfirmed")
            if transport_verified and recentered < 2:
                recentered += 1
                still = 0
                first,frame,view=v2,f2,v2
                phone.record("縮放後地標重疊不足，從目前營地重新確認視角")
                continue
            raise EngineBlocked("ZOOM_UNCONFIRMED：縮放前後營地地標不足以核對")
        if scale<.985 and not check_gesture:
            responded_out = True
            still = 0
        elif scale>1.015 and check_gesture:
            responded_in = True
            still = 0
        elif check_gesture:
            raise EngineBlocked("ZOOM_UNCONFIRMED：無法從實際視野變化驗證雙指手勢")
        elif gesture == "wheel" and .985<=scale<=1.015:
            import time
            engine.host_wheel_retry_at = time.monotonic() + HOST_WHEEL_RETRY_SECONDS
            still = 0
            phone.record("Ctrl＋滾輪後倍率未變，不當作最遠證據，改用雙指確認")
            first,frame,view=v2,f2,v2
            continue
        elif .985<=scale<=1.015:
            reader = getattr(vision,"background_change",None)
            change = reader(view,v2) if reader else {"kind":"UNKNOWN"}
            # Scale 1 with a camera translation is a pan, not a zoom plateau.
            # Keep motion() as the separate animation/liveness requirement.
            stationary = (change.get("kind") == "STABLE" and
                          vision.motion(view,v2,"up") == "NO_MOVEMENT_CONFIRMED")
            if not stationary and getattr(getattr(phone, "adapter", None), "virtual", False) is True:
                # v13 MuMu: an outward pinch at the zoom limit pans the camera
                # sideways (~150 work px, 2026-11-26 live) while the landmark
                # scale stays 1.000. The scale plateau is the limit evidence;
                # the position is re-established by the patrol's edge search.
                stationary = change.get("kind") in ("STABLE", "TRANSLATED")
            still = still + 1 if stationary else 0
            if not stationary:
                phone.record("倍率未變，但鏡頭仍位移或地標未確認，不計入最遠視角證據")
        else:
            still=0
        phone.record(f"雙指{'放大校準' if check_gesture else '縮遠'}，地標比例 {scale:.3f}")
        if still>=2 and responded_out:
            proof=phone.evidence(f2,"zoom-farthest")
            with engine._update() as (_,cp,__,___):
                cp["zoom_evidence"]=proof
                cp.update(still=0, unknown=0, position=[0,0], last_start=None, home_position=None, edges={})
                for target in (cp["tracks"] + cp.get("pending_drops",[]) + list(cp.get("feet_owners",{}).values())
                               + cp.get("bubble_reframe",{}).get("sites",[])):
                    target["unlocated"]=True
            with engine.edit() as state:
                state["devices"][engine.profile]["cmd_zoom"]={"game_version":phone.profile["game_version"]["name"],
                    "method":"two_pointer","response_verified":True,"evidence":proof,
                    "scene_key":scene,"response_source":"observed_zoom_out","reverse_checked":responded_in,
                    "limit_basis":"two_stationary_out_attempts"}
            engine.recent_view=engine.captured_at,f2,v2
            return "視角已縮至最遠，兩次雙指縮遠後地標倍率穩定"
        if still>=2 and responded_in and not responded_out:
            raise EngineBlocked("ZOOM_UNCONFIRMED：已確認放大，但未確認縮遠回復，不能當作最遠視角")
        check_gesture = still>=2 and not responded_out
        first,frame,view=v2,f2,v2
    raise EngineBlocked("ZOOM_UNCONFIRMED：縮放範圍仍未確認")
