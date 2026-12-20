"""Verify camp camera scale using static background landmarks on the USB phone."""
import cv2
import numpy as np

from sleep_loop import EngineBlocked, FrameChanged, HumanIntervention, clear_path
from sleep_vision import FLOOR_SCENES, WORK, TOP, BOTTOM, hud_mask
import patrol_guard as guard
import sleep_geometry as geo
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
    # FullScreen: the scenery strip at the top of the landscape world (beside
    # the HUD panels) moves with the camera; the HUD itself never counts.
    mask[TOP:geo.work_box((0, 0, 1, 300))[3], :] = 255
    mask[hud_mask(mask.shape) > 0] = 0
    return mask


def _scale_sift_features(detector, view, mask, *, close=False):
    """v24h (運行流暢性 O6): 快取每張 View 於 scale_change 中的 SIFT 特徵，避免連拍縮遠每張重算兩次。"""
    cache = getattr(view, "background_cache", None)
    key = "_scale_sift_close" if close else "_scale_sift"
    if isinstance(cache, dict) and key in cache:
        return cache[key]
    gray = cache.get("gray") if isinstance(cache, dict) else None
    if gray is None:
        gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
    pair = detector.detectAndCompute(gray, mask)
    if isinstance(cache, dict):
        cache[key] = pair
    return pair


def scale_change(vision, a, b):
    if not a.camp or not b.camp:
        return None
    detector = cv2.SIFT_create(nfeatures=2200,contrastThreshold=.012)
    masks = [_scale_landmarks(v) for v in (a,b)]
    if any(not m.any() for m in masks):
        return None
    scale = _fit_scale_pairs([_scale_sift_features(detector, v, m, close=False) for v, m in zip((a, b), masks)])
    if scale is not None:
        return scale
    # A close view centered on Snorlax has very little overlapping scenery
    # when the game recenters during a pinch. Use the bed, paws and face as
    # additional scale cues only for a positively located, screen-filling body.
    if (getattr(a,"scene_key",None) not in FLOOR_SCENES and getattr(b,"scene_key",None) not in FLOOR_SCENES
            and any(o.role=="snorlax" and o.box[2]-o.box[0] > 400 for o in vision._objects(a.image))):
        for mask in masks:
            mask[TOP:BOTTOM] = 255
            mask[hud_mask(mask.shape) > 0] = 0
        return _fit_scale_pairs([_scale_sift_features(detector, v, m, close=True) for v, m in zip((a, b), masks)], close=True)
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
# FullScreen: virtual rows of the landscape world (top edge to the bottom bar).
WORLD_ROWS = (0, geo.to_virtual((0, geo.BOTTOM_BAR_TOP))[1])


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


def _fit_scale_pairs(pairs, close=False):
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


def _fit_scale(detector, grays, masks, close=False):
    pairs = [detector.detectAndCompute(gray,mask) for gray,mask in zip(grays,masks)]
    return _fit_scale_pairs(pairs, close=close)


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
# FullScreen (landscape 3840x2400): there are no hidden native rows. The same
# veto-checked row pinch is used on open world rows above Snorlax (below the
# research capsule) and above the bottom buttons, inside the action rectangle.
STRIP_OUTER = (600, 3240)
STRIP_INNER = (1500, 2340)
STRIP_GENTLE_INNER = (1100, 2740)
STRIP_BAND = (478, 800)
STRIP_CANDIDATE_Y = (560, 620, 680, 740, 520)
STRIP_BANDS = ((STRIP_BAND, STRIP_CANDIDATE_Y), ((1560, 1852), (1640, 1700, 1760, 1800, 1600)))
STRIP_EDGE = 40            # native px kept clear of the screen edge
STRIP_RUN_INSET = 20       # native px between a finger and the end of a clear run
STRIP_SHORT_MIN = 330      # shortest clear run (native px) for a short pinch
STRIP_SHORT_KEEP = 0.25    # inner finger spread / run length (zoom out)
STRIP_SHORT_GENTLE_KEEP = 0.45
# v17v: login closest-view safe ellipses (native cx, cy, semi-axes) measured on
# patrol_data/datasets/login_zoom_20261201/圖片1.png (image y -> native
# 142 + (y - 102) * 1.3897, x * 1.39): above the head and below the feet.
LOGIN_ZOOM_ELLIPSES = ((756, 802, 627, 158), (557, 2703, 499, 158))
# FullScreen v23d (2026-12-04 使用者定案): 橫向畫面幾乎均為縮放安全區，雙指點在幫手
# 寶可夢身上縮放亦安全；僅須避開中央卡比獸、樹果籃、左上帳篷區、右下午睡島告示牌，以及
# 上下方的橫幅與活動按鈕（HUD）。以下橢圓作為最近鏡頭優先嘗試的左右開闊走廊，並搭配全區
# 橫向候選列（LANDSCAPE_ZOOM_ROWS）使用；不再等待使用者核對。
LOGIN_ZOOM_ELLIPSES = ((634, 1152, 384, 96), (2746, 1536, 326, 86))
LOGIN_ZOOM_OUTER = 0.85
LANDSCAPE_ZOOM_ROWS = (1150, 1350, 1520, 950, 620, 740, 1680, 1780, 540)


def landscape_zoom_veto(vision, native):
    """建立 3840x2400 橫向縮放專用禁區遮罩（work 尺寸 1866x1166，255 表示不可落指）。

    僅避開使用者明定的 5 類區域：
    1. 上下方的橫幅與活動按鈕（y < 478、y > 1852 及所有 HUD_NATIVE）
    2. 中央卡比獸（含肚皮與床墊，不誤擋周邊藍色幫手寶可夢）
    3. 樹果籃
    4. 左上帳篷區（含露營組合／薰香／鍋子設施與名牌）
    5. 右下午睡島告示牌（含名牌與下方木牌）
    幫手寶可夢不列入禁區，允許雙指直接落於幫手身上進行縮放。
    """
    h, w = WORK[1], WORK[0]
    work = cv2.resize(native, (w, h), interpolation=cv2.INTER_AREA)
    sx, sy = w / native.shape[1], h / native.shape[0]
    veto = hud_mask((h, w))
    # 上下橫幅與活動按鈕外擴保護帶
    veto[:max(0, round(geo.ACTION_NATIVE[1] * sy)), :] = 255
    veto[min(h, round(geo.ACTION_NATIVE[3] * sy)):, :] = 255
    for l, t, r, b in geo.HUD_NATIVE:
        x0, y0 = max(0, round((l - 20) * sx)), max(0, round((t - 20) * sy))
        x1, y1 = min(w, round((r + 20) * sx)), min(h, round((b + 20) * sy))
        veto[y0:y1, x0:x1] = 255

    def mark(x0, y0, x1, y1, pad=10):
        lx, ly = max(0, round(x0 - pad)), max(0, round(y0 - pad))
        rx, ry = min(w, round(x1 + pad)), min(h, round(y1 + pad))
        if rx > lx and ry > ly:
            veto[ly:ry, lx:rx] = 255

    # 1. 透過物件辨識標出中央卡比獸、樹果籃與設施（僅掃描非幫手角色，跳過耗時的幫手物種模板）
    snorlax_marked = False
    if hasattr(vision, "_objects"):
        try:
            objects = vision._objects(work, roles={"snorlax", "basket", "tent", "facility", "pot", "incense"})
        except TypeError:
            try:
                objects = vision._objects(work)
            except Exception:
                objects = ()
        except Exception:
            objects = ()
        for obj in objects:
            role = getattr(obj, "role", "")
            box = getattr(obj, "box", None)
            if not box:
                continue
            if role == "snorlax":
                mark(*box, pad=12)
                snorlax_marked = True
            elif role in ("basket", "tent", "facility", "pot", "incense"):
                mark(*box, pad=12)

    from sleep_vision import FACILITY_LABEL_SCORE, FACILITY_MIN_SCORE, FACILITY_SCALES

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    # 2. 中央卡比獸備援偵測（最近鏡頭／夜景未命中標準模板時）：只取中央區塊面積夠大的卡比獸
    # 青藍身體與床墊（area >= 1000 work px²），涵蓋整個米白肚皮，不誤擋外圍藍色幫手（赫拉克羅斯）。
    snorlax_box = None
    if not snorlax_marked:
        cx0, cx1 = round(1300 * sx), round(2540 * sx)
        cy0, cy1 = round(320 * sy), round(1480 * sy)
        center = hsv[cy0:cy1, cx0:cx1]
        snorlax = (cv2.inRange(center, (84, 170, 50), (103, 255, 200))
                   | cv2.inRange(center, (88, 25, 140), (112, 170, 255)))
        snorlax = cv2.morphologyEx(snorlax, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(snorlax)
        boxes = [(stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                  stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH],
                  stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT])
                 for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 1000]
        if boxes:
            snorlax_box = (cx0 + min(b[0] for b in boxes), cy0 + min(b[1] for b in boxes),
                           cx0 + max(b[2] for b in boxes), cy0 + max(b[3] for b in boxes))
            mark(*snorlax_box, pad=14)

    # 3. 左上帳篷區（含夜景較暗的黃色帳篷）
    tx1, ty1 = round(1400 * sx), round(1100 * sy)
    tent = cv2.inRange(hsv[:ty1, :tx1], (18, 90, 80), (35, 255, 255))
    count, _, stats, _ = cv2.connectedComponentsWithStats(tent)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area >= 120:
            mark(x, y, x + bw, y + bh, pad=22)

    # 4. 設施名牌（露營組合、薰香、鍋子、午睡島等）並向下延伸涵蓋午睡島木牌本體
    if hasattr(vision, "_facility_labels"):
        for tag in vision._facility_labels(hsv):
            l, t, r, b = tag.box
            mark(l, t, r, b + 95, pad=10)

    # 5. 樹果籃（若樹果籃局部被氣泡遮住未命中模板，依卡比獸右腳外側固定相對位置補設保護框）
    baskets = vision._berry_boxes(work) if hasattr(vision, "_berry_boxes") else ()
    for basket in baskets:
        mark(*basket.box, pad=12)
    if not baskets and snorlax_box is not None:
        bx0 = snorlax_box[2] - 110
        by0 = snorlax_box[3] - 20
        mark(bx0, by0, snorlax_box[2] + 90, by0 + 135, pad=10)

    # 6. 各島已知設施模板（採與 Vision._island_facilities 相同的半解析度比對並優先重用預縮放快取）
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gray_half = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    scaled_map = getattr(vision, "_island_facilities_scaled", None)
    if scaled_map:
        for bank in scaled_map.values():
            for label, scaled_list in bank:
                threshold = FACILITY_LABEL_SCORE.get(label, FACILITY_MIN_SCORE)
                for _, t_img in scaled_list:
                    if t_img.shape[0] >= gray_half.shape[0] or t_img.shape[1] >= gray_half.shape[1]:
                        continue
                    res = cv2.matchTemplate(gray_half, t_img, cv2.TM_CCOEFF_NORMED)
                    _, score, _, (x, y) = cv2.minMaxLoc(res)
                    if score >= threshold:
                        mark(2 * x, 2 * y - 18, 2 * (x + t_img.shape[1]), 2 * (y + t_img.shape[0]), pad=12)
    else:
        for bank in getattr(vision, "island_facilities", {}).values():
            for label, template in bank:
                threshold = FACILITY_LABEL_SCORE.get(label, FACILITY_MIN_SCORE)
                for sc in FACILITY_SCALES:
                    t_img = cv2.resize(template, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                    if t_img.shape[0] >= gray_half.shape[0] or t_img.shape[1] >= gray_half.shape[1]:
                        continue
                    res = cv2.matchTemplate(gray_half, t_img, cv2.TM_CCOEFF_NORMED)
                    _, score, _, (x, y) = cv2.minMaxLoc(res)
                    if score >= threshold:
                        mark(2 * x, 2 * y - 18, 2 * (x + t_img.shape[1]), 2 * (y + t_img.shape[0]), pad=12)
    return veto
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
    if getattr(getattr(phone, "adapter", None), "landscape", False):
        return None   # portrait virtual mapping only; landscape uses the pinch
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
    if before is None:
        return "缺少原生畫面", None, None
    veto_fn = getattr(engine.vision, "_native_tap_veto", None)
    landscape_native = before.shape[:2] == (geo.NATIVE_SCREEN[1], geo.NATIVE_SCREEN[0])
    if veto_fn is None and not landscape_native:
        return "沒有禁點區辨識", None, None
    # v24c 修正（17:34 實機 STALE_FRAME）：於擷取第二張畫面之前即先依 before 計算橫向縮放禁區，
    # 不佔用 capture 後的 5 秒鮮度核對視窗；實際落指走廊仍會在下方以 absdiff(before, after) 核對靜止。
    full_veto = landscape_zoom_veto(engine.vision, before) if landscape_native else None
    phone.wait(.30)
    current, observed = engine._capture()
    if not observed.camp and not (allow_unsupported and getattr(observed, "hud_verified", False)
                                  and getattr(observed, "scene_status", None) == "UNSUPPORTED_CAMP_SCENE"):
        return "畫面不是營地", None, None
    after = phone.native_for(current) if hasattr(phone, "native_for") else None
    if after is None or before.shape != after.shape:
        return "缺少原生畫面", None, None
    scale = WORK[0] / after.shape[1]
    sy = WORK[1] / after.shape[0] if landscape_native else scale

    def ellipse_pinch():
        # 優先嘗試左右開闊區；橫向模式下使用放寬禁區（允許雙指落於幫手身上，
        # 仍嚴格避開中央卡比獸、樹果籃、左上帳篷區、右下午睡島告示牌及上下 HUD）。
        for cx, cy, ax, ay in LOGIN_ZOOM_ELLIPSES:
            for dy in (0, -ay // 3, ay // 3):
                y = cy + dy
                reach = ax * (1 - (dy / ay) ** 2) ** .5
                left, right = round(cx - reach * LOGIN_ZOOM_OUTER), round(cx + reach * LOGIN_ZOOM_OUTER)
                top, bottom = max(0, y - STRIP_PATH_HALF), min(after.shape[0], y + STRIP_PATH_HALF)
                if left < 0 or right > after.shape[1] or bottom - top < 8:
                    continue
                if full_veto is not None:
                    r0, r1 = max(0, round(top * sy)), min(WORK[1], round(bottom * sy))
                    c0, c1 = max(0, round(left * scale)), min(WORK[0], round(right * scale))
                    if float(np.mean(full_veto[r0:r1, c0:c1] > 0)) > STRIP_MAX_BLOCKED:
                        continue
                else:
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
    if full_veto is not None:
        vetoes.append(((0, after.shape[0]), LANDSCAPE_ZOOM_ROWS, full_veto))
    else:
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
            r0 = max(0, round((y - STRIP_PATH_HALF - band_rows[0]) * sy))
            r1 = round((y + STRIP_PATH_HALF - band_rows[0]) * sy)
            rows = np.s_[y - STRIP_PATH_HALF:y + STRIP_PATH_HALF, STRIP_OUTER[0] - 40:STRIP_OUTER[1] + 40]
            if (float(np.mean(veto[r0:r1, x0:x1] > 0)) <= STRIP_MAX_BLOCKED
                    and float(np.mean(cv2.absdiff(before[rows], after[rows]))) <= STRIP_MAX_DIFF):
                chosen = (y, STRIP_OUTER[0], STRIP_OUTER[1])
                break
        if chosen:
            break
    if not chosen and not allow_unsupported and ellipse_pinch():
        return None, current, observed
    # Longest clear horizontal run on each candidate row (avoids Snorlax, basket,
    # tent, Nap Island signpost and HUD while allowing helpers on landscape).
    for band_rows, candidates, veto in ([] if chosen else vetoes):
        for y in candidates:
            r0 = max(0, round((y - STRIP_PATH_HALF - band_rows[0]) * sy))
            r1 = round((y + STRIP_PATH_HALF - band_rows[0]) * sy)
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
    path = guard.run_image(reference)
    if path is None or guard.digest(path.read_bytes()) != path.stem:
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
    # v24b: 左右涵蓋檢查測得位移判定未拉最遠時，須略過舊原圖捷徑，實際重新雙指拉遠並更新原圖。
    ref_checked = False
    if not getattr(engine, "force_zoom_pinch", False) and prior_response and same_scene and previous.get("evidence"):
        from sleep_vision import read_image
        file = guard.run_image(previous["evidence"])
        if file is not None and guard.digest(file.read_bytes())==file.stem:
            ref_checked = True
            reference = vision.inspect(read_image(file))
            # A paused console can resume on the same camera view. Preserve
            # the current framing when landmarks already confirm the limit.
            if (reference.camp and getattr(reference,"scene_key",None) == scene
                    and vision.register(reference,view) is not None):
                sizes = [scale_change(vision,reference,v) for v in (first,view)]
                if all(size is not None and abs(size-1)<.005 for size in sizes):
                    return "已用最遠視角原圖核對當前地標，開始巡場"
    # v24h (運行流暢性 O6): 若檢查歷史最遠原圖未命中且耗時已讓現有畫面老化逾 2 秒，
    # 先取一張新鮮營地畫面再進雙指縮放，避免帶著快過期的舊幀直接撞上 5 秒鮮度紅線爆 STALE_FRAME。
    if ref_checked and getattr(phone, "last_capture_at", 0.0):
        import time as _time
        if _time.monotonic() - phone.last_capture_at > 2.0:
            first = view
            frame, view = observe_camp()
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
    prefer_relaxed = False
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
            if not prefer_relaxed:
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
            prefer_relaxed = False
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
                try:
                    phone.pinch(frame, start, end, vision, before_view=view)
                except TypeError:
                    phone.pinch(frame, start, end, vision)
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
            if getattr(getattr(phone, "adapter", None), "landscape", False):
                prefer_relaxed = True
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
