"""Recognize one authorized menu/popup step in a fresh POCO F6 BGR frame."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import cv2
import numpy as np

from patrol_guard import ROOT  # v13e: honours PMS_PROJECT_ROOT for code snapshots
import sleep_geometry as geo
LABELS = ROOT / "patrol_data/datasets/popups_and_events/control_labels"
BAG_SAMPLE = "skill_bag_full_user_20261116"
# v23: landscape wording of the same skill-blocked prompt (user P0 sample).
BAG_SKILL_SAMPLE = "skill_bag_full_landscape_20261204"
HELPER_DISPLAY_NAMES = {"heracross":"赫拉克羅斯","shuckle":"壺壺","dragonite":"快龍","salamence":"暴飛龍","mew":"夢幻","sceptile":"蜥蜴王","helper":"幫手寶可夢"}
USER_SAMPLES = ROOT / "patrol_data/datasets/user_20261121"


@dataclass(frozen=True)
class Notice:
    sample: str
    title: str
    # Native reference crops contain the specific title, body or exact value.
    landmarks: tuple
    button: tuple | None = None
    # Only these positively identified information pages allow Android Back if
    # their exit is missing and their other, untouched footer is still visible.
    back_landmark: tuple | None = None


NOTICES = {
    "TIMEZONE_NOTICE": Notice("11-21-02-03-53-458", "遊戲提示裝置時區已變更，須從標題重新開始",
        ((183,971,371,1029), (331,1213,844,1274), (280,1283,928,1347)), (568,1523,652,1580)),
    "SKILL_CAP_70": Notice("11-18-20-55-22-085", "料理漂亮成功的機率提升量已達上限值 70%，無法使用主技能",
        ((180,865,509,922), (308,1106,911,1165), (407,1178,658,1239), (660,1180,712,1234),
         (716,1180,768,1234))),
    "RANK_UP": Notice("11-20-19-24-48-076", "卡比獸級別提升",
        ((402,1387,815,1446), (575,1759,647,1805)), (565,1754,657,1812)),
    "RECIPE_MENU": Notice("11-21-01-23-05-498", "料理選單",
        ((189,450,385,506), (512,742,905,797)), (553,2090,669,2148), (931,1274,1028,1327)),
    "INCENSE": Notice("11-21-01-23-09-350", "設置薰香",
        ((187,751,378,810), (419,953,805,1020), (244,1342,314,1433),
         (575,1342,645,1433), (904,1342,974,1433)), (566,1750,656,1810)),
    "CAMP_SET": Notice("11-21-01-23-37-087", "好露營組合",
        ((194,467,431,523), (306,1218,906,1272)), (297,2077,408,2135), (825,2078,935,2134)),
    "EVENT_NEWS": Notice("11-21-01-24-02-851", "大餐週活動說明",
        ((396,549,941,616), (102,1418,786,1470)), (298,2092,408,2149), (780,2091,971,2149)),
    "EVENT_BONUS": Notice("11-21-01-24-07-547", "活動獎勵",
        ((181,582,371,637), (176,1107,645,1161)), (569,1931,651,1980)),
    "NAP_ISLAND": Notice("11-21-01-24-15-637", "午睡島移動確認",
        ((180,825,558,885), (396,1352,818,1411)), (318,1668,430,1729)),
    "COOK": Notice("11-21-07-25-36-986", "做料理確認",
        ((178,791,331,849), (513,1106,715,1254)), (319,1692,427,1753)),
}

NOTICE_DIGESTS = {
    "TIMEZONE_NOTICE": "3c95594e42d7ebc73f8805d9f2e3daf4574bd1ee4aae5c48487c5aa212192ee9",
    "SKILL_CAP_70": "ac651ebb2ad781b540c141b78e2ba306c0223ea45db597bafd98af48fa8aa85d",
    "RANK_UP": "55ed3f9535274677ef7a566e1310aaf2d28806d27a5c0b6accb7b91771a6780a",
    "RECIPE_MENU": "dc5e6ca793823cf144411585a68211f68f9ddddc4419155d74080cca53a3217a",
    "INCENSE": "8b61ebd5c88921f7613992d178eb624cff9c0070355c2879e2729c0825011ad8",
    "CAMP_SET": "18221c1dccc7eccd99c67d9c3f35b1dd59d3e28fa830a807bf5260801f0a4e69",
    "EVENT_NEWS": "a76111babacba6c7fcb6c8ff9429cbce5010ccb46ae5e020831915e2743271ec",
    "EVENT_BONUS": "372e75d02f8ff016a9ec2e416834801e7954f6b112786debfa7acb28b1ea8d83",
    "NAP_ISLAND": "f42a76cd076be8168f6de9c703b6da1dd480c6b613d7f51f264e710ceb6f994a",
    "COOK": "f7cb70489bc275d2076a63559fadccffefee696152264a565aed46e16cfecb8f",
}


@lru_cache(maxsize=1)
def _notice_templates():
    templates = {}
    for key, notice in NOTICES.items():
        source = USER_SAMPLES / f"Screenshot_2026-{notice.sample}_jp.pokemon.pokemonsleep.jpg"
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != NOTICE_DIGESTS[key]:
            raise ValueError(f"已校準的遊戲提示原圖已變更：{source.name}")
        native = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if native is None or native.shape[:2] != (2712,1220):
            raise ValueError(f"非預期的遊戲提示原圖尺寸：{source.name}")
        small = _Screen(native, {}).image
        regions = (*notice.landmarks, notice.button, notice.back_landmark)
        for box in filter(None, regions):
            x,y,r,b = (round(value*.3) for value in box)
            templates[key, box] = small[y:b,x:r].copy()
    return templates


# v15 (2026-11-28, user-approved): generic in-game notice. Any centred game
# dialog whose button row offers "OK" (preferred) or "關閉" is acknowledged,
# unless the page text contains a forbidden wording. Samples:
# patrol_data/datasets/popups_and_events/game_notices_20261128/原始附件/.
NOTICE_OK = ("OK", "0K")
NOTICE_CLOSE = ("關閉",)
# v23 (user 2026-12-04): OK, X, 關閉 and 返回 all close a window opened by
# mistake (no order among them). A window whose text holds a forbidden word is
# never answered with OK; only its X / 關閉 / 返回 / 取消 (the full-bag and sale
# flows read their own pages and are not handled here).
NOTICE_X = ("X", "×", "✕", "╳")
NOTICE_BACK = ("返回",)
# v16b (user 2026-11-28 17:26): 「取消」 is the last resort (e.g. the 設置薰香 list).
NOTICE_CANCEL = ("取消",)
# v16g (user 2026-11-29 11:50): in-game 「更新」 pages may be answered (更新 first);
# 更新 / 下載資料 are therefore no longer forbidden words here.
NOTICE_FORBIDDEN = (r"購買|鑽石|刪除|帳號|登入|登出|註冊|引繼|資料轉移|帳號連結|初始化|修復資料|"
                    r"開始新遊戲|維護|重設|重置|清除|出售|包包")
# Result names: GAME_NOTICE_TITLE when the text says the game restarts from the
# title page (error / timezone / day change), otherwise GAME_NOTICE.
GENERIC_NOTICES = ("GAME_NOTICE", "GAME_NOTICE_TITLE", "GAME_UPDATE", "COOK_SCREEN", "NAP_ISLAND")
# v17m (2026-11-30 18:46): a prompt that would take the camera out of the camp
# (「要移動到午睡島嗎？」 取消／OK) is always cancelled; on the 午睡島 page itself
# only its bottom-left 「返回」 is used.
NOTICE_LEAVE_CAMP = r"要移動到|移動到午睡島|前往午睡島"
# v16f: in-game data update window (sample 2026-11-29 10:55: 「下載資料」 即將下載更新資料。
# (0.7MB) 建議使用Wi-Fi網路進行下載。 取消／下載). Always download / update.
UPDATE_TEXT = r"更新|即將下載|下載資料|資料下載|追加資料"
UPDATE_BUTTONS = ("更新", "下載", "下載資料", "開始下載", "立即更新", "前往更新")
UPDATE_FORBIDDEN = r"購買|鑽石|刪除|帳號|登入|登出|引繼|資料轉移|初始化|修復資料|重設|重置|清除|出售"


# v14: Phone sets this to map a captured (virtual) frame to its native screen.
NATIVE_LOOKUP = None
# v16d (2026-11-29): the main menu's close bar on MuMu 4 matches the POCO crop
# with NCC 0.98 (unique, next best 0.21) but a colour offset of ~25 levels.
MENU_CLOSE_MAX_DIFF = 32
# v16e: 「關閉」 centre above the end of the sheet's white margins (127 of 3440 px).
NOTICE_SHEET_CLOSE_OFFSET = 0.0369
# Phases of the social flow that look at the main menu / research pages
# rather than the camp; on a mapped (virtual) screen they are read natively.
SOCIAL_MENU_PHASES = ("MENU", "RESULT", "RESULT_RETRY", "ACK", "RETURN", "AFTER_FRIENDSHIP", "RETURN_MENU",
                      "EXIT_PREVIOUS")
SOCIAL_RETURN_PHASES = ("ACK", "RETURN", "AFTER_FRIENDSHIP", "RETURN_MENU", "EXIT_PREVIOUS", "CAMP")
# Virtual point tapped to leave the title page when only the native screen
# showed the start prompt: native (720, ~1857) on MuMu 4, the title Snorlax.
TITLE_TAP_VIRTUAL = (610, 1500)


def notice_sheet_close(image):
    """v16e (2026-11-29 07:52 incident): the 「通知」 sheet over the main menu,
    found by its frame only, not by its (possibly still loading) content:
    a full-width green header band (measured y 638-772 of 3440, i.e. 3.9 %%
    of the height, top at 18.5 %%) directly above a tall white sheet (to y 2769,
    58 %% of the height). Returns the native point of its bottom 「關閉」 button
    (white margin end y 2739 - 3.69 %% of the height = y 2612, centred), else None.
    Never used for short dialogs (錯誤／時區變更): the sheet must be >= 45 %% tall."""
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        return None
    h, w = image.shape[:2]
    x0, x1 = int(.06 * w), int(.94 * w)
    hsv = cv2.cvtColor(image[:, x0:x1], cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] >= 55) & (hsv[..., 0] <= 80) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 150)).mean(1)
    # The sheet's side margins stay white even while banners load in the middle.
    margin = list(range(int(.045 * w), int(.065 * w))) + list(range(int(.935 * w), int(.955 * w)))
    white = (image[:, margin].min(2) >= 238).mean(1)
    y, top = int(.10 * h), None
    while y < int(.40 * h):
        if green[y] >= .85:
            start = y
            while y < h and green[y] >= .85:
                y += 1
            if .025 * h <= y - start <= .060 * h:
                top = (start, y)
                break
        y += 1
    if top is None:
        return None
    bottom, gap = top[1], 0
    while bottom < h and gap <= 8:
        gap = 0 if (white[bottom] >= .90 or bottom - top[1] < 6) else gap + 1
        bottom += 1
    bottom -= gap
    if bottom - top[1] < .45 * h:
        return None
    cy, cx = bottom - round(NOTICE_SHEET_CLOSE_OFFSET * h), w // 2
    glyph = cv2.cvtColor(image[cy - round(.012 * h):cy + round(.012 * h), int(.40 * w):int(.60 * w)],
                         cv2.COLOR_BGR2GRAY)
    if glyph.size == 0 or float((glyph < 120).mean()) < .01 or float((glyph > 220).mean()) < .5:
        return None
    return cx, cy


# ---- FullScreen (2026-12-03): landscape pages ---------------------------------
# Full-screen pages (main menu, research, bag, dialogs, title) are laid out by
# the game as a centred portrait-like column at 1.11x the POCO scale. The
# column cropped from the native 3840x2400 screen and scaled to 1220 px wide is
# a POCO-scale "page" (1220x2162): the calibrated templates, OCR rules and
# relative search areas below run on it unchanged; every point found on a page
# is mapped back to native landscape pixels and returned with native=True.
PAGE_SCALE = geo.PAGE_WIDTH / (geo.PAGE_COLUMN_NATIVE[1] - geo.PAGE_COLUMN_NATIVE[0])


def landscape_native(frame):
    """The native 3840x2400 screen of a landscape frame (virtual canvas or
    native), else None (portrait / page frames)."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    if frame.shape[:2] == (geo.NATIVE_SCREEN[1], geo.NATIVE_SCREEN[0]):
        return frame
    if frame.shape[:2] != (geo.VIRTUAL[1], geo.VIRTUAL[0]):
        return None
    native = NATIVE_LOOKUP(frame) if NATIVE_LOOKUP else None
    if isinstance(native, np.ndarray) and native.shape[:2] == (geo.NATIVE_SCREEN[1], geo.NATIVE_SCREEN[0]):
        return native
    return cv2.resize(frame, geo.NATIVE_SCREEN, interpolation=cv2.INTER_AREA)


def to_page(frame):
    """POCO-scale page image of a landscape frame; other frames unchanged."""
    native = landscape_native(frame)
    if native is None:
        return frame
    x0, x1 = geo.PAGE_COLUMN_NATIVE
    column = native[:, x0:x1]
    return cv2.resize(column, (geo.PAGE_WIDTH, round(native.shape[0] * PAGE_SCALE)), interpolation=cv2.INTER_AREA)


def page_to_native(point):
    x, y = point
    return (int(round(x / PAGE_SCALE + geo.PAGE_COLUMN_NATIVE[0])), int(round(y / PAGE_SCALE)))


def _native_title_target(native, step):
    """OCR has already confirmed title, footer/brand and start text. Anchor to its blue strip."""
    from dataclasses import replace
    roi = native[1800:2240]
    day = cv2.inRange(roi, (205,115,30), (255,198,130))
    night = cv2.inRange(roi, (242,236,225), (255,255,249))
    strips = []
    for mask in (day, night):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        strips.extend((mask,x,y,w,h) for x,y,w,h in map(cv2.boundingRect, contours)
                      if 900 <= w <= 1000 and 70 <= h <= 90)
    if len(strips) != 1:
        return None
    mask,x,y,w,h = strips[0]
    if mask is night:
        # Night uses the inverse palette. Require both side marks and the
        # blue lettering itself even when OCR is supplied by a cached reader.
        for col in (x-28, x+w+27):
            if col < 5 or col+5 >= mask.shape[1] or np.mean(mask[y+6:y+h-6,col-5:col+5]>0)<.90:
                return None
        cx,cy = x+w//2, y+h//2
        ink = cv2.inRange(roi[cy-26:cy+26,cx-136:cx+120],(160,55,0),(245,145,95))
        if cv2.countNonZero(ink)<2000:
            return None
    px,py = step.point
    if (abs(x+w//2-1928)>8 or abs(y+h//2-224)>6
            or not x+w*.35 < px < x+w*.65 or abs(py-1800-y-h//2)>12
            or np.mean(mask[y+5:y+h-5,x+8:x+w-8]>0)<.86):
        return None
    return replace(step,point=(x+w//2,1800+y+h//2))


def _on_page(method):
    """Run an EventReader method on the landscape page and map its point back."""
    from functools import wraps

    @wraps(method)
    def wrapper(self, frame, *args, **kwargs):
        native = landscape_native(frame)
        if native is None:
            return method(self, frame, *args, **kwargs)
        page = to_page(frame)
        # v23: a reader may also need the whole landscape screen (the title
        # page puts Ver./MENU in the corners, outside the centre column).
        previous, self.page_source = getattr(self, "page_source", None), native
        try:
            step = method(self, page, *args, **kwargs)
        finally:
            self.page_source = previous
        if isinstance(step, EventStep) and step.point is not None and not step.native:
            from dataclasses import replace as _replace
            step = _replace(step, point=page_to_native(step.point), native=True)
        if isinstance(step, EventStep) and step.result == "GAME_TITLE" and step.point:
            return _native_title_target(native, step)
        return step
    return wrapper


def _folded(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).upper()


def _title_page(lines, shape):
    """The start-prompt line of the Pokémon Sleep title page, else None (v13 logic)."""
    height, width = shape
    # 3.9.1 (zh-TW) shows 點擊來開始; keep the explicit older wordings too.
    starts = [l for l in lines if (l.text in ("TAPTOSTART","點擊畫面開始","點擊螢幕開始","點選畫面開始",
              "輕觸螢幕開始","點擊開始","點撃來開始","輕觸畫面開始","觸碰螢幕開始","觸碰畫面開始") or
              re.fullmatch(r"(?:點擊|點選|輕觸|觸碰)(?:來|以|畫面|螢幕)?開始(?:遊戲)?",l.text)) and
              .36*height < l.y < .94*height and .18*width < l.x+l.w/2 < .82*width]
    if len(starts) != 1:
        return None
    start = starts[0]
    names = [l for l in lines if .04*height < l.y < .66*height and l.y+l.h < start.y-.04*height
             and l.w > .10*width and l.h > .012*height]
    brand = any(re.fullmatch(r"(?:POKEMONSLEEP|寶可夢睡眠)(?:TM|®)?", _folded(l.text)) for l in names)
    if not brand:
        brand = any(_folded(a.text) == "POKEMON" and _folded(b.text) == "SLEEP" and
                    abs(a.y-b.y) < .18*height and abs(a.x+a.w/2-b.x-b.w/2) < .25*width
                    for a in names for b in names)
    if not brand:
        # The stylised logo is not OCR-readable on 3.9.1. Require the title
        # page's own fixed texts instead: the copyright footer below the start
        # prompt, plus the version line and MENU at the top.
        footer = any(l.y > start.y and "NINTENDO" in _folded(l.text) and "GAMEFREAK" in _folded(l.text)
                     for l in lines)
        # OCR may drop separators or the last digit on a soft frame.
        version = any(l.y < .25*height and re.fullmatch(r"VER\.?\d+(?:[·.,]\d*)*", _folded(l.text))
                      for l in lines)
        menu = any(l.y < .20*height and _folded(l.text) == "MENU" for l in lines)
        brand = footer and version and menu
    return start if brand else None


@dataclass(frozen=True)
class EventStep:
    kind: str
    point: tuple[int, int] | None = None
    next_phase: str | None = None
    reason: str = ""
    result: str | None = None
    skill_actor: str | None = None
    # v15: True when `point` is in native emulator pixels (the virtual screen hides it).
    native: bool = False
    # v24k: 錯誤提示視窗之獨立錯誤代碼（例如 "001100"），供登入衝突人工操作判定使用。
    error_code: str | None = None
    declared_skill: str | None = None
    caption_blank: bool = False


def _extract_error_code(text_or_lines):
    """從遊戲錯誤視窗 OCR 文字（優先逐行，避免跨行數字相黏）嚴格擷取完整錯誤代碼（如 001100）。"""
    if isinstance(text_or_lines, str):
        candidates = text_or_lines.splitlines() or [text_or_lines]
    else:
        candidates = [getattr(line, "text", str(line)) for line in (text_or_lines or ())]
    for raw in candidates:
        normalized = unicodedata.normalize("NFKC", raw or "")
        match = re.search(r"錯誤代碼\s*[:：]?\s*(\d{4,8})(?!\d)", normalized)
        if match:
            return match.group(1)
    # 若「錯誤代碼」與純數字代碼被 OCR 分在相鄰兩行，僅允許換行分隔後獨立成行之代碼
    joined = "\n".join(unicodedata.normalize("NFKC", c or "") for c in candidates)
    match = re.search(r"錯誤代碼\s*[:：]?\s*\n\s*(\d{4,8})(?!\d)", joined)
    return match.group(1) if match else None


@dataclass(frozen=True)
class TextLine:
    text: str
    x: int
    y: int
    w: int
    h: int


class OcrUnavailable(RuntimeError):
    pass


def _clean(text):
    return re.sub(r"[\s，。,、！!？?：:・．.]", "", unicodedata.normalize("NFKC", text)).upper()


def _read_text(frame, *, separate_columns=False):
    # Keep original glyph resolution for this Chinese UI. OCR output stays in memory.
    scale = min(1.0, 1220 / frame.shape[1], 3300 / frame.shape[0])
    sample = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    ok, encoded = cv2.imencode(".jpg", sample, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OcrUnavailable("無法讀取當前辨識畫面")
    from sleep_ocr_transport import read_frame
    try:
        data = read_frame(encoded.tobytes())
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise OcrUnavailable("Windows 繁體中文 OCR 無法讀取結果") from exc
    return _ocr_lines(data, scale, separate_columns=separate_columns)


def _ocr_lines(data, scale, *, separate_columns):
    lines = []
    groups = []
    for row in data:
        group = []
        for word in row["words"]:
            if separate_columns and group:
                previous = group[-1]
                gap = word["x"] - previous["x"] - previous["w"]
                if gap > max(8, .66*min(word["h"], previous["h"])):
                    groups.append(group)
                    group = []
            group.append(word)
        if group:
            groups.append(group)
    for words in groups:
        x = min(w["x"] for w in words) / scale
        y = min(w["y"] for w in words) / scale
        right = max(w["x"] + w["w"] for w in words) / scale
        bottom = max(w["y"] + w["h"] for w in words) / scale
        lines.append(TextLine(_clean("".join(w["text"] for w in words)), round(x), round(y),
                              round(right - x), round(bottom - y)))
    return lines


class _Screen:
    def __init__(self, frame, templates):
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("需要原生 BGR 截圖")
        self.scale = 366 / frame.shape[1]
        self.image = cv2.resize(frame, (366, round(frame.shape[0] * self.scale)), interpolation=cv2.INTER_AREA)
        self.height = self.image.shape[0]
        self.templates = templates

    def find(self, name, area, threshold=0.89, max_diff=16):
        """Locate actual pixels in a search area. Reject ambiguous or darkened copies."""
        x0, y0, x1, y1 = area
        y0, y1 = int(y0 * self.height), int(y1 * self.height)
        region = self.image[y0:y1, x0:x1]
        template = self.templates.get(name)
        if template is None:
            return None              # control not sampled in this folder (e.g. camp_pokemon)
        h, w = template.shape[:2]
        if region.shape[0] < h or region.shape[1] < w:
            return None
        scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, top, _, (x, y) = cv2.minMaxLoc(scores)
        if top < threshold:
            return None
        actual = region[y:y+h, x:x+w]
        if cv2.absdiff(actual, template).mean() > max_diff:
            return None
        scores[max(0, y-h//2):y+h//2+1, max(0, x-w//2):x+w//2+1] = -1
        if scores.max() > max(threshold, top - .045):
            return None
        return round((x0+x+w/2) / self.scale), round((y0+y+h/2) / self.scale)

    def dialog(self):
        """Locate the opaque, wide, centered white panel of an in-game dialog."""
        white = np.min(self.image, axis=2) >= 242
        contours, _ = cv2.findContours(white.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # FullScreen: a landscape page is shorter (1220x2162 -> 366x649), so the
        # same dialog starts higher and fills more of the height (2026-12-03
        # 「收到了研究」: top 13 %, height 78 %).
        landscape_page = self.height < 1.95 * self.image.shape[1]
        top_min, height_max = (.08, .86) if landscape_page else (.15, .63)
        if landscape_page:
            # The thin grey rule above a dialog's OK footer splits the white
            # panel at this scale; bridge it so the footer belongs to the panel.
            bridged = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
            contours, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (0 < x < 42 and 280 < w < 362 and abs(x + w / 2 - 183) < 14):
                continue
            if not (top_min*self.height < y < .63*self.height and 70 < h < height_max*self.height):
                continue
            if cv2.contourArea(contour) / (w*h) > .90:
                return tuple(round(v / self.scale) for v in (x, y, x+w, y+h))
        return None

    def skill_transition(self):
        # Three skill sequences in the POCO recording have solid dark bars
        # above and below the still visible camp, unlike the normal camp HUD.
        h = self.height
        bands = (self.image[int(h*.01):int(h*.06)], self.image[int(h*.94):int(h*.99)])
        for band in bands:
            if band.size == 0 or np.percentile(band[::3, ::4], 98) > 46 or band.std() > 6:
                return False
        core = self.image[int(h*.24):int(h*.76):4, ::4]
        return np.percentile(core, 90) > 64 and core.std() > 18

    def skill_caption(self):
        white = (self.image.min(axis=2) >= 237).astype(np.uint8)
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if (285 < w < 348 and abs(x+w/2-183) < 12 and .64*self.height < y < .81*self.height
                    and 46 < h < .16*self.height and cv2.contourArea(contour)/(w*h) > .85):
                return tuple(round(v/self.scale) for v in (x, y, x+w, y+h))
        return None


def _inside(lines, box):
    left, top, right, bottom = box
    return [line for line in lines if left < line.x + line.w / 2 < right and top < line.y + line.h / 2 < bottom]


def _button_encloses(screen, point):
    sx,sy = (round(v*screen.scale) for v in point)
    left,top = max(0,sx-135),max(0,sy-42)
    roi = screen.image[top:sy+43,left:sx+136]
    contours,_ = cv2.findContours(cv2.Canny(roi,20,80),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if (90 < w < 264 and 28 < h < 52 and 2.2 < w/h < 8
                and abs(sx-left-x-w/2) < w*.10 and abs(sy-top-y-h/2) < h*.18):
            return True
    return False


def _safe_ok(screen, box, lines):
    left, top, right, bottom = box
    point = screen.find("ok_button", (0, .15, 366, .87))
    if point and left < point[0] < right and top + (bottom-top)*.47 < point[1] < bottom:
        return point
    # An untemplated OK must be a single label inside a visible rounded button.
    labels = [line for line in _inside(lines, box) if line.text in ("OK", "0K") and line.y > top+(bottom-top)*.46]
    if len(labels) != 1:
        return None
    label = labels[0]
    center = (round(label.x+label.w/2), round(label.y+label.h/2))
    sx, sy = (int(v*screen.scale) for v in center)
    edges = cv2.Canny(screen.image, 32, 110)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 75 < w < 290 and 24 < h < 62 and 2 < w/h < 9 and cv2.contourArea(contour) > w*h*.67:
            if abs(sx-(x+w/2)) < w*.13 and abs(sy-(y+h/2)) < h*.21:
                return center
    return None


def _ticket_list_ok(screen, box, lines):
    """F.58. Identify the exact wide-screen list, never a receipt or offer."""
    left, top, right, bottom = box
    if (screen.height != 649 or abs(screen.scale - .3) > .0001
            or max(abs(x-y) for x, y in zip(box, (37,257,1183,2007))) > 16):
        return None
    # Page OCR may split the red 2 off from the item name and read the
    # decorative vertical bar as a word. Nothing else may be in the list.
    visible = _inside(lines, (left, top-65/screen.scale, right, bottom))
    if any(re.search(r"未領|可領|待領|嗎|[?？]|購買|鑽石|擴充|刪除|分享|使用|確認|交換|消耗", t.text)
           for t in lines):
        return None
    def band(y0, y1):
        return [t for t in visible if y0 < t.y+t.h/2 < y1]
    title, sub, item, footer = (band(145,245), band(330,455), band(535,635), band(1810,1930))
    # v35e-03 (F.70): the same received list also shows a single ticket
    # (2026-12-18 16:01 frame b05c7416…). Only the one-digit count may vary.
    if (len(visible) != len(title)+len(sub)+len(item)+len(footer)
            or [t.text for t in title] != ["已領取報酬"]
            or [t.text for t in sub] not in (["領取的報酬"], ["丨", "領取的報酬"])
            or not re.fullmatch(r"食材券S×[1-9]", "".join(t.text for t in sorted(item, key=lambda t:t.x)))
            or not all(310 <= t.x and t.x+t.w <= 640 for t in item)
            or [t.text for t in footer] != ["OK"]):
        return None
    ok = _safe_ok(screen, box, lines)
    if (not ok or not _button_encloses(screen, ok)
            or abs(ok[0]-610)>15 or abs(ok[1]-1868)>15
            or abs(footer[0].x+footer[0].w/2-ok[0])>15
            or abs(footer[0].y+footer[0].h/2-ok[1])>15):
        return None
    # Verify the single centred green control and empty remaining rows.
    image = screen.image
    if np.any(image[214:514, 21:345].min(axis=2) < 224):
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (49,110,145), (90,255,255))
    stats = cv2.connectedComponentsWithStats(green[512:594, 18:348], 8)[2][1:]
    buttons = [(x+18,y+512,w,h) for x,y,w,h,area in stats if area>350]
    if len(buttons) != 1:
        return None
    x,y,w,h = buttons[0]
    if not (150<w<175 and 35<h<47 and abs(x+w/2-183)<5 and abs(y+h/2-560)<5):
        return None
    return ok


class EventReader:
    def __init__(self, ocr=_read_text):
        self.ocr = ocr
        self.templates = {}
        with (ROOT/"data/Ingredients.csv").open(encoding="utf-8-sig", newline="") as source:
            self.ingredient_names = {row["name_zh"] for row in csv.DictReader(source)}
        sources = json.loads((LABELS / "sources.json").read_text(encoding="utf-8"))
        for name, source in sources.items():
            data = (LABELS / f"{name}.png").read_bytes()
            if hashlib.sha256(data).hexdigest() != source["crop_sha256"]:
                raise ValueError(f"按鈕樣本已變更：{name}")
            self.templates[name] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        # FullScreen: a landscape-page variant "<name>_fs" replaces the portrait
        # crop of the same control (the portrait files stay on disk).
        for name in [n for n in self.templates if n.endswith("_fs")]:
            self.templates[name[:-3]] = self.templates[name]

    def observation_reader(self):
        """One classification only. Share identical OCR pixels, never the next frame."""
        from copy import copy
        reader = copy(self)
        cache = {}
        def once(image):
            key = (image.shape, image.dtype.str, hashlib.blake2b(image.tobytes(),digest_size=16).digest())
            if key not in cache:
                cache[key] = self.ocr(image)
            return cache[key]
        reader.ocr = once
        return reader

    @_on_page
    def interruption(self, frame):
        """Recognize only supplied pages and their permitted exit, including before a new cycle."""
        if not isinstance(frame,np.ndarray) or frame.ndim != 3 or frame.shape[1] != 1220:
            return None
        native = getattr(self, "page_source", None)
        if native is not None:
            from sleep_rank_banner import measure
            candidate, ok, scores = measure(native)
            self.rank_scores = scores
            if candidate:
                # A dimmed/obstructed banner must never fall through to a
                # generic OK or an unrelated exit, including on the final frame.
                return EventStep("RECOVER_TAP" if ok else "RECOVER_WAIT", ok,
                                 reason="卡比獸級別提升橫幅" if ok else "等待級別橫幅和唯一 OK 完整顯示",
                                 result="RANK_UP", native=True)
            from sleep_reload_landscape import pokemon_point
            back = pokemon_point(native, False, "back")
            if back and np.mean(native[800:1330:8,1280:2560:8].min(axis=2)>230) > .80:
                return EventStep("RECOVER_TAP", back, reason="寶可夢頁面左下角返回",
                                 result="POKEMON_PAGE", native=True)
        screen = _Screen(frame, _notice_templates())

        def locate(key, box, offset, margin):
            x,y,r,b = (round(v*.3) for v in box)
            dx,dy = offset
            area = (max(0,x+dx-margin),max(0,y+dy-margin)/screen.height,
                    min(366,r+dx+margin),min(screen.height,b+dy+margin)/screen.height)
            return screen.find((key, box), area, threshold=.94)

        for key, notice in NOTICES.items():
            head = notice.landmarks[0]
            anchor = locate(key, head, (0,0), 20)
            if not anchor:
                continue
            delta = tuple(round((anchor[i] - (head[i]+head[i+2])/2)*.3) for i in (0,1))
            if not all(locate(key, box, delta, 5) for box in notice.landmarks[1:]):
                continue
            if key == "SKILL_CAP_70":
                return EventStep("STOP_CAP", reason=notice.title, result=key)
            point = locate(key,notice.button,delta,6)
            if point and _button_encloses(screen,point):
                return EventStep("RECOVER_TAP",point,reason=notice.title,result=key)
            if notice.back_landmark and locate(key,notice.back_landmark,delta,6):
                # A changed label (e.g.購買) or a still-rendered disabled button
                # is not a missing exit. Require an empty white footer at its spot.
                x,y,r,b = notice.button
                sx,sy = round((x+r)*.15)+delta[0],round((y+b)*.15)+delta[1]
                footer = screen.image[sy-16:sy+17,sx-44:sx+45]
                center = (round(sx/screen.scale),round(sy/screen.scale))
                if np.min(footer) >= 241 and np.std(footer) < 3 and not _button_encloses(screen,center):
                    return EventStep("RECOVER_BACK",reason=notice.title,result=key)
            return EventStep("RECOVER_WAIT",reason=f"{notice.title}的退出按鈕尚未確認",result=key)
        card = self._rank_up_card(frame)
        if card:
            return card
        return self._timezone_by_text(frame, screen, locate)

    def _green_ok_button(self, frame, screen, box):
        """v24g: 當實心綠底白字 OK 按鈕遭全頁 OCR 漏讀時，定位對話框下方唯一置中的
        實心綠色圓角按鈕，僅裁切該按鈕區域執行 OCR，嚴格核對唯一文字為 OK／0K 後才回傳中心點。"""
        s = screen.scale
        left, top, right, bottom = (round(v * s) for v in box)
        y_base = top + (bottom - top) * 2 // 3
        sub = screen.image[y_base:bottom, left:right]
        if sub.size == 0:
            return None
        b, g, r = sub[:, :, 0].astype(int), sub[:, :, 1].astype(int), sub[:, :, 2].astype(int)
        mask = ((g > 170) & (g - r > 50) & (g - b > 20)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mid_x = (left + right) / 2
        box_w = right - left
        candidates = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (75 < w < 290 and 24 < h < 62 and 2.0 < w / h < 9.0):
                continue
            if cv2.contourArea(contour) < w * h * 0.78:
                continue
            if abs((left + x + w / 2) - mid_x) > box_w * 0.12:
                continue
            candidates.append((left + x, y_base + y, left + x + w, y_base + y + h))
        if len(candidates) != 1:
            return None
        sx0, sy0, sx1, sy1 = candidates[0]
        px0, py0, px1, py1 = (round(v / s) for v in (sx0, sy0, sx1, sy1))
        fh, fw = frame.shape[:2]
        pad = 20
        cx0, cy0 = max(0, px0 - pad), max(0, py0 - pad)
        cx1, cy1 = min(fw, px1 + pad), min(fh, py1 + pad)
        crop = frame[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            return None
        try:
            crop_lines = self.ocr(crop)
        except OcrUnavailable:
            return None
        if len(crop_lines) != 1 or crop_lines[0].text not in ("OK", "0K"):
            return None
        lbl = crop_lines[0]
        btn_cx, btn_cy = (px0 + px1) / 2, (py0 + py1) / 2
        lbl_cx, lbl_cy = cx0 + lbl.x + lbl.w / 2, cy0 + lbl.y + lbl.h / 2
        if abs(lbl_cx - btn_cx) > (px1 - px0) * 0.25 or abs(lbl_cy - btn_cy) > (py1 - py0) * 0.30:
            return None
        return (round(btn_cx), round(btn_cy))

    def _rank_up_card(self, frame):
        """Second page of Snorlax's rank-up: the white result card.

        Reference: 2026-11-26 user video (JP UI, 1080×1920, copied to
        patrol_data/datasets/popups_and_events/snorlax_rank_up_video_20261126)
        and 2026-12-05 FullScreen live zh-TW sample (intercepted_20261205/
        130629_unknown_native_3840x2400.png).
        After the banner (RANK_UP, OK) the game can show a white card with a
        red header 「卡比獸評價・<rank>」 / 「卡比獸級別：<rank>」, the sleep-style
        counts, a pink 「合計 N 種」 pill and a green OK. Cheap pixel checks
        run first so OCR is rare."""
        screen = _Screen(frame, self.templates)
        box = screen.dialog()
        if not box:
            return None
        s = screen.scale
        left, top, right, bottom = (round(v*s) for v in box)
        strip = screen.image[max(0, top-14):max(0, top-3), left+8:right-8].reshape(-1, 3).astype(int)
        if strip.size == 0:
            return None
        b, g, r = strip[:, 0], strip[:, 1], strip[:, 2]
        if np.mean((r > 190) & (r - g > 60) & (r - b > 60)) < .55:
            return None
        lower = screen.image[top + (bottom-top)*2//3:bottom, left:right].reshape(-1, 3).astype(int)
        b, g, r = lower[:, 0], lower[:, 1], lower[:, 2]
        if np.mean((g > 170) & (g - r > 50) & (g - b > 20)) < .01:
            return None
        try:
            lines = self.ocr(frame)
        except OcrUnavailable:
            return None
        native = box
        header = "".join(l.text for l in _inside(lines, (native[0], max(0, native[1]-160), native[2], native[1]+40)))
        inner = "".join(l.text for l in _inside(lines, native))
        text = header + inner
        # v24g: 粉紅膠囊白字「合計 240種」在橫向整頁 OCR 可能讀為「合十240種」，
        # 須同時驗證四顆精靈球下的「N種」計數與卡比獸級別結果卡片語意，絕不放寬至其他對話框。
        has_total = ("合計" in inner) or (
            len(re.findall(r"\d+種", inner)) >= 4
            and bool(re.search(r"合[計十什千]\d*種|\+\d+種|睡意之力|睡姿", inner))
        )
        if "卡比獸" not in header or not re.search(r"評價|級別", header) or not has_total:
            return None
        if re.search(r"購買|鑽石|擴充|道具|料理|分享|刪除|出售|包包|登出|帳號|初始化|重設|要.*嗎", text):
            return None
        ok = _safe_ok(screen, native, lines) or self._green_ok_button(frame, screen, native)
        if not ok:
            return EventStep("RECOVER_WAIT", reason="卡比獸評價提升結果卡片的 OK 尚未出現", result="RANK_UP_CARD")
        return EventStep("RECOVER_TAP", ok, reason="卡比獸評價提升結果卡片", result="RANK_UP_CARD")

    def _timezone_by_text(self, frame, screen, locate):
        """Timezone notice whose green header colour drifted past the strict crop.

        The two exact body-text crops and the OK button must still match at
        one consistent offset, and OCR must read the header 時區變更 above the
        body plus the restart instruction. Anything else stays unrecognised.
        """
        key = "TIMEZONE_NOTICE"
        notice = NOTICES[key]
        body = notice.landmarks[1]
        anchor = locate(key, body, (0,0), 20)
        if not anchor:
            return None
        delta = tuple(round((anchor[i] - (body[i]+body[i+2])/2)*.3) for i in (0,1))
        if not all(locate(key, box, delta, 5) for box in notice.landmarks[2:]):
            return None
        point = locate(key, notice.button, delta, 6)
        if not point or not _button_encloses(screen, point):
            return None
        try:
            lines = self.ocr(frame)
        except OcrUnavailable:
            return None
        top = anchor[1]
        header = [l for l in lines if l.text == "時區變更" and top-420 < l.y < top]
        text = "".join(l.text for l in lines)
        if len(header) != 1 or "時區" not in text or "標題畫面重新開始" not in text:
            return None
        return EventStep("RECOVER_TAP", point, reason=notice.title + "（文字核對）", result=key)

    @_on_page
    def generic_notice(self, frame):
        """v15: acknowledge a centred game notice by its OK / 關閉 button.

        Reads the native screen when the frame is a virtual (mapped) screen,
        because MuMu 4 shows some notice footers in rows the virtual screen
        does not carry. Returns a RECOVER_TAP with a native point in that case.
        Never used for the main menu, the ingredient bag or account pages."""
        native = NATIVE_LOOKUP(frame) if NATIVE_LOOKUP else None
        image = native if native is not None else frame
        if not isinstance(image, np.ndarray) or image.ndim != 3:
            return None
        small = _Screen(frame, self.templates)
        if self.templates and (small.find("main_header", (8, .03, 240, .28)) or
                               small.find("bag_title", (4, .10, 255, .67))):
            return None
        try:
            lines = self.ocr(image)
        except OcrUnavailable:
            return None
        text = "".join(l.text for l in lines)
        if "卡比獸級別提升" in text:
            # A damaged or differently rendered banner needs its own anchors.
            return EventStep("RECOVER_WAIT", reason="等待確認級別提示安全按鈕", result="RANK_UP")
        height, width = image.shape[:2]
        screen = _Screen(image, {})

        def buttons(labels):
            found = [l for l in lines if l.text in labels and .30*height < l.y < .92*height
                     and .08*width < l.x + l.w/2 < .92*width]
            return [l for l in found if _button_encloses(screen, (round(l.x + l.w/2), round(l.y + l.h/2)))]
        # v16h (2026-11-29 12:31 incident): the cooking screen (「做料理」 page with
        # 隨機料理／自選料理) is left with its bottom-left 「返回」 only.
        if "做料理" in text and ("隨機料理" in text or "自選料理" in text):
            back = [l for l in lines if l.text == "返回" and l.y > .85*height and l.x + l.w/2 < .35*width]
            if len(back) == 1:
                l = back[0]
                return EventStep("RECOVER_TAP", (round(l.x + l.w/2), round(l.y + l.h/2)),
                                 reason="料理畫面：點左下角「返回」回營地", result="COOK_SCREEN",
                                 native=native is not None)
            return None
        if re.search(NOTICE_LEAVE_CAMP, text):
            leave = buttons(NOTICE_CANCEL) or buttons(NOTICE_CLOSE)
            if len(leave) != 1:
                return None
            l = leave[0]
            return EventStep("RECOVER_TAP", (round(l.x + l.w/2), round(l.y + l.h/2)),
                             reason=f"離開營地的提示（午睡島），點「{l.text}」留在營地", result="GAME_NOTICE",
                             native=native is not None)
        # OCR reads the title as 午睡島／午陲島／午島 and the 返回 box varies
        # (18:56 live), so the page is identified by its two fixed buttons and
        # the tap is snapped to the 返回 button's centre (same point each frame).
        if ("領回寶可夢" in text or "撿拾箱" in text) and "午" in text and "島" in text:
            back = [l for l in lines if l.text == "返回" and l.y > .85*height and l.x + l.w/2 < .35*width]
            if len(back) == 1:
                return EventStep("RECOVER_TAP", (round(.135*width), round(.968*height)),
                                 reason="午睡島畫面：點左下角「返回」回營地", result="NAP_ISLAND",
                                 native=native is not None)
            return None
        # v24m (2026-12-05 使用者核准): 「寶可夢（編組隊伍／寶可夢盒）」頂層頁安全離頁辨識。
        # 嚴格要求同時存在「編組隊伍」與「寶可夢盒」（不誤判隊伍詳情／培育等子頁）及左下角唯一「返回」按鈕；
        # POKEMON_PAGE 不列入 AUTOMATIC_NOTICES，巡場中人工開啟時仍觸發固定 120 秒人工等待保護，
        # 啟動前或 120 秒等待結束後才安全點「返回」回營並強制拉遠鏡頭。
        if "編組隊伍" in text and "寶可夢盒" in text and not re.search(NOTICE_FORBIDDEN, text):
            back = [l for l in lines if l.text == "返回" and l.y > .85*height and l.x + l.w/2 < .45*width]
            if len(back) == 1:
                l = back[0]
                return EventStep("RECOVER_TAP", (round(l.x + l.w/2), round(l.y + l.h/2)),
                                 reason="寶可夢頁面：點左下角「返回」回營地", result="POKEMON_PAGE",
                                 native=native is not None)
            return None
        # v16f (user 2026-11-29 10:58): the in-game data-update window (「下載資料」
        # 即將下載更新資料 … 取消／下載) is always answered with 下載／更新.
        if re.search(UPDATE_TEXT, text) and not re.search(UPDATE_FORBIDDEN, text):
            update = buttons(UPDATE_BUTTONS)
            if len(update) == 1:
                l = update[0]
                return EventStep("RECOVER_TAP", (round(l.x + l.w/2), round(l.y + l.h/2)),
                                 reason=f"遊戲資料更新視窗（{l.text}）", result="GAME_UPDATE",
                                 native=native is not None)
        close, cancel = buttons(NOTICE_CLOSE + NOTICE_X), buttons(NOTICE_CANCEL)
        back = buttons(NOTICE_BACK)
        # The camp banner is still readable behind an unrelated dialog
        # (including 001100). Only a heading can identify the activity.
        heading = "".join(l.text for l in lines if l.y + l.h/2 < .5*height)
        activity = (bool(re.search(r"技能週|強化發動|活動說明|活動詳情", heading))
                    and not re.search(r"發生了?錯誤|錯誤代碼", text))
        if activity:
            chosen, ok = close, []
        elif re.search(NOTICE_FORBIDDEN, text):
            # v23: never OK here; a single non-committing exit only.
            chosen = close or back or cancel
            ok = []
        else:
            ok = buttons(NOTICE_OK)
            chosen = ok or close or cancel or back
        if len(chosen) != 1:
            return None
        l = chosen[0]
        point = (round(l.x + l.w/2), round(l.y + l.h/2))
        title = re.search(r"標題畫面|從標題|返回標題|回到標題", text)
        label = "OK" if ok else l.text
        error_code = None
        if title and ok and re.search(r"發生了?錯誤|錯誤代碼", text):
            error_code = _extract_error_code(lines)
        # v16h: the cooking dialog (做料理 … 取消／開始料理) is only ever left with
        # 取消／關閉; 「開始料理」 is never in any button list above.
        if activity:
            reason = f"活動說明（{label}）"
        elif error_code:
            reason = f"遊戲提示視窗（{label}，錯誤代碼：{error_code}），依提示會回到標題畫面"
        else:
            reason = f"遊戲提示視窗（{label}）" + ("，依提示會回到標題畫面" if title else "")
        return EventStep("RECOVER_TAP", point, reason=reason,
                         result="GAME_NOTICE_TITLE" if title else "GAME_NOTICE",
                         native=native is not None, error_code=error_code)

    @_on_page
    def manual_exit(self, frame):
        """Locate an exit after manual handoff; never enter or collect research.

        This deliberately does not share social()'s phase-dependent actions:
        even a known reward dialog is left alone during manual recovery.
        """
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[1] != 1220:
            return None
        screen = _Screen(frame, self.templates)
        if screen.dialog():
            return None
        header = screen.find("main_header", (8, .03, 240, .28))
        entry = screen.find("research_entry", (120, .40, 366, .93))
        if header:
            close = screen.find("menu_close", (78, .85, 287, 1), max_diff=MENU_CLOSE_MAX_DIFF) if entry else None
            return (EventStep("RECOVER_TAP", close, reason="主選單的關閉按鈕", result="MAIN_MENU")
                    if close else None)
        back = screen.find("back", (0, .83, 174, 1))
        if not back:
            return None
        try:
            lines = self.ocr(frame)
        except OcrUnavailable:
            return None
        titles = [line for line in lines if line.text in ("社群研究", "好友研究")
                  and line.y < frame.shape[0] * .49]
        if len(titles) == 1:
            return EventStep("RECOVER_TAP", back, reason="社群研究頁的返回按鈕", result="SOCIAL_PAGE")
        return None

    @_on_page
    def reentry(self, frame):
        """Read game text for an unsampled connection or title page, only outside camp."""
        screen = _Screen(frame,self.templates)
        if screen.find("main_header",(8,.03,240,.28)) or screen.find("camp_menu",(70,.82,295,1)):
            return None
        box = screen.dialog()
        if box and screen.find("bag_title",(4,.10,255,.67)):
            return None
        if not box and screen.skill_transition() and screen.skill_caption():
            return None
        try:
            lines = self.ocr(frame)
        except OcrUnavailable:
            return None
        text = "".join(line.text for line in lines)
        if re.search(r"登入|登出|註冊|引繼|資料轉移|帳號連結|同意|購買|鑽石|擴充|刪除|清除|重設|重置|"
                     r"初始化|修復資料|開始新遊戲|維護|請更新|版本更新|下載資料",text):
            return None
        if box:
            left,top,right,bottom = box
            header = "".join(line.text for line in _inside(lines,(left,max(0,top-200),right,top)))
            body = "".join(line.text for line in _inside(lines,box))
            connection_title = re.search(r"(?:網路|網絡|網路連線|網絡連線|通訊|連線|連接)(?:錯誤|失敗|異常|中斷)",header)
            if header in ("錯誤","錯誤訊息","發生錯誤"):
                connection_title = re.search(r"無法(?:連線|連接)(?:至|到)?伺服器|(?:網路連線|連線|通訊)(?:已|發生)?(?:中斷|失敗|錯誤)",body)
            reconnect_text = re.search(r"重新(?:連線|連接|開始)|(?:返回|回到|回到遊戲|從)標題|確認(?:網路|網絡|通訊)環境|檢查(?:網路|網絡|連線)|重試",body)
            # Exact Traditional Chinese offline notice, also seen above a pending
            # sale. Acknowledge only its sole OK, never a retry or a sale button.
            if (header == "連線錯誤" and getattr(self, "page_source", None) is not None
                    and "沒有連線到網路" in body):
                contents = sorted(_inside(lines, box), key=lambda line: line.y)
                if [line.text for line in contents[:3]] != [
                        "沒有連線到網路", "請在確認網路連線後", "再試一次"] or len(contents) != 4:
                    return None
                label = contents[-1]
                if label.text not in ("OK", "0K") or label.y <= top + .65*(bottom-top):
                    return None
                point = (round(label.x+label.w/2), round(label.y+label.h/2))
                if abs(point[0] - (left+right)/2) > 20 or not _button_encloses(screen, point):
                    return None
                # Green header and bounded white panel distinguish this from
                # dimmed sale text behind it. Fail closed on missing pixels.
                strip = frame[top-92:top-25, left+420:right-65]
                if (strip.size == 0 or np.mean(cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV),
                                                         (65, 150, 155), (81, 255, 255)) > 0) < .90):
                    return None
                return EventStep("RECOVER_TAP", point, reason="已確認連線錯誤提示，關閉唯一 OK 後重新核對",
                                 result="NETWORK_NOTICE")
            if connection_title and reconnect_text:
                buttons = [l for l in _inside(lines,box) if l.y > top+(bottom-top)*.49 and
                           l.text in ("重試","重新連線","重新連接","返回標題畫面","回到標題畫面","重新開始","OK","0K")]
                if len(buttons)==1:
                    l = buttons[0]
                    point = (round(l.x+l.w/2),round(l.y+l.h/2))
                    if _button_encloses(screen,point):
                        return EventStep("RECOVER_TAP",point,reason="網路連線中斷，依遊戲提示重新連入",result="NETWORK_NOTICE")
            return None
        start = _title_page(lines, frame.shape[:2])
        if start:
            return EventStep("RECOVER_TAP",(round(start.x+start.w/2),round(start.y+start.h/2)),
                             reason="Pokémon Sleep 標題畫面的開始提示",result="GAME_TITLE")
        source = getattr(self, "page_source", None)
        if isinstance(source, np.ndarray):
            # v23 FullScreen: the landscape title spreads Ver./MENU and the
            # copyright footer over the whole width; read the full native
            # screen and tap the start prompt itself (native coordinates).
            try:
                full_lines = self.ocr(source)
            except OcrUnavailable:
                return None
            start = _title_page(full_lines, source.shape[:2])
            if start:
                return EventStep("RECOVER_TAP", (round(start.x+start.w/2), round(start.y+start.h/2)),
                                 reason="Pokémon Sleep 標題畫面（依橫向全畫面文字確認）", result="GAME_TITLE",
                                 native=True)
            return None
        native = NATIVE_LOOKUP(frame) if NATIVE_LOOKUP else None
        if native is not None:
            # v14 MuMu 4: the start prompt sits in native rows the virtual screen
            # does not show. Read the real screen; the title starts on a tap
            # anywhere, so tap a fixed point in the shown world band (title
            # Snorlax), away from MENU and the service-ID line at the top.
            try:
                native_lines = self.ocr(native)
            except OcrUnavailable:
                return None
            if _title_page(native_lines, native.shape[:2]):
                return EventStep("RECOVER_TAP", TITLE_TAP_VIRTUAL,
                                 reason="Pokémon Sleep 標題畫面（依原生畫面文字確認）", result="GAME_TITLE")
        return None

    @_on_page
    def bag_space(self, frame):
        """Only read an already-open ingredient inventory. Never navigate to it."""
        screen = _Screen(frame, self.templates)
        if screen.dialog() or screen.find("camp_menu", (70,.82,295,1)):
            return None
        try:
            lines = self.ocr(frame)
        except OcrUnavailable:
            return None
        height = frame.shape[0]
        top = [line.text for line in lines if line.y < height*.40]
        dedicated = any(re.fullmatch(r"(?:食材(?:包包|口袋)|(?:包包|背包)[\-－–—]?食材)(?:[（(]?\d+/\d+[)）]?)?",t)
                        for t in top)
        bag = any(t in ("背包", "包包") for t in top)
        tab = any(re.fullmatch(r"食材([（(]?\d+/\d+[)）]?)?", t) for t in top)
        names = {name for name in self.ingredient_names for line in lines if name in line.text}
        if not dedicated and not (bag and tab and len(names) >= 2):
            return None
        ratios = []
        for line in lines:
            if line.y > height*.55:
                continue
            match = re.fullmatch(r"(?:持有數量|持有數|容量|食材包包|食材口袋|食材)?[(（]?(\d{1,5})/(\d{1,5})[)）]?", line.text)
            if match:
                used, capacity = map(int, match.groups())
                if used < 0 or capacity <= 0 or used > capacity * 3:
                    return None
                ratios.append((used, capacity))
        return ratios[0] if len(ratios) == 1 else None

    @_on_page
    def early_skill_caption(self, frame):
        """Timing hint only. This cannot identify an actor or a skill."""
        if getattr(self, "page_source", None) is None:
            return False
        screen = _Screen(frame, self.templates)
        if screen.dialog() is not None or not screen.skill_transition():
            return False
        box = screen.skill_caption()
        if box is None:
            return True
        x, y, r, b = box
        # Exclude the icon and rounded corners. At the beginning of the
        # animation the text can be only 5 grey levels below its white panel.
        w, h = r-x, b-y
        text = frame[y+h//10:b-h//10, x+w//4:r-w//8]
        return bool(text.size and text.min() >= 236)

    def _skill_result(self, frame, screen):
        return EventReader._read_skill(self, frame, screen)[:2]

    def _read_skill(self, frame, screen):
        # The last field is true only for no caption or a successful empty
        # OCR response. Never override failed OCR, partial or conflicting text.
        box = screen.skill_caption()
        if not box:
            return None, None, True
        left, top, right, bottom = box
        try:
            lines = self.ocr(frame[top:bottom, left:right])
        except OcrUnavailable:
            return None, None, False
        if not lines:
            return None, None, lines is not None
        names = [match[1] for line in lines
                 if (match := re.fullmatch(r"(.{1,16})發動了主技能", line.text))]
        gained = any(re.fullmatch(r"(?:已)?獲得(?:了)?[1-9]\d{0,2}(?:個|種|份)?(?:的)?食材", line.text)
                     for line in lines)
        ingredient = names[0] if gained and len(names) == 1 else None
        # DEC-43. The letterbox and pan alone are not proof. Share the same
        # OCR pass, but keep actor confirmation separate from ingredient credit.
        if len(names)!=1 or any(re.search(r"無法|受阻|失敗|未發動|包包|確認|購買|鑽石|售出|刪除|帳號", x.text)
                                for x in lines):
            return ingredient, None, False
        return ingredient, names[0], False

    def _ingredient_skill(self, frame, screen):
        return self._skill_result(frame, screen)[0]

    @_on_page
    def popup(self, frame, trigger):
        if trigger not in ("BODY", "DROP", "PATROL"):
            return None
        screen = _Screen(frame, self.templates)
        box = screen.dialog()
        if box is None:
            if trigger == "BODY" and screen.skill_transition():
                helper, declared, blank = self._read_skill(frame, screen)
                if helper:
                    return EventStep("WAIT", reason=f"{helper}的主技能已獲得食材，等待回營地",
                                     result="INGREDIENT_SKILL_CONFIRMED",skill_actor=helper,declared_skill=declared)
                return EventStep("WAIT", reason="等待幫手技能過場結束並重認營地",
                                 declared_skill=declared, caption_blank=blank)
            return None
        title = screen.find("bag_title", (4,.10,255,.67))
        body = screen.find("bag_skill_body", (20,.20,346,.77))
        left, top, right, bottom = box
        if title and not (left < title[0] < right and top-95/screen.scale < title[1] < top):
            title = None
        if body and not (left < body[0] < right and top < body[1] < bottom):
            body = None
        if trigger == "BODY" and title and body:
            return EventStep("BAG_B", _safe_ok(screen, box, ()), reason=f"B 類主技能受阻；{BAG_SAMPLE}")
        try:
            lines = self.ocr(frame)
        except OcrUnavailable as exc:
            return EventStep("WAIT", reason=str(exc))
        inner = "".join(line.text for line in _inside(lines, box))
        head_box = (left, max(0,top-65/screen.scale), right, top)
        header = "".join(line.text for line in _inside(lines, head_box))
        bag = title or ("食材包包已滿" in header or "食材包包已經滿了" in header)
        ok = _safe_ok(screen, box, lines)
        if bag:
            if trigger == "BODY" and "請整理食材" in inner and "技能獲得食材" in inner:
                return EventStep("BAG_B", ok, reason=f"B 類主技能受阻；{BAG_SAMPLE}")
            # v23 (user P0, 2026-12-04; sample MuMu-20261204-021133-496): the game
            # now says 「請整理食材包包，讓寶可夢可以發動技能。」. A helper body tap is
            # the only input that starts a main skill; a prompt seen after the
            # sweep that followed it is read with trigger PATROL.
            if (trigger in ("BODY", "PATROL") and "請整理食材" in inner
                    and re.search(r"(?:發動|使用|用)(?:主)?技能", inner)):
                return EventStep("BAG_B", ok, reason=f"B 類主技能受阻（滿包無法發動主技能）；{BAG_SKILL_SAMPLE}")
            # v17z (2026-12-03): the post-help horizontal sweep and the direct
            # off-screen drop taps also collect ingredients (own trigger BODY /
            # PATROL), so a full-bag prompt without any 技能 wording after any of
            # our own taps is the ground case A.
            if "技能" not in inner and (
                    trigger in ("BODY", "PATROL") or
                    re.search(r"(無法|不能|沒辦法)(再|繼續)?(撿取|領取|拾取|獲得|收取|收集|放入|放進|裝下|持有)(更多的?|新的?)?食材", inner)
                    or "請整理食材" in inner or not inner.strip()):
                return EventStep("BAG_A", ok, reason="A 類地圖食材回收受阻，食材包包已滿")
            return EventStep("WAIT", reason="食材包包提示與當次操作的受阻語意待確認")
        if ok and "卡比獸" in header+inner and re.search(r"評價(提升|上升|提高)(了|至|為)", header+inner):
            if not re.search(r"購買|鑽石|使用道具|擴充|要.*嗎", inner):
                return EventStep("TAP", ok, reason="確認卡比獸評價提升的資訊視窗")
        return None

    def pokemon_reload(self, frame, phase, camp_ready=False):
        """v12g: camp -> bottom-left 寶可夢 page (Now Loading) -> back -> camp.

        2026-11-26 user: this reload (not the 選單 button) makes unclaimed
        drops reappear. OPEN taps only the calibrated 寶可夢 nav button
        (``camp_pokemon``); PAGE taps only the calibrated bottom-left back
        button on a page that is neither camp nor the main menu nor a dialog;
        loading screens are waited for. Nothing on that page is touched."""
        native = landscape_native(frame)
        if native is not None:
            from sleep_reload_landscape import pokemon_point
            if phase in ("OPEN", "CAMP"):
                point = pokemon_point(native, camp_ready, "pokemon")
                if point and phase == "CAMP":
                    return EventStep("DONE", reason="已返回營地")
                if point:
                    return EventStep("TAP", point, "PAGE", native=True)
            elif phase == "PAGE":
                point = pokemon_point(native, camp_ready, "back")
                if point:
                    return EventStep("TAP", point, "CAMP", native=True)
            else:
                return EventStep("BLOCKED", reason="未知重載步驟")
            return EventStep("WAIT", reason="等待已核對的營地或寶可夢頁面")
        screen = _Screen(frame, self.templates)
        if phase == "OPEN":
            button = screen.find("camp_pokemon", (0, .85, 120, 1)) if camp_ready else None
            return (EventStep("TAP", button, "PAGE", "營地左下角「寶可夢」") if button else
                    EventStep("WAIT", reason="等待營地及左下角「寶可夢」按鈕"))
        if phase == "PAGE":
            if camp_ready:
                return EventStep("WAIT", reason="仍在營地，等待「寶可夢」頁面載入")
            if screen.find("main_header", (8, .03, 240, .28)) or screen.dialog():
                return EventStep("BLOCKED", reason="出現非預期的主選單或對話框")
            back = screen.find("back", (0, .83, 174, 1))
            if back:
                return EventStep("TAP", back, "CAMP", "寶可夢頁面左下角返回")
            return EventStep("WAIT", reason="Now Loading／寶可夢頁面載入中")
        if phase == "CAMP":
            if camp_ready and screen.find("camp_pokemon", (0, .85, 120, 1)):
                return EventStep("DONE", reason="已返回營地")
            return EventStep("WAIT", reason="Now Loading／等待返回營地")
        return EventStep("BLOCKED", reason="寶可夢頁面重新載入的進度無法識別")

    def _social_update_notice(self, screen, box, lines):
        """An update of the open research list. This is never a receipt."""
        image = getattr(self, "page_source", None)
        if (image is None or image.shape != (geo.NATIVE_SCREEN[1],geo.NATIVE_SCREEN[0],3)
                or max(abs(a-b) for a,b in zip(box,(47,790,1173,1440))) > 14):
            return None
        # OCR on the standard, mapped centre column. Include the green title
        # above the white dialog. Reject an extra line, option or offer.
        labels = sorted(_inside(lines,(26,662,1194,1440)), key=lambda t:t.y)
        if len(labels)!=4:
            return None
        for line, words, cx, cy in zip(labels, (("更新",), ("社群研究已更新",),
                ("即將重新讀取畫面",), ("OK","0K")), (232,603,586,612), (728,968,1039,1275)):
            if (line.text not in words or abs(line.x+line.w/2-cx)>32
                    or abs(line.y+line.h/2-cy)>18):
                return None
        ok = _safe_ok(screen, box, lines)
        if not ok or abs(ok[0]-610)>10 or abs(ok[1]-1280)>12:
            return None
        # Check the same frame's shaded research tab, envelope background,
        # footer and unshaded modal title. No game-display coordinates.
        def match(x,y,x2,y2,lo,hi,portion):
            return cv2.inRange(image[y:y2,x:x2],lo,hi).mean() >= 255*portion
        dim = (31,75,3),(72,125,50)
        if (not match(1270,111,1958,193,*dim,.79)
                or not match(80,2230,890,2350,*dim,.97)
                or not match(1420,377,1694,523,(45,87,90),(105,133,133),.82)
                or not match(1690,770,2480,849,(76,176,10),(151,249,80),.96)
                or not match(1390,908,2445,992,(235,235,235),(255,255,255),.96)):
            return None
        # A single centred rounded button only. Exclude an extra button
        # or non-white controls even when their labels could not be read.
        area = image[1235:1560,1325:2515]
        gray = cv2.cvtColor(area,cv2.COLOR_BGR2GRAY)
        if (np.mean(gray[:,:263] < 228)>.001 or np.mean(gray[:,-263:] < 228)>.001):
            return None
        contours = cv2.findContours(cv2.Canny(gray,32,110),cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[0]
        buttons = [(x,y,w,h) for x,y,w,h in map(cv2.boundingRect,contours) if w>=90 and h>=44]
        if len(buttons)!=1:
            return None
        x,y,w,h = buttons[0]
        if not (554<=w<=625 and 131<=h<=185 and abs(x+w/2-595)<=10 and abs(y+h/2-184)<=17):
            return None
        return ok

    def _social_refresh_label(self, lines, titles):
        """A clipped leading glyph can lose 距離 while the update label,
        list heading, minute counter and page geometry all remain readable.
        Only verify a list. Never infer a reward, a return target or no news.
        """
        source = getattr(self, "page_source", None)
        if (source is None or source.shape[1::-1] != geo.NATIVE_SCREEN or len(titles) != 1
                or not (48 <= titles[0].x <= 112 and 860 <= titles[0].y <= 930)):
            return False
        def single(test):
            return sum(1 for line in lines if test(line)) == 1
        if (not single(lambda t: t.text == "最近收到的研究" and
                       90 <= t.x <= 160 and 1180 <= t.y <= 1250)
                or not single(lambda t: t.text.startswith("排序") and
                              800 <= t.x <= 928 and 1180 <= t.y <= 1250)
                or not single(lambda t: 48 <= t.x <= 164 and 990 <= t.y <= 1065
                              and re.fullmatch(r".{0,4}下次研究更新還.{1,7}[0-9]{1,2}分",t.text))
                or any(re.search(r"未領取|待領取|可領取|是否領取|尚未獲得|購買|確認使用", t.text)
                       for t in lines)):
            return False
        # Standard reference grid only. Re-read the static part of the same
        # frame without player names, the countdown digits or status text.
        label = source[1107:1198,1374:1740]
        gray = cv2.cvtColor(label,cv2.COLOR_BGR2GRAY)
        dark = np.clip((gray.astype(np.float32)-110)*(255/145),0,255).astype(np.uint8)
        try:
            words = self.ocr(cv2.cvtColor(dark,cv2.COLOR_GRAY2BGR))
        except OcrUnavailable:
            return False
        return len(words)==1 and words[0].text in ("下次研究更新","距離下次研究更新")

    @_on_page
    def social(self, frame, phase, camp_ready=False):
        """v16d: on MuMu 4 the research entry and some menu buttons sit in native
        rows the virtual screen does not show, so menu/research phases read the
        native screen and return native tap points (EventStep.native)."""
        screen = _Screen(frame, self.templates)
        if phase in ("CAMP", "EXIT_PREVIOUS") and not camp_ready:
            import sleep_social_growth as growth
            point = growth.button(getattr(self, "page_source", None))
            if point:
                return EventStep("TAP", point, "CAMP",
                                 "已核對社群回營成長通知並按一次 OK，保留原回執待確認營地及鏡頭",
                                 result=growth.RESULT, native=True)
        if phase in SOCIAL_RETURN_PHASES and camp_ready and screen.find("camp_menu", (70,.82,295,1)):
            return EventStep("DONE", reason="已確認社群研究返回營地")
        native = NATIVE_LOOKUP(frame) if NATIVE_LOOKUP else None
        if native is not None and phase in SOCIAL_MENU_PHASES:
            step = self._social_core(native, phase, camp_ready, virtual=frame)
            if step.point is not None:
                from dataclasses import replace as _replace
                step = _replace(step, native=True)
            return step
        return self._social_core(frame, phase, camp_ready)

    def _menu_notice(self, frame, lines, screen):
        """v16d (user samples 2026-11-28 22:33): the 「通知」 sheet (tabs 更新資訊 /
        活動通知 / 異常問題通知) that can pop up over the main menu; close it
        with its single 「關閉」 button, then continue the social flow."""
        texts = {l.text for l in lines}
        if "通知" not in texts or len(texts & {"更新資訊", "活動通知", "異常問題通知"}) < 2:
            return None
        closes = [l for l in lines if l.text == "關閉" and l.y > frame.shape[0] * .55]
        if len(closes) != 1:
            return None
        l = closes[0]
        point = (round(l.x + l.w / 2), round(l.y + l.h / 2))
        if not _button_encloses(screen, point):
            return None
        return point

    @_on_page
    def menu_notice(self, frame, *, allow_ocr=True):
        """v24 (#4): 辨識主選單上方彈出的官方「通知」活動頁，回傳其「關閉」按鈕。"""
        close = notice_sheet_close(frame)
        if close is None and allow_ocr:
            screen = _Screen(frame, self.templates)
            try:
                notice_lines = self.ocr(frame)
            except OcrUnavailable:
                notice_lines = []
            close = self._menu_notice(frame, notice_lines, screen)
        if close:
            return EventStep("RECOVER_TAP", close, reason="關閉主選單上的活動通知", result="MENU_NOTICE")
        return None

    def _social_core(self, frame, phase, camp_ready=False, virtual=None):
        screen = _Screen(frame, self.templates)
        camp_screen = _Screen(virtual, self.templates) if virtual is not None else screen
        exiting_previous = phase == "EXIT_PREVIOUS"
        if phase == "START":
            menu = camp_screen.find("camp_menu", (70,.82,295,1)) if camp_ready else None
            return (EventStep("TAP", menu, "MENU", "營地選單") if menu else
                    EventStep("WAIT", reason="等待營地及選單圖示"))
        if phase == "CAMP":
            if camp_ready and camp_screen.find("camp_menu", (70,.82,295,1)):
                return EventStep("DONE", reason="已返回營地")
            return EventStep("WAIT", reason="等待主選單關閉回營地")
        header = screen.find("main_header", (8,.03,240,.28))
        entry = screen.find("research_entry", (120,.40,366,.93))
        # v25: a single OCR pass per capture. Reuse the same text for the
        # notice, reward and list checks within the fresh-input time budget.
        lines = None
        if not entry and phase in SOCIAL_MENU_PHASES and not camp_ready:
            # v16e: the game's own 「通知」 sheet over the main menu. Close it as
            # soon as its frame is there; its content may still be loading.
            close = notice_sheet_close(frame)
            if close is None:
                try:
                    lines = self.ocr(frame)
                except OcrUnavailable as exc:
                    return EventStep("WAIT", reason=str(exc))
                close = self._menu_notice(frame, lines, screen)
            if close:
                return EventStep("TAP", close, phase, "關閉主選單上的活動通知", result="MENU_NOTICE")
        if phase == "MENU":
            if header and entry:
                return EventStep("TAP", entry, "RESULT", "主選單的社群研究")
            return EventStep("WAIT", reason="等待主選單與社群研究入口")
        if phase in SOCIAL_RETURN_PHASES and header and entry:
            close = screen.find("menu_close", (78,.85,287,1), max_diff=MENU_CLOSE_MAX_DIFF)
            if close:
                return EventStep("TAP", close, "CAMP", "關閉本循環開啟的主選單", result="MAIN_MENU")
        if phase not in ("RESULT", "RESULT_RETRY", "ACK", "RETURN", "AFTER_FRIENDSHIP", "RETURN_MENU", "EXIT_PREVIOUS"):
            return EventStep("BLOCKED", reason="社群研究進度無法識別")
        if header and entry:
            # The game can absorb the first tap while the main menu is fading
            # in. Both freshly inspected frames must still show the exact
            # main menu and entry. The new checkpoint prevents repeated entry.
            if phase=="RESULT":
                return EventStep("TAP",entry,"RESULT_RETRY","主選單仍顯示社群研究入口，重新進入一次")
            return EventStep("WAIT", reason="社群畫面尚未確認")
        if lines is None:
            try:
                lines = self.ocr(frame)
            except OcrUnavailable as exc:
                return EventStep("WAIT", reason=str(exc))
        box = screen.dialog()
        if box:
            content = "".join(line.text for line in _inside(lines, (box[0], box[1]-65/screen.scale, box[2], box[3])))
            if phase in ("RESULT","RESULT_RETRY","EXIT_PREVIOUS") and "社群研究已更新" in content:
                updated = self._social_update_notice(screen,box,lines)
                if updated:
                    return EventStep("TAP", updated, phase,
                                     "社群研究已更新通知，僅關閉原通知，等候同次清單重新載入",
                                     result="SOCIAL_UPDATE_NOTICE")
                return EventStep("WAIT", reason="社群更新通知的頁首、內容或唯一按鈕未核實")
            if "食材包包已滿" in content or screen.find("bag_title", (4,.10,255,.67)):
                return EventStep("BLOCKED", reason="社群研究途中出現食材包包提示，保留當前畫面")
            if "食材券" in content:
                ticket_ok = (_ticket_list_ok(screen, box, lines)
                             if phase == "AFTER_FRIENDSHIP" and getattr(self,"page_source",None) is not None
                             else None)
                if ticket_ok:
                    return EventStep("TAP", ticket_ok, "AFTER_FRIENDSHIP",
                                     "關閉已領取的食材券 S ×2 清單", result="SOCIAL_TICKET_LIST")
                return EventStep("WAIT", reason="未核實社群食材券清單，保留畫面")
            reward = ("糖果" in content and ("好友" in content or "研究" in content) and
                      any(word in content for word in ("獲得", "收到了", "收到", "送來")))
            # FullScreen sample 2026-12-03 (zh-TW 3.9.1): 「收到了研究」「收到的研究：7件」
            # 「收到了好友的研究結果以及相關的報酬！」 (candies shown as icons only).
            # 「最近收到的研究」 is also the list heading. A heading, a count
            # or an offer to claim cannot stand in for the actual receipt.
            reward = reward or "收到了研究" in content or "收到了好友的研究" in content
            if re.search(r"尚未收到|未領取|待領取|可領取|尚未領取|是否領取|尚未獲得", content):
                return EventStep("WAIT", reason="尚未核實社群研究領取結果")
            # v26d (2026-12-08 00:00:40 live, zh-TW 3.10.0): the game says
            # 「友誼度提升」「友誼度提升了！」「友誼度達到5了。」, not 親密度.
            friendship = (("親密度" in content or "友誼度" in content) and
                          any(word in content for word in ("提升", "提高", "升到", "達到")))
            # v31 (2026-12-11 20:01:10 live, zh-TW 3.10.0): after the receipt and the
            # friendship notice the game listed what was given: 「已領取報酬」
            # 「領取的報酬」「萬能糖果S×2」 with one OK. It states rewards that were
            # already received; it offers nothing to claim.
            claimed = (("已領取報酬" in content or "領取的報酬" in content) and "糖果" in content
                       and not reward and not friendship)
            if re.search(r"購買|鑽石|擴充|要.*嗎|刪除|分享設定", content) or not (reward or friendship or claimed):
                return EventStep("WAIT", reason="社群視窗內容尚未確認")
            ok = _safe_ok(screen, box, lines)
            if exiting_previous and ok:
                return EventStep("TAP", ok, "EXIT_PREVIOUS", "關閉前次已開啟的好友研究通知",
                                 result=("SOCIAL_REWARD_DIALOG" if reward else
                                         "SOCIAL_CLAIMED_DIALOG" if claimed else "SOCIAL_FRIENDSHIP_DIALOG"))
            if phase in ("RESULT","RESULT_RETRY") and (reward or claimed):
                return EventStep("CONFIRMED", next_phase="ACK", result="REWARD_CONFIRMED",
                                 reason="好友研究糖果取得訊息" if reward else "已領取的好友研究報酬清單")
            if phase == "ACK" and (reward or claimed) and ok:
                return EventStep("TAP", ok, "RETURN", "關閉已核對的好友研究結果",
                                 result="SOCIAL_REWARD_DIALOG" if reward else "SOCIAL_CLAIMED_DIALOG")
            if phase in ("RETURN", "AFTER_FRIENDSHIP") and claimed and ok:
                # The receipt was already confirmed and stays the slot's result.
                return EventStep("TAP", ok, "AFTER_FRIENDSHIP", "關閉已領取報酬清單",
                                 result="SOCIAL_CLAIMED_DIALOG")
            if phase in ("ACK", "RETURN", "AFTER_FRIENDSHIP") and friendship and not reward and ok:
                # Several friends can level up in one visit: each notice has
                # its own single OK; the fresh-frame input check prevents a
                # second tap on a notice that has already closed.
                return EventStep("TAP", ok, "AFTER_FRIENDSHIP", "確認社群友誼度提升訊息",
                                 result="SOCIAL_FRIENDSHIP_DIALOG")
            return EventStep("WAIT", reason="等待社群研究結果轉場或確認按鈕")
        # On the live research sheet the header slides up from mid-screen.
        # Text aligned underneath its own title distinguishes the list from a
        # research entry still visible behind a different page.
        titles = [line for line in lines if line.text in ("社群研究", "好友研究")
                  and line.y < frame.shape[0]*.49]
        # On the 12/11 FullScreen list, full-page Windows OCR dropped the
        # title and timer together. Inspect the public label band on this
        # same capture, only on an unobscured list with its own back button.
        # The original text stays available for unclaimed-result checks.
        if (not titles and getattr(self, "page_source", None) is not None
                and any(line.text == "最近收到的研究" and .50 < line.y/frame.shape[0] < .62 for line in lines)
                and screen.find("back", (0,.83,174,1))):
            try:
                labels = self.ocr(frame[810:1300, 46:1170])
            except OcrUnavailable:
                labels = []
            headings = [line for line in labels if line.text in ("社群研究", "好友研究")
                        and 0 <= line.y < 190 and line.x < 360]
            if (len(headings) == 1
                    and any("距離下次研究更新" in line.text and 190 <= line.y < 340 for line in labels)
                    and any(line.text == "最近收到的研究" and 340 <= line.y for line in labels)):
                title = headings[0]
                titles = [TextLine(title.text, title.x+46, title.y+810, title.w, title.h)]
                lines = [*lines, *(TextLine(line.text, line.x+46, line.y+810, line.w, line.h)
                                    for line in labels)]
        if not titles:
            return EventStep("WAIT", reason="尚未讀到社群研究頁標題")
        content = "".join(line.text for line in lines if line.y >= max(t.y+t.h for t in titles))
        if phase in ("RESULT","RESULT_RETRY"):
            # During the slide-in, headings can already be readable under
            # another layer. Require the active sheet's own return control.
            if not screen.find("back", (0,.83,174,1)) or re.search(r"未領取|待領取|可領取|是否領取", content):
                return EventStep("WAIT", reason="研究清單尚未就緒或仍有待領取提示")
            no_new = re.search(r"(沒有|尚無|尚未收到|還沒有|目前沒有)(新的?)?(好友的?)?(研究|報告)", content)
            if no_new:
                return EventStep("CONFIRMED", next_phase="RETURN", reason="已讀到沒有新研究的明文", result="NO_NEW_RESEARCH")
            # Read the actual report list and its refresh indicator; this covers
            # repeat visits where the game shows reports without a reward modal.
            list_ready = any(s in content for s in ("最近收到的研究", "最新研究", "最新的研究", "最新收件", "最新的報告", "研究報告", "已收到的研究"))
            refresh = any(s in content for s in ("下次更新", "更新時間", "距離下次", "下次的更新", "上次更新"))
            if list_ready and not refresh and self._social_refresh_label(lines, titles):
                return EventStep("CONFIRMED", next_phase="RETURN", reason="已核對清單、排序及原圖下次研究更新標籤",
                                 result="RESEARCH_LIST_VERIFIED")
            if list_ready and refresh:
                return EventStep("CONFIRMED", next_phase="RETURN", reason="已讀到研究清單和更新資訊", result="RESEARCH_LIST_VERIFIED")
            return EventStep("WAIT", reason="已進入社群研究，等待可核對的結果")
        if phase in ("RETURN", "ACK", "AFTER_FRIENDSHIP", "EXIT_PREVIOUS"):
            back = screen.find("back", (0,.83,174,1))
            if back:
                return EventStep("TAP", back, "RETURN_MENU", "社群研究頁的返回按鈕", result="SOCIAL_PAGE")
        return EventStep("WAIT", reason="等待返回按鈕或主選單")
