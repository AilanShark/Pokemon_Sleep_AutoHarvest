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
LABELS = ROOT / "patrol_data/datasets/popups_and_events/control_labels"
BAG_SAMPLE = "skill_bag_full_user_20261116"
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


def _folded(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).upper()


def _title_page(lines, shape):
    """The start-prompt line of the Pokémon Sleep title page, else None (v13 logic)."""
    height, width = shape
    # 3.9.1 (zh-TW) shows 點擊來開始; keep the explicit older wordings too.
    starts = [l for l in lines if (l.text in ("TAPTOSTART","點擊畫面開始","點擊螢幕開始","點選畫面開始",
              "輕觸螢幕開始","點擊開始","輕觸畫面開始","觸碰螢幕開始","觸碰畫面開始") or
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
    script = Path(__file__).with_name("sleep_ocr.ps1")
    try:
        done = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
             "-File", str(script)], input=encoded.tobytes(), capture_output=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True,
        )
        data = json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise OcrUnavailable("Windows 繁體中文 OCR 無法讀取結果") from exc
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
        template = self.templates[name]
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
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (0 < x < 42 and 280 < w < 362 and abs(x + w / 2 - 183) < 14):
                continue
            if not (.15*self.height < y < .63*self.height and 70 < h < .63*self.height):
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

    def interruption(self, frame):
        """Recognize only supplied pages and their permitted exit, including before a new cycle."""
        if not isinstance(frame,np.ndarray) or frame.shape != (2712,1220,3):
            return None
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

    def _rank_up_card(self, frame):
        """Second page of Snorlax's rank-up: the white result card.

        Reference: 2026-11-26 user video (JP UI, 1080×1920, copied to
        patrol_data/datasets/popups_and_events/snorlax_rank_up_video_20261126).
        After the banner (RANK_UP, OK) the game can show a white card with a
        red header 「卡比獸評價・<rank>」, the sleep-style counts, a pink
        「合計 N 種」 pill and a green OK. The zh-TW wording is not yet sampled,
        so the header/pill are read with OCR and every other wording is left
        unrecognised. Cheap pixel checks run first so OCR is rare."""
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
        if "卡比獸" not in header or not re.search(r"評價|級別", header) or "合計" not in inner:
            return None
        if re.search(r"購買|鑽石|擴充|道具|料理|分享|刪除|要.*嗎", text):
            return None
        ok = _safe_ok(screen, native, lines)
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
        # v16f (user 2026-11-29 10:58): the in-game data-update window (「下載資料」
        # 即將下載更新資料 … 取消／下載) is always answered with 下載／更新.
        if re.search(UPDATE_TEXT, text) and not re.search(UPDATE_FORBIDDEN, text):
            update = buttons(UPDATE_BUTTONS)
            if len(update) == 1:
                l = update[0]
                return EventStep("RECOVER_TAP", (round(l.x + l.w/2), round(l.y + l.h/2)),
                                 reason=f"遊戲資料更新視窗（{l.text}）", result="GAME_UPDATE",
                                 native=native is not None)
        if re.search(NOTICE_FORBIDDEN, text):
            return None
        ok, close, cancel = buttons(NOTICE_OK), buttons(NOTICE_CLOSE), buttons(NOTICE_CANCEL)
        chosen = ok or close or cancel
        if len(chosen) != 1:
            return None
        l = chosen[0]
        point = (round(l.x + l.w/2), round(l.y + l.h/2))
        title = re.search(r"標題畫面|從標題|返回標題|回到標題", text)
        label = "OK" if ok else "關閉" if close else "取消"
        # v16h: the cooking dialog (做料理 … 取消／開始料理) is only ever left with
        # 取消／關閉; 「開始料理」 is never in any button list above.
        reason = f"遊戲提示視窗（{label}）" + ("，依提示會回到標題畫面" if title else "")
        return EventStep("RECOVER_TAP", point, reason=reason,
                         result="GAME_NOTICE_TITLE" if title else "GAME_NOTICE", native=native is not None)

    def manual_exit(self, frame):
        """Locate an exit after manual handoff; never enter or collect research.

        This deliberately does not share social()'s phase-dependent actions:
        even a known reward dialog is left alone during manual recovery.
        """
        if not isinstance(frame, np.ndarray) or frame.shape != (2712, 1220, 3):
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
                if not 0 <= used <= capacity or capacity <= 0:
                    return None
                ratios.append((used, capacity))
        return ratios[0] if len(ratios) == 1 else None

    def _ingredient_skill(self, frame, screen):
        box = screen.skill_caption()
        if not box:
            return None
        left, top, right, bottom = box
        try:
            lines = self.ocr(frame[top:bottom, left:right])
        except OcrUnavailable:
            return None
        names = [match[1] for line in lines
                 if (match := re.fullmatch(r"(.{1,16})發動了主技能", line.text))]
        gained = any(re.fullmatch(r"(?:已)?獲得(?:了)?[1-9]\d{0,2}(?:個|種|份)?(?:的)?食材", line.text)
                     for line in lines)
        return names[0] if gained and len(names) == 1 else None

    def popup(self, frame, trigger):
        if trigger not in ("BODY", "DROP", "PATROL"):
            return None
        screen = _Screen(frame, self.templates)
        box = screen.dialog()
        if box is None:
            if trigger == "BODY" and screen.skill_transition():
                helper = self._ingredient_skill(frame, screen)
                if helper:
                    return EventStep("WAIT", reason=f"{helper}的主技能已獲得食材，等待回營地",
                                     result="INGREDIENT_SKILL_CONFIRMED",skill_actor=helper)
                return EventStep("WAIT", reason="等待幫手技能過場結束並重認營地")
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
            if trigger == "DROP" and "技能" not in inner and re.search(r"(無法|不能|沒辦法)(再|繼續)?(撿取|領取|拾取|獲得|收取|收集|放入|放進|裝下|持有)(更多的?|新的?)?食材", inner):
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

    def social(self, frame, phase, camp_ready=False):
        """v16d: on MuMu 4 the research entry and some menu buttons sit in native
        rows the virtual screen does not show, so menu/research phases read the
        native screen and return native tap points (EventStep.native)."""
        screen = _Screen(frame, self.templates)
        if phase == "EXIT_PREVIOUS" and camp_ready and screen.find("camp_menu", (70,.82,295,1)):
            return EventStep("DONE", reason="前次研究已回營地")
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
        if not entry and phase in SOCIAL_MENU_PHASES and not camp_ready:
            # v16e: the game's own 「通知」 sheet over the main menu. Close it as
            # soon as its frame is there; its content may still be loading.
            close = notice_sheet_close(frame)
            if close is None:
                try:
                    notice_lines = self.ocr(frame)
                except OcrUnavailable:
                    notice_lines = []
                close = self._menu_notice(frame, notice_lines, screen)
            if close:
                return EventStep("TAP", close, phase, "關閉主選單上的活動通知", result="MENU_NOTICE")
        if phase == "MENU":
            if header and entry:
                return EventStep("TAP", entry, "RESULT", "主選單的社群研究")
            return EventStep("WAIT", reason="等待主選單與社群研究入口")
        if (phase == "RETURN_MENU" or exiting_previous) and header and entry:
            close = screen.find("menu_close", (78,.85,287,1), max_diff=MENU_CLOSE_MAX_DIFF)
            if close:
                return EventStep("TAP", close, "CAMP", "關閉本循環開啟的主選單")
        if phase == "RETURN_MENU" and camp_ready:
            return EventStep("DONE", reason="已直接返回營地")
        if phase not in ("RESULT", "RESULT_RETRY", "ACK", "RETURN", "AFTER_FRIENDSHIP", "RETURN_MENU", "EXIT_PREVIOUS"):
            return EventStep("BLOCKED", reason="社群研究進度無法識別")
        if header and entry:
            # The game can absorb the first tap while the main menu is fading
            # in. Both freshly inspected frames must still show the exact
            # main menu and entry. The new checkpoint prevents repeated entry.
            if phase=="RESULT":
                return EventStep("TAP",entry,"RESULT_RETRY","主選單仍顯示社群研究入口，重新進入一次")
            return EventStep("WAIT", reason="社群畫面尚未確認")
        try:
            lines = self.ocr(frame)
        except OcrUnavailable as exc:
            return EventStep("WAIT", reason=str(exc))
        box = screen.dialog()
        if box:
            content = "".join(line.text for line in _inside(lines, (box[0], box[1]-65/screen.scale, box[2], box[3])))
            if "食材包包已滿" in content or screen.find("bag_title", (4,.10,255,.67)):
                return EventStep("BLOCKED", reason="社群研究途中出現食材包包提示，保留當前畫面")
            reward = ("糖果" in content and ("好友" in content or "研究" in content) and
                      any(word in content for word in ("獲得", "收到了", "收到", "送來")))
            friendship = "親密度" in content and ("提升" in content or "提高" in content or "升到" in content)
            if re.search(r"購買|鑽石|擴充|要.*嗎|刪除|分享設定", content) or not (reward or friendship):
                return EventStep("WAIT", reason="社群視窗內容尚未確認")
            ok = _safe_ok(screen, box, lines)
            if exiting_previous and ok:
                return EventStep("TAP", ok, "EXIT_PREVIOUS", "關閉前次已開啟的好友研究通知")
            if phase in ("RESULT","RESULT_RETRY") and reward:
                return EventStep("CONFIRMED", next_phase="ACK", reason="好友研究糖果取得訊息", result="REWARD_CONFIRMED")
            if phase == "ACK" and ok:
                return EventStep("TAP", ok, "RETURN", "關閉已核對的好友研究結果")
            if phase == "RETURN" and friendship and not reward and ok:
                return EventStep("TAP", ok, "AFTER_FRIENDSHIP", "確認社群親密度提升訊息")
            return EventStep("WAIT", reason="等待社群研究結果轉場或確認按鈕")
        # On the live research sheet the header slides up from mid-screen.
        # Text aligned underneath its own title distinguishes the list from a
        # research entry still visible behind a different page.
        titles = [line for line in lines if line.text in ("社群研究", "好友研究")
                  and line.y < frame.shape[0]*.49]
        if not titles:
            return EventStep("WAIT", reason="尚未讀到社群研究頁標題")
        content = "".join(line.text for line in lines if line.y >= max(t.y+t.h for t in titles))
        if phase in ("RESULT","RESULT_RETRY"):
            no_new = re.search(r"(沒有|尚無|尚未收到|還沒有|目前沒有)(新的?)?(好友的?)?(研究|報告)", content)
            if no_new:
                return EventStep("CONFIRMED", next_phase="RETURN", reason="已讀到沒有新研究的明文", result="NO_NEW_RESEARCH")
            # Read the actual report list and its refresh indicator; this covers
            # repeat visits where the game shows reports without a reward modal.
            list_ready = any(s in content for s in ("最近收到的研究", "最新研究", "最新的研究", "最新收件", "最新的報告", "研究報告", "已收到的研究"))
            refresh = any(s in content for s in ("下次更新", "更新時間", "距離下次", "下次的更新", "上次更新"))
            if list_ready and refresh:
                return EventStep("CONFIRMED", next_phase="RETURN", reason="已讀到研究清單和更新資訊", result="RESEARCH_LIST_VERIFIED")
            return EventStep("WAIT", reason="已進入社群研究，等待可核對的結果")
        if phase in ("RETURN", "ACK", "AFTER_FRIENDSHIP", "EXIT_PREVIOUS"):
            back = screen.find("back", (0,.83,174,1))
            if back:
                return EventStep("TAP", back, "RETURN_MENU", "社群研究頁的返回按鈕")
        return EventStep("WAIT", reason="等待返回按鈕或主選單")
