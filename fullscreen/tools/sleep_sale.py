"""Read the currently visible ingredient transaction. Never perform device I/O."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np

from sleep_events import ROOT, EventReader, MENU_CLOSE_MAX_DIFF, OcrUnavailable, _Screen, _clean, _read_text


Point = tuple[int, int]
SALE_QTY = 11
TAIL_KEY = "slowpoketail"
NON_TAIL_SENTINEL = "non_tail_ingredient"
_TAIL_TOKENS = ("美味尾巴", "尾巴", "尾", "おいしいシッポ", "シッポ", "slowpoketail", "slowpoke", "tail")


def is_tail_text(text: str | None) -> bool:
    """檢查任何 OCR 字串或片段是否包含美味尾巴名稱或特徵字根（最高優先硬性攔截）。"""
    if not text:
        return False
    cleaned = _clean(str(text)).lower()
    raw = str(text).strip().lower()
    return any(tok in cleaned or tok in raw for tok in _TAIL_TOKENS)


def is_valid_non_tail_key(key: str | None) -> bool:
    """確認品項代號屬於合法且已排除美味尾巴的可售食材（含精確品名未定但已確認非尾巴之代號）。"""
    return bool(key) and key != TAIL_KEY and (key == NON_TAIL_SENTINEL or key in _catalog())

# v17z (2026-12-03): the ingredient bag sorted by holdings (排序：按持有數) puts
# the largest stack in the first cell; the user rule sells 11 of the first
# non-美味尾巴 cell. Button labels as Windows OCR reads them on MuMu natives.
PLUS_LABELS = {"+", "+1", "＋", "十"}
PLUS10_LABELS = {"+10", "十10", "＋10"}
MINUS_LABELS = {"−", "-", "－", "-1", "−1", "一", "—", "–"}
MINUS10_LABELS = {"−10", "-10", "－10", "一10", "—10", "–10"}
SORT_HOLDINGS = re.compile(r"(?:排序[:：]?)?按?持有數")
COMMIT_WORDS = {"賣出", "出售", "賣掉", "販賣", "售出", "確定", "決定", "確認", "是"}
# v18 (2026-12-03 06:12 live): after 「出售」 the game shows a 「完成」 dialog
# reading 「出售食材，獲得了夢之碎片。」 with the shards gained and one OK; it
# names no ingredient, so the item/quantity receipt below never matched and the
# sale waited until LOAD_STAGE_TIMEOUT. Sample:
# patrol_data/datasets/popups_and_events/bag_sale_20261203/receipt_061227_native_1440x3440.png
GENERIC_RECEIPT = re.compile(r"出售食材[，,、。.]?獲得(?:了)?夢之碎片")


class SaleReadError(ValueError):
    pass


@dataclass(frozen=True)
class InventoryItem:
    key: str
    count: int
    point: Point


@dataclass(frozen=True)
class SaleScreen:
    kind: str
    buttons: dict[str, Point] = field(default_factory=dict)
    items: tuple[InventoryItem, ...] = ()
    capacity: tuple[int, int] | None = None
    selected_item: str | None = None
    quantity: int | None = None
    quantity_max: int | None = None
    scroll: tuple[Point, Point] | None = None
    at_top: bool = False
    at_bottom: bool = False
    reason: str = ""
    remaining: int | None = None
    # v17z: grid cells in reading order (count -1 when its ×N was not read),
    # the sort shown under 「排序」 and whether the read counts never increase.
    cells: tuple[InventoryItem, ...] = ()
    sort_label: str | None = None
    descending: bool | None = None
    checks: dict = field(default_factory=dict, compare=False, repr=False)


@lru_cache(maxsize=1)
def _catalog():
    with (ROOT/"data/Ingredients.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {Path(row["image"]).stem: row for row in csv.DictReader(stream)}


def choose_item(rows, capacity):
    """Completeness is provable from positive, unique counts and the bag total."""
    keys = [key for key, _ in rows]
    if (not capacity or not 0 < capacity[0] <= capacity[1] or len(set(keys)) != len(keys)
            or any(k not in _catalog() or type(n) is not int or n < 1 for k,n in rows)
            or sum(n for _, n in rows) != capacity[0]):
        raise SaleReadError("食材清單或持有總數無法完整核對")
    # Equal maxima have exactly the same effect on the count distribution.
    # Stable IDs break the tie even when the game's sort order changes.
    eligible = [(k,n) for k,n in rows if k != "slowpoketail" and n >= SALE_QTY]
    return min(eligible, key=lambda row: (-row[1], row[0]))[0] if eligible else None


def pick_sorted(cells):
    """v17z (user rule 2026-12-03): with the bag sorted by holdings (largest
    first), the first cell in reading order that is not 美味尾巴 (slowpoketail,
    never sold) is the one to sell. Returns that InventoryItem or None."""
    for cell in cells:
        if cell.key != "slowpoketail":
            return cell
    return None


def merge_page(previous, page):
    old = [tuple(entry) for entry in previous]
    fresh = [(row.key,row.count) for row in page.items]
    if page.kind != "INVENTORY" or not page.capacity or not fresh:
        raise SaleReadError("尚未讀到有效食材清單")
    if (len(set(k for k,_ in fresh)) != len(fresh)
            or any(k not in _catalog() or type(n) is not int or n <= 0 for k,n in fresh)):
        raise SaleReadError("本頁食材品項或數量重複／不明")
    if not old:
        if not page.at_top and sum(n for _,n in fresh) != page.capacity[0]:
            raise SaleReadError("尚未確認食材清單起點")
        merged = fresh
    elif fresh == old[-len(fresh):]:
        merged = old
    else:
        overlap = next((i for i in range(min(len(fresh),len(old)),0,-1) if old[-i:]==fresh[:i]),0)
        if not overlap:
            raise SaleReadError("兩頁食材沒有可驗證的重疊或持有數已變")
        merged = old + fresh[overlap:]
    if len(set(k for k,_ in merged)) != len(merged) or sum(n for _,n in merged) > page.capacity[0]:
        raise SaleReadError("食材順序或容量與前頁衝突")
    return merged


def _point(line):
    return round(line.x+line.w/2), round(line.y+line.h/2)


def _unique(lines, words):
    matches = [line for line in lines if line.text in words]
    return matches[0] if len(matches)==1 else None


def _capacity(lines, height):
    matches = []
    for line in lines:
        if line.y > height*.53:
            continue
        found = re.fullmatch(r"(?:持有數量|持有數|包包容量|容量|食材包包|食材)?[（(]?(\d{1,5})/(\d{1,5})[）)]?", line.text)
        if found:
            used, maximum = map(int,found.groups())
            if used >= 0 and maximum > 0 and used <= maximum * 3:
                matches.append((used,maximum))
    return matches[0] if len(matches)==1 else None


@lru_cache(maxsize=1)
def _quantity_reference():
    path = ROOT / "patrol_data/datasets/user_20261121/Screenshot_2026-11-21-01-44-14-629_jp.pokemon.pokemonsleep.jpg"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "89e784a06b9e5cd768ac1ddb8bed93a503ce04ed7895babca28077accb836099":
        raise SaleReadError("食材出售數量參考圖已變更")
    frame = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    digits = {}
    # The game's two preview rows and Dream Shard balances in the reference
    # supply all ten glyphs at native resolution, including thin orange ones.
    for box, text in zip(_NUMBER_BOXES, ("0","11","36","25","274634","274689")):
        glyphs = _number_glyphs(frame,box)
        if len(glyphs) != len(text):
            raise SaleReadError("數量參考圖的數字無法完整讀取")
        for digit,glyph in zip(text,glyphs):
            digits.setdefault(digit,[]).append(glyph)
    return frame,digits


_NUMBER_BOXES = ((497,1310,735,1398),(820,1310,1099,1398),
                 (499,1432,738,1518),(820,1432,1099,1518),
                 (485,1550,746,1650),(830,1550,1100,1650))


def _number_glyphs(frame, box):
    l,t,r,b = box
    band = frame[t:b,l:r]
    mask = np.uint8(band.min(axis=2)<140)
    count,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    components = sorted((x,y,w,h,i) for i,(x,y,w,h,_) in enumerate(stats[1:count],1)
                        if h>=26)
    return [np.uint8(labels[y:y+h,x:x+w]==i) for x,y,w,h,i in components]


def _read_game_number(frame, box, digits):
    result = ""
    for glyph in _number_glyphs(frame, box):
        scores = []
        for digit, examples in digits.items():
            for ref in examples:
                if abs(glyph.shape[1]/glyph.shape[0]-ref.shape[1]/ref.shape[0]) > .13:
                    continue
                norm = cv2.resize(glyph, (ref.shape[1],ref.shape[0]),interpolation=cv2.INTER_NEAREST)
                diff = np.count_nonzero(norm != ref) / np.count_nonzero(norm | ref)
                scores.append((diff,digit))
        if not scores: return None
        error,digit = min(scores)
        second = min((d for d,k in scores if k!=digit),default=1)
        if error > .18 or second-error < .035: return None
        result += digit
    return int(result) if 1 <= len(result) <= 5 else None


def _read_badge_variants(frames):
    """One eight-second Windows OCR invocation for one cell of one native capture."""
    import base64
    import json
    import subprocess
    from sleep_events import _ocr_lines
    if len(frames) != 8:
        raise OcrUnavailable("持有數讀取須核對八份影像")
    blobs = []
    for i, frame in enumerate(frames):
        scale = 1 + i//2
        if frame.shape != (70*scale+80, 160*scale+120, 3) or frame.dtype != np.uint8:
            raise OcrUnavailable("持有數圖示尺寸不符")
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY,92])
        if not ok:
            raise OcrUnavailable("持有數影像編碼失敗")
        blobs.append(data.tobytes())
    request = json.dumps([base64.b64encode(raw).decode("ascii") for raw in blobs]).encode("ascii")
    try:
        done = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
             "-File", str(Path(__file__).with_name("sleep_ocr.ps1")), "-IngredientBadgeBatch"],
            input=request, capture_output=True, timeout=8, check=True,
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        rows = done.stdout.splitlines()
        if len(rows) != len(blobs):
            raise ValueError("incomplete OCR response")
        results = []
        for i, (line, image) in enumerate(zip(rows, blobs)):
            obj = json.loads(line)
            if (type(obj["index"]) is not int or obj["index"] != i or
                    obj["sha256"] != hashlib.sha256(image).hexdigest()):
                raise ValueError("OCR image identity mismatch")
            data = json.loads(obj["result"])
            if not isinstance(data,list):
                raise ValueError("invalid OCR lines")
            results.append(_ocr_lines(data, 1., separate_columns=True))
        return results
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, OverflowError, AttributeError) as exc:
        raise OcrUnavailable("持有數八次辨識未完整核實") from exc


class SaleReader:
    def __init__(self, ocr=None):
        self.events = EventReader()
        self.ocr = ocr or (lambda frame: _read_text(frame, separate_columns=True))
        self._builtin_ocr = self.ocr if ocr is None else None
        self.names = {_clean(row[locale]):key for key,row in _catalog().items()
                      for locale in ("name_zh", "name_ja", "name_en") if row[locale]}
        self.icons = {}
        for key,row in _catalog().items():
            raw = np.fromfile(ROOT/"images/Ingredients"/row["image"], dtype=np.uint8)
            img = cv2.imdecode(raw,cv2.IMREAD_UNCHANGED)
            if img is None or img.ndim != 3 or img.shape[2] != 4:
                raise SaleReadError(f"食材名稱與圖示無法核對：{key}")
            x,y,w,h = cv2.boundingRect((img[:,:,3]>130).astype(np.uint8))
            self.icons[key] = img[y:y+h,x:x+w]

    def _icon(self, frame, key, bounds, sizes):
        """Search the same cell/panel for the actual alpha-masked ingredient artwork."""
        if key == NON_TAIL_SENTINEL:
            matched, _ = self.verify_non_tail_icon(frame, bounds, sizes)
            return (int((bounds[0] + bounds[2]) // 2), int((bounds[1] + bounds[3]) // 2)) if matched and matched != TAIL_KEY else None
        h,w = frame.shape[:2]
        l,t,r,b = (max(0,int(bounds[0])),max(0,int(bounds[1])),min(w,int(bounds[2])),min(h,int(bounds[3])))
        if r<=l or b<=t: return None
        patch = cv2.resize(frame[t:b,l:r],None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA)
        score, point = self._patch_icon_score(patch, key, l, t, w, sizes)
        return point if score < .045 else None

    def _patch_icon_score(self, patch, key, l, t, w, sizes):
        original = self.icons[key]
        best = 1.0
        point = None
        for ratio in sizes:
            scale = .4*w*ratio/max(original.shape[:2])
            tw, th = (max(1,round(v*scale)) for v in (original.shape[1],original.shape[0]))
            if tw<10 or th<10 or tw>patch.shape[1] or th>patch.shape[0]:
                continue
            icon = cv2.resize(original,(tw,th),interpolation=cv2.INTER_AREA)
            mask = cv2.erode((icon[:,:,3]>175).astype(np.uint8),np.ones((3,3),np.uint8))
            if np.count_nonzero(mask)<32: continue
            scores = cv2.matchTemplate(patch,icon[:,:,:3],cv2.TM_SQDIFF_NORMED,mask=mask)
            scores[~np.isfinite(scores)] = 1
            score,_,loc,_ = cv2.minMaxLoc(scores)
            if score < best:
                best = float(score)
                if score < .045:
                    y,x = np.unravel_index(np.argmax(cv2.distanceTransform(np.pad(mask,1),cv2.DIST_L2,5)[1:-1,1:-1]), mask.shape)
                    point = round(l+(loc[0]+x)/.4), round(t+(loc[1]+y)/.4)
        return best, point

    def verify_non_tail_icon(self, frame, bounds, sizes, preferred_keys=()):
        """以正向非尾巴圖示匹配加上嚴格美味尾巴距離門檻，可靠確認目標不是美味尾巴。"""
        h, w = frame.shape[:2]
        l, t, r, b = (max(0, int(bounds[0])), max(0, int(bounds[1])), min(w, int(bounds[2])), min(h, int(bounds[3])))
        if r <= l or b <= t:
            return None, {"tail_blocked": False, "reason": "empty_bounds"}
        patch = cv2.resize(frame[t:b, l:r], None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)
        tail_score, _ = self._patch_icon_score(patch, TAIL_KEY, l, t, w, sizes)
        if tail_score < .065:
            return (TAIL_KEY if tail_score < .045 else None,
                    {"tail_score": round(tail_score, 5), "tail_blocked": True})
        scored = []
        for key in self.icons:
            if key == TAIL_KEY:
                continue
            sc, _ = self._patch_icon_score(patch, key, l, t, w, sizes)
            scored.append((sc, key))
        scored.sort()
        if not scored:
            return None, {"tail_score": round(tail_score, 5), "tail_blocked": False}
        best_score, best_key = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 1.0
        score_map = {k: s for s, k in scored}
        for pk in preferred_keys:
            if pk and pk != TAIL_KEY and score_map.get(pk, 1.0) < .045 and tail_score - score_map[pk] >= .025:
                return pk, {
                    "best_icon": pk,
                    "best_score": round(score_map[pk], 5),
                    "tail_score": round(tail_score, 5),
                    "tail_blocked": False,
                }
        if best_score < .045 and tail_score - best_score >= .025:
            resolved = best_key if (second_score - best_score >= .008) else NON_TAIL_SENTINEL
            return resolved, {
                "best_icon": best_key,
                "best_score": round(best_score, 5),
                "second_score": round(second_score, 5),
                "tail_score": round(tail_score, 5),
                "tail_blocked": False,
            }
        return None, {
            "best_icon": best_key,
            "best_score": round(best_score, 5),
            "tail_score": round(tail_score, 5),
            "tail_blocked": False,
        }

    def _button(self, frame, label, *, allow_tab=False, compact=False):
        if label is None: return None
        x,y = _point(label)
        h,w = frame.shape[:2]
        if not (0<x<w and 0<y<h): return None
        # Labels must be inside a visibly delineated control with actual ink.
        scale = 488/w
        small = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        sx, sy = round(x*scale),round(y*scale)
        ink = frame[max(0,label.y):label.y+label.h,max(0,label.x):label.x+label.w]
        if ink.size==0 or ink.max()-int(ink.min()) < 38: return None
        if allow_tab:
            return x,y
        edges = cv2.Canny(small,28,95)
        for contour in cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            l,t,bw,bh = cv2.boundingRect(contour)
            if ((19 if compact else 32)<bw<475 and 19<bh<125 and bw>(.75 if compact else 1.35)*bh
                    and l+5<sx<l+bw-5 and t+4<sy<t+bh-4
                    and cv2.contourArea(contour) > .66*bw*bh):
                return x,y
        return None

    def _labeled_button(self, frame, lines, words, *, compact=False):
        points = set()
        for line in lines:
            if line.text not in words: continue
            if compact and any(q is not line and re.fullmatch(r"[+＋]?10|MAX|最大", q.text)
                               and abs(_point(q)[0]-_point(line)[0]) < frame.shape[1]*.085
                               and abs(_point(q)[1]-_point(line)[1]) < max(line.h, q.h) for q in lines):
                continue
            point = self._button(frame,line,compact=compact)
            if point: points.add(point)
        return points.pop() if len(points)==1 else None

    def _name_key(self, text):
        """Ingredient key for an OCR name; one dropped leading/trailing glyph
        (「鮮蘑菇」 for 品鮮蘑菇, 2026-12-03 MuMu native) is accepted only when it
        identifies exactly one ingredient. The icon match still has to agree."""
        if text in self.names:
            return self.names[text]
        if len(text) < 2:
            return None
        keys = {key for alias, key in self.names.items()
                if len(alias) - len(text) == 1 and (alias.endswith(text) or alias.startswith(text))}
        return keys.pop() if len(keys) == 1 else None

    def _sort_info(self, frame, lines, nav):
        """Sort label shown after 「排序」, the bottom sort pill and the order
        button (green circle right of the pill). Adds "sort"/"order"/"back"."""
        h, w = frame.shape[:2]
        label = None
        for line in lines:
            if not line.text.startswith("排序") or line.y > h*.60:
                continue
            same_row = sorted((q for q in lines if q is not line and q.x >= line.x + line.w - 4
                               and abs(_point(q)[1] - _point(line)[1]) < max(line.h, q.h)), key=lambda q: q.x)
            label = (line.text[2:].lstrip(":：") + "".join(q.text for q in same_row)).lstrip(":：") or None
            break
        bottom = [l for l in lines if l.y > h*.93]
        if "back" not in nav:
            back = [l for l in bottom if l.text == "返回" and _point(l)[0] < w*.40]
            if len(back) == 1:
                nav["back"] = _point(back[0])
        pill = [l for l in bottom if l.text != "返回" and w*.45 < _point(l)[0] < w*.85]
        if len(pill) == 1:
            nav["sort"] = _point(pill[0])
            px, py = nav["sort"]
            region = frame[max(0, py - round(w*.06)):min(h, py + round(w*.06)), round(px + w*.08):w]
            if region.size:
                hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
                green = cv2.inRange(hsv, (40, 90, 120), (90, 255, 255))
                count, _, stats, centroids = cv2.connectedComponentsWithStats(green)
                blobs = [(stats[i, cv2.CC_STAT_AREA], centroids[i]) for i in range(1, count)
                         if stats[i, cv2.CC_STAT_AREA] > (w*.025) ** 2]
                if len(blobs) == 1:
                    cx, cy = blobs[0][1]
                    nav["order"] = (round(px + w*.08 + cx), round(max(0, py - round(w*.06)) + cy))
        return label

    def _inventory(self, frame, lines, capacity, nav):
        h,w = frame.shape[:2]
        named = [(line,key) for line in lines if (key := self._name_key(line.text))]
        counts = []
        for line in lines:
            match = re.fullmatch(r"[X×✕](\d{1,5})",line.text)
            if match and int(match[1])>0: counts.append((line,int(match[1])))
        items = []
        cells = []
        for line,key in named:
            x,y = _point(line)
            nearby = [(q,n) for q,n in counts if -.06*w < _point(q)[0]-x < .145*w and
                      .018*w < y-_point(q)[1] < .16*w]
            icon = self._icon(frame,key,(x-w*.13,y-w*.30,x+w*.13,line.y-w*.025),
                              np.linspace(.060,.178,21))
            if not icon:
                continue
            count = nearby[0][1] if len(nearby) == 1 else -1
            cells.append(InventoryItem(key, count, icon))
            if count > 0 and line.text in self.names:
                items.append(InventoryItem(key,count,icon))
        sort_label = self._sort_info(frame, lines, nav)
        grid = []
        for cell in sorted(cells, key=lambda c: c.point[1]):
            if not grid or cell.point[1]-grid[-1][0].point[1] > w*.08: grid.append([])
            grid[-1].append(cell)
        cells = tuple(c for row in grid for c in sorted(row, key=lambda c: c.point[0]))
        known = [c.count for c in cells if c.count > 0]
        descending = (all(a >= b for a, b in zip(known, known[1:])) if len(known) >= 2 else None)
        if not items:
            return SaleScreen("INVENTORY",nav,capacity=capacity,cells=cells,sort_label=sort_label,
                              descending=descending,
                              at_top=any(l.text.startswith("排序") for l in lines),
                              reason="尚無名稱、圖示及數量均可核對的食材列")
        # Same-row text may wrap. Cluster by the actual icon centers, then read left-to-right.
        rows = []
        for item in sorted(items,key=lambda i:i.point[1]):
            if not rows or item.point[1]-rows[-1][0].point[1] > w*.08: rows.append([])
            rows[-1].append(item)
        items = tuple(i for row in rows for i in sorted(row,key=lambda i:i.point[0]))
        total = sum(item.count for item in items)
        top = any(re.search(r"(顯示順序|排列順序|顯示順|排序方式|顯示方式|排列方式|排序|表示順)",l.text)
                  and l.y < items[0].point[1] for l in lines)
        whole = bool(capacity and total == capacity[0] and len({i.key for i in items})==len(items))
        scroll = None
        if len(rows)>=2 and not whole:
            # Use the empty left gutter of the identified grid. Maintain one
            # visible row of overlap when moving down the inventory.
            gutter = max(round(.013*w),min(i.point[0] for i in items)-round(w*.105))
            y1,y2 = round(np.mean([i.point[1] for i in rows[-1]])),round(np.mean([i.point[1] for i in rows[0]]))
            if y1-y2 >= .20*w and gutter < min(i.point[0] for i in items)-w*.04:
                scroll = ((gutter,y1),(gutter,y2))
        return SaleScreen("INVENTORY",nav,items,capacity,scroll=scroll,at_top=top or whole,at_bottom=whole,
                          cells=cells,sort_label=sort_label,descending=descending)

    def _game_quantity(self, frame, lines):
        # Labels, buttons and digit shapes are matched anew. Use the detected
        # title to anchor the sheet vertically if Android's inset has changed.
        h,w = frame.shape[:2]
        scale = 1220/w
        image = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if w!=1220 else frame
        reference,digits = _quantity_reference()
        def locate(box, offset=0, tolerance=16):
            l,t,r,b = box
            y0,y1 = max(0,t+offset-tolerance),min(len(image),b+offset+tolerance)
            pat = reference[t:b,l:r]
            search = image[y0:y1,l-12:r+12]
            if search.shape[0]<pat.shape[0]: return None
            _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(search,pat,cv2.TM_CCOEFF_NORMED))
            found = search[y:y+pat.shape[0],x:x+pat.shape[1]]
            if score < .94 or np.mean(cv2.absdiff(found,pat))>13: return None
            return l-12+x+(r-l)//2, y0+y+(b-t)//2
        title = locate((95,462,385,526),tolerance=240)
        if not title: return None
        offset = title[1]-494
        if not all(locate(box,offset) for box in ((171,1328,440,1385),(175,1450,440,1506))):
            return SaleScreen("UNKNOWN",reason="無法定位出售數量與持有數兩欄")
        name_lines = [l for l in lines if 930<l.y*scale-offset<1150]
        if any(is_tail_text(l.text) for l in name_lines):
            return SaleScreen("UNKNOWN",reason="美味尾巴不得出售")
        keys = [self.names[l.text] for l in name_lines if l.text in self.names]
        unique_keys = list(dict.fromkeys(keys))
        if TAIL_KEY in unique_keys:
            return SaleScreen("UNKNOWN",reason="美味尾巴不得出售")
        icon_box = (370,590+offset,850,983+offset)
        icon_sizes = np.linspace(.065,.185,25)
        if len(unique_keys) == 1 and self._icon(image, unique_keys[0], icon_box, icon_sizes):
            key = unique_keys[0]
        else:
            key, _ = self.verify_non_tail_icon(image, icon_box, icon_sizes, preferred_keys=unique_keys)
            if not is_valid_non_tail_key(key):
                return SaleScreen("UNKNOWN",reason="無法排除美味尾巴或確認可售食材圖示")
        values = [_read_game_number(image,(l,t+offset,r,b+offset),digits)
                  for l,t,r,b in _NUMBER_BOXES[:4]]
        zero,qty,held,left = values
        if None in values or zero!=0 or held-left!=qty:
            return SaleScreen("UNKNOWN",reason="出售的 0→數量 與持有數差額不符")
        areas = {"minus10":(215,1796,344,1866),"minus":(455,1798,524,1860),"plus":(689,1796,760,1866),
                 "plus10":(873,1796,987,1863), "cancel":(297,2054,405,2133),
                 "commit":(800,2056,912,2126)}
        buttons = {}
        for name,box in areas.items():
            if name=="commit" and qty!=SALE_QTY: continue
            point = locate(box,offset)
            if point: buttons[name]=tuple(round(v/scale) for v in point)
        return SaleScreen("CONFIRM" if "commit" in buttons else "QUANTITY",
                          buttons,selected_item=key,quantity=qty,quantity_max=held,remaining=left)

    def screen(self, frame, camp_ready=False):
        h,w = frame.shape[:2]
        if frame.shape == (2400, 3840, 3) and frame.dtype == np.uint8:
            from sleep_sale_landscape import read_landscape
            return read_landscape(self, frame, camp_ready)
        if h<=w or frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8:
            return SaleScreen("UNKNOWN",reason="畫面格式無法核對")
        screen = _Screen(frame,self.events.templates)
        if camp_ready:
            menu = screen.find("camp_menu",(70,.82,295,1))
            if menu: return SaleScreen("CAMP",{"menu":menu})
        try:
            lines = self.ocr(frame)
        except OcrUnavailable as err:
            return SaleScreen("UNKNOWN",reason=str(err))
        if not lines: return SaleScreen("UNKNOWN",reason="尚未讀到穩定的遊戲文字")
        calibrated = self._game_quantity(frame,lines)
        if calibrated and calibrated.kind == "QUANTITY" and calibrated.quantity == SALE_QTY:
            # v17z (2026-12-03 MuMu): the calibrated digit reader confirmed 0→11 and
            # the ± / 取消 buttons, but the final button sits lower on MuMu than on
            # the POCO reference. Take it from OCR: the one commit label on the
            # same row as 取消, to its right, inside a drawn button.
            cancel = calibrated.buttons.get("cancel")
            row = [l for l in lines if cancel and l.text in COMMIT_WORDS
                   and abs(_point(l)[1] - cancel[1]) < max(l.h, w*.03) and _point(l)[0] > cancel[0] + w*.15]
            commit = self._button(frame, row[0]) if len(row) == 1 else None
            if commit:
                return replace(calibrated, kind="CONFIRM", buttons={**calibrated.buttons, "commit": commit})
            return calibrated
        if calibrated:
            return calibrated
        if screen.find("main_header",(8,.03,240,.28)) and screen.find("research_entry",(120,.40,366,.93)):
            bag = self._button(frame,_unique(lines,{"包包","背包"}))
            # v17z: same colour tolerance as the social flow (MuMu natives, v16d).
            close = screen.find("menu_close",(78,.85,287,1),max_diff=MENU_CLOSE_MAX_DIFF)
            return SaleScreen("MENU",{k:v for k,v in (("bag",bag),("close",close)) if v})
        nav = {}
        back = screen.find("back",(0,.83,174,1))
        if back: nav["back"] = back
        # A modal owns the foreground. Ignore inventory rows behind it.
        dialog = screen.dialog()
        footer = []
        if dialog:
            l,t,r,b = dialog
            # v17z: the white panel found on MuMu natives ends at the divider
            # above the 取消／出售 row; that row is read separately.
            footer = [line for line in lines if l<_point(line)[0]<r and b<=_point(line)[1]<b+h*.055]
            lines = [line for line in lines if l<_point(line)[0]<r and t-h*.065<_point(line)[1]<b]
            nav = {}
        trans = self._transaction(frame,lines,nav,dialog,footer)
        if trans: return trans
        if dialog: return SaleScreen("UNKNOWN",reason="包包流程遇到未核對用途的視窗")
        header = [l.text for l in lines if l.y<h*.42]
        ing_title = any(re.fullmatch(r"(包包|背包)[\-－–—・]?食材|食材(包包|口袋)", t) for t in header)
        bag_header = ing_title or any(t in {"包包","背包"} or re.fullmatch(r"(包包|背包)[\-－–—・]?道具",t) for t in header)
        cap = _capacity(lines,h)
        if bag_header and cap and (ing_title or any(t=="食材" for t in header)
                                   and sum(l.text in self.names for l in lines)>=2):
            return self._inventory(frame,lines,cap,nav)
        if bag_header:
            tab = _unique([l for l in lines if l.y<h*.40],{"食材","食材包包"})
            pt = self._button(frame,tab,allow_tab=True)
            if pt: nav["ingredients"] = pt
            return SaleScreen("BAG",nav)
        return SaleScreen("UNKNOWN",reason="未確認食材包包或食材交易畫面")

    def _transaction(self, frame, lines, nav, dialog, footer=()):
        h,w = frame.shape[:2]
        footer = [line for line in footer if line.text in {"取消","賣出","出售","賣掉","販賣","售出","確定","決定","確認","是"}]
        content = "".join(line.text for line in lines)
        selling = re.search(r"賣出|賣掉|出售|販賣|售出", content)
        if not selling: return None
        if re.search(r"丟棄|購買|消耗鑽石|擴充容量|增加容量|擴充包包",content):
            return SaleScreen("UNKNOWN",reason="交易畫面出現非出售操作")
        if dialog and GENERIC_RECEIPT.search(content) and not re.search(r"出售數量|持有數|[＋+]10|[−\-－一]10", content):
            # v18: the game's own completion dialog (no item name, one OK).
            ok = self._button(frame,_unique(lines,{"OK","0K","確定","關閉"}))
            return SaleScreen("RECEIPT",{"ok":ok} if ok else {},reason="遊戲回執：出售食材，獲得了夢之碎片")
        if is_tail_text(content):
            return SaleScreen("UNKNOWN",reason="美味尾巴不得出售")
        keys = list(dict.fromkeys(k for alias,k in self.names.items() if alias in content))
        if TAIL_KEY in keys:
            return SaleScreen("UNKNOWN",reason="美味尾巴不得出售")
        if dialog:
            l,t,r,b = dialog
            bounds = (l,t-h*.045,r,b)
        else:
            bounds = (0, h*.04, w, h*.77)
        icon_sizes = np.linspace(.047,.235,26)
        if len(keys) == 1 and self._icon(frame, keys[0], bounds, icon_sizes):
            key = keys[0]
        else:
            key, _ = self.verify_non_tail_icon(frame, bounds, icon_sizes, preferred_keys=keys)
            if not is_valid_non_tail_key(key):
                return SaleScreen("UNKNOWN",reason="出售品項無法可靠排除美味尾巴")
        qty = self._quantity(lines,w)
        held = self._labeled_number(lines,{"持有數量","持有個數","持有數","目前持有數量"},w)
        if re.search(r"(已(?:經)?(?:成功)?(?:出售|賣出|售出)|(?:出售|賣出)成功)",content):
            names = "|".join(re.escape(alias) for alias,k in self.names.items() if k==key)
            receipt_qty = re.search(r"(?:已(?:經)?(?:成功)?(?:出售|賣出|售出)|(?:出售|賣出)成功)"
                                    rf"(?:了)?(?:{names})?([1-9]\d{{0,3}})[個份]",content)
            if not receipt_qty: return SaleScreen("UNKNOWN",reason="出售回執未顯示實際數量")
            qty = int(receipt_qty[1])
            ok = self._button(frame,_unique(lines,{"OK","0K","確定","關閉"}))
            return SaleScreen("RECEIPT",{"ok":ok} if ok else {},selected_item=key,quantity=qty)
        # An actual submission can take place directly on the quantity screen:
        # reserve the transaction before handing its button to the controller.
        if qty is not None:
            projected_hold = self._holding_change(lines,w)
            if projected_hold is not None and projected_hold!=qty:
                return SaleScreen("UNKNOWN",reason="持有數量的預覽變化與出售數量不符")
            remaining = held-projected_hold if held is not None and projected_hold is not None else None
            minus = self._labeled_button(frame,lines,MINUS_LABELS,compact=True)
            if minus: nav["minus"]=minus
            minus10 = self._labeled_button(frame,lines,MINUS10_LABELS,compact=True)
            if minus10: nav["minus10"]=minus10
            plus = self._labeled_button(frame,lines,PLUS_LABELS,compact=True)
            if plus: nav["plus"]=plus
            plus10 = self._labeled_button(frame,lines,PLUS10_LABELS,compact=True)
            if plus10: nav["plus10"]=plus10
            cancel = self._labeled_button(frame,lines,{"取消"}) or self._labeled_button(frame,footer,{"取消"})
            if cancel: nav["cancel"]=cancel
            review = self._labeled_button(frame,lines,{"下一步","前往確認畫面","查看出售明細"})
            if review and qty==SALE_QTY:
                nav["review"]=review
                return SaleScreen("QUANTITY",nav,selected_item=key,quantity=qty,quantity_max=held,remaining=remaining)
            commit_words = {"賣出","出售","賣掉","販賣","售出","確定","決定","確認","是"}
            commit = self._labeled_button(frame,lines,commit_words)
            if commit is None and cancel:
                # v17z (2026-12-03 MuMu): the sheet also has a small 「出售」 section
                # title; the real button sits on the same row as 「取消」.
                row = [l for l in [*lines, *footer] if l.text in commit_words
                       and abs(_point(l)[1] - cancel[1]) < max(l.h, frame.shape[1]*.03)
                       and _point(l)[0] > cancel[0] + frame.shape[1]*.15]
                if len(row) == 1:
                    commit = self._button(frame, row[0])
            if (commit and qty==SALE_QTY and
                    (re.search(r"(出售|賣出|販賣|賣掉|售出)(數量|個數|11個)|是否.*(出售|賣出|賣掉|售出)",content)
                     or "夢之碎片" in content)):
                nav["commit"] = commit
                return SaleScreen("CONFIRM",nav,selected_item=key,quantity=qty,quantity_max=held,remaining=remaining)
            return SaleScreen("QUANTITY",nav,selected_item=key,quantity=qty,quantity_max=held,remaining=remaining)
        # An unqualified 賣出 button could itself submit. Only an explicit
        # quantity-selection link is handed out as a non-committing action.
        choose = self._button(frame,_unique(lines,{"選擇出售數量","選擇賣出數量","選擇販賣數量"}))
        if choose: nav["sell"]=choose
        return SaleScreen("ITEM",nav,selected_item=key,reason="等待可確認的出售數量介面")

    @staticmethod
    def _labeled_number(lines, labels, width, *, projected=False):
        values = []
        for line in lines:
            for label in labels:
                if not line.text.startswith(label): continue
                suffix = line.text[len(label):]
                if suffix:
                    numbers = re.fullmatch(r"(\d+)(?:[▶►→➜>](\d+))?(?:個)?",suffix)
                    if numbers:
                        values.append(int(numbers[2] if projected and numbers[2] else numbers[1]))
                    continue
                right = sorted((q for q in lines if q.x>=line.x+line.w and
                                abs(_point(q)[1]-_point(line)[1])<max(line.h*.70,width*.012)
                                and re.fullmatch(r"\d{1,5}",q.text)),key=lambda q:q.x)
                if len(right)==1: values.append(int(right[0].text))
                if len(right)==2 and (not projected or right[0].text=="0"):
                    values.append(int(right[-1 if projected else 0].text))
        return values[0] if len(values)==1 else None

    def _quantity(self, lines, width):
        qty = self._labeled_number(lines,{"出售數量","賣出數量","販賣數量","售出數量","賣出個數","出售個數","售出個數"},width,projected=True)
        if qty is not None: return qty
        content = "".join(l.text for l in lines)
        match = re.search(r"(?:是否|確定|要)(?:要)?(?:出售|賣出|賣掉|售出)([1-9]\d{0,3})個",content)
        return int(match[1]) if match else None

    @staticmethod
    def _holding_change(lines, width):
        for line in lines:
            hit = re.fullmatch(r"(?:目前)?持有(?:數量|個數|數)(\d+)[▶►→➜>](\d+)",line.text)
            if hit: return int(hit[1])-int(hit[2])
            if line.text not in {"持有數量","持有個數","持有數","目前持有數量"}: continue
            amounts = sorted((q for q in lines if re.fullmatch(r"\d{1,5}",q.text) and q.x>=line.x+line.w
                              and abs(_point(q)[1]-_point(line)[1])<max(line.h*.7,width*.012)),key=lambda q:q.x)
            if len(amounts)==2: return int(amounts[0].text)-int(amounts[1].text)
        return None
