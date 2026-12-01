"""Read the currently visible ingredient transaction. Never perform device I/O."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np

from sleep_events import ROOT, EventReader, OcrUnavailable, _Screen, _clean, _read_text


Point = tuple[int, int]
SALE_QTY = 11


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
            if maximum >= used >= 0 and maximum:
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


class SaleReader:
    def __init__(self, ocr=None):
        self.events = EventReader()
        self.ocr = ocr or (lambda frame: _read_text(frame, separate_columns=True))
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
        h,w = frame.shape[:2]
        l,t,r,b = (max(0,int(bounds[0])),max(0,int(bounds[1])),min(w,int(bounds[2])),min(h,int(bounds[3])))
        if r<=l or b<=t: return None
        patch = cv2.resize(frame[t:b,l:r],None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA)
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
            if score < min(best,.045):
                y,x = np.unravel_index(np.argmax(cv2.distanceTransform(np.pad(mask,1),cv2.DIST_L2,5)[1:-1,1:-1]), mask.shape)
                point = round(l+(loc[0]+x)/.4), round(t+(loc[1]+y)/.4)
                best = score
        return point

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

    def _inventory(self, frame, lines, capacity, nav):
        h,w = frame.shape[:2]
        named = [(line,self.names[line.text]) for line in lines if line.text in self.names]
        counts = []
        for line in lines:
            match = re.fullmatch(r"[X×✕](\d{1,5})",line.text)
            if match and int(match[1])>0: counts.append((line,int(match[1])))
        items = []
        for line,key in named:
            x,y = _point(line)
            nearby = [(q,n) for q,n in counts if -.06*w < _point(q)[0]-x < .145*w and
                      .018*w < y-_point(q)[1] < .16*w]
            if len(nearby)!=1: continue
            icon = self._icon(frame,key,(x-w*.13,y-w*.30,x+w*.13,line.y-w*.025),
                              np.linspace(.060,.178,21))
            if icon: items.append(InventoryItem(key,nearby[0][1],icon))
        if not items:
            return SaleScreen("INVENTORY",nav,capacity=capacity,reason="尚無名稱、圖示及數量均可核對的食材列")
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
        return SaleScreen("INVENTORY",nav,items,capacity,scroll=scroll,at_top=top or whole,at_bottom=whole)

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
        keys = {self.names[l.text] for l in lines if l.text in self.names
                and 930<l.y*scale-offset<1150}
        if len(keys)!=1 or "slowpoketail" in keys:
            return SaleScreen("UNKNOWN",reason="無法確認可售食材名稱")
        key = keys.pop()
        if not self._icon(image,key,(370,590+offset,850,983+offset),np.linspace(.065,.185,25)):
            return SaleScreen("UNKNOWN",reason="出售品名與食材圖示不符")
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
        if calibrated: return calibrated
        if screen.find("main_header",(8,.03,240,.28)) and screen.find("research_entry",(120,.40,366,.93)):
            bag = self._button(frame,_unique(lines,{"包包","背包"}))
            close = screen.find("menu_close",(78,.85,287,1))
            return SaleScreen("MENU",{k:v for k,v in (("bag",bag),("close",close)) if v})
        nav = {}
        back = screen.find("back",(0,.83,174,1))
        if back: nav["back"] = back
        # A modal owns the foreground. Ignore inventory rows behind it.
        dialog = screen.dialog()
        if dialog:
            l,t,r,b = dialog
            lines = [line for line in lines if l<_point(line)[0]<r and t-h*.065<_point(line)[1]<b]
            nav = {}
        trans = self._transaction(frame,lines,nav,dialog)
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

    def _transaction(self, frame, lines, nav, dialog):
        h,w = frame.shape[:2]
        content = "".join(line.text for line in lines)
        selling = re.search(r"賣出|賣掉|出售|販賣|售出", content)
        if not selling: return None
        if re.search(r"丟棄|購買|消耗鑽石|擴充容量|增加容量|擴充包包",content):
            return SaleScreen("UNKNOWN",reason="交易畫面出現非出售操作")
        keys = {k for alias,k in self.names.items() if alias in content}
        if len(keys)!=1: return SaleScreen("UNKNOWN",reason="出售品名不唯一或無法讀取")
        key = keys.pop()
        if key=="slowpoketail": return SaleScreen("UNKNOWN",reason="美味尾巴不得出售")
        if dialog:
            l,t,r,b = dialog
            bounds = (l,t-h*.045,r,b)
        else:
            bounds = (0, h*.04, w, h*.77)
        icon = self._icon(frame,key,bounds,np.linspace(.047,.235,26))
        if not icon: return SaleScreen("UNKNOWN",reason="出售品項文字與圖示未交叉確認")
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
            minus = self._labeled_button(frame,lines,{"−","-","－","-1","−1"},compact=True)
            if minus: nav["minus"]=minus
            minus10 = self._labeled_button(frame,lines,{"−10","-10","－10"},compact=True)
            if minus10: nav["minus10"]=minus10
            plus = self._labeled_button(frame,lines,{"+","+1"},compact=True)
            if plus: nav["plus"]=plus
            plus10 = self._labeled_button(frame,lines,{"+10","十10"},compact=True)
            if plus10: nav["plus10"]=plus10
            review = self._labeled_button(frame,lines,{"下一步","前往確認畫面","查看出售明細"})
            if review and qty==SALE_QTY:
                nav["review"]=review
                return SaleScreen("QUANTITY",nav,selected_item=key,quantity=qty,quantity_max=held,remaining=remaining)
            commit = self._labeled_button(frame,lines,{"賣出","出售","賣掉","販賣","售出","確定","決定","確認","是"})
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
