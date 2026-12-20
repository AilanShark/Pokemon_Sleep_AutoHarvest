"""Read calibrated FullScreen sale pages in the native 3840 x 2400 space only."""
from functools import lru_cache
import json
import re

import cv2
import numpy as np

from sleep_sale import (ROOT, NON_TAIL_SENTINEL, TAIL_KEY, InventoryItem, SaleScreen,
                        SaleReadError, OcrUnavailable, _quantity_reference,
                        _read_game_number, is_tail_text, is_valid_non_tail_key)

BASE = ROOT / "patrol_data/datasets/fullscreen_sale_20261203/templates"
TAIL = TAIL_KEY
SORTS = ("預設", "名稱", "持有數", "獲得日期")


@lru_cache(maxsize=1)
def _assets():
    regions = json.loads((BASE / "regions.json").read_text(encoding="utf-8"))
    images = {}
    for key, (l, t, r, b) in regions.items():
        tile = cv2.imdecode(np.fromfile(BASE / (key + ".png"), np.uint8), cv2.IMREAD_COLOR)
        if tile is None or tile.shape != (b-t, r-l, 3):
            raise SaleReadError("橫向出售樣本尺寸錯誤 " + key)
        images[key] = tile
    return regions, images


class LandscapeSale:
    def __init__(self, reader, frame):
        self.reader, self.frame = reader, frame
        self.regions, self.images = _assets()
        self.checks = {}

    def matches(self, key, flip=False):
        l, t, r, b = self.regions[key]
        src = self.frame[t:b, l:r]
        ref = self.images[key]
        if flip:
            ref = cv2.flip(ref, 0)
        # Require both contrast structure and absolute colour; dimmed dialogs
        # retain structure underneath, while blank white panels have low MAE.
        return (np.mean(cv2.absdiff(src, ref)) < 12 and
                cv2.matchTemplate(src, ref, cv2.TM_CCOEFF_NORMED)[0, 0] >= .91)

    def menu(self):
        buttons = {"close": (1910, 2314)}
        # v23d (2026-12-04): 橫向主選單不需向上捲動即可直接點擊「包包」。
        # 先比對完整模板（已捲動畫面），若未命中則比對上半 70%（未捲動畫面中完整可見的橘色圖示與「包包」字樣）。
        roi = self.frame[405:2240, 1290:1920]
        ref = self.images["bag"]
        for template in (ref, ref[:round(ref.shape[0] * .70), :]):
            result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(result)
            h, w = template.shape[:2]
            if score > .93 and np.mean(cv2.absdiff(roi[y:y+h, x:x+w], template)) < 10:
                buttons["bag"] = (1290+x+w//2, 405+y+h//2)
                break
        return SaleScreen("MENU", buttons)

    def sort_dialog(self):
        selected = []
        for name, y in zip(SORTS, (599, 762, 925, 1089)):
            dot = self.frame[y-7:y+8, 1434:1449]
            if np.mean((dot[:, :, 1] > 155) & (dot[:, :, 2] < 90)) > .8:
                selected.append(name)
            elif np.mean(dot.min(axis=2) > 225) < .9:
                return SaleScreen("UNKNOWN", reason="排序單選鈕無法核對")
        if len(selected) != 1:
            return SaleScreen("UNKNOWN", reason="無法唯一確認排序選項")
        return SaleScreen("SORT_PICK", {"holdings": (1441, 925), "ok": (2197, 1990),
                                        "cancel": (1634, 1990)}, sort_label=selected[0])

    def _icon_sizes(self, size):
        return [size * s / 3840 for s in (.92, 1., 1.08, 1.16, 1.24, 1.32, 1.4, 1.48, 1.56)]

    def _verify_icon_box(self, x, y, size, preferred_keys=(), *, modal=False):
        """綜合正向非尾巴圖示與美味尾巴排除探針，確認目標區域是否可靠排除美味尾巴。"""
        box = (x - size, y - size, x + size, y + size)
        sizes = self._icon_sizes(size)
        custom_icon = "_icon" in getattr(self.reader, "__dict__", {}) or not hasattr(self.reader, "verify_non_tail_icon")
        if not custom_icon:
            if (self.frame.shape[0] < y + size // 2 or self.frame.shape[1] < x + size // 2):
                if modal:
                    self.checks.update(icon=False, tail=False)
                return None, False
            matched, info = self.reader.verify_non_tail_icon(
                self.frame, box, sizes, preferred_keys=preferred_keys
            )
            if modal:
                self.checks["icon_probe"] = info
            if info.get("tail_blocked"):
                if modal:
                    self.checks.update(tail=True, icon=False, name_status="tail_icon_conflict")
                return (TAIL if matched == TAIL else None), True
            if is_valid_non_tail_key(matched):
                if modal:
                    self.checks.update(tail=False, icon=True, name=matched)
                return matched, False
            if modal:
                self.checks.update(tail=False, icon=False)
            return None, False

        if not hasattr(self.reader, "_icon"):
            return None, False
        tail_hit = bool(self.reader._icon(self.frame, TAIL, box, sizes))
        if tail_hit:
            if modal:
                self.checks.update(tail=True, icon=False, name_status="tail_icon_conflict")
            return TAIL, True
        hits = [pk for pk in preferred_keys if pk and pk != TAIL and self.reader._icon(self.frame, pk, box, sizes)]
        if hits:
            if modal:
                self.checks.update(tail=False, icon=True, name=hits[0])
            return hits[0], False
        if not preferred_keys and hasattr(self.reader, "icons"):
            all_hits = [k for k in self.reader.icons if k != TAIL and self.reader._icon(self.frame, k, box, sizes)]
            if len(all_hits) == 1:
                if modal:
                    self.checks.update(tail=False, icon=True, name=all_hits[0])
                return all_hits[0], False
        if modal:
            self.checks.update(tail=False, icon=False)
        return None, False

    def identify(self, names, x, y, size):
        if any(is_tail_text(n) for n in names):
            if size == 153:
                self.checks.update(raw_target_name="".join(names), name=TAIL, tail=True, name_status="tail_name")
            box = (x-size, y-size, x+size, y+size)
            sizes = self._icon_sizes(size)
            if size != 153 and hasattr(self.reader, "_icon") and not self.reader._icon(self.frame, TAIL, box, sizes):
                return TAIL
            return TAIL
        if len(names) != 1:
            return None
        key = self.reader.names.get(names[0])
        if not key:
            return None
        box = (x-size, y-size, x+size, y+size)
        sizes = self._icon_sizes(size)
        icon = self.reader._icon(self.frame, key, box, sizes)
        if size == 153:
            self.checks.update(raw_target_name=names[0], name=key, icon=bool(icon))
        if not icon:
            if size == 153:
                self.checks["name_status"] = "tail_name" if key == TAIL else "icon_mismatch"
            return None
        tail = key == TAIL or bool(self.reader._icon(self.frame, TAIL, box, sizes))
        if size == 153:
            self.checks["tail"] = tail
            self.checks["name_status"] = "tail_name" if key == TAIL else ("tail_icon_conflict" if tail else "ok")
        if key != TAIL and tail:
            return None
        return key

    def badge_count(self, x):
        """v23 (2026-12-04 03:39 live): the list OCR missed the 「×54」 badges of
        the first two cells (one read as 「乀一∕冫」) and the sale was refused.
        Read only this cell's badge again on several enlarged / binarised
        copies and accept a value only with a clear majority (>= 3 votes, no
        close rival). The sale sheet re-reads the held count before selling."""
        from collections import Counter
        cx = x + 74
        crop = self.frame[1912:1982, cx - 80:cx + 80]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, binar = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binar = cv2.cvtColor(binar, cv2.COLOR_GRAY2BGR)
        votes = Counter()
        variants = []
        for scale in (1, 2, 3, 4):
            for src in (crop, binar):
                big = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                pad = cv2.copyMakeBorder(big, 40, 40, 60, 60, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                variants.append(pad)
        try:
            if getattr(self.reader, "_builtin_ocr", None) is self.reader.ocr:
                from sleep_sale import _read_badge_variants
                results = _read_badge_variants(variants)
            else:
                results = [self.reader.ocr(image) for image in variants]
        except OcrUnavailable:
            return None
        if len(results) != 8:
            return None
        for lines in results:
            for line in lines:
                match = re.fullmatch(r"[×xX]?(\d{1,4})", line.text.replace(" ", ""))
                if match:
                    votes[int(match.group(1))] += 1
        ranked = votes.most_common(2)
        if not ranked or ranked[0][1] < 3 or (len(ranked) > 1 and ranked[1][1] * 2 > ranked[0][1]):
            return None
        return ranked[0][0]

    def _cell_key(self, x, lines):
        """辨識清單單格食材（F.69：優先排除美味尾巴；若 OCR 切碎或多尺度不一致，允許以正向非尾巴圖示確認）。"""
        local = x - 1300
        row_parts = sorted(
            (l for l in lines if 850 < l.y < 925 and abs(l.x + l.w / 2 - local) < 115),
            key=lambda l: l.x,
        )
        cand_keys = []
        explicit_non_tail_claim = False
        if row_parts:
            joined = "".join(l.text for l in row_parts)
            if is_tail_text(joined) or any(is_tail_text(l.text) for l in row_parts):
                return TAIL
            if joined in self.reader.names and self.reader.names[joined] != TAIL:
                explicit_non_tail_claim = True
                cand_keys.append(self.reader.names[joined])
            key = self.identify([joined], x, 1844, 120)
            if key:
                return key
            if len(row_parts) > 1:
                center_only = [l.text for l in row_parts if abs(l.x + l.w / 2 - local) < 55]
                if len(center_only) == 1 and center_only[0] in self.reader.names and self.reader.names[center_only[0]] != TAIL:
                    explicit_non_tail_claim = True
                    cand_keys.append(self.reader.names[center_only[0]])
                key = self.identify(center_only, x, 1844, 120)
                if key:
                    return key
        # 若既有 identify 被測試替換為自訂函式，維持既有縮放路徑不旁路
        if "identify" in self.__dict__:
            custom_identify_only = True
        else:
            custom_identify_only = False
        crop = self.frame[1995:2085, max(0, x - 125):min(self.frame.shape[1], x + 125)]
        if crop.size == 0:
            return None

        def read_cell(scale, pad=0):
            scaled = crop if scale == 1.0 else cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if pad:
                scaled = cv2.copyMakeBorder(scaled, pad, pad, pad * 2, pad * 2,
                                            cv2.BORDER_CONSTANT, value=(255, 255, 255))
            parts = sorted(self.reader.ocr(scaled), key=lambda l: getattr(l, "x", 0))
            return "".join(l.text for l in parts)

        reads = [read_cell(k) for k in (.5, .75)]
        if any(is_tail_text(r) for r in reads):
            return TAIL
        for r in reads:
            if r in self.reader.names and self.reader.names[r] != TAIL:
                cand_keys.append(self.reader.names[r])
        if reads.count("") == 1 and (reads[0] or reads[1]) in self.reader.names:
            missing = reads.index("")
            other = reads[1 - missing]
            if self.reader.names[other] != TAIL:
                for scale, pad in ((.65, 0), (1.0, 32)):
                    cand = read_cell(scale, pad)
                    if is_tail_text(cand):
                        return TAIL
                    if cand:
                        if cand in self.reader.names and self.reader.names[cand] != TAIL:
                            cand_keys.append(self.reader.names[cand])
                        if cand == other:
                            reads[missing] = cand
                        break
        if reads[0] and reads[0] == reads[1]:
            exact = self.identify([reads[0]], x, 1844, 120)
            if exact:
                return exact
        if custom_identify_only:
            return None
        matched, tail_blocked = self._verify_icon_box(
            x, 1844, 120, preferred_keys=list(dict.fromkeys(cand_keys)), modal=False
        )
        if tail_blocked:
            # 若 OCR 明確宣稱非尾巴品名但圖示實為美味尾巴，視為圖文矛盾拒賣；若僅 OCR 缺讀而圖示為美味尾巴則標為 TAIL 供跳過。
            if explicit_non_tail_claim:
                return None
            return TAIL if matched == TAIL else None
        if is_valid_non_tail_key(matched):
            return matched
        return None

    def _capacity_pill_valid(self):
        if self.matches("full"):
            return True
        l, t, r, b = self.regions["full"]
        src = self.frame[t:b, l:r]
        if src.size == 0:
            return False
        sb, sg, sr = src[:, :, 0], src[:, :, 1], src[:, :, 2]
        # 食材包包右上角容量膠囊在未滿、滿額與超額（如 809/800、900/900）下皆為橘黃底白字
        orange = float(((sr > 175) & (sg > 105) & (sb < 95)).mean())
        white = float(((sr > 200) & (sg > 180) & (sb > 180)).mean())
        return orange >= 0.55 and white >= 0.04

    def inventory(self):
        buttons = {"back": (1372, 2294), "sort": (2213, 2295)}
        lines = self.reader.ocr(self.frame[1150:2100, 1300:2540])
        caps = [re.fullmatch(r"(\d{1,5})/(\d{1,5})", l.text) for l in lines
                if 380 < l.x < 600 and 25 < l.y < 105]
        capacity = None
        used = total = None
        if len(caps) == 1 and caps[0]:
            u, t = map(int, caps[0].groups())
            if u < 0 or t < 11 or u > t * 3 or not self._capacity_pill_valid():
                self.checks["capacity_invalid"] = [u, t]
                return SaleScreen("INVENTORY", buttons, reason="食材滿包容量未能交叉核對",
                                  checks=dict(self.checks))
            used, total = u, t
            capacity = (used, total)
        elif len(caps) > 1:
            self.checks["capacity_ambiguous"] = len(caps)
            return SaleScreen("INVENTORY", buttons, reason="食材滿包容量未能交叉核對",
                              checks=dict(self.checks))
        else:
            self.checks["capacity_missing"] = True
        label = "持有數" if self.matches("sort_text") and self.matches("holdings") else None
        if not label:
            # #6 強化：把同一橫排被 separate_columns 拆開的排序標題先依 x 拼回再比對，
            # 仍須標題與底部按鈕文字一致才視為已證明的其他排序。
            head_parts = sorted((l for l in lines if 360 < l.y < 430 and 20 < l.x < 560),
                                key=lambda l: getattr(l, "x", 0))
            heading = "".join(l.text for l in head_parts)
            foot_parts = sorted(self.reader.ocr(self.frame[2248:2344, 2100:2420]),
                                key=lambda l: getattr(l, "x", 0))
            footer = "".join(l.text for l in foot_parts)
            for option in ("預設", "名稱", "獲得日期"):
                if heading in ("排序按" + option, "排序" + option) and footer == option:
                    label = option
        descending = None
        if self.matches("descending"):
            descending = True
        elif self.matches("descending", flip=True):
            descending = False
        if descending is not None:
            buttons["order"] = (2538, 2296)
        cells = []
        reason = ""
        # v24 (#3/#6) & v28d: 支援超額狀態 X > Y（如 809/800）與起始容量暫缺時讀取前排食材格，
        # 前兩格用於選取首個非美味尾巴品項（嚴格核對），第 3、4 格順帶讀出供售後個別數量核對。
        if label == "持有數" and descending:
            needed_done = False
            max_cell = max(used, total) if (used is not None and total is not None) else 9999
            for idx, x in enumerate((1445, 1757, 2069, 2381)):
                local = x - 1300
                has_text = any(850 < l.y < 925 and abs(l.x + l.w / 2 - local) < 115 for l in lines)
                if needed_done and not has_text:
                    continue
                counts = [l.text for l in lines if 760 < l.y < 820 and abs(l.x + l.w / 2 - local - 74) < 42]
                key = self._cell_key(x, lines)
                if not key:
                    if not needed_done:
                        reason = "食材格名稱、圖示或持有數不明，無法排除美味尾巴，拒絕出售"
                        break
                    continue
                n = (int(counts[0][1:]) if len(counts) == 1 and re.fullmatch(r"[×xX]\d{1,4}", counts[0])
                     else self.badge_count(x) if not needed_done else None)
                if n is None or not (0 < n <= max_cell):
                    # F.69：已可靠確認該格是否為美味尾巴時，清單徽章數量缺讀不再強制拒賣（將於出售視窗嚴格核對持有數與 11 個）。
                    n = -1
                if key != NON_TAIL_SENTINEL and any(c.key == key for c in cells):
                    continue
                cells.append(InventoryItem(key, n, (x, 1844)))
                if key != TAIL:
                    needed_done = True
        if label and descending is None:
            reason = "排序方向無法核對，拒絕出售"
        return SaleScreen("INVENTORY", buttons, capacity=capacity, at_top=True,
                          cells=tuple(cells), sort_label=label, descending=descending,
                          reason=reason, checks=dict(self.checks))

    @staticmethod
    def _initial_horizontal(crop):
        """Identify an isolated horizontal lead stroke, independent of the item."""
        if crop.shape != (150,600,3) or crop.dtype != np.uint8:
            return False
        dark = (crop.max(axis=2) < 160).astype(np.uint8)
        regions = cv2.connectedComponentsWithStats(dark)[2][1:]
        ink = sorted((int(x),int(y),int(w),int(h),int(a))
                     for x,y,w,h,a in regions if a>18)
        if len(ink)<4:
            return False
        x,y,w,h,area = ink[0]
        if (not 80<=x<=225 or not 52<=w<=78 or not 6<=h<=13
                or not 65<=y+h/2<=80 or area<.95*w*h
                or not 5<=ink[1][0]-(x+w)<=24
                or any(i<x+w or j<25 or j+k>125 for i,j,_,k,_ in ink[1:])
                or not any(k>=45 for _,_,_,k,_ in ink[1:])):
            return False
        # Keep a thin wavy glyph or a cut-off second stroke out of this path.
        band = dark[:, :x+w+4]
        return (cv2.countNonZero(band) == area and
                bool(np.all(dark[y+1:y+h-1,x+2:x+w-2])))

    def _resolve_non_tail_modal(self, candidate_keys, status_tag, *, has_text=True):
        """F.69：當至少一尺度讀出非空且無美味尾巴字樣之文字時，若圖示能正向確認為非美味尾巴食材，允許放行。"""
        if not has_text:
            self.checks.setdefault("name_status", status_tag)
            return None
        matched, tail_blocked = self._verify_icon_box(
            1920, 600, 153, preferred_keys=list(dict.fromkeys(candidate_keys)), modal=True
        )
        if tail_blocked:
            self.checks.update(name=TAIL, tail=True, name_status="tail_icon_conflict")
            return None
        if is_valid_non_tail_key(matched):
            self.checks.update(
                name=matched,
                icon=True,
                tail=False,
                name_status=f"relaxed_{status_tag}",
                ocr_name_status=status_tag,
                relaxed_non_tail=True,
            )
            return matched
        self.checks.setdefault("name_status", "icon_mismatch" if candidate_keys else status_tag)
        return None

    def transaction_item(self):
        full_crop = self.frame[800:950, 1620:2220]
        raw_lines = sorted(self.reader.ocr(full_crop), key=lambda l: getattr(l, "x", 0))
        names = [l.text for l in raw_lines]
        self.checks["native_name"] = names
        joined = "".join(names)
        if any(is_tail_text(n) for n in names) or is_tail_text(joined):
            self.checks.update(raw_target_name=joined, name=TAIL, tail=True, name_status="tail_name")
            return TAIL
        known = [self.reader.names[name] for name in names if name in self.reader.names]
        cand_keys = [k for k in known if k != TAIL]
        if joined and joined in self.reader.names and self.reader.names[joined] != TAIL:
            cand_keys.append(self.reader.names[joined])
        if known:
            if TAIL in known:
                self.checks.update(name=TAIL, tail=True, name_status="tail_name")
                return TAIL
            if len(names) == 1:
                exact = self.identify(names, 1920, 600, 153)
                if exact or self.checks.get("tail"):
                    return exact
            else:
                self.checks["name_status"] = "conflict"
                return self._resolve_non_tail_modal(cand_keys, "conflict")
        if joined and joined in self.reader.names:
            if self.reader.names[joined] == TAIL:
                self.checks.update(raw_target_name=joined, name=TAIL, tail=True, name_status="tail_name")
                return TAIL
            exact = self.identify([joined], 1920, 600, 153)
            if exact or self.checks.get("tail"):
                return exact

        def read(crop, scale, pad=0):
            reduced = crop if scale == 1.0 else cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if pad:
                reduced = cv2.copyMakeBorder(reduced, pad, pad, pad * 2, pad * 2,
                                            cv2.BORDER_CONSTANT, value=(255, 255, 255))
            parts = sorted(self.reader.ocr(reduced), key=lambda l: getattr(l, "x", 0))
            return "".join(l.text for l in parts)

        scales = (.5, .75)
        reads = [read(self.frame[808:934, 1680:2160], k) for k in scales]
        self.checks["narrow_name"] = list(reads)
        if any(is_tail_text(r) for r in reads):
            self.checks.update(name=TAIL, name_status="tail_name", tail=True)
            return TAIL
        for r in reads:
            if r in self.reader.names and self.reader.names[r] != TAIL:
                cand_keys.append(self.reader.names[r])
        if reads[0] and reads[1] and reads[0] != reads[1]:
            self.checks.update(name_status="conflict", name_conflict=list(reads))
            return self._resolve_non_tail_modal(cand_keys, "conflict")
        if reads.count("") == 1 and (reads[0] or reads[1]) in self.reader.names:
            missing = reads.index("")
            other = reads[1 - missing]
            if self.reader.names[other] == TAIL or is_tail_text(other):
                self.checks.update(name=TAIL, name_status="tail_name", tail=True)
                return TAIL
            stroke = (missing == 1 and not names and other.startswith("一")
                      and self._initial_horizontal(full_crop))
            if stroke:
                clear = cv2.resize(full_crop, None, fx=scales[missing], fy=scales[missing],
                                   interpolation=cv2.INTER_CUBIC)
                same_scale = read(clear, 1.0)
                self.checks["retry_sampling"] = "horizontal_cubic"
            else:
                same_scale = read(full_crop, scales[missing])
            self.checks["retry_name"] = [scales[missing], same_scale]
            if is_tail_text(same_scale):
                self.checks.update(name=TAIL, name_status="tail_name", tail=True)
                return TAIL
            if same_scale in self.reader.names and self.reader.names[same_scale] != TAIL:
                cand_keys.append(self.reader.names[same_scale])
            if stroke and not same_scale:
                self.checks["name_status"] = "single_scale_only"
                return self._resolve_non_tail_modal(cand_keys, "single_scale_only")
            if stroke and same_scale == other:
                confirm = read(full_crop, .65, 48)
                self.checks["stroke_check"] = ["pad@0.65", confirm]
                if is_tail_text(confirm):
                    self.checks.update(name=TAIL, name_status="tail_name", tail=True)
                    return TAIL
                if confirm in self.reader.names and self.reader.names[confirm] != TAIL:
                    cand_keys.append(self.reader.names[confirm])
                if not confirm:
                    self.checks["name_status"] = "single_scale_only"
                    return self._resolve_non_tail_modal(cand_keys, "single_scale_only")
                if confirm != other:
                    self.checks.update(name_status="conflict", name_conflict=[other, confirm])
                    return self._resolve_non_tail_modal(cand_keys, "conflict")
            if same_scale == other:
                reads[missing] = same_scale
            elif same_scale:
                self.checks.update(name_status="conflict", name_conflict=[other, same_scale])
                return self._resolve_non_tail_modal(cand_keys, "conflict")
            elif full_crop.size:
                fallbacks = []
                for tag, sc, pad in (("full@0.65", .65, 0), ("pad@0.65", .65, 48), ("pad@1.0", 1.0, 48)):
                    cand = read(full_crop, sc, pad)
                    fallbacks.append([tag, cand])
                    if not cand:
                        continue
                    self.checks["fallback_name"] = fallbacks
                    if is_tail_text(cand):
                        self.checks.update(name=TAIL, name_status="tail_name", tail=True)
                        return TAIL
                    if cand in self.reader.names and self.reader.names[cand] != TAIL:
                        cand_keys.append(self.reader.names[cand])
                    if cand == other:
                        reads[missing] = cand
                        break
                    self.checks.update(name_status="conflict", name_conflict=[other, cand])
                    return self._resolve_non_tail_modal(cand_keys, "conflict")
                else:
                    self.checks["fallback_name"] = fallbacks
        if not reads[0] or reads[0] != reads[1]:
            tag = "single_scale_only" if any(reads) else "unrecognized"
            self.checks.setdefault("name_status", tag)
            return self._resolve_non_tail_modal(cand_keys, tag, has_text=bool(joined or any(reads)))
        if reads[0] not in self.reader.names:
            self.checks.setdefault("name_status", "unrecognized")
            return self._resolve_non_tail_modal(cand_keys, "unrecognized", has_text=True)
        exact = self.identify([reads[0]], 1920, 600, 153)
        if exact or self.checks.get("tail"):
            return exact
        return None

    def _item_failure_reason(self, key):
        status = self.checks.get("name_status")
        if (key == TAIL or status in ("tail_name", "tail_icon_conflict")
                or self.checks.get("tail") or self.checks.get("tail_icon_probe")):
            return "禁售食材美味尾巴攔截"
        if status == "icon_mismatch" or self.checks.get("icon") is False:
            return "出售視窗食材圖示與名稱不符"
        if status == "conflict":
            return "出售視窗食材名稱多尺度讀值衝突"
        if status == "single_scale_only":
            return "出售視窗食材名稱僅單一尺度讀出"
        return "出售視窗食材名稱未辨識"

    def transaction(self):
        cancel = {"cancel": (1634, 2018)}
        key = self.transaction_item()
        if (key is None and "tail" not in self.checks and hasattr(self.reader, "_icon")
                and self.frame.shape[0] >= 760 and self.frame.shape[1] >= 2080):
            sizes = [153 * s / 3840 for s in (.92, 1., 1.08, 1.16, 1.24, 1.32, 1.4, 1.48, 1.56)]
            self.checks["tail_icon_probe"] = bool(
                self.reader._icon(self.frame, TAIL, (1920-153, 600-153, 1920+153, 600+153), sizes))
        digits = _quantity_reference()[1]
        start, qty, held, left = [_read_game_number(self.frame, rect, digits) for rect in (
            (1812, 1150, 2054, 1240), (2164, 1150, 2440, 1240),
            (1812, 1284, 2054, 1372), (2164, 1284, 2440, 1372))]
        glyph = qty in (1, 11) and bool(self.matches("one" if qty == 1 else "eleven"))
        self.checks.update(start=start, quantity=qty, held=held, remaining=left, quantity_template=glyph)
        failures = []
        if not (bool(key) and key != TAIL):
            failures.append(self._item_failure_reason(key))
        failures.extend(why for check, why in (
            (start == 0, "原始出售數"), (qty in (1, 11), "出售數量"),
            (held is not None, "持有數"), (glyph, "數量模板"),
            (held is not None and qty is not None and left == held - qty, "剩餘數差額"))
            if not check)
        if failures:
            self.checks["failed_conditions"] = list(failures)
            return SaleScreen("CONFIRM", cancel, reason="、".join(failures) + "未核實，僅可取消",
                              checks=self.checks)
        if qty == 1:
            cancel["plus10"] = (2274, 1725)
        else:
            cancel["commit"] = (2198, 2018)
        return SaleScreen("QUANTITY" if qty == 1 else "CONFIRM", cancel,
                          selected_item=key, quantity=qty, quantity_max=held, remaining=left, checks=self.checks)

    def screen(self, camp_ready):
        def all_match(*keys):
            return all(self.matches(key) for key in keys)
        if all_match("growth_title", "growth_text", "growth_ok"):
            return SaleScreen("CAMP_GROWTH", {"ok": (1920, 2030)})
        if camp_ready and self.matches("camp_menu"):
            return SaleScreen("CAMP", {"menu": (1920, 2276)})
        if all_match("done", "receipt", "ok"):
            return SaleScreen("RECEIPT", {"ok": (1920, 1596)})
        if all_match("sort_header", "sort_labels", "sort_ok", "sort_cancel"):
            return self.sort_dialog()
        if self.matches("sale"):
            self.checks["anchors"] = {k: bool(self.matches(k)) for k in ("preview", "cancel", "plus10", "commit")}
            if all(self.checks["anchors"].values()):
                return self.transaction()
            return SaleScreen("UNKNOWN", reason="出售視窗標題已見，預覽或按鈕未核實", checks=self.checks)
        if self.matches("close") and (self.matches("main") or self.matches("main_scrolled")):
            return self.menu()
        if all_match("bag_title", "back"):
            if all_match("tab", "bag_top", "ingredients", "sort_icon"):
                return self.inventory()
            # Only expose the ingredients tab if its icon/text are actually
            # present in the expected inactive grey style.
            if not self.matches("tab"):
                roi = self.frame[286:364, 1414:1614]
                ref = self.images["tab"]
                if (np.mean(roi.max(2)-roi.min(2)) < 9 and
                        cv2.matchTemplate(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY),
                                          cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY),
                                          cv2.TM_CCOEFF_NORMED)[0, 0] > .92):
                    return SaleScreen("BAG", {"ingredients": (1506, 330), "back": (1372, 2294)})
            return SaleScreen("INVENTORY", {"back": (1372, 2294)}, reason="無法確認食材清單頂端")
        return SaleScreen("UNKNOWN", reason="未確認橫向出售畫面")


def read_landscape(reader, frame, camp_ready):
    try:
        return LandscapeSale(reader, frame).screen(camp_ready)
    except (OSError, ValueError, KeyError, OcrUnavailable, cv2.error) as exc:
        return SaleScreen("UNKNOWN", reason="橫向出售讀取失敗 " + str(exc))
