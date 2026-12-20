"""Journaled ingredient sale when the ingredient bag is full (v17z, 2026-12-03).

User rule 2026-12-03 (overrides AGENTS 15.6/15.8/15.11 where they differ):
only when the bag is full and an ingredient cannot be collected (A: a ground
ingredient tap, B: a helper's main skill blocked), open 選單 → 包包 → 食材,
keep the list sorted by holdings (排序：按持有數, largest first), never sell
美味尾巴 (slowpoketail) and sell exactly 11 of the first other cell, then
return to the camp and the normal patrol. A full bag found again later opens a
new event and repeats this (at most SALE_HOURLY_LIMIT sales per rolling hour).
B no longer retries the blocked skill or stops the program.

Safety kept from the earlier flow: the destination phase is saved before every
input; the sale budget is reserved and marked SALE_UNCERTAIN before the final
button; an uncertain submission is never sent again; the result is verified by
the bag usage dropping by 11 (or the game's receipt). On MuMu every page is
read and tapped on the native emulator screen (rows hidden from the virtual
screen hold the 出售 button).

v18 (user rule 2026-12-03 10:40): a sale whose result is still open
(SALE_UNCERTAIN / SUBMITTED, e.g. the program or the game restarted between
「出售」 and the check) never stops the program. It is checked on the live
screen instead: the game's 「完成／出售食材，獲得了夢之碎片」 receipt, else an
AUDIT that opens 選單 → 包包 → 食材 and compares the bag usage and the sold
item's count with the values saved before the sale. Confirmed → normal end;
unchanged (not applied) or still unclear → the event is closed without ever
resending that submission, no new sale for SALE_RETRY_COOLDOWN_SECONDS, and the
patrol continues. A later sale still needs a fresh full-bag prompt and a bag
read as full, so nothing can be sold twice for one shortage."""
from __future__ import annotations

import time
from datetime import datetime, timedelta

from sleep_loop import EngineBlocked, near
from sleep_sale import (NON_TAIL_SENTINEL, SALE_QTY, SORT_HOLDINGS, TAIL_KEY,
                        is_valid_non_tail_key, pick_sorted)
import sleep_social as social
import patrol_guard as guard

# v24 (2026-12-04 使用者定案) & F.69 (2026-12-17 使用者定案):
# 取消每小時／每循環 6 次出售上限與 30 分鐘封鎖；每次觸發僅執行單筆 11 個出售後立即退出包包返回營地（即使仍滿包或超額亦不留在包包連賣）。
SALE_HOURLY_LIMIT = None     # None = 不設每小時上限
SALE_CYCLE_LIMIT = None      # None = 不設每循環上限
IN_BAG_RETRY_LIMIT = 0       # F.69: 停用留在包包內重開第二筆出售，一律退出包包回營後依新觸發啟動
SORT_ATTEMPTS = 3            # taps on the sort pill / sort option / order button
RETURN_STEPS = 6             # back / close taps on the way to the camp
# v18: live verification of a sale whose result is open (never a stop).
UNCERTAIN = ("SALE_UNCERTAIN", "SUBMITTED")
VERIFY_LOOKS = 6             # unmatched screen pairs right after 「出售」 before the bag audit
ITEM_VERIFY_LOOKS = 2        # 出售視窗初開暫時缺讀名稱（無尾巴／異名／數量衝突）時的有界重觀察上限
CAPACITY_WAIT_LOOKS = 2      # 進入食材包包時若起始 X/Y 暫未讀出，有界等待穩定幀數（已確認滿包事件不無限阻塞）
UNTRIGGERED_CAP_LOOKS = 4    # 回彈推定事件進入包包持續讀不到容量時的安全退出上限
POST_SALE_CAP_LOOKS = 4      # 相容常數保留（F.69 單筆售後直接退出包包回營，不於包包內等待續賣）
CAPACITY_RECHECK_SECONDS = 120  # 相容常數保留（F.69 停用營地空閒主動重開包包複查）
SALE_AUDIT_LIMIT = 2         # bag audits per open sale; then closed as UNVERIFIED
SALE_AUDIT_STEPS = 14        # taps + looks inside one audit
SALE_RETRY_COOLDOWN_SECONDS = 600.0   # no new sale after a sale that was not applied / not verified
SALE_CONSECUTIVE_FAILURE_LIMIT = 3    # 同一候選與同一失敗原因連續取消達上限時啟動有界重試退避
SALE_FAILURE_RETRY_SECONDS = 120.0    # 連續取消失敗後的有界短暫退避秒數（絕不轉為永久禁售政策）


class SaleFlow:
    @staticmethod
    def _ground_block_verified(event):
        proof = event.get("collection_block_evidence") or {}
        if proof:
            if proof.get("basis") == "game_prompt":
                return bool(proof.get("evidence"))
            point = proof.get("virtual_point")
            return bool(proof.get("basis") in ("settled_ingredient_and_badge", "settled_ingredient_for_capacity_check")
                        and proof.get("evidence") and proof.get("settled") and proof.get("ingredient")
                        and isinstance(point, (list, tuple)) and len(point) == 2)
        # Older releases also recorded positive rebound/prompt evidence.
        # A passive full badge or failed_drop flag alone has no such witness.
        reason = event.get("trigger_reason") or ""
        return bool(event.get("prompt_evidence") and any(
            text in reason for text in ("彈回", "地面食材收不進去", "A 類地圖食材回收受阻")))

    def __init__(self, engine, reader=None):
        from sleep_sale import SaleReader
        self.engine = engine
        self.reader = reader or SaleReader()
        self.live_commit = None

    def save(self, event_id, **fields):
        with self.engine._update() as (_, cp, account, __):
            if event_id not in (account.get("active_bag_event_id"),account.get("cmd_ingredient_blocked")):
                raise EngineBlocked("食材滿包事件已變更")
            account["bag_events"][event_id].update(fields)
            cp["wait_stage"] = {}

    @staticmethod
    def due_capacity_recheck(account, stamp):
        # F.69 (2026-12-17): 單筆出售後一律返回營地正常巡場，不再於營地空閒時無觸發主動重開食材包包查容量。
        return None

    @classmethod
    def start_capacity_recheck(cls, engine, eid, stamp):
        with engine._update() as (_, cp, account, __):
            if cls.due_capacity_recheck(account, stamp) != eid:
                return None
            row = account["bag_events"][eid]
            account["active_bag_event_id" if row["kind"] == "B" else "cmd_ingredient_blocked"] = eid
            row.update(sale_phase="RETURN", capacity_readback_only=True, post_exit_checked=False,
                       post_sale_nav=[], post_sale_nav_waits=0, post_sale_cap_looks=0, return_path=[],
                       capacity_recheck_attempts=(row.get("capacity_recheck_attempts") or 0) + 1)
            account["capacity_recheck_after"] = (
                datetime.fromisoformat(stamp) + timedelta(seconds=CAPACITY_RECHECK_SECONDS)
            ).isoformat(timespec="milliseconds")
            cp["wait_stage"] = {}
        return "營地空閒，依原成交帳本重新核對目前容量"

    def on_camp_after_reentry(self, event):
        """The caller verified the camp after re-entry. Never send an input here."""
        self.live_commit = None
        eid = event["event_id"]
        status = event.get("sale_submission_status")
        if status=="CONFIRMED":
            self.save(eid,sale_phase="RETURN",return_path=[])
            return "已回營，接續原出售結果"
        if self._uncertain(event):
            # v18: verify on the live bag instead of stopping (was SALE_UNCERTAIN halt).
            return self._begin_audit(event, "已回營")
        if event.get("sale_phase") in ("RETURN","SKILL","MANUAL_REQUIRED","AUDIT","VERIFY") or status!="NOT_SUBMITTED":
            self.save(eid,sale_phase="RETURN",return_path=[])
            return "已回營，結束滿包事件並繼續巡場"
        self.save(eid,sale_phase="OPEN",sale_budget_total=SALE_QTY,sale_rows=[],sale_item=None,
                  expected_quantity=None,reviewed_preview=None,sort_attempts=0,order_attempts=0,return_path=[])
        return "已回營，原交易尚未提交，重新打開包包"

    @staticmethod
    def _modal_items_valid(chosen, sa, sb, *, allow_update_chosen=False):
        """F.69：核對雙幀出售視窗品項皆已可靠排除美味尾巴且彼此一致。"""
        if not is_valid_non_tail_key(chosen):
            return False, None
        for scr in (sa, sb):
            chk = getattr(scr, "checks", None) or {}
            if (chk.get("tail") or chk.get("tail_icon_probe")
                    or chk.get("name") == TAIL_KEY
                    or chk.get("name_status") in ("tail_name", "tail_icon_conflict")):
                return False, None
            if not is_valid_non_tail_key(scr.selected_item):
                return False, None
        ka, kb = sa.selected_item, sb.selected_item
        if ka != kb and NON_TAIL_SENTINEL not in (ka, kb):
            return False, None
        resolved = kb if kb != NON_TAIL_SENTINEL else ka
        if chosen != NON_TAIL_SENTINEL and resolved != NON_TAIL_SENTINEL and resolved != chosen:
            if not allow_update_chosen:
                return False, None
        final_key = resolved if resolved != NON_TAIL_SENTINEL else chosen
        return True, final_key
    @staticmethod
    def _uncertain(event):
        return event.get("sale_submission_status") in UNCERTAIN

    def _begin_audit(self, event, where):
        """Open the bag to check an open sale (no input here). Bounded per event."""
        eid = event["event_id"]
        self.live_commit = None
        attempts = event.get("audit_attempts", 0) + 1
        if attempts > SALE_AUDIT_LIMIT:
            return self._close_open_sale(event, "UNVERIFIED", f"已核對 {SALE_AUDIT_LIMIT} 次仍無法確認")
        self.save(eid, sale_phase="AUDIT", audit_attempts=attempts, audit_steps=0, return_path=[],
                  audit_started_at=guard.now())
        return (f"{where}，上次出售 11 個「{event.get('sale_item')}」的結果待核實：打開食材包包核對"
                f"（第 {attempts}/{SALE_AUDIT_LIMIT} 次，不重送出售）")

    def _close_open_sale(self, event, result, why, evidence=None):
        """NOT_APPLIED (bag and item unchanged) or UNVERIFIED: close the event,
        never resend this submission, pause new sales for a while, keep patrolling."""
        until = datetime.now(guard.TZ) + timedelta(seconds=SALE_RETRY_COOLDOWN_SECONDS)
        self.save(event["event_id"], sale_phase="RETURN", return_path=[], sale_submission_status=result,
                  sale_budget_reserved=False, audit_result=result, audit_reason=why, audit_at=guard.now(),
                  audit_evidence=evidence, sale_retry_after=until.isoformat(timespec="milliseconds"),
                  sale_skip_reason=f"上次出售{'未生效' if result == 'NOT_APPLIED' else '無法核實'}")
        label = "未生效" if result == "NOT_APPLIED" else "仍無法核實"
        return (f"上次出售{label}（{why}），不重送該筆出售；結束此滿包事件並繼續巡場，"
                f"{SALE_RETRY_COOLDOWN_SECONDS/60:.0f} 分鐘內不再出售")

    def _cooldown_active(self):
        now = datetime.now(guard.TZ)
        for row in self.engine._state()[2].get("bag_events", {}).values():
            try:
                if row.get("sale_retry_after") and datetime.fromisoformat(row["sale_retry_after"]) > now:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    @staticmethod
    def _receipt_ok(event, a, b):
        """The game's receipt for this sale: the generic 「出售食材，獲得了夢之碎片」
        dialog, or an item receipt naming this item and 11."""
        if not (a.kind == b.kind == "RECEIPT"):
            return False
        if a.selected_item is None and b.selected_item is None and a.quantity is None and b.quantity is None:
            return True
        return (a.quantity == b.quantity == event.get("sale_quantity")
                and a.selected_item == b.selected_item == event.get("sale_item"))

    def _audit(self, event, a, b, frame, native):
        """Phase AUDIT: walk to the ingredient list (never a sale button) and
        compare it with the values saved before the sale."""
        eid = event["event_id"]
        io = self.engine.io
        steps = event.get("audit_steps", 0)
        if steps >= SALE_AUDIT_STEPS:
            return self._close_open_sale(event, "UNVERIFIED", "核對步驟已達上限")

        def look(reason):
            self.save(eid, audit_steps=steps + 1)
            io.wait(.8)
            return "核對上次出售：" + reason

        def tap(key, reason):
            pa, pb = a.buttons.get(key), b.buttons.get(key)
            if not pa or not pb or not near(pa, pb, 12):
                return look("等待辨識" + reason)
            self.save(eid, audit_steps=steps + 1)
            self._tap(frame, pb, native, eid=eid, action="audit-" + key)
            io.wait(.45)
            return "核對上次出售：" + reason

        if self._receipt_ok(event, a, b):
            return self.confirm(event, frame, None, None, "receipt")
        if a.kind != b.kind or b.kind == "UNKNOWN":
            return look("等待兩張畫面確認營地、包包或出售畫面")
        if b.kind == "CAMP":
            return tap("menu", "打開營地選單")
        if b.kind == "MENU":
            return tap("bag", "打開包包")
        if b.kind == "BAG":
            return tap("ingredients", "打開食材分頁")
        if b.kind in ("QUANTITY", "CONFIRM", "ITEM"):
            return tap("cancel", "關閉仍開著的出售視窗（取消，不出售）")
        if b.kind == "RECEIPT":
            return tap("ok", "關閉其他回執")
        if b.kind != "INVENTORY":
            return look("等待食材包包")
        if not b.capacity or a.capacity != b.capacity:
            return look("等待穩定的食材包包容量")
        used, capacity = b.capacity
        qty = event.get("sale_quantity") or SALE_QTY
        chosen = event.get("sale_item")
        counts_a = {c.key: c.count for c in a.cells if c.count > 0 and c.key != NON_TAIL_SENTINEL}
        counts_b = {c.key: c.count for c in b.cells if c.count > 0 and c.key != NON_TAIL_SENTINEL}
        count = counts_b.get(chosen) if (chosen and chosen != NON_TAIL_SENTINEL) else None
        if chosen and chosen != NON_TAIL_SENTINEL and counts_a.get(chosen) != count:
            return look("等待已出售食材的持有數穩定")
        before_used, before_cap = event.get("before_used"), event.get("before_capacity")
        before_count = event.get("before_count", -1)
        if count is not None and before_count is not None and before_count > 0 and count == before_count - qty:
            return self.confirm(event, frame, used, capacity, "audit-count", observed_count=count)
        if (before_used is not None and capacity == before_cap and used <= before_used - qty
                and (count is None or before_count is None or before_count <= 0 or count <= before_count - qty)):
            return self.confirm(event, frame, used, capacity, "audit-space", observed_count=count)
        proof = io.evidence(frame, "sale-audit")
        if (count is not None and before_count is not None and count == before_count
                and before_used is not None and used >= before_used):
            return self._close_open_sale(event, "NOT_APPLIED",
                                         f"「{chosen}」仍為 {count} 個、包包 {used}/{capacity}", proof)
        return self._close_open_sale(event, "UNVERIFIED",
                                     f"包包 {used}/{capacity}、「{chosen}」{count if count is not None else '未讀到'}", proof)

    # ---- helpers ---------------------------------------------------------------
    def _cycle_sales(self):
        return sum(bool(row.get("sale_intent_at")) and row.get("sale_cycle") == self.engine.cycle_id
                   for row in self.engine._state()[2].get("bag_events", {}).values())

    def _hourly_sales(self):
        account = self.engine._state()[2]
        since = datetime.now(guard.TZ) - timedelta(hours=1)
        count = 0
        for row in account.get("bag_events", {}).values():
            stamp = row.get("sale_intent_at")
            if not stamp:
                continue
            try:
                if datetime.fromisoformat(stamp) >= since:
                    count += 1
            except (TypeError, ValueError):
                count += 1
        return count

    def _frames(self, frame1, frame):
        """The pair of images the reader uses: native emulator captures on a
        mapped (virtual) screen, else the frames themselves. None = not yet."""
        io = self.engine.io
        if not getattr(getattr(io, "adapter", None), "virtual", False):
            return frame1, frame, False
        a, b = (io.native_for(f) if hasattr(io, "native_for") else None for f in (frame1, frame))
        if a is None or b is None:
            return None
        return a, b, True

    def _tap(self, frame, point, native, *, transaction=False, eid=None, action=None):
        io = self.engine.io
        try:
            if native:
                result = io.tap_native(frame, *point, transaction=transaction)
            elif transaction:
                result = io.confirm_sale(frame, *point)
            else:
                result = io.tap(frame, *point)
        except Exception as exc:
            if eid and hasattr(io, "record"):
                outcome = "未送出" if getattr(exc, "input_not_sent", False) else "送達未確認"
                try:
                    io.record(f"出售輸入 {eid} {action} {point} {outcome} {exc}")
                except OSError:
                    pass  # Never hide the original, especially input_not_sent.
            raise
        if eid and hasattr(io, "record"):
            io.record(f"出售輸入 {eid} {action} {point} 已送出，尚待畫面核對 {result}")

    def _failure_backoff_info(self):
        now = datetime.now(guard.TZ)
        info = (self.engine._state()[2].get("last_sale_failure") or {})
        reason = str(info.get("reason") or "")
        # F.69 跨版交接相容：舊版因「多尺度讀值衝突」（非美味尾巴攔截）寫入的退避，於新版不再視為失敗阻擋。
        if "多尺度讀值衝突" in reason and "美味尾巴" not in reason:
            return None
        stamp = info.get("retry_after")
        if not stamp:
            return None
        try:
            until = datetime.fromisoformat(stamp)
        except (TypeError, ValueError):
            return None
        if until > now:
            return info, (until - now).total_seconds()
        return None

    def _record_cancel_context(self, event, reason, *, frame=None, a=None, b=None, recovery="關閉包包並返回營地"):
        io = self.engine.io
        eid = event["event_id"]
        chosen = event.get("sale_item")
        actual = getattr(b, "selected_item", None) if b is not None else None
        cur_ui = f"{getattr(a, 'kind', '-')}/{getattr(b, 'kind', '-')}" if (a or b) else "未進入介面"
        qty = getattr(b, "quantity", None) if b is not None else None
        exp_qty = event.get("expected_quantity")
        held = getattr(b, "quantity_max", None) if b is not None else event.get("before_count")
        rem = getattr(b, "remaining", None) if b is not None else None
        sub_status = event.get("sale_submission_status") or "NOT_SUBMITTED"
        proof = io.evidence(frame, "sale-cancel") if (frame is not None and hasattr(io, "evidence")) else None
        checks = [getattr(a, "checks", None), getattr(b, "checks", None)] if (a or b) else None
        detail = {
            "candidate_item": chosen,
            "actual_item": actual,
            "expected_phase": event.get("sale_phase"),
            "current_screen": cur_ui,
            "quantity": qty,
            "expected_quantity": exp_qty,
            "held": held,
            "remaining": rem,
            "submission_status": sub_status,
            "reason": reason,
            "checks": checks,
            "recovery": recovery,
            "evidence": proof,
            "at": guard.now(),
        }
        if hasattr(io, "record"):
            try:
                io.record(
                    f"出售取消 {eid} 候選={chosen or '未選'} 實讀={actual or '未核實'} "
                    f"預期階段={event.get('sale_phase')} 當前畫面={cur_ui} "
                    f"數量={qty}(目標={exp_qty},持有={held},剩餘={rem}) 提交狀態={sub_status} "
                    f"失敗原因={reason} 恢復方式={recovery} 證據={proof or '無'} 核對明細={checks}"
                )
            except OSError:
                pass
        return detail, proof

    def _skip(self, eid, reason, *, event=None, frame=None, a=None, b=None, backoff_skip=False):
        updates = dict(sale_phase="RETURN", sale_skip_reason=reason)
        if backoff_skip:
            updates["failure_backoff_skip"] = True
        if event is not None:
            detail, proof = self._record_cancel_context(
                event, reason, frame=frame, a=a, b=b,
                recovery="有界退避期間略過重開並返回營地" if backoff_skip else "略過本次出售並關閉包包返回營地",
            )
            updates["sale_cancel_detail"] = detail
            if proof:
                updates["sale_cancel_evidence"] = proof
        self.save(eid, **updates)
        return reason + "，略過出售並返回營地"

    # ---- main step ---------------------------------------------------------------
    def step(self, event, frame1, first, frame, view):
        e = self.engine
        eid, phase = event["event_id"], event["sale_phase"]
        kind = event["kind"]
        submitted_qty = event.get("sale_quantity")
        def wait(reason):
            # Count consecutive waits at this navigation step, not earlier pages.
            stage = "sale-" + phase
            if phase == "RETURN" and getattr(getattr(e.io, "adapter", None), "landscape", False):
                stage += "-" + str(len(event.get("return_path") or []))
            return e._bounded_wait(frame, stage, reason)

        if self._uncertain(event) and phase not in ("VERIFY", "AUDIT"):
            return self._begin_audit(event, "交易尚未核實，原導覽階段已失效")
        if phase == "DISMISS":
            if first.camp and view.camp:
                # v24 (#7 加速): 已在營地時直接切為 OPEN 並於同一步銜接開啟選單，省去一整步等待與雙幀辨識。
                self.save(eid, sale_phase="OPEN")
                event = dict(event, sale_phase="OPEN")
                phase = "OPEN"
            else:
                if not first.camp and not view.camp:
                    trigger = e.own_trigger or ("BODY" if kind=="B" else "DROP")
                    prompts = [e.events.popup(f,trigger) for f in (frame1,frame)]
                    if all(p and p.kind=="BAG_"+kind for p in prompts):
                        e.own_trigger = trigger
                        return e._popup(frame1,frame)
                return wait("等待確認已記錄的滿包提示或營地")
        if kind not in ("A","B"):
            raise EngineBlocked("食材滿包事件類型不明")
        if phase in ("MANUAL_REQUIRED","SKILL"):
            # Records of the earlier B rule (retry the blocked skill, then stop).
            self.save(eid,sale_phase="RETURN",return_path=[])
            return "依 2026-12-03 規則不再重試原技能，返回營地後繼續巡場"
        pre_commit = phase not in ("RETURN","VERIFY","AUDIT")
        status = event.get("sale_submission_status")
        fs = getattr(getattr(e.io, "adapter", None), "landscape", False)
        if (fs and pre_commit and kind == "A" and event.get("failed_drop")
                and status == "NOT_SUBMITTED" and not event.get("sale_budget_reserved")
                and not self._ground_block_verified(event)):
            why = "舊事件缺少同次食材受阻證據，回營重新核對地面目標"
            self.save(eid, sale_phase="RETURN", return_path=[], legacy_block_recheck=True, sale_skip_reason=why)
            return why
        if fs and pre_commit and not event.get("sale_budget_reserved"):
            # v23 (user P0): A needs a failed ground ingredient tap, B the
            # confirmed "bag too full for the main skill" prompt.
            if not (kind == "A" and event.get("failed_drop") or kind == "B" and event.get("skill_blocked")):
                return self._skip(eid, "缺少食材收取受阻或主技能受阻證據", event=event, frame=frame)
            if SALE_CYCLE_LIMIT and self._cycle_sales() >= SALE_CYCLE_LIMIT:
                return self._skip(eid, "本循環已達出售次數上限", event=event, frame=frame)
        if pre_commit and (event.get("sale_budget_reserved") or status!="NOT_SUBMITTED"):
            # v18: an old submission is never sent again; check or close it instead of stopping.
            if self._uncertain(event):
                return self._begin_audit(event, "出售額度已保留")
            self.save(eid, sale_phase="RETURN", return_path=[])
            return "此滿包事件已有出售紀錄，不再出售，返回營地"
        if pre_commit and event.get("notification", {}).get("status") not in ("submitted", "accepted", "delivered"):
            return self._skip(eid, "出售前通知未確認", event=event, frame=frame)
        if phase == "OPEN" and SALE_HOURLY_LIMIT and self._hourly_sales() >= SALE_HOURLY_LIMIT:
            return self._skip(eid, f"一小時內已出售 {SALE_HOURLY_LIMIT} 次（防卡死上限）", event=event, frame=frame)
        if phase == "OPEN" and self._cooldown_active():
            return self._skip(eid, "上次出售未生效或無法核實，冷卻中", event=event, frame=frame)
        if phase == "OPEN":
            backoff = self._failure_backoff_info()
            if backoff is not None:
                info, remain = backoff
                return self._skip(
                    eid,
                    f"前次出售連續 {info.get('consecutive_count')} 次未核實（{info.get('reason')}），"
                    f"有界退避剩餘 {remain:.0f} 秒後重新觀察",
                    event=event, frame=frame, backoff_skip=True,
                )

        pair = self._frames(frame1, frame)
        if pair is None:
            return wait("等待模擬器原生畫面")
        fa, fb, native = pair
        a = self.reader.screen(fa, camp_ready=first.camp)
        b = self.reader.screen(fb, camp_ready=view.camp)
        if fs and a.kind == b.kind == "UNKNOWN":
            # v24 (#4): 販售途中若遇明確的斷線視窗、標題畫面、跨日／回標題視窗或主選單官方通知，
            # 先交由急救流程處理，避免 SaleFlow 在未知畫面原地逾時。
            handler = getattr(e, "_sale_interruption", None)
            if handler is not None:
                _, cur_cp, _ = e._state()
                sale_note = handler(frame1, frame, first.camp and view.camp, cur_cp, fast_only=False)
                if sale_note is not None:
                    return sale_note
        if fs and phase in ("ITEM","QUANTITY","CONFIRM","VERIFY","AUDIT","RETURN","BAG","SORT") and (
                a.kind in ("QUANTITY","CONFIRM","INVENTORY","RECEIPT") or
                b.kind in ("QUANTITY","CONFIRM","INVENTORY","RECEIPT") or a.checks or b.checks):
            record = getattr(e.io,"record",None)
            if record and hasattr(e.io,"evidence"):
                fields = [(x.kind, x.selected_item, x.quantity, x.quantity_max, x.remaining, x.reason,
                           x.checks, x.buttons, x.capacity, x.sort_label, x.descending,
                           [(c.key, c.count) for c in x.cells]) for x in (a,b)]
                proofs = [e.io.evidence(f, "sale-preview") for f in (frame1, frame)]
                record(
                    f"出售預覽 {eid} 預期階段={phase} 候選={event.get('sale_item') or '未選'} "
                    f"實讀={a.selected_item}/{b.selected_item} 當前畫面={a.kind}/{b.kind} "
                    f"提交狀態={event.get('sale_submission_status')} 雙幀={fields} 畫面={proofs}"
                )
        if not fs and phase == "SORT_PICK" and b.kind != "INVENTORY":
            return self.sort_pick(event, frame1, frame)
        if phase == "AUDIT":
            return self._audit(event, a, b, frame, native)
        if phase == "VERIFY":
            reserved = (event.get("sale_budget_reserved") and submitted_qty == SALE_QTY
                        and event.get("sale_submission_status") in UNCERTAIN)
            if reserved and self._receipt_ok(event, a, b):
                return self.confirm(event, frame, None, None, "receipt")
            if not reserved or self.live_commit != eid:
                # v18 (10:28 live): this used to stop the program (SALE_UNCERTAIN)
                # and every restart stopped again. Check the live bag instead.
                if not self._uncertain(event):
                    self.save(eid, sale_phase="RETURN", return_path=[])
                    return "出售紀錄已結束，返回營地"
                return self._begin_audit(event, "出售後程式已重新啟動")
            if a.kind == b.kind == "INVENTORY" and b.capacity and a.capacity == b.capacity:
                used, capacity = b.capacity
                counts = {c.key: c.count for c in b.cells if c.count > 0 and c.key != NON_TAIL_SENTINEL}
                prior_counts = {c.key: c.count for c in a.cells if c.count > 0 and c.key != NON_TAIL_SENTINEL}
                chosen = event.get("sale_item")
                tracked_key = chosen if (chosen and chosen != NON_TAIL_SENTINEL) else None
                item_ok = (tracked_key is None or (
                    counts.get(tracked_key) == prior_counts.get(tracked_key) and
                    (tracked_key not in counts or event.get("before_count", -1) < 0
                     or counts[tracked_key] == event["before_count"] - submitted_qty)))
                if (event.get("sale_submission_status") == "SUBMITTED"
                        and event.get("before_used") is not None
                        and used == event["before_used"] - submitted_qty
                        and capacity == event["before_capacity"] and item_ok):
                    return self.confirm(event, frame, used, capacity, "inventory",
                                        observed_count=counts.get(tracked_key) if tracked_key else None)
            looks = event.get("verify_looks", 0) + 1
            if looks >= VERIFY_LOOKS:
                return self._begin_audit(event, "出售後畫面未能直接核對")
            self.save(eid, verify_looks=looks)
            e.io.wait(.45)
            return f"等待遊戲的出售回執或食材包包用量減少 {submitted_qty}"
        if a.kind != b.kind or b.kind == "UNKNOWN":
            return wait("等待兩張畫面確認食材包包或出售介面")

        def press(key, next_phase, reason, *, transaction=False, **fields):
            pa, pb = a.buttons.get(key), b.buttons.get(key)
            if not pa or not pb or not near(pa,pb,12):
                return wait("等待辨識" + reason)
            # Persist the destination first. An interruption can strand navigation
            # on the previous page, but can never implicitly press a sale button.
            prior = {k: event.get(k) for k in fields}
            self.save(eid, sale_phase=next_phase, **fields)
            try:
                self._tap(frame, pb, native, transaction=transaction, eid=eid, action=key)
            except Exception as exc:
                if getattr(exc,"input_not_sent",False):
                    self.save(eid, sale_phase=phase, **prior)
                raise
            e.io.wait(.25)
            return reason

        def cancel_press(user_msg, skip_reason):
            detail, proof = self._record_cancel_context(
                event, skip_reason, frame=frame, a=a, b=b,
                recovery="點擊取消關閉出售視窗並返回營地",
            )
            extra = {"sale_skip_reason": skip_reason, "sale_cancel_detail": detail}
            if proof:
                extra["sale_cancel_evidence"] = proof
            return press("cancel", "RETURN", user_msg, **extra)

        chosen = event.get("sale_item")
        if pre_commit and status == "NOT_SUBMITTED" and not event.get("sale_budget_reserved") and b.kind == "CAMP":
            return press("menu", "MENU", "打開營地選單", sale_item=None, expected_quantity=None,
                         reviewed_preview=None, capacity_wait_looks=0, return_path=[])
        if fs and phase in ("SORT_PICK", "SORT_OK") and b.kind == "SORT_PICK":
            if not a.sort_label or a.sort_label != b.sort_label:
                return wait("等待兩幀確認選中的排序")
            if SORT_HOLDINGS.fullmatch(b.sort_label):
                return press("ok", "SORT", "確認持有數排序")
            if phase == "SORT_PICK" and b.sort_label in ("預設", "名稱", "獲得日期"):
                return press("holdings", "SORT_OK", "選擇持有數")
            return wait("等待持有數選項勾選完成")
        if phase == "MENU" and b.kind == "MENU":
            # v23d (2026-12-04): 橫向主選單不需向上捲動，直接點擊「包包」（正常出售與 _audit 皆免捲動）。
            return press("bag", "BAG", "打開包包")
        if phase == "BAG" and b.kind == "BAG":
            return press("ingredients", "SORT", "打開食材分頁")
        if phase in ("BAG","SORT","SORT_PICK","ORDER") and b.kind == "INVENTORY":
            if fs and phase=="BAG" and (self._inventory_art_loading(event,a,b,fa,fb)
                    or self._blocked_art_loading(event,a,b,fa,fb)):
                # Preserve the existing wait counter. Never write a candidate,
                # transaction, quota, or phase based on a loading image.
                with e._update() as (_, cp, account, __):
                    live=account["bag_events"].get(eid)
                    active = "active_bag_event_id" if kind=="B" else "cmd_ingredient_blocked"
                    if (account.get(active)!=eid or not live or live!=event
                            or (kind=="B" and account.get("cmd_ingredient_blocked"))
                            or live.get("inventory_art_waited")):
                        raise EngineBlocked("食材圖示載入中，事件已變更，停止核對")
                    live["inventory_art_waited"]=guard.now()
                return wait("食材清單圖示由空白轉為完整，未選取，另取兩張新圖重新核對")
            return self._inventory(event, a, b, frame, native, press, wait)
        if fs and b.kind == "QUANTITY" and phase in ("ITEM","QUANTITY"):
            ok_item, modal_key = self._modal_items_valid(
                chosen, a, b, allow_update_chosen=(phase == "ITEM" and event.get("expected_quantity") is None)
            )
            if not (ok_item
                    and a.quantity == b.quantity == 1 and a.quantity_max == b.quantity_max
                    and (b.quantity_max or 0) >= SALE_QTY
                    and a.remaining == b.remaining == (b.quantity_max or 0)-1):
                if a.quantity_max == b.quantity_max and b.quantity_max is not None and b.quantity_max < SALE_QTY:
                    return cancel_press("持有數不足 11 個，取消出售", f"{chosen} 持有 {b.quantity_max} 個，不足 11 個")
                mismatch_detail = (
                    f"品項或起始數量不符（候選={chosen}，實讀={a.selected_item}/{b.selected_item}，"
                    f"起始數量={a.quantity}/{b.quantity}，持有={b.quantity_max}，剩餘={b.remaining}）"
                )
                return cancel_press(mismatch_detail + "，取消出售", mismatch_detail)
            allow_sync_held = (phase == "ITEM" and event.get("expected_quantity") is None)
            if modal_key != chosen or event.get("before_count", -1) <= 0 or (
                    allow_sync_held and b.quantity_max and event.get("before_count") != b.quantity_max):
                upd = {}
                if modal_key != chosen:
                    upd["sale_item"] = modal_key
                    chosen = modal_key
                if b.quantity_max and (event.get("before_count", -1) <= 0 or allow_sync_held):
                    upd["before_count"] = b.quantity_max
                if upd:
                    self.save(eid, **upd)
                    event = dict(event, **upd)
            if phase != "ITEM" or event.get("expected_quantity") is not None:
                return wait("已按過 +10，等待 11 個預覽，不重送")
            if not a.buttons.get("plus10") or not b.buttons.get("plus10"):
                return wait("等待辨識 +10，禁止改按其他數量鍵")
        if phase in ("ITEM","QUANTITY") and b.kind == "QUANTITY" and self._modal_items_valid(
                chosen, a, b, allow_update_chosen=(phase == "ITEM" and event.get("expected_quantity") is None))[0]:
            if a.quantity != b.quantity or b.quantity is None or a.quantity_max != b.quantity_max:
                return wait("等待出售數量核對")
            held = b.quantity_max
            if event.get("before_count", -1) < 0 and held:
                self.save(eid, before_count=held)
                event = dict(event, before_count=held)
            if held is None or held < SALE_QTY:
                return cancel_press("持有數不足 11 個，取消出售", f"{chosen} 持有 {held} 個，不足 11 個")
            if not (held == event.get("before_count") and a.remaining == b.remaining == held - b.quantity):
                if fs:
                    diff_why = f"清單持有數({event.get('before_count')})與預覽({held}→{b.remaining})不一致"
                    return cancel_press(diff_why + "，取消出售", diff_why)
                return wait("等待原持有數與本次出售預覽差額相符")
            expected = event.get("expected_quantity")
            if expected is not None and b.quantity != expected:
                return wait(f"等待剛才調整後的出售數量 {expected}")
            if b.quantity == SALE_QTY:
                if "review" in b.buttons:
                    return press("review","CONFIRM","開啟出售 11 個食材的最終確認",
                                 reviewed_preview=[chosen,b.quantity,b.quantity_max,b.remaining])
                return wait("出售數量已是 11，等待辨識「出售」按鈕")
            if b.quantity <= 1 and "plus10" in b.buttons:
                return press("plus10","QUANTITY",
                             f"已核實「{chosen}」起始數量 1（持有 {held}→{b.remaining}），按一次 +10 將出售數量設為 11（已送出待新畫面確認）",
                             expected_quantity=b.quantity+10)
            if b.quantity >= SALE_QTY+10 and a.buttons.get("minus10") and b.buttons.get("minus10"):
                return press("minus10","QUANTITY","按 −10 調整出售數量",expected_quantity=b.quantity-10)
            key,delta = ("plus",1) if b.quantity < SALE_QTY else ("minus",-1)
            return press(key,"QUANTITY",f"按「{'＋' if delta > 0 else '−'}」把出售數量調為 11",
                         expected_quantity=b.quantity+delta)
        if phase in ("ITEM","QUANTITY","CONFIRM") and b.kind == "CONFIRM":
            held = event.get("before_count", -1)
            if held < 0 and a.quantity_max == b.quantity_max and b.quantity_max:
                held = b.quantity_max
                self.save(eid, before_count=held)
                event = dict(event, before_count=held)
            ok_confirm_item, confirm_key = self._modal_items_valid(chosen, a, b, allow_update_chosen=False)
            if not ((not fs or (phase == "QUANTITY" and event.get("expected_quantity") == SALE_QTY))
                    and ok_confirm_item
                    and a.quantity == b.quantity == SALE_QTY and event.get("expected_quantity") in (None,SALE_QTY)
                    and type(held) is int and held >= SALE_QTY and a.quantity_max == b.quantity_max == held
                    and a.remaining == b.remaining == held - SALE_QTY
                    and a.buttons.get("commit") and b.buttons.get("commit")
                    and near(a.buttons["commit"], b.buttons["commit"],12)):
                def _transient_item_unverified(scr):
                    chk = scr.checks or {}
                    if scr.selected_item is not None or not chk:
                        return False
                    if chk.get("tail") or chk.get("tail_icon_probe") or chk.get("name") == "slowpoketail":
                        return False
                    if chk.get("name_status") in ("tail_name", "tail_icon_conflict", "conflict", "icon_mismatch"):
                        return False
                    if chk.get("name") not in (None, chosen):
                        return False
                    if chk.get("start") not in (None, 0) or chk.get("quantity") not in (None, 1):
                        return False
                    if held > 0 and chk.get("held") not in (None, held):
                        return False
                    return True

                if (fs and phase == "ITEM" and event.get("expected_quantity") is None
                        and (_transient_item_unverified(a) or _transient_item_unverified(b))
                        and all(x.selected_item in (None, chosen) for x in (a, b))
                        and not any((x.checks or {}).get("tail") or (x.checks or {}).get("tail_icon_probe")
                                    or (x.checks or {}).get("name_status") in ("tail_name", "tail_icon_conflict", "conflict", "icon_mismatch")
                                    for x in (a, b))):
                    looks = event.get("item_verify_looks", 0) + 1
                    if looks <= ITEM_VERIFY_LOOKS:
                        why_now = "、".join(dict.fromkeys(filter(None, (a.reason, b.reason)))) or "出售視窗名稱暫未讀出"
                        self.save(eid, item_verify_looks=looks, last_item_recheck_reason=why_now)
                        e.io.wait(.35)
                        return f"候選「{chosen}」{why_now}，重新擷取新畫面確認（第 {looks}/{ITEM_VERIFY_LOOKS} 次，尚未送出操作）"
                # v18: never sell on a mismatch, but do not stop the program either.
                if a.buttons.get("cancel") and b.buttons.get("cancel"):
                    why = "、".join(dict.fromkeys(filter(None, (a.reason, b.reason)))) or (
                        f"雙幀品項或數量差額不符（候選={chosen}，實讀={a.selected_item}/{b.selected_item}，"
                        f"階段={phase}，數量={a.quantity}/{b.quantity}，目標={event.get('expected_quantity')}）"
                    )
                    return cancel_press(why + "，取消出售", why + "（未出售）")
                return wait("出售確認畫面核對不符，等待「取消」按鈕（不出售）")
            evidence = e.io.evidence(frame,"before-sale")
            with e._update() as (_, cp, account, __):
                row = account["bag_events"][eid]
                active = account.get("active_bag_event_id" if kind=="B" else "cmd_ingredient_blocked")
                other_id = account.get("cmd_ingredient_blocked" if kind=="B" else "active_bag_event_id")
                other = account["bag_events"].get(other_id,{})
                if (active != eid or row["sale_budget_total"] != SALE_QTY
                        or row["sale_budget_reserved"] or row["sale_submission_status"] != "NOT_SUBMITTED"
                        or other.get("sale_budget_reserved") and other.get("sale_submission_status")
                            in ("SUBMITTED","SALE_UNCERTAIN")):
                    raise EngineBlocked("此滿包事件已使用或保留出售額度")
                if fs:
                    trigger_ok = (row.get("failed_drop") and self._ground_block_verified(row)
                                  if kind == "A" else row.get("skill_blocked"))
                    before_cap = row.get("before_capacity")
                    if (not trigger_ok or row.get("sale_item") != chosen or row.get("expected_quantity") != SALE_QTY
                            or row.get("before_count") != held or row.get("sale_phase") != phase
                            or row.get("kind") != kind or (before_cap is not None and before_cap < SALE_QTY)
                            or (row.get("notification") or {}).get("status") not in ("accepted","submitted","delivered")):
                        raise EngineBlocked("出售前的食材或收取受阻紀錄已變更")
                    row["sale_cycle"] = e.cycle_id
                row.update(sale_phase="VERIFY", sale_budget_reserved=True, sale_quantity=SALE_QTY,
                           sale_submission_status="SALE_UNCERTAIN", sale_intent_at=guard.now(), sale_confirm_evidence=evidence)
            try:
                self._tap(frame, b.buttons["commit"], native, transaction=True, eid=eid, action="commit")
            except Exception as exc:
                if getattr(exc,"input_not_sent",False):
                    # v24 (#3 修正): 未實際送出點擊時退回原 phase（橫向為 QUANTITY），
                    # 確保下一步能重新核對並按出售，不會因 phase 變成 CONFIRM 而自我取消。
                    self.save(eid,sale_phase=phase,sale_budget_reserved=False,sale_submission_status="NOT_SUBMITTED",
                              sale_intent_at=None, sale_quantity=None, last_unsent_reason=str(exc))
                raise
            self.live_commit = eid
            self.save(eid,sale_submission_status="SUBMITTED")
            e.io.wait(.35)
            return f"已提交出售 11 個「{chosen}」（已送出待核實成交，證據 {evidence}），等待遊戲回應"
        if phase == "RETURN":
            if first.camp and view.camp:
                return self._finish(event)
            if fs and b.kind == "CAMP_GROWTH":
                path = event.get("return_path") or []
                if len(path) >= RETURN_STEPS or ["CAMP_GROWTH","ok"] in path:
                    return wait("等待回營能量報告關閉")
                return press("ok","RETURN","關閉回營能量報告「不知不覺中長大了！」",
                             return_path=path+[["CAMP_GROWTH","ok"]])
            # F.69 (2026-12-17 使用者定案):
            # 1. 每次觸發僅執行單筆 11 個出售，無論售後容量已低於上限（X < Y）或仍滿包／超額（X >= Y），
            #    均立即退出出售介面與食材包包，絕不留在包包內連續出售第二筆，亦不重開包包查容量。
            # 2. 已安全退出出售視窗與包包來到主選單（MENU）時，若無未結案交易且有到期的社群研究，
            #    先結案本次出售事件並直接執行已到期的社群研究，完成後再返回營地恢復正常巡場。
            if (fs and b.kind == "INVENTORY" and status == "CONFIRMED"
                    and not event.get("post_exit_checked")):
                cap_invalid = any(
                    (x.checks or {}).get("capacity_invalid") or (x.checks or {}).get("capacity_ambiguous")
                    for x in (a, b)
                )
                before_cap = event.get("before_capacity")
                cap_mismatch = (not b.capacity or a.capacity != b.capacity or b.capacity[1] < SALE_QTY
                                or b.capacity[0] < 0 or (
                                    before_cap is not None and b.capacity[1] != before_cap))
                if cap_invalid or cap_mismatch:
                    proof = e.io.evidence(frame, "sale-post-cap-unknown")
                    why = "售後食材包包容量未於退出前讀出，保留回執成交紀錄並直接退出包包返回營地"
                    updates = {
                        "post_exit_checked": True,
                        "post_sale_capacity_unverified": True,
                        "below_cap_verified": False,
                        "post_sale_cap_evidence": proof,
                    }
                    self.save(eid, **updates)
                    event = dict(event, **updates)
                else:
                    used, cap = b.capacity
                    counts_a = {c.key: c.count for c in a.cells if c.count > 0}
                    counts_b = {c.key: c.count for c in b.cells if c.count > 0}
                    after_count = counts_b.get(chosen) if (chosen and chosen != NON_TAIL_SENTINEL) else None
                    if chosen and chosen != NON_TAIL_SENTINEL and counts_a.get(chosen) != after_count:
                        item_looks = (event.get("post_sale_item_looks") or 0) + 1
                        if item_looks <= 1:
                            self.save(eid, post_sale_item_looks=item_looks)
                            e.io.wait(.35)
                            return f"等待兩幀核對售後品項持有數，不重送出售（第 {item_looks}/1 次）"
                        after_count = None
                    before_used = event.get("before_used")
                    before_count = event.get("before_count")
                    item_ok = (after_count is not None and before_count is not None
                               and before_count >= SALE_QTY and after_count == before_count - SALE_QTY)
                    total_ok = (before_used is not None and used <= before_used - SALE_QTY)
                    check_info = {
                        "used": used, "capacity": cap, "item": chosen,
                        "before_used": before_used, "before_capacity": before_cap,
                        "before_count": before_count, "after_count": after_count, "at": guard.now(),
                        "item_verified": item_ok,
                        "total_verified": total_ok,
                        "evidence": e.io.evidence(frame, "post-sale-inventory-capacity"),
                    }
                    unchanged = (before_used is not None and before_cap is not None
                                 and used == before_used and cap == before_cap and used >= cap
                                 and after_count is not None
                                 and before_count == after_count and before_count >= SALE_QTY)
                    item_contradicts = (after_count is not None and before_count is not None
                                        and before_count >= SALE_QTY and not item_ok)
                    total_contradicts = (before_used is not None and used > before_used - SALE_QTY)
                    applied = (not unchanged and not item_contradicts and not total_contradicts
                               and (total_ok or item_ok
                                    or (before_used is None and event.get("sale_result_basis") == "receipt"
                                        and after_count is None)))
                    if not applied:
                        why = "售後總數仍滿或品項變化不符"
                        proof_unv = e.io.evidence(frame, "sale-post-exit-unverified")
                        self._close_open_sale(event, "NOT_APPLIED" if unchanged else "UNVERIFIED", why, proof_unv)
                        updates = {
                            "post_exit_checked": True,
                            "post_exit_check": check_info,
                            "below_cap_verified": False,
                            "available_space": None,
                        }
                        if after_count is not None:
                            updates["observed_item_count_after"] = after_count
                        self.save(eid, **updates)
                        event = dict(event, **updates)
                    else:
                        sold_qty = event.get("sale_quantity") or SALE_QTY
                        tx_list = list(event.get("transactions") or [])
                        tx_entry = {
                            "tx_index": len(tx_list) + 1,
                            "item": chosen,
                            "quantity": sold_qty,
                            "before_used": before_used,
                            "before_capacity": before_cap,
                            "after_used": used,
                            "after_capacity": cap,
                            "before_count": before_count,
                            "after_count": after_count,
                            "basis": event.get("sale_result_basis"),
                            "confirm_evidence": event.get("sale_confirm_evidence"),
                            "result_evidence": event.get("sale_result_evidence"),
                            "after_capacity_evidence": check_info["evidence"],
                            "at": guard.now(),
                        }
                        tx_list.append(tx_entry)
                        total_sold = sum(int(t.get("quantity") or SALE_QTY) for t in tx_list)
                        note_count = f"、「{chosen}」剩餘 {after_count} 個" if after_count is not None else ""
                        still_full = used >= cap
                        updates = {
                            "transactions": tx_list,
                            "completed_sales_count": len(tx_list),
                            "total_sold_quantity": total_sold,
                            "post_exit_checked": True,
                            "below_cap_verified": not still_full,
                            "still_full_after_single_sale": still_full,
                            "post_exit_check": check_info,
                            "available_space": {
                                "used": used, "total": cap, "basis": "post-exit-inventory",
                                "estimated": False, "still_full": still_full, "at": guard.now(),
                                "evidence": check_info["evidence"],
                            },
                        }
                        if after_count is not None:
                            updates["observed_item_count_after"] = after_count
                        self.save(eid, **updates)
                        event = dict(event, **updates)
                        if hasattr(e, "_record_screen"):
                            cap_state = "仍滿包或超額，依規則先退出包包返回營地" if still_full else "已低於上限 X < Y，退出包包返回營地"
                            e._record_screen(
                                f"單筆出售完成：售後食材總數 {used}/{cap}{note_count}（{cap_state}，本次 {sold_qty} 個），"
                                f"總數差額核實 {check_info['total_verified']}，品項差額核實 {check_info['item_verified']}"
                            )
            if b.kind == "MENU" and not self._uncertain(event):
                handover_note = self._maybe_handover_due_social_from_menu(event, frame1, first, frame, view)
                if handover_note is not None:
                    return handover_note
            for key in ("ok","cancel","back","close"):
                if key in b.buttons and b.kind in ("RECEIPT","QUANTITY","CONFIRM","INVENTORY","BAG","MENU","ITEM"):
                    if key == "cancel" and b.kind not in ("QUANTITY","CONFIRM"):
                        continue
                    path = event.get("return_path")
                    if path is None:  # A cancelled preview can persist a null path.
                        path = []
                    if len(path) >= RETURN_STEPS or path[-1:] == [[b.kind,key]]:
                        return wait("等待包包導覽回應")
                    return press(key,"RETURN","關閉食材包包並返回營地",return_path=path+[[b.kind,key]])
        return wait("目前畫面尚未符合已保存的出售步驟")

    @staticmethod
    def _inventory_art_loading(event, first, last, before, current):
        """One veto-only observation of partially rendered item artwork.

        Neither inventory may supply a selection. Only consider an initial
        uncommitted BAG screen with independent obstruction evidence, the
        exact same heading, badges and names, and multiple empty plates
        becoming a complete, independently identified row. A changed icon,
        a tail or any uncertainty must follow the ordinary refusal path.
        """
        if (event.get("kind")!="A" or not event.get("failed_drop")
                or not SaleFlow._ground_block_verified(event)
                or (event.get("collection_block_evidence") or {}).get("basis") not in
                   ("settled_ingredient_and_badge","settled_ingredient_for_capacity_check")):
            return False
        return SaleFlow._art_transition(event, first, last, before, current, skill=False)

    @staticmethod
    def _blocked_art_loading(event, first, last, before, current):
        """Observed skill-block case only. No grid, selection or sale is authorised."""
        owner=event.get("original_target_evidence")
        if (event.get("kind")!="B" or event.get("skill_blocked") is not True
                or event.get("prompt_evidence")!="skill_bag_full_landscape_20261204"
                or not isinstance(owner,dict) or owner.get("kind")!="help"
                or not owner.get("track") or not owner.get("before")
                or not event.get("blocked_helper") or event["blocked_helper"]!=owner.get("label")
                or not isinstance(owner.get("point"),(list,tuple)) or len(owner["point"])!=2
                or not isinstance(owner.get("bubble"),(list,tuple)) or len(owner["bubble"])!=2
                or event.get("failed_drop") or event.get("resumed_verify_space")
                or event.get("sale_cancel_detail") or event.get("sale_skip_reason")
                or event.get("audit") or event.get("previous_sale_event")
                or not first.capacity or first.capacity[0]!=first.capacity[1]
                or len(last.cells)!=4 or len({cell.count for cell in last.cells})!=1):
            return False
        return SaleFlow._art_transition(event,first,last,before,current,skill=True)

    @staticmethod
    def _art_transition(event, first, last, before, current, *, skill):
        if (event.get("sale_phase")!="BAG" or event.get("inventory_art_waited")
                or event.get("sale_submission_status")!="NOT_SUBMITTED"
                or event.get("resolution_status")!="OPEN" or event.get("sale_budget_reserved")
                or event.get("transactions") or event.get("sale_item") or event.get("sale_quantity")
                or event.get("expected_quantity") or event.get("reviewed_preview")
                or event.get("resumed_verify_space") or event.get("completed_sales_count")
                or first.kind!="INVENTORY" or last.kind!="INVENTORY"
                or first.reason!="食材格名稱、圖示或持有數不明，無法排除美味尾巴，拒絕出售"
                or first.cells or last.reason or first.checks or last.checks
                or not first.at_top or not last.at_top or first.sort_label!="持有數"
                or first.sort_label!=last.sort_label or first.descending is not True
                or last.descending is not True or first.buttons!=last.buttons
                or not first.capacity or first.capacity!=last.capacity
                or first.capacity[0]<first.capacity[1] or first.capacity[1]<SALE_QTY
                or len(last.cells)!=4):
            return False
        from sleep_sale import _catalog
        import numpy as np
        xs=(1445,1757,2069,2381)
        if (not all(c.key in _catalog() and c.key!="slowpoketail"
                    and c.point==(x,1844) and 0<c.count<=first.capacity[0]
                    for x,c in zip(xs,last.cells))
                or len({c.key for c in last.cells})!=4 or last.cells[0].count<SALE_QTY
                or any(l.count<r.count for l,r in zip(last.cells,last.cells[1:]))
                or not all(isinstance(f,np.ndarray) and f.dtype==np.uint8
                           and f.shape==(2400,3840,3) for f in (before,current))
                or np.shares_memory(before,current)):
            return False
        # Coordinates below address the normalized 16:10 sale reader grid.
        # Never use this predicate to interpret an item name or to select it.
        for top,bottom in ((1180,1690),(1930,2085)):
            if not np.array_equal(before[top:bottom,1300:2540],current[top:bottom,1300:2540]):
                return False
        empty=[]
        for x in xs:
            old=before[1780:1890,x-60:x+60]
            new=current[1780:1890,x-60:x+60]
            if np.min(new)>125 or np.std(new.astype(np.float32),axis=(0,1)).max()<25:
                return False
            if np.all(old==(223,249,255)):
                empty.append(x)
            elif not np.array_equal(old,new):
                return False
        if skill:
            # Unlike the A case, only slot one may be empty. The badges,
            # names and the rest of the rendered row must be identical.
            if empty != [xs[0]]:
                return False
            return all(np.array_equal(before[1690:1930,l:r],current[1690:1930,l:r])
                       for l,r in ((1300,1350),(1540,2540)))
        return xs[0] in empty and 2<=len(empty)<4

    def _inventory(self, event, a, b, frame, native, press, wait):
        """Sorted-bag decision: space left → no sale; wrong sort → switch it;
        else select the first non-美味尾巴 cell.

        v28d (2026-12-10 使用者定案):
        - 支援超額狀態 X > Y（如 809/800）與動態容量上限 Y（不寫死 800）；
        - 已確認營地滿包／超額觸發事件不以穩定容量數字作必備前置條件（有界等待後可依穩定排序與清單推進）；
        - 同一滿包事件已完成至少一筆交易後，再進入 _inventory 時若讀到 X < Y 立即返回營地，若容量未知則絕不盲賣。
        """
        eid = event["event_id"]
        fs = getattr(getattr(self.engine.io, "adapter", None), "landscape", False)
        triggered = fs and ((event.get("failed_drop") and not event.get("full_check")) or event.get("skill_blocked"))
        if any((x.checks or {}).get("capacity_invalid") or (x.checks or {}).get("capacity_ambiguous") for x in (a, b)):
            return self._skip(eid, b.reason or a.reason or "食材包包容量數字矛盾，拒絕出售",
                              event=event, frame=frame, a=a, b=b)
        prior_tx = len(event.get("transactions") or [])
        used = capacity = None
        if b.capacity and a.capacity == b.capacity:
            used, capacity = b.capacity
            if used < 0 or capacity < SALE_QTY:
                return self._skip(eid, f"食材包包容量異常（{used}/{capacity}）",
                                  event=event, frame=frame, a=a, b=b)
            if used < capacity and (not triggered or prior_tx > 0 or event.get("resumed_verify_space")):
                if not 0 <= used < capacity:
                    raise EngineBlocked("食材包包容量無法核對")
                proof = self.engine.io.evidence(frame, "ingredient-space")
                self.save(eid, sale_phase="RETURN", space_before_sale=(prior_tx == 0),
                          below_cap_verified=True,
                          available_space={"used": used, "total": capacity, "at": guard.now(), "evidence": proof})
                return f"食材包包 {used}/{capacity} 已有空間，免出售並返回營地"
        else:
            if not fs:
                return wait("等待穩定的食材包包容量")
            looks = (event.get("capacity_wait_looks") or 0) + 1
            if prior_tx > 0:
                if looks <= POST_SALE_CAP_LOOKS:
                    self.save(eid, capacity_wait_looks=looks)
                    self.engine.io.wait(.45)
                    return f"售後等待穩定的食材包包容量以判定是否低於上限（第 {looks}/{POST_SALE_CAP_LOOKS} 次）"
                proof = self.engine.io.evidence(frame, "post-sale-cap-unverified")
                why = "售後食材包包容量無法可靠判定，不假稱已低於上限亦不盲目續賣"
                self.save(eid, sale_phase="RETURN", return_path=[], post_exit_checked=True,
                          post_sale_capacity_unverified=True, below_cap_verified=False,
                          available_space=None, sale_skip_reason=why, post_sale_cap_evidence=proof)
                return why + "，安全返回營地"
            if triggered and not event.get("resumed_verify_space"):
                ready_without_cap = bool(a.sort_label and a.sort_label == b.sort_label and a.descending == b.descending)
                if looks < CAPACITY_WAIT_LOOKS:
                    self.save(eid, capacity_wait_looks=looks)
                    self.engine.io.wait(.45)
                    return f"等待穩定的食材包包容量（第 {looks}/{CAPACITY_WAIT_LOOKS} 次）"
                if not ready_without_cap:
                    if looks <= UNTRIGGERED_CAP_LOOKS:
                        self.save(eid, capacity_wait_looks=looks)
                        self.engine.io.wait(.45)
                        return f"等待食材包包排序與清單穩定（第 {looks}/{UNTRIGGERED_CAP_LOOKS} 次）"
                    return self._skip(eid, "食材包包容量與排序持續無法辨識，安全返回營地避免無進展等待",
                                      event=event, frame=frame, a=a, b=b)
            else:
                if looks <= UNTRIGGERED_CAP_LOOKS:
                    self.save(eid, capacity_wait_looks=looks)
                    self.engine.io.wait(.45)
                    return f"等待穩定的食材包包容量（第 {looks}/{UNTRIGGERED_CAP_LOOKS} 次）"
                return self._skip(eid, "食材包包容量持續無法辨識，安全退出回營避免無進展等待",
                                  event=event, frame=frame, a=a, b=b)
        if fs and (not a.sort_label or a.sort_label != b.sort_label or a.descending != b.descending):
            return self._skip(eid, "排序狀態無法唯一確認", event=event, frame=frame, a=a, b=b)
        if fs and not SORT_HOLDINGS.fullmatch(b.sort_label) and b.sort_label not in ("預設","名稱","獲得日期"):
            return self._skip(eid, "未知排序，保持原狀", event=event, frame=frame, a=a, b=b)
        if not (a.sort_label and b.sort_label and SORT_HOLDINGS.fullmatch(b.sort_label)):
            tries = event.get("sort_attempts") or 0
            if tries >= SORT_ATTEMPTS:
                return self._skip(eid, f"無法把食材包包切換為持有數排序（目前 {b.sort_label or '未讀到'}）",
                                  event=event, frame=frame, a=a, b=b)
            return press("sort", "SORT_PICK", "切換食材排序為持有數", sort_attempts=tries + 1)
        if b.descending is False:
            tries = event.get("order_attempts") or 0
            if tries >= 2:
                return self._skip(eid, "持有數排序無法切換為由多到少", event=event, frame=frame, a=a, b=b)
            return press("order", "ORDER", "把持有數排序切換為由多到少", order_attempts=tries + 1)
        if not (a.at_top and b.at_top):
            return wait("等待食材清單回到最上方")
        if fs:
            # F.69: 僅要求選取格與其前方格均已可靠辨識（前方僅可為美味尾巴），且已讀出之正數持有數未出現升冪反序，
            # 不因個別徽章持有數缺讀（-1）拒賣（將於出售視窗嚴格核對持有數 >= 11 與差額 11）。
            if (b.descending is not True or not a.cells or not b.cells or a.reason or b.reason
                    or any(c.key != TAIL_KEY and not is_valid_non_tail_key(c.key) for c in (*a.cells, *b.cells))
                    or any(c.count == 0 or c.count < -1 for c in (*a.cells, *b.cells))
                    or any(0 < x.count < y.count for seq in (a.cells, b.cells) for x, y in zip(seq, seq[1:]))):
                return self._skip(eid, b.reason or a.reason or "無法排除美味尾巴或確認排序，拒絕出售",
                                  event=event, frame=frame, a=a, b=b)
        first_a, first_b = pick_sorted(a.cells), pick_sorted(b.cells)
        if not first_b or not is_valid_non_tail_key(first_b.key):
            return self._skip(eid, "食材包包只有美味尾巴或未讀到可確認非尾巴食材", event=event, frame=frame, a=a, b=b)
        same_cand = bool(
            first_a and is_valid_non_tail_key(first_a.key)
            and (first_a.key == first_b.key or NON_TAIL_SENTINEL in (first_a.key, first_b.key))
            and near(first_a.point, first_b.point, 12)
        )
        if not same_cand:
            return wait("等待持有數最多的食材位置穩定")
        if first_a.count > 0 and first_b.count > 0 and first_a.count != first_b.count:
            count_waits = (event.get("list_count_waits") or 0) + 1
            if count_waits <= 1:
                self.save(eid, list_count_waits=count_waits)
                return wait("等待清單選取格持有數穩定")
        ahead_a = [c.key for c in a.cells[:a.cells.index(first_a)]]
        ahead = [c.key for c in b.cells[:b.cells.index(first_b)]]
        if (ahead and set(ahead) != {TAIL_KEY}) or (ahead_a and set(ahead_a) != {TAIL_KEY}):
            return self._skip(eid, "清單前方存在無法排除美味尾巴的未知格，拒絕出售",
                              event=event, frame=frame, a=a, b=b)
        if 0 <= first_b.count < SALE_QTY:
            return self._skip(eid, f"持有數最多的非美味尾巴食材 {first_b.key} 只有 {first_b.count} 個，不足 11 個",
                              event=event, frame=frame, a=a, b=b)
        chosen_key = first_b.key if first_b.key != NON_TAIL_SENTINEL else first_a.key
        rows = [[c.key, c.count] for c in b.cells]
        reason = ("持有數最多的是美味尾巴（不出售），改選下一個" if ahead else "選取持有數最多的非美味尾巴食材") + f"「{chosen_key}」"
        prior_phase = event["sale_phase"]
        self.save(eid, sale_phase="ITEM", sale_rows=rows, sale_item=chosen_key, before_used=used,
                  before_capacity=capacity, before_count=first_b.count if (first_b.count > 0 and first_a.count == first_b.count) else -1,
                  expected_quantity=None, item_verify_looks=0, capacity_wait_looks=0, list_count_waits=0,
                  initial_capacity_unavailable=(used is None))
        try:
            self._tap(frame, first_b.point, native, eid=eid, action="select_item")
        except Exception as exc:
            if getattr(exc,"input_not_sent",False):
                self.save(eid, sale_phase=prior_phase)
            raise
        self.engine.io.wait(.45)
        return reason

    def sort_pick(self, event, frame1, frame):
        """SORT_PICK on a page that is not the bag list (the sort chooser):
        tap the one 「持有數」 option above the bottom bar."""
        e = self.engine
        pair = self._frames(frame1, frame)
        if pair is None:
            return e._bounded_wait(frame, "sale-SORT_PICK", "等待模擬器原生畫面")
        _, fb, native = pair
        from sleep_events import OcrUnavailable
        try:
            lines = self.reader.ocr(fb)
        except OcrUnavailable:
            return e._bounded_wait(frame, "sale-SORT_PICK", "等待排序選項文字")
        h = fb.shape[0]
        options = [l for l in lines if SORT_HOLDINGS.fullmatch(l.text) and l.y < h*.90]
        point = self.reader._button(fb, options[0], allow_tab=True) if len(options) == 1 else None
        if not point:
            return e._bounded_wait(frame, "sale-SORT_PICK", "等待「持有數」排序選項")
        self.save(event["event_id"], sale_phase="SORT")
        try:
            self._tap(frame, point, native)
        except Exception as exc:
            if getattr(exc,"input_not_sent",False):
                self.save(event["event_id"], sale_phase="SORT_PICK")
            raise
        e.io.wait(.45)
        return "選擇「持有數」排序"

    def _finalize_event_locked(self, event, run, cp, account, *, at_camp=True):
        """在持有狀態更新鎖下完成本次出售事件結案，釋放阻塞索引，並處理容量受阻目標的重試資格與到期社群排程標記。"""
        e = self.engine
        eid, kind = event["event_id"], event["kind"]
        row = account["bag_events"][eid]
        has_confirmed_tx = (row.get("sale_submission_status") == "CONFIRMED"
                            or bool(row.get("transactions")))
        audit = row.get("audit_result")
        freed = (not row.get("capacity_readback_only")
                 and not audit and not event.get("legacy_block_recheck")
                 and (has_confirmed_tx or bool(row.get("space_before_sale"))))
        still_full = bool(row.get("still_full_after_single_sale"))
        row["sale_phase"] = None
        if kind == "B" and getattr(getattr(e.io, "adapter", None), "landscape", False):
            row["skill_followup"] = "NORMAL_PATROL_NO_TARGETED_RETRY"
            for k in ("retry_event", "stop_after_skill"):
                if cp.get(k) == eid:
                    cp.pop(k, None)
        key = "active_bag_event_id" if kind == "B" else "cmd_ingredient_blocked"
        other_key = "cmd_ingredient_blocked" if kind == "B" else "active_bag_event_id"
        if freed:
            tx_rows = list(row.get("transactions") or [])
            if not tx_rows and row.get("sale_submission_status") == "CONFIRMED":
                tx_rows = [{
                    "tx_index": 1,
                    "item": row.get("sale_item"),
                    "quantity": row.get("sale_quantity") or SALE_QTY,
                    "before_used": row.get("before_used"),
                    "before_capacity": row.get("before_capacity"),
                    "after_used": (row.get("available_space") or {}).get("used"),
                    "after_capacity": (row.get("available_space") or {}).get("total"),
                    "before_count": row.get("before_count"),
                    "after_count": row.get("observed_item_count_after"),
                    "basis": row.get("sale_result_basis"),
                    "confirm_evidence": row.get("sale_confirm_evidence"),
                    "result_evidence": row.get("sale_result_evidence"),
                    "at": guard.now(),
                }]
                row["transactions"] = tx_rows
                row["completed_sales_count"] = len(tx_rows)
                row["total_sold_quantity"] = sum(int(t.get("quantity") or SALE_QTY) for t in tx_rows)
            tx_count = len(tx_rows)
            total_qty = (sum(int(t.get("quantity") or SALE_QTY) for t in tx_rows)
                         if tx_rows else (row.get("sale_quantity") or 0))
            last_item = (tx_rows[-1].get("item") if tx_rows else None) or row.get("sale_item")
            row.update(resolution_status="RESOLVED", resolved_at=guard.now(), verification_pending=False)
            account.pop("last_sale_failure", None)
            account["last_sale_resolved"] = {
                "event_id": eid,
                "item": last_item,
                "transactions_count": tx_count,
                "total_sold_quantity": total_qty,
                "available_space": row.get("available_space"),
                "still_full": still_full,
                "status": "CONFIRMED" if tx_count > 0 else "SPACE_VERIFIED",
                "at": guard.now(),
            }
            if account.get(key) == eid:
                account[key] = None
            # F.69: 單筆成交後釋放原滿包受阻那一次點擊對目標嘗試次數的占用，確保超額需分多趟回營單筆出售時不會在第二趟卡在 attempts>=2，
            # 且同一隻幫手後續自然巡場再次遇到時仍能正常點擊（不主動追蹤原幫手）。
            if tx_count > 0 and isinstance(cp.get("tracks"), list):
                orig_tid = (row.get("original_target_evidence") or {}).get("track")
                if orig_tid:
                    for trk in cp["tracks"]:
                        if trk.get("id") == orig_tid:
                            if kind == "B":
                                trk["state"] = "SKILL_BLOCKED_RESOLVED"
                            elif trk.get("kind") == "ingredient":
                                trk["attempts"] = max(0, int(trk.get("attempts", 1)) - 1)
                                trk["possible_prior_ids"] = []
        elif event.get("legacy_block_recheck"):
            row.update(resolution_status="AWAITING_FRESH_BLOCKAGE", needs_fresh_blockage=True)
            if account.get(key) == eid:
                account[key] = None
        elif row.get("capacity_readback_only") and row.get("later_capacity_observation"):
            row.update(resolution_status="CAPACITY_RECHECKED", verification_pending=False,
                       capacity_readback_only=False, next_capacity_check_at=None)
            if account.get(key) == eid:
                account[key] = None
        elif audit:
            row.update(resolution_status="AUDIT_" + audit, resolved_at=guard.now())
            if account.get(key) == eid:
                account[key] = None
        else:
            stamp_now = guard.now()
            row.update(resolution_status="SKIPPED", resolved_at=stamp_now)
            if kind == "B" and isinstance(cp.get("tracks"), list):
                orig_tid = (row.get("original_target_evidence") or {}).get("track")
                if orig_tid:
                    for trk in cp["tracks"]:
                        if trk.get("id") == orig_tid and trk.get("state") == "UNKNOWN":
                            trk["state"] = "SKILL_BLOCKED_SKIPPED"
            if not row.get("failure_backoff_skip"):
                prev = account.get("last_sale_failure") or {}
                cand = row.get("sale_item")
                skip_why = row.get("sale_skip_reason") or "未出售"
                same_failure = (prev.get("candidate_item") == cand and prev.get("reason") == skip_why)
                count = (prev.get("consecutive_count", 0) + 1) if same_failure else 1
                retry_after = None
                if count >= SALE_CONSECUTIVE_FAILURE_LIMIT:
                    retry_after = (datetime.now(guard.TZ) + timedelta(seconds=SALE_FAILURE_RETRY_SECONDS)).isoformat(timespec="milliseconds")
                account["last_sale_failure"] = {
                    "event_id": eid,
                    "candidate_item": cand,
                    "reason": skip_why,
                    "detail": row.get("sale_cancel_detail"),
                    "evidence": row.get("sale_cancel_evidence"),
                    "consecutive_count": count,
                    "retry_after": retry_after,
                    "at": stamp_now,
                }
            if account.get(key) == eid:
                account[key] = None
        other = account["bag_events"].get(account.get(other_key) or "", {})
        if freed and not still_full and other and not other.get("sale_budget_reserved") and not other.get("sale_phase"):
            other.update(resolution_status="RESOLVED", resolved_at=guard.now(), space_from_event=eid,
                         available_space=row.get("available_space"))
            account[other_key] = None
        if at_camp and (event.get("sale_item") or event.get("return_path") or event.get("space_before_sale")
                        or event.get("menu_scrolled") or event.get("audit_result")):
            from sleep_loop import Engine
            Engine._mark_camp_return(e, cp, "選單／食材包包")
        if ("social_schedule" in account and not (isinstance(run, dict) and run.get("social_due"))
                and hasattr(e, "_social") and hasattr(getattr(e, "events", None), "social")
                and social.ready(account.get("social_schedule", {}), guard.now())):
            cp["social_priority_after_sale"] = True
        return freed, still_full

    def _maybe_handover_due_social_from_menu(self, event, frame1, first, frame, view):
        """F.69 第 5 節：出售完成或安全取消並已退出包包至營地主選單（MENU）時，若有到期社群研究，先執行社群研究再回營。"""
        e = self.engine
        if self._uncertain(event):
            return None
        if not (hasattr(e, "_social") and hasattr(getattr(e, "events", None), "social")):
            return None
        now = guard.now()
        try:
            cur_run, _, cur_acc = e._state()
        except Exception:
            return None
        if not isinstance(cur_run, dict) or cur_run.get("social_due") or "social_schedule" not in cur_acc:
            return None
        if not social.ready(cur_acc.get("social_schedule", {}), now):
            return None
        with e._update() as (run, cp, account, __):
            if run.get("social_due") or not social.ready(account.get("social_schedule", {}), now):
                return None
            freed, _ = self._finalize_event_locked(event, run, cp, account, at_camp=False)
            cp.pop("social_priority_after_sale", None)
            slot = social.begin(account, now)
            if run.get("social_result"):
                run.setdefault("social_history", []).append(run["social_result"])
            run.update(social_due=True, social_result=None, social_slot=slot)
            run.pop("social_interruption", None)
            cp.pop("social_ticket_gate", None)
            cp.update(social_phase="MENU", social_opened_at=None, social_cleanup=False, wait_stage={})
        sale_state = "已完成單筆出售並退出包包" if freed else f"已安全結束本次出售流程（{event.get('sale_skip_reason') or '未出售'}）並退出包包"
        if hasattr(e, "_record_screen"):
            e._record_screen(f"{sale_state}，偵測到社群研究 {slot} 到期，於主選單優先執行社群研究後再返回營地")
        run_now, cp_now, _ = e._state()
        return e._social(frame1, first, frame, view, run_now, cp_now)

    def _finish(self, event):
        """Back at the camp: close the event and return to the normal patrol."""
        e = self.engine
        with e._update() as (run, cp, account, __):
            freed, still_full = self._finalize_event_locked(event, run, cp, account, at_camp=True)
        if freed:
            if still_full:
                return "已回營地，已完成單筆 11 個出售（售後容量仍滿或超額，依規則返回營地繼續巡場）"
            return "已回營地，食材包包已有空間，繼續巡場與收取"
        if event.get("later_capacity_observation"):
            return "已回營地，已保存稍後複查的容量，繼續巡場與收取"
        return f"已回營地（{event.get('sale_skip_reason') or '未出售'}），繼續巡場"

    def confirm(self, event, frame, used, capacity, basis, *, observed_count=None):
        proof = self.engine.io.evidence(frame,"after-sale")
        qty = event.get("sale_quantity") or SALE_QTY
        if used is None and event.get("before_used") is not None:
            used, capacity = event["before_used"] - qty, event.get("before_capacity")
        self.live_commit = None
        self.save(event["event_id"], sale_phase="RETURN", sale_submission_status="CONFIRMED",
                  sale_result_evidence=proof,sale_result_basis=basis,return_path=[],
                  post_sale_nav=[], post_sale_nav_waits=0,
                  observed_item_count_after=observed_count,
                  available_space={"used":used,"total":capacity,"basis":basis,"estimated":basis == "receipt",
                  "at":guard.now(),"evidence":proof})
        how = {"receipt": "遊戲回執", "inventory": "包包用量", "audit-count": "重新核對持有數",
               "audit-space": "重新核對包包空間"}.get(basis, basis)
        return f"已核對出售 {qty} 個「{event.get('sale_item')}」（已核實成交，依據：{how}，證據：{proof}），返回營地"
