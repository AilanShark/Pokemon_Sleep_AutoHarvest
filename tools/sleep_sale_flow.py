"""Run a single, journaled sale for a confirmed blocked ingredient skill."""
from __future__ import annotations

from dataclasses import replace
from sleep_loop import EngineBlocked, clear_path, near
from sleep_vision import ACTION_RECT, in_action
from sleep_sale import SALE_QTY, SaleReadError, choose_item, merge_page
import patrol_guard as guard


class SaleFlow:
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

    def on_camp_after_reentry(self, event):
        """The caller verified the camp after re-entry. Never send an input here."""
        self.live_commit = None
        eid = event["event_id"]
        status = event.get("sale_submission_status")
        if status=="CONFIRMED":
            if event.get("sale_phase")!="SKILL":
                self.save(eid,sale_phase="RETURN",return_path=[])
            return "已回營，接續原出售結果與技能額度"
        if event.get("sale_budget_reserved") or status in ("SALE_UNCERTAIN","SUBMITTED"):
            self.save(eid,sale_phase="VERIFY")
            return "已回營，上次出售仍待核實；保留原交易額度"
        if event.get("sale_phase") in ("RETURN","SKILL","MANUAL_REQUIRED"):
            return "已回營，保留待核對的滿包或技能狀態"
        if status!="NOT_SUBMITTED" or event.get("skill_retry_status"):
            raise EngineBlocked("食材交易與技能重試狀態無法核對，保留已有紀錄")
        self.save(eid,sale_phase="OPEN",sale_budget_total=SALE_QTY,sale_rows=[],sale_item=None,
                  expected_quantity=None,reviewed_preview=None,top_probe=None,top_still=0,top_scrolls=0,
                  return_path=[],find_page=None,find_retried_page=None,scan_retried_page=None)
        return "已回營，原交易尚未提交，重新核對完整食材清單"

    def _find_helper(self, event, first, frame, view):
        e = self.engine
        original = event.get("original_target_evidence") or {}
        source = e._source_view(original.get("before"))
        if source is None or not original.get("point") or not original.get("bubble"):
            raise EngineBlocked("缺少可重新定位原幫手的營地原圖，已保留技能與出售紀錄")
        # Follow the old camp landmarks when two new captures agree. The
        # projected point chooses only a camera direction, never a body tap.
        direction, distance = None, 390
        shifts = [e._registered_shift(source,v) for v in (first,view)]
        if all(s is not None for s in shifts) and near(*shifts,24):
            left,top,right,bottom = ACTION_RECT
            x = original["point"][0]+shifts[1][0]-(left+right)/2
            y = original["point"][1]+shifts[1][1]-(top+bottom)/2
            if max(abs(x),abs(y)) > 140:
                direction = ("right" if x>0 else "left") if abs(x)>abs(y) else ("down" if y>0 else "up")
                distance = min(640,max(abs(x),abs(y)))
        # A bounded spiral can regain common terrain when the views do not
        # overlap. Each swipe is re-planned; patrol laps do not advance.
        pattern = ("right","down","left","left","up","up","right","right",
                   "right","down","down","down","left","left","left","up")
        count = event.get("skill_search_count",0)
        if count>=len(pattern):
            raise EngineBlocked("已完成原幫手的有限搜尋，仍未核對相同幫手與氣泡；保留一次重試額度")
        choices = dict.fromkeys([direction or pattern[count], *pattern[count:], *pattern[:count]])
        for candidate in choices:
            if any(path and clear_path(e.vision, first, path) and clear_path(e.vision,view,path)
                   for path in (e.vision.drag(view,candidate,i) for i in range(5))):
                direction = candidate
                break
        else:
            raise EngineBlocked("沒有雙畫面都可核對的安全地面供搜尋原幫手")
        eid = event["event_id"]
        run,cp,_ = e._state()
        self.save(eid,skill_search_count=count+1,skill_search_direction=direction)
        try:
            e._move(first,frame,view,run,cp,"find-skill-helper:"+eid,direction,
                    distance=distance,observation_swipe=True,swipe_priority=-1)
        except Exception as exc:
            if getattr(exc,"input_not_sent",False):
                self.save(eid,skill_search_count=count)
            raise
        return f"正在營地重新定位原受阻幫手，第 {count+1}/{len(pattern)} 次安全拖曳"

    def step(self, event, frame1, first, frame, view):
        e = self.engine
        eid, phase = event["event_id"], event["sale_phase"]
        kind = event["kind"]
        submitted_qty = event.get("sale_quantity")
        def wait(reason):
            return e._bounded_wait(frame, "sale-" + phase, reason)

        if phase == "DISMISS":
            if first.camp and view.camp:
                self.save(eid,sale_phase="OPEN")
                return "已回營地，接續同一個食材滿包事件"
            if not first.camp and not view.camp:
                trigger = "BODY" if kind=="B" else "DROP"
                prompts = [e.events.popup(f,trigger) for f in (frame1,frame)]
                if all(p and p.kind=="BAG_"+kind for p in prompts):
                    e.own_trigger = trigger
                    return e._popup(frame1,frame)
            return wait("等待確認已記錄的滿包提示或營地")
        if kind not in ("A","B"):
            raise EngineBlocked("食材滿包事件類型不明")
        if phase == "MANUAL_REQUIRED":
            raise EngineBlocked("原技能仍受阻；請手動整理食材，再於食材分頁按 P 核對容量")
        if phase not in ("RETURN","SKILL","VERIFY") and event.get("notification", {}).get("status") not in ("submitted", "accepted", "delivered"):
            if kind=="A":
                self.save(eid,sale_phase="RETURN",sale_skip_reason="出售前通知未確認")
                return "出售前通知未確認，保留地圖食材並返回營地"
            raise EngineBlocked("主技能受阻，出售前通知尚未確認送出")
        if phase not in ("RETURN","SKILL","VERIFY") and (event.get("sale_budget_reserved") or
                  event.get("sale_submission_status")!="NOT_SUBMITTED"):
            raise EngineBlocked("舊交易已保留或使用額度，須核對結果")
        if phase == "SKILL":
            retry = event.get("skill_retry_status")
            if retry:
                if retry == "SUBMITTED" and not first.camp and not view.camp:
                    a, b = [e.events.popup(f, "BODY") for f in (frame1,frame)]
                    e._verify_skill(a, b, eid, frame)
                    if e._state()[1].get("stop_after_skill"):
                        return "原受阻技能已發動"
                    if any(item and item.kind == "BAG_B" for item in (a,b)):
                        raise EngineBlocked("原技能重試後仍受阻，已停止，保留出售與重試紀錄")
                return wait("已保留原技能的重試額度，等待技能發動證據")
            if not (first.camp and view.camp):
                return wait("等待返回原來的營地視角")
            if not e._collect_stationary(first,view):
                return wait("等待營地鏡頭穩定後，重新定位原受阻幫手")
            old = [t for t in first.targets if e._same_blocked_helper(t, first, event)]
            new = [t for t in view.targets if e._same_blocked_helper(t, view, event)]
            if (len(old)==len(new)==1 and near(old[0].bubble,new[0].bubble,22)
                    and near(old[0].point,new[0].point,36)):
                if not all(in_action(t.point,8) and in_action(t.bubble,8) for t in (old[0],new[0])):
                    return self._find_helper(event,first,frame,view)
                return e._harvest(frame, new[0], view, old[0])
            return self._find_helper(event,first,frame,view)

        a = self.reader.screen(frame1, camp_ready=first.camp)
        b = self.reader.screen(frame, camp_ready=view.camp)
        if phase == "VERIFY":
            reserved = (event.get("sale_budget_reserved") and submitted_qty in (1,SALE_QTY)
                        and event.get("sale_submission_status") in ("SALE_UNCERTAIN", "SUBMITTED"))
            if (reserved and a.kind == b.kind == "RECEIPT" and a.quantity == b.quantity == submitted_qty
                    and a.selected_item == b.selected_item == event["sale_item"]):
                return self.confirm(event,frame,event["before_used"]-submitted_qty,event["before_capacity"],"receipt")
            if not reserved or self.live_commit != eid:
                raise EngineBlocked("SALE_UNCERTAIN：出售額度已保留，須核對上次提交結果")
        if a.kind != b.kind or b.kind == "UNKNOWN":
            return wait("等待兩張畫面確認食材包包或出售介面")

        def tap(key, next_phase, reason, **fields):
            pa, pb = a.buttons.get(key), b.buttons.get(key)
            if not pa or not pb or not near(pa,pb,12):
                return wait("等待辨識" + reason)
            # Persist the destination first. An interruption can strand navigation
            # on the previous page, but can never implicitly press a sale button.
            self.save(eid, sale_phase=next_phase, **fields)
            try:
                e.io.tap(frame, *pb)
            except Exception as exc:
                if getattr(exc,"input_not_sent",False):
                    self.save(eid,sale_phase=phase,**{k:event.get(k) for k in fields})
                raise
            e.io.wait(.45)
            return reason

        def scroll(reverse=False):
            if not a.scroll or not b.scroll or not all(near(x,y,12) for x,y in zip(a.scroll,b.scroll)):
                raise EngineBlocked("未能核對食材清單的安全捲動範圍")
            start, end = reversed(b.scroll) if reverse else b.scroll
            e.io.scroll_ingredients(frame,start,end)
            e.io.wait(.55)
            return "回到已核對的食材" if reverse else "捲動並核對重疊的食材清單"

        chosen = event.get("sale_item")
        if phase not in ("RETURN","SKILL","VERIFY") and event.get("sale_budget_total") != SALE_QTY:
            # An old, unsubmitted selection must be replaced by a fresh full
            # scan under the new tie rule. Never upgrade a spent reservation.
            if b.kind == "CAMP":
                self.save(eid,sale_phase="OPEN",sale_budget_total=SALE_QTY,sale_rows=[],sale_item=None)
                return "舊交易尚未提交，重新盤點可出售 11 個的食材"
            for button in ("cancel","back","close"):
                if button in b.buttons and b.kind in ("ITEM","QUANTITY","CONFIRM","INVENTORY","BAG","MENU"):
                    return tap(button,"REPLAN","取消未提交的舊數量，重新盤點")
            return wait("舊數量尚未提交，等待核對返回按鈕或營地")
        if phase == "OPEN" and b.kind == "CAMP":
            return tap("menu", "MENU", "打開營地選單")
        if phase == "MENU" and b.kind == "MENU":
            return tap("bag", "BAG", "打開包包")
        if phase == "BAG" and b.kind == "BAG":
            return tap("ingredients", "SCAN", "打開食材分頁")
        if phase in ("BAG","SCAN","FIND","VERIFY") and b.kind == "INVENTORY":
            ra = [(t.key,t.count) for t in a.items]
            rb = [(t.key,t.count) for t in b.items]
            if ra != rb or not b.capacity or a.capacity != b.capacity or not rb and phase != "VERIFY":
                return wait("等待穩定的食材名稱、圖示、持有量及容量")
            used, capacity = b.capacity
            if phase == "VERIFY":
                counts = dict(rb)
                if event["before_count"] == submitted_qty:
                    # The reader only returns positive rows. The last unit of
                    # a type disappears; a partial page cannot prove that.
                    expected = {k:n for k,n in event["sale_rows"] if k != chosen}
                    decreased = counts == expected and sum(counts.values()) == used
                else:
                    decreased = counts.get(chosen) == event["before_count"]-submitted_qty
                if (event.get("sale_submission_status") != "SUBMITTED" or len(counts) != len(rb)
                        or used != event["before_used"]-submitted_qty or capacity != event["before_capacity"] or not decreased):
                    return wait(f"等待持有數量與包包用量各減 {submitted_qty}")
                return self.confirm(event, frame, used, capacity,"inventory")
            if used != capacity:
                if not 0 <= used < capacity:
                    raise EngineBlocked("食材包包容量無法核對")
                proof = e.io.evidence(frame,"ingredient-space")
                self.save(eid,sale_phase="RETURN",space_before_sale=True,
                          available_space={"used":used,"total":capacity,"at":guard.now(),"evidence":proof})
                return "已核對食材包包有空間，免出售並返回營地"
            if phase == "FIND":
                candidates = [row for row in b.items if row.key == chosen and row.count == event["before_count"]]
                if len(candidates) == 1:
                    old = next(t for t in a.items if t.key == chosen)
                    if not near(old.point,candidates[0].point,12):
                        return wait("等待食材位置穩定")
                    self.save(eid, sale_phase="ITEM")
                    try:
                        e.io.tap(frame,*candidates[0].point)
                    except Exception as exc:
                        if getattr(exc,"input_not_sent",False):
                            self.save(eid,sale_phase="FIND")
                        raise
                    return "選取已核對的最多非尾巴食材"
                fingerprint = list(map(list,rb))
                # The sort control can remain pinned as the rows scroll. The
                # original ordered first rows establish the actual list top.
                first_rows = [tuple(row) for row in event["sale_rows"][:len(rb)]]
                repeated = event.get("find_page") == fingerprint
                if (b.at_top and rb == first_rows) or repeated and event.get("find_retried_page") == fingerprint:
                    raise EngineBlocked("已盤點的食材數量或位置變動，停止出售")
                self.save(eid, find_page=fingerprint, find_retried_page=fingerprint if repeated else None)
                return scroll(reverse=True)
            previous = [tuple(row) for row in event.get("sale_rows",[])]
            # Summing to the observed capacity is independent evidence that
            # the first page is complete, even on a screen without a scrollbar.
            if not previous and not (a.at_top and b.at_top) and sum(n for _,n in rb) != used:
                fingerprint = [list(row) for row in rb]
                same = event.get("top_probe") == fingerprint
                still = event.get("top_still",0)+1 if same else 0
                if still < 2:
                    attempts = event.get("top_scrolls",0)
                    if attempts >= 24:
                        raise EngineBlocked("食材清單起點尚未確認")
                    self.save(eid,sale_phase="SCAN",top_probe=fingerprint,top_still=still,top_scrolls=attempts+1)
                    return scroll(reverse=True)
                # Two independent scrolls returned the same rows. The final
                # sum must still reconcile to the on-screen capacity.
                b = replace(b,at_top=True)
            try:
                rows = merge_page(previous,b)
                if sum(n for _,n in rows) == used:
                    chosen = choose_item(rows,b.capacity)
                    if not chosen:
                        self.save(eid,sale_phase="RETURN",sale_rows=rows,sale_skip_reason="完整盤點無非尾巴食材滿11個")
                        return "沒有任何非美味尾巴食材達 11 個，略過出售並返回營地"
                    self.save(eid, sale_phase="FIND", sale_rows=rows, sale_item=chosen,
                              before_used=used, before_capacity=capacity, before_count=dict(rows)[chosen])
                    return "完成全包盤點，等待重新核對選定食材"
            except SaleReadError as exc:
                raise EngineBlocked(str(exc)) from exc
            same_page = [list(row) for row in rb] if rows == previous else None
            if (same_page and same_page == event.get("scan_retried_page")) or b.at_bottom:
                raise EngineBlocked("食材清單合計與持有總量不符")
            # Rows must survive a process interruption before the swipe. A
            # fresh pair showing the same page allows one bounded retry.
            self.save(eid, sale_phase="SCAN", sale_rows=rows, scan_retried_page=same_page)
            return scroll()
        if phase == "ITEM" and b.kind == "ITEM" and chosen == b.selected_item == a.selected_item:
            return tap("sell","QUANTITY","進入選定食材的出售數量畫面")
        if phase in ("ITEM","QUANTITY") and b.kind == "QUANTITY" and chosen == b.selected_item == a.selected_item:
            if a.quantity != b.quantity or b.quantity is None:
                return wait("等待出售數量核對")
            if not (a.quantity_max==b.quantity_max==event["before_count"] and
                    a.remaining==b.remaining==event["before_count"]-b.quantity):
                return wait("等待原持有數與本次出售預覽差額相符")
            expected = event.get("expected_quantity")
            if expected is not None and b.quantity != expected:
                return wait(f"等待剛才調整後的出售數量 {expected}")
            if b.quantity == SALE_QTY:
                return tap("review","CONFIRM","開啟出售 11 個食材的最終確認",
                           reviewed_preview=[chosen,b.quantity,b.quantity_max,b.remaining])
            if b.quantity == 1:
                return tap("plus10","QUANTITY","按 +10 將出售數量從 1 設為 11",expected_quantity=SALE_QTY)
            if b.quantity >= SALE_QTY+10 and a.buttons.get("minus10") and b.buttons.get("minus10"):
                return tap("minus10","QUANTITY","按 −10 調整出售數量",expected_quantity=b.quantity-10)
            key,delta = ("plus",1) if b.quantity < SALE_QTY else ("minus",-1)
            return tap(key,"QUANTITY","按已核對的單位按鈕調整出售數量",expected_quantity=b.quantity+delta)
        if phase in ("ITEM","QUANTITY","CONFIRM") and b.kind == "CONFIRM":
            held = event["before_count"]
            current_preview = a.quantity_max==b.quantity_max==held and a.remaining==b.remaining==held-SALE_QTY
            prior_preview = (phase=="CONFIRM" and event.get("reviewed_preview")==[chosen,SALE_QTY,held,held-SALE_QTY]
                             and a.quantity_max==b.quantity_max and b.quantity_max in (None,held)
                             and a.remaining==b.remaining and b.remaining in (None,held-SALE_QTY))
            if not (chosen and chosen != "slowpoketail" and a.selected_item == b.selected_item == chosen
                    and a.quantity == b.quantity == SALE_QTY and event.get("expected_quantity") in (None,SALE_QTY)
                    and event["before_count"] >= SALE_QTY and a.buttons.get("commit") and b.buttons.get("commit")
                    and (current_preview or prior_preview)
                    and near(a.buttons["commit"], b.buttons["commit"],12)):
                raise EngineBlocked("出售品項、固定數量 11 或最終按鈕未能核對")
            evidence = e.io.evidence(frame,"before-sale")
            with e._update() as (_, cp, account, __):
                row = account["bag_events"][eid]
                active = account.get("active_bag_event_id" if kind=="B" else "cmd_ingredient_blocked")
                other_id = account.get("cmd_ingredient_blocked" if kind=="B" else "active_bag_event_id")
                other = account["bag_events"].get(other_id,{})
                if (active != eid or row["sale_budget_total"] != SALE_QTY
                        or row["sale_budget_reserved"] or row["sale_submission_status"] != "NOT_SUBMITTED"
                        or other.get("sale_budget_reserved") or other.get("sale_submission_status")
                            in ("SUBMITTED","SALE_UNCERTAIN","CONFIRMED")):
                    raise EngineBlocked("此受阻事件已使用或保留出售額度")
                row.update(sale_phase="VERIFY", sale_budget_reserved=True, sale_quantity=SALE_QTY,
                           sale_submission_status="SALE_UNCERTAIN", sale_intent_at=guard.now(), sale_confirm_evidence=evidence)
            try:
                e.io.confirm_sale(frame,*b.buttons["commit"])
            except Exception as exc:
                if getattr(exc,"input_not_sent",False):
                    self.save(eid,sale_phase="CONFIRM",sale_budget_reserved=False,sale_submission_status="NOT_SUBMITTED")
                raise
            self.live_commit = eid
            self.save(eid,sale_submission_status="SUBMITTED")
            e.io.wait(.55)
            return "已提交出售 11 個食材，等待遊戲回應"
        if phase == "RETURN":
            if first.camp and view.camp:
                if kind=="A":
                    confirmed = event.get("sale_submission_status")=="CONFIRMED" or event.get("space_before_sale")
                    with e._update() as (_,cp,account,__):
                        row = account["bag_events"][eid]
                        row["sale_phase"] = None
                        if confirmed and account.get("cmd_ingredient_blocked")==eid:
                            row.update(resolution_status="RESOLVED",resolved_at=guard.now())
                            account["cmd_ingredient_blocked"] = None
                    return "已回營地，繼續採集" if confirmed else "已記錄略過原因，繼續巡場並略過滿包食材"
                if event.get("sale_skip_reason"):
                    self.save(eid,sale_phase="MANUAL_REQUIRED")
                    raise EngineBlocked("原技能仍受阻："+event["sale_skip_reason"])
                with e._update() as (_,cp,account,__):
                    ground_id = account.get("cmd_ingredient_blocked")
                    ground = account["bag_events"].get(ground_id,{})
                    space = event.get("available_space") or {}
                    if (ground.get("kind")=="A" and not ground.get("sale_budget_reserved")
                            and ground.get("sale_submission_status") in (None,"NOT_SUBMITTED")
                            and ground.get("opened_at") and space.get("at") and ground["opened_at"]<=space["at"]):
                        ground.update(resolution_status="RESOLVED",resolved_at=guard.now(),sale_phase=None,
                                      space_from_event=eid,available_space=space)
                        account["cmd_ingredient_blocked"] = None
                self.save(eid,sale_phase="SKILL")
                return "已回營地，尋找原受阻幫手"
            for key in ("ok","back","close"):
                if key in b.buttons and b.kind in ("RECEIPT","INVENTORY","BAG","MENU","ITEM"):
                    path = event.get("return_path",[])
                    if len(path) >= 6 or path[-1:] == [[b.kind,key]]:
                        return wait("等待包包導覽回應")
                    return tap(key,"RETURN","關閉食材包包並返回營地",return_path=path+[[b.kind,key]])
        return wait("目前畫面尚未符合已保存的出售步驟")

    def confirm(self, event, frame, used, capacity, basis):
        proof = self.engine.io.evidence(frame,"after-sale")
        self.save(event["event_id"], sale_phase="RETURN", sale_submission_status="CONFIRMED",
                  sale_result_evidence=proof,sale_result_basis=basis,
                  observed_item_count_after=event["before_count"]-event["sale_quantity"] if basis=="inventory" else None,
                  available_space={"used":used,"total":capacity,"basis":basis,
                  "at":guard.now(),"evidence":proof})
        return f"已核對出售 {event['sale_quantity']} 個食材，返回營地"
