"""Four-lap vertical camp patrol. Android I/O and keyboard ownership belong to the CMD host."""
from __future__ import annotations

import copy
import gc
from collections import deque
import json
import math
import os
import re
import time
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import patrol_guard as guard
import sleep_social as social
import sleep_geometry as geo
import sleep_sweep_pixels as sweep_pixels
import sleep_banner_recovery as banner
VIRTUAL_SIZE_WH = geo.VIRTUAL
from sleep_vision import ACTION_RECT, in_action, tappable



# v17q: runtime.json held all 156 cycles since 2026-11-23 (6.6 MB); every state
# read/write (4-10 per step) cost ~0.1-0.4 s, about 2 s of each ~9 s patrol
# step. Only recent cycles stay in the authoritative state; older ones are
# appended unchanged to patrol_data/state/runs_archive/runs-YYYYMM.jsonl.
# v24 (#7 瘦身): 僅保留最近 3 個循環於 runtime.json，舊循環自動歸檔至 runs_archive/runs-YYYYMM.jsonl，
# 搭配緊湊 JSON 序列化，將單次寫檔耗時壓至毫秒級，避免 5 秒核對時窗逾時。
RUNTIME_KEEP_RUNS = 3


def _active_account_reference_obj(accounts):
    """僅抽取活躍或未結案出售事件與帳戶狀態以核對舊循環引用，避免歷史已結案 bag_events 鎖死舊 runs 導致 runtime.json 膨脹。"""
    if not isinstance(accounts, dict):
        return accounts
    slim = {}
    for acc_id, acc in accounts.items():
        if not isinstance(acc, dict):
            slim[acc_id] = acc
            continue
        active_ids = {acc.get("active_bag_event_id"), acc.get("cmd_ingredient_blocked")} - {None, ""}
        open_events = {}
        for eid, ev in (acc.get("bag_events") or {}).items():
            if not isinstance(ev, dict):
                open_events[eid] = ev
                continue
            is_open = (
                eid in active_ids
                or not ev.get("resolved_at")
                or bool(ev.get("sale_phase"))
                or ev.get("sale_submission_status") in ("SUBMITTED", "SALE_UNCERTAIN")
                or bool(ev.get("verification_pending"))
            )
            if is_open:
                open_events[eid] = ev
        acc_copy = {k: v for k, v in acc.items() if k != "bag_events"}
        acc_copy["bag_events"] = open_events
        slim[acc_id] = acc_copy
    return slim


def archive_old_runs(state, keep=(), limit=RUNTIME_KEEP_RUNS, archive_dir=None):
    """Move all but the newest ``limit`` runs (and any run referenced by a
    session, active/open account event or device, or named in ``keep``) to monthly JSONL files.
    Returns the number of archived runs."""
    runs = state.get("runs", {})
    if len(runs) <= limit:
        return 0
    referenced = set(keep)
    for rid, rdata in runs.items():
        if isinstance(rdata, dict) and rdata.get("status") == "ACTIVE":
            referenced.add(rid)
    ref_payload = {
        "sessions": state.get("sessions"),
        "accounts": _active_account_reference_obj(state.get("accounts")),
        "devices": state.get("devices"),
    }
    text = json.dumps(ref_payload, ensure_ascii=False)
    referenced.update(run_id for run_id in runs if run_id in text)
    newest = sorted(runs, key=lambda rid: str(runs[rid].get("started_at") or ""), reverse=True)[:limit]
    referenced.update(newest)
    old = [rid for rid in runs if rid not in referenced]
    if not old:
        return 0
    folder = Path(archive_dir) if archive_dir else guard.DATA / "state" / "runs_archive"
    folder.mkdir(parents=True, exist_ok=True)
    by_month = {}
    for rid in old:
        stamp = str(runs[rid].get("started_at") or "")
        month = stamp[:7].replace("-", "") if len(stamp) >= 7 else "unknown"
        by_month.setdefault(month, []).append(rid)
    for month, ids in by_month.items():
        with (folder / f"runs-{month}.jsonl").open("a", encoding="utf-8") as handle:
            for rid in ids:
                handle.write(json.dumps({"run_id": rid, "archived_at": guard.now(), "run": runs[rid]},
                                        ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    for rid in old:
        del runs[rid]
    return len(old)


STATIC_WORLD_DIFF = 3.0


def static_world(before, after):
    """v17x: True when the world band of two views is pixel-identical within
    STATIC_WORLD_DIFF (mean absolute difference, working resolution)."""
    from sleep_vision import TOP, BOTTOM
    a, b = getattr(before, "image", None), getattr(after, "image", None)
    if a is None or b is None or a.shape != b.shape:
        return False
    return float(np.mean(cv2.absdiff(a[TOP:BOTTOM], b[TOP:BOTTOM]))) <= STATIC_WORLD_DIFF


class EngineBlocked(RuntimeError):
    """The checkpoint can be resumed after the reported obstacle is resolved.

    `recovery` (optional) tells the CMD host which bounded, no-person recovery
    is safe: "resume" (fixed wait, full re-verification, same cycle) or
    "reset_cycle" (fixed wait, archive the unfinished cycle exactly like a
    CMD restart, start a fresh 0/4 cycle). None keeps the original P stop.
    """
    recovery = None


def blocked(reason, recovery=None):
    exc = EngineBlocked(reason)
    exc.recovery = recovery
    return exc


class SkillFinished(Exception):
    """The user requested an orderly stop after recovering the blocked skill."""


class SkillCapReached(Exception):
    """The displayed 70% skill cap ends this CMD session without dismissing it."""


class FrameChanged(guard.GuardError):
    """Reobserve the frame. A completed gesture explicitly retains its spent attempt."""
    input_not_sent = True


class HumanIntervention(guard.GuardError):
    """Unexplained geometry/navigation: the CMD host owns the 120-second wait."""
    input_not_sent = True


# v25: only the up and down boundary stages count toward a lap.
DIRECTIONS = guard.DIRECTIONS
LAPS = guard.LAPS
# Start-point search: only the bottom edge (the old portrait search was left, down).
SEEK_DIRECTIONS = ("down",)
NAMES = {"up": "上", "right": "右", "down": "下", "left": "左"}
BODY = {"help", "candy"}
DROP = {"berry", "ingredient"}
PRIORITY = {"candy": 0, "help": 1, "berry": 2, "ingredient": 2}
# v13h (2026-11-26 user correction of the harvest strategy)
SWEEP_DROP_RADIUS = 500        # native px: drops counted as "around this helper"
PENDING_SWEEP_SECONDS = 90.0   # settle + re-locate budget after a main skill
SKILL_RESWEEP_LIMIT = 2        # v23b: full re-sweeps after a skill interrupted / followed one tap
SKILL_RESWEEP_SECONDS = 25.0   # v23b: a skill animation this soon after a finished sweep owes a redo
CANDY_FOLLOWUP_SECONDS = 15.0  # look for a help bubble hidden under a candy bubble
CANDY_FOLLOWUP_RADIUS = 260
# LRU sizes for re-projecting unlocated tracks. One cycle can hold a few dozen
# unconfirmed tracks; each cached source view is a few MB (bounded memory).
# v24h (運行流暢性 O5): 歷史快取 View 改採剝離 15.2 MB _preflight_static 與灰階副本之輕量結構，
# 並將上限調為 24（約 ~360 MB），避免長時間運行累積近 4 GB 私有記憶體造成 Swap 卡頓。
SOURCE_VIEW_CACHE = 24
REGISTRATION_CACHE = 64  # FullScreen v24e: 涵蓋錨點與預檢重用
# v24e (2026-12-05 工作三): 移動中幫手（含通用 helper 與轉身降級幫手）的動態重定位與落空補點容差。
WALKING_BUBBLE_RADIUS = 150
WALKING_BODY_RADIUS = 180
WALKING_DELTA_TOLERANCE = 60
WALKING_ISOLATION_RADIUS = 230
POST_TAP_WALKING_BUBBLE_RADIUS = 280
POST_TAP_WALKING_BODY_RADIUS = 320
# v24d (2026-12-04 18:13 夜景 STALE_FRAME 自主修復): 跨光線時段連續對位失敗達此上限之舊證據圖，
# 於同一時段不再每步重讀與跑 SIFT（換時段自動重置）。
UNLOCATED_REGISTER_MISS_LIMIT = 3
# v24o (2026-12-05 19:11 慢截圖／低幀率拖曳停穩保護 O10):
# Windows 閒置關閉顯示器後 MuMu 進入低幀率省電，單張截圖由 ~0.95s 增至 2.1～2.7s 且 Unity 拖曳
# 慣性煞停延後；僅於單張截圖 >= SLOW_CAPTURE_SECONDS 時啟用加長初始等待與有界停穩確認，
# 亮螢幕正常高速狀態（< 1.6s）完全不增加等待或截圖。
SLOW_CAPTURE_SECONDS = 1.6
VERTICAL_SWIPE_SETTLE_SLOW = 1.6
SWIPE_SETTLE_CHECK_WAIT = 0.25
SWIPE_SETTLE_MAX_CHECKS = 2
SWIPE_SETTLE_MAX_DX = 24.0
SWIPE_SETTLE_MAX_SCALE_DELTA = 0.015
SWIPE_SETTLE_MAX_REBOUND_DY = 25.0
# Observation pans toward a clipped helper's feet (see _check_feet).
FEET_PANS_PER_STAGE = 2
FEET_PANS_PER_CYCLE = 20   # _move halts any single key at 24 per cycle
# No-corridor re-observations before _move gives up (see _move).
NO_PATH_REOBSERVE = 3
# Camp return (see _return_home). At a view where Snorlax itself is identified
# but no helper yet, re-observe (no input) before dragging away; helpers walk
# around Snorlax. Reset whenever the camera actually moves.
HOME_HELPER_REOBSERVE = 4
# A pause/resume discards every camp-return coordinate (position, edges). Each
# resumed return search is a new bounded stage with fresh per-direction drag
# counters (still 24 each); at most this many searches per cycle.
HOME_RETURN_SEARCHES = 3
HOME_KEYS = ("home:",)
# Two consecutive drags whose displacement could not be measured: stop
# dragging, wait and re-observe with no input, then continue the same stage
# (its 24-drag limit still counts every attempt). Per stage key and cycle.
MOTION_RECOVERY_PER_STAGE = 2
MOTION_RECOVERY_WAIT = 1.5
# Observation pans toward an edge bubble (see _reframe_bubble). Stay below
# _move's per-cycle 24-gesture limit for this key, like FEET_PANS_PER_CYCLE.
REFRAME_PANS_PER_CYCLE = 20
REFRAME_PANS_PER_STAGE = 3   # v17z: per patrol direction stage (03:30 oscillation)
# v23 (user rule 2026-12-04): helpers hidden by a landscape HUD row. Native
# (x0, y0, x1, y1) of the 任務／睡眠票證／商店／下一個目標 row and of the top
# row (卡比獸能量列、研究階級膠囊、相機鈕), from geo.HUD_NATIVE.
HUD_ROW_BOTTOM = (1290, 1862, 2560, 2080)
HUD_ROW_TOP = (1290, 20, 2535, 468)
HUD_OWNER_UNCERTAIN = object()
HUD_REFRAME_PER_TARGET = 3
HUD_REFRAME_PER_STAGE = 6
HUD_REFRAME_PER_CYCLE = 18   # below _move's 24-drag stop for one key
# v32 (F.39): a higher bubble that was already on the planning frame, and that
# the planner itself just passed over before choosing a residual drop, cancels
# that drop at most once in this window. A newly appearing bubble always does.
FALLBACK_YIELD_SECONDS = 90.0
FALLBACK_YIELD_RADIUS = 240
# Evidence of a verified edge rebound kept for diagnosis (bounded).
EDGE_REBOUND_RECORDS = 8
# v26: a background-estimate camera change is overridden only when the masked
# full-frame map registration of the same two frames shows a well-supported
# identity (native px). Real pans / zooms move far more than this.
CAMERA_STILL_INLIERS = 24
CAMERA_STILL_SCALE = .006
CAMERA_STILL_SHIFT = 8.0


REENTRY_PAGES = {"TIMEZONE_NOTICE","NETWORK_NOTICE","GAME_TITLE","GAME_NOTICE_TITLE","GAME_UPDATE",
                 "COOK_SCREEN","NAP_ISLAND"}  # v15/v16f/v16h/v17m: back in camp -> zoom out + start point
GENERIC_NOTICES = {"GAME_NOTICE","GAME_NOTICE_TITLE","GAME_UPDATE","COOK_SCREEN","NAP_ISLAND"}
# v17u (user rule 2026-12-01): title-return error dialogs (001100 etc.) retry
# 2x, then a fixed 120 s no-input cooldown, then the budget is cleared once and
# the cycle repeats until the camp is back (budget reset there).
TITLE_ERROR_PAGES = {"GAME_NOTICE_TITLE", "NETWORK_NOTICE"}
TITLE_ERROR_ATTEMPTS = 2
TITLE_ERROR_COOLDOWN = 120.0
TITLE_ERROR_WAIT_STEP = 10.0
# v24k (2026-12-05 使用者定案): 錯誤代碼 001100 獨立事件人工操作判定規範。
# 連續兩次獨立 001100 錯誤事件於 60 秒（含）內出現，視為疑似另一台裝置登入造成之
# 登入衝突，不按 OK，立即進入既有固定 120 秒人工操作等待。
ERROR_001100_CODE = "001100"
ERROR_001100_WINDOW_SECONDS = 60.0
UNSUPPORTED_ZOOM_TRIES = 6
# v17x: consecutive 「背景無法對位」 steps before the self-rescue.
ALIGN_FAIL_RECOVER = 3
# v15 patrol: one valid still drag turns only where this cycle already confirmed
# the same boundary (two still drags) and the tracked position is within this
# many virtual px of it (AGENTS 14.5 as revised 2026-11-28).
VERIFIED_EDGE_TOLERANCE = 40.0
# Same-scene, same-camera boundary match tolerance in virtual pixels.
BOUNDARY_MATCH_TOLERANCE = 24.0
# v16e: our own menu / social pages stay "expected" this long after our last input.
SOCIAL_PAGE_WINDOW_SECONDS = 120.0
# v24 (#5 使用者定案): 取消 30 分鐘拒賣封鎖，未出售事件回營即刻釋放索引，不封鎖食材或幫手。
BAG_BLOCK_RETRY_SECONDS = 0.0
# v23d (2026-12-04 使用者定案): 辨識到 1 次地面食材彈回，或辨識到卡比獸等級下方
# 食材包包 800/800 滿額指示，即立即進入販售食材程序。
FULL_SEEN_SECONDS = 1800.0
GROUND_STUCK_LIMIT = 1
# v15: a lap stage that used all 24 drags redoes the start point instead of turning.
START_REINITS_PER_CYCLE = 2
# v17: balloons in native rows hidden by the virtual screen -> reframe hints.
HIDDEN_BAND_BUBBLES = True
# v17d: drops in the hidden native rows -> observed drops (drop recovery pans to them).
HIDDEN_BAND_DROPS = True
# v17f (user rule 2026-11-30 14:18): tap drops outside the virtual screen directly.
OFFSCREEN_DROP_TAPS = True
OFFSCREEN_TAPS_PER_SITE = 2
OFFSCREEN_TAPS_PER_STEP = 10
# v17: a different island must be read on this many consecutive camp steps
# (after the farthest view) before the program treats it as the current map.
ISLAND_CHANGE_CONFIRMATIONS = 3
AUTOMATIC_NOTICES = REENTRY_PAGES | GENERIC_NOTICES | {"RANK_UP", "RANK_UP_CARD", "SKILL_CAP_70"}
# v12: bounded, input-free look for a game-driven notice (Snorlax rank-up)
# before a non-camp screen is attributed to a person (≈ 6 × 0.8 s + captures).
AUTOMATIC_NOTICE_LOOKS = 6
RANK_UP_PAGES = ("RANK_UP", "RANK_UP_CARD")
# A normal rank-up needs 2 acknowledgements (banner + card). 6 in 10 minutes
# means the animation is looping; stop tapping and use bounded recovery.
RANK_UP_EXIT_LIMIT = 6
RANK_UP_WINDOW_SECONDS = 600.0
# v12g: optional camp reload via the bottom-left 寶可夢 page (2026-11-26 user
# correction: the 選單 open/close does not re-show unclaimed drops) at the start
# of a new cycle when the previous one left unconfirmed drops; at most once per
# 30 minutes. Mandatory page-return check afterwards (zoom_required).
MENU_REFRESH_MIN_INTERVAL = 1800.0


def green_scale_changed(first, second):
    """A page return may calibrate scale, never a map/actor offset alone."""
    if not first or not second:
        return False
    a, b = first["scale"], second["scale"]
    return ((a < .985 and b < .985 or a > 1.015 and b > 1.015)
            and abs(a - b) <= .01 and 0 < min(a, b))


def drop_reload_blocked(account, schedule):
    """Optional reloads never preempt a sale or an unfinished visit."""
    if schedule.get("receipt") or schedule.get("result") in ("RETURN_PENDING", "IN_PROGRESS"):
        return True
    rows = account.get("bag_events", {})
    for key in ("active_bag_event_id", "cmd_ingredient_blocked"):
        eid = account.get(key)
        if eid and not rows.get(eid, {}).get("resolved_at"):
            return True
    for row in rows.values():
        if row.get("resolved_at"):
            continue
        status = row.get("sale_submission_status")
        if row.get("sale_phase") or status in ("SUBMITTED", "SALE_UNCERTAIN") or (
                status != "CONFIRMED" and (row.get("sale_budget_reserved") or row.get("sale_intent_at"))):
            return True
    return False


def drop_reload_ready(session, runs, sid, stamp):
    """Carry only the optional previous-cycle drop refresh across processes.

    Called inside the existing state transaction, before archiving old runs.
    A real camera recovery has its own independent interlock.
    """
    key = "drop_reload_reserved_at"
    # Older builds may have run between two launches of this version.
    # Reconcile even a populated reservation with their more recent log.
    latest = session.get(key)
    invalid_time = (ValueError, TypeError, AttributeError, OverflowError)
    try:
        last = social.taipei(latest) if latest is not None else None
        now = social.taipei(stamp)
    except invalid_time:
        return False
    for prior in runs.values():
        if prior.get("session_id") != sid:
            continue
        cp = prior.get("cmd_checkpoint") or {}
        log = cp.get("pokemon_reload_log", [])
        if not isinstance(log, (tuple, list)):
            return False
        for item in (*log, cp.get("pokemon_reload")):
            if (not isinstance(item, dict) or item.get("camera")
                    or not str(item.get("reason", "")).startswith("上一循環留下 ")):
                continue
            try:
                started = social.taipei(item.get("started_at") or item.get("at"))
            except invalid_time:
                # Block only this optional refresh if no time can be proved.
                session.setdefault(key, stamp)
                return False
            if last is None or started > last:
                last = started
    if last is not None:
        session[key] = last.isoformat(timespec="microseconds" if last.microsecond % 1000 else "milliseconds")
    else:
        session[key] = None
    return last is None or (now - last).total_seconds() >= MENU_REFRESH_MIN_INTERVAL

SOCIAL_RECEIPTS = social.RECEIPTS
# v17: 灰褐洞窟 and 黃金舊發電廠 (panorama database, adaptive floor). The power
# plant is calibrated on panoramas only (sleep_vision.LIVE_UNVERIFIED_SCENES).
VERIFIED_SCENES = {"canyon", "cyan_grass", "taupe_hollow", "old_gold_plant", "greengrass_isle", "cyan_beach",
                   "snowdrop_tundra"}


def near(a, b, radius):
    return math.dist(a, b) <= radius


def clear_path(vision, view, path):
    # Both endpoints and the full interior must stay inside the eroded ground mask.
    a, b = path
    if not all(in_action(p) for p in (a,b)):
        return False
    intervals = max(1, math.ceil(math.dist(a, b) / 3))
    for i in range(intervals + 1):
        p = tuple(round(start + (end - start) * i / intervals) for start, end in zip(a, b))
        if not vision.ground(view, p):
            return False
    return True


def matching(target, targets, radius=22, body_tolerance=None):
    anchor = target.bubble if target.kind in BODY else target.point
    point_radius = body_tolerance if target.kind in BODY and body_tolerance is not None else radius * 1.5
    possible = [t for t in targets if t.kind == target.kind and t.label == target.label
                and near(anchor, t.bubble if t.kind in BODY else t.point, radius)
                and near(target.point, t.point, point_radius)]
    return possible[0] if len(possible) == 1 else None


def same_blocked_ingredient(target, before, first, last, probed=()):
    """A nearby residual is useful for tracking but cannot authorize a sale.

    Keep the wider ambiguity search. An overlapping pile can lose a unit
    without removing its remaining neighbour. Include masked observations as
    vetoes only, never as positive proof that the tapped ingredient stayed.
    """
    if target.kind != "ingredient":
        return False

    def other_in_pile(view, expected, extra=()):
        return any(t.kind == target.kind and t.label == target.label
                   and tuple(t.point) != tuple(expected.point)
                   and (near(t.point, target.point, 55) or near(t.point, expected.point, 55))
                   for t in (*view.targets, *getattr(view, "observed_drops", ()), *extra))

    if other_in_pile(before, target, probed):
        return False
    found = []
    for view in (first, last):
        hit = matching(target, view.targets, 55)
        if hit is None or not near(target.point, hit.point, 22) or other_in_pile(view, hit):
            return False
        found.append(hit)
    return near(found[0].point, found[1].point, 22)


def bubble_gone_after(frame, after, center):
    """The tapped balloon's patch no longer shows a balloon in the latest frame."""
    return isinstance(after, np.ndarray) and bubble_patch_cleared(frame, (after,), center)


def bubble_patch_cleared(frame, afters, center):
    """Use the size of a far-camera symbol, independent of landscape width."""
    if not isinstance(frame, np.ndarray) or not afters or center is None:
        return False
    x, y = center
    # FullScreen: a 31–32 work-pixel balloon is ~78 virtual pixels wide.
    # A radius of 103 (canvas width / 45) diluted true white ink to 9%.
    radius = 28
    if (x < radius or y < radius or x + radius > frame.shape[1] or y + radius > frame.shape[0]
            or any(not isinstance(img, np.ndarray) or img.shape != frame.shape for img in afters)):
        return False
    roi = np.s_[y-radius:y+radius, x-radius:x+radius]
    before = frame[roi].min(axis=2) > 218
    if before.size == 0 or before.mean() < .15:
        return False
    return all(np.count_nonzero(before & (image[roi].min(axis=2) > 210)) < .28 * before.sum()
               for image in afters)


def bubble_near(target, view):
    """The balloon can bob or follow a walking helper while the torso turns."""
    return any(t.kind == target.kind and t.bubble and near(t.bubble, target.bubble, 108)
               for t in view.targets) or any(
        kind == target.kind and near(point, target.bubble, 108)
        for kind, point, _ in getattr(view, "reframe_bubbles", ()))


def bubble_present(target, view):
    matches = [t for t in view.targets if t.kind == target.kind and t.label == target.label
               and t.bubble and near(t.bubble, target.bubble, 108)
               and (near(t.point, target.point, 180) or
                    (near(t.bubble, target.bubble, 60) and near(t.point, target.point, 240)))]
    return matches[0] if len(matches) == 1 else None


def walking_bubble_present(target, before, view):
    """v24e (工作三): 辨識點擊落空後繼續移動（或轉身降級為通用 helper）的原氣泡，防止誤判為 UNKNOWN 或氣泡已消失。

    先沿用嚴格的 bubble_present；未命中時僅在目標範圍內恰有一顆相容標籤的同類氣泡、
    且點擊前畫面該目的地附近不存在其他同類氣泡（防相鄰個體錯換）時才回傳該移動後氣泡。
    """
    strict = bubble_present(target, view)
    if strict is not None:
        return strict
    if target.kind not in BODY or target.bubble is None or not getattr(view, "camp", False):
        return None
    before_targets = getattr(before, "targets", ()) if before is not None else ()
    same_kind_after = [t for t in view.targets if t.kind == target.kind and t.bubble is not None]
    candidates = [
        t for t in same_kind_after
        if (t.label == target.label or "helper" in (t.label, target.label))
        and near(t.bubble, target.bubble, POST_TAP_WALKING_BUBBLE_RADIUS)
        and near(t.point, target.point, POST_TAP_WALKING_BODY_RADIUS)
        and not any(
            o != target and o.kind == target.kind and o.bubble is not None and near(o.bubble, t.bubble, 160)
            for o in before_targets
        )
    ]
    if len(candidates) != 1:
        return None
    cand = candidates[0]
    if any(other is not cand and near(other.bubble, cand.bubble, 180) for other in same_kind_after):
        return None
    return cand


class Engine:
    """Caller holds both guard.input_locks for start, all steps and suspend."""

    def __init__(self, vision, io, *, state_edit=None, state_read=None,
                 profile=guard.PROFILE, account=guard.ACCOUNT, events=None, clock=time.monotonic, auto_zoom=None):
        self.vision, self.io = vision, io
        self.observations = None
        self._dynamic_rows = None
        if getattr(io,"helper_observations",False) is True:
            from sleep_observations import Observations
            self.observations = Observations(io)
        if events is None:
            from sleep_events import EventReader
            events = EventReader()
        self.events = events
        base_edit, base_read = state_edit or guard.state_edit, state_read or guard.state_read
        # v17q: time spent on the authoritative state file and on recognition,
        # reported per step in summary.txt (efficiency measurements).
        self.state_seconds = 0.0
        self.history_seconds = 0.0
        self.vision_seconds = 0.0

        @contextmanager
        def timed_edit(*args, **kwargs):
            started = time.perf_counter()
            try:
                with base_edit(*args, **kwargs) as state:
                    yield state
            finally:
                self.state_seconds += time.perf_counter() - started

        def timed_read(*args, **kwargs):
            started = time.perf_counter()
            try:
                return base_read(*args, **kwargs)
            finally:
                self.state_seconds += time.perf_counter() - started
        self.edit, self.read = timed_edit, timed_read
        self._active_journal = None
        if self.observations is not None and state_edit is None and state_read is None:
            from sleep_active import ActiveJournal
            self._active_journal = ActiveJournal()
        self.profile, self.account = profile, account
        self.session_id = self.cycle_id = None
        self.token = uuid.uuid4().hex
        # One Engine is shared by all cycles and P/resume in this CMD process.
        self.clock = clock
        self.patrol_elapsed = 0.0
        self.patrol_since = None
        self.social_done = False
        self.social_watch = None
        self.social_images = []
        self.social_replayed = set()
        self.capture_number = 0
        self.rules = guard.rules()
        self.own_trigger = ""
        self.sale_flow = None
        self._auto_zoom = auto_zoom
        self.zoom_pending = self.auto_zoom
        self.force_zoom_pinch = False
        self.boundary_views = {}
        self.unlocated_misses = {}
        self._preflight_anchor = None
        self.drop_references = {}
        from sleep_history import GreenHistory
        self.green_history = GreenHistory()
        self._history_lookup_depth = 0
        self.registrations = {}
        self.bubble_clearance = {}
        self.io.before_swipe = self.before_swipe
        self.io.before_harvest = self.before_harvest
        self.io.before_sweep = self.before_sweep
        self.planned_swipe_view = None
        self.planned_target = None
        self.harvest_observation = None
        self.alternate_touch = False
        self.observation_swipe = False
        self.swipe_priority = 3
        self.deferred_view = None
        self.deferred_reason = ""
        self.walking_target = None
        self.skill_started = None
        self.skill_return = False
        self.recent_view = None
        self.captured_at = 0.0
        self.camp_hint_until = 0.0
        self.start_recovery = {}
        # v24k: 錯誤代碼 001100 獨立事件追蹤狀態（與通用 screen_recovery.attempts 隔離）
        self.error_001100_state = {
            "active": False,
            "active_exempt": False,
            "first_at": None,
            "count": 0,
            "last_confirmed_at": None,
            "reenter_attempted": False,
            "manual_wait_pending": False,
        }
        self.rank_up_exits = deque()
        self.last_menu_refresh = float("-inf")
        self.pending_sweep = None
        self.last_help_sweep = None   # v23b: last finished help sweep (redo after a late skill)
        self.candy_followup = None
        self.observation_baseline = None
        self.latest_observation = None
        self.own_transition_pending = False
        self.step_expected_transition = False
        self.baseline_input_serial = getattr(io, "input_serial", None)
        self.latest_input_serial = self.baseline_input_serial

    def _active_elapsed(self):
        """Active patrol seconds of this launch (P pauses and manual waits excluded)."""
        return self.patrol_elapsed + (self.clock() - self.patrol_since if self.patrol_since is not None else 0.0)

    def _social_due(self, frame1, first, frame, view, account):
        """Only dispatch at the safe point after skill, drops and feet checks."""
        now = guard.now()
        if not social.ready(account.get("social_schedule", {}), now):
            return None
        if not (first.camp and view.camp and self._collect_stationary(first, view)):
            return None
        with self._update() as (run, cp, owner, _):
            slot = social.begin(owner, now)
            if run.get("social_result"):
                run.setdefault("social_history", []).append(run["social_result"])
            run.update(social_due=True, social_result=None, social_slot=slot)
            run.pop("social_interruption", None)
            cp.pop("social_ticket_gate", None)
            cp.update(social_phase="START", social_opened_at=None, social_cleanup=False)
        self._record_screen(f"社群研究到期 {slot}，已完成當前收穫，準備進入選單")
        return self._social(frame1, first, frame, view, run, cp)

    def _complete_social(self, frame):
        proof = self.io.evidence(frame, "social-camp-verified")
        with self._update() as (run, cp, owner, _):
            state = social.complete(owner, guard.now(), proof)
            cp.update(social_phase="FINISHED", wait_stage={})
            run["social_due"] = False
        self.social_done = True
        return (f"社群研究 {state['last_success_slot']} 已完成 {state['result']}，"
                f"已核對營地與預設鏡頭，下個固定時段 {state['next_slot']}")

    @property
    def auto_zoom(self):
        return bool(self._auto_zoom or (getattr(getattr(self.io, "adapter", None), "landscape", False) and hasattr(self.io, "native_for") and hasattr(self.io, "input_serial")))

    def reset_pending_cycle(self, reason="CMD_RESTART_RESET"):
        """Archive any unfinished patrol cycle on fresh CMD launch while preserving history and account sale budgets."""
        if self.cycle_id:
            return None
        stamp = guard.now()
        cleared = None
        with self.edit() as state:
            sessions = state["sessions"]
            candidates = [sid for sid, s in sessions.items()
                          if s["target_profile"] == self.profile and s["target_account"] == self.account]
            if len(candidates) > 1:
                raise EngineBlocked("存在多個相符工作階段，請核對權威進度")
            if not candidates:
                return None
            session = sessions[candidates[0]]
            if session.get("active_run") and session.get("controller") != "CMD":
                raise EngineBlocked("LOCK_HELD：先前的工作階段仍持有輸入權")
            pending = session.get("pending_cycle_run")
            if pending:
                run = state["runs"].get(pending)
                if run and not run.get("completed_at") and run.get("status") != "COMPLETED":
                    run["status"] = "ABORTED"
                    run["stop_reason"] = reason
                    run["ended_at"] = stamp
                    run["cmd_owner"] = None
                    cp = run.get("cmd_checkpoint")
                    if isinstance(cp, dict) and cp.get("manual_recovery") and cp["manual_recovery"].get("phase") != "COMPLETED":
                        cp["manual_recovery"].update(phase="RESET_ON_RESTART", reset_at=stamp)
                cleared = pending
            session["pending_cycle_run"] = None
            session["active_run"] = None
            session["pause_reason"] = None
            if session.get("status") == "PAUSED":
                session["status"] = "IDLE"
        self.recent_view = self.observation_baseline = None
        self.zoom_pending = self.auto_zoom
        return cleared

    def _clear_page_transients(self):
        """No frame or page-owned authority survives entry into a segment.

        Keep the independent 001100/rank budgets, calibrations and all journal
        evidence. A real host relaunch can be reported just before start().
        """
        # Only an anchor to a diagnostic record survives an uninterrupted
        # auto-wait. Never carry a frame, a tap, or a page reservation.
        self._skill_zoom_token=vars(self).get("_skill_zoom_resume")
        self._skill_zoom_resume=self._skill_zoom_waiting=self._confirm_skill_zoom=None
        self._seek_token=self._seek_probe=self._confirm_seek_zoom=None
        self.recent_view = self.latest_observation = self.observation_baseline = None
        self._checked_camp = self._capture_reuse_ref = self._preflight_anchor = None
        self.planned_swipe_view = self.planned_target = self.harvest_observation = None
        self.walking_target = self.deferred_view = self.candy_followup = None
        self.last_help_sweep = self.swipe_ignore_hud_target = None
        self.away_page = self.camp_return_reason = self.notice_pending = None
        self.away_streak = 0
        self.own_transition_pending = self.step_expected_transition = False
        self.baseline_input_serial = self.latest_input_serial = getattr(self.io, "input_serial", None)
        self.registrations.clear()
        self.bubble_clearance.clear()
        self.start_recovery = {k: v for k, v in self.start_recovery.items() if k == "game_reentry"}
        # Drop the exact-frame memo and native mapping before a fresh capture.
        # Reference assets and receipt evidence have their own lifetimes.
        for name in ("_inspection_key", "_inspection_view", "_lighting_reference"):
            if hasattr(self.vision, name):
                setattr(self.vision, name, None)
        if hasattr(self.io, "natives") and hasattr(self.io, "last_native"):
            self.io.natives.clear()
            self.io.frames.clear()
            self.io.last_native = None
        if self.sale_flow is not None:
            self.sale_flow.live_commit = None  # uncertain submission requires journal audit

    def _reconcile_page_checkpoint(self, cp, camp, notice):
        """Rebuild page ownership from the new scene, never from an old tap."""
        intent = cp.get("intent") or {}
        if intent.get("kind") == "help" and intent.get("status") == "PLANNED" and not cp.get("pending_sweep"):
            # A crash can occur between ADB and the acknowledgement write.
            # No claim of submission and no automatic second body tap.
            cp["pending_sweep"] = {"track": intent.get("track"), "redo_reason": "幫忙點擊送達未確認"}
        self._defer_sweep(cp, "跨執行段，未核實的連點不重送")
        self.pending_sweep = None
        recovery = cp.pop("screen_recovery", None) or {}
        if not camp and notice and recovery:
            # Keep retry/cooldown accounting, but not the previous button,
            # page, or expectation that a tap is still in flight.
            counters = {k: recovery[k] for k in ("attempts", "cooldown_until", "cooldowns")
                        if k in recovery}
            if counters:
                cp["screen_recovery"] = counters
        reload_pending = cp.pop("pokemon_reload", None)
        for key in ("camera_candidate", "camera_return", "wait_stage"):
            cp.pop(key, None)
        cp.update(wait_stage={}, intent=None)
        if reload_pending:
            # An actual Pokémon page will be re-read by _interruptions. At
            # camp, verify the camera instead of replaying OPEN or PAGE.
            cp["zoom_required"] = True
            self.zoom_pending = True
        reentry = cp.pop("game_reentry", None)
        if camp and (reentry or self.start_recovery.get("game_reentry")):
            # Preserve any owed sale/receipt reconciliation, not the previous
            # transition. _reentry_camp still requires two live camp frames.
            cp["game_reentry"] = {"phase": "CAMP", "at": guard.now(), "reason": "重新辨識已回營"}
        return bool(reload_pending)

    def start(self):
        if self.cycle_id:
            return "循環已啟動"
        self.social_replayed.clear()
        self._clear_page_transients()
        info = guard.rules()
        if info["sha256"] != self.rules["sha256"]:
            raise EngineBlocked("RULES_CHANGED：請重新啟動 CMD 載入新規則")
        frame, initial = self._capture()
        if getattr(initial, "scene_status", None) == "UNSUPPORTED_CAMP_SCENE":
            from sleep_field import observation_only
            observation_only(self,frame,initial)
            raise EngineBlocked("UNSUPPORTED_CAMP_SCENE：目前營地地形尚未通過此辨識器校準，已停止輸入")
        if getattr(initial, "camp", False):
            self.unsupported_zoom_tries = 0
        # Fresh launches archive patrol progress. Recover an outstanding receipt
        # on its own page only when a specific exit was actually recognised.
        recovering_social = recovering_sale = False
        if not initial.camp and getattr(getattr(self.io, "adapter", None), "landscape", False):
            recovering_sale = bool(Engine._journalled_sale(self.read()["accounts"][self.account]))
        if not initial.camp and not recovering_sale and hasattr(self.events, "social"):
            prior = self.read()["accounts"][self.account].get("social_schedule", {})
            if prior.get("receipt"):
                exit_step = self.events.social(frame, "EXIT_PREVIOUS", camp_ready=False)
                recovering_social = exit_step.kind == "TAP" and bool(exit_step.point)
        protected_page = recovering_social or recovering_sale
        notice = self._notice(frame, outside_camp=not initial.camp, allow_generic=not protected_page,
                              sale_safe=protected_page)
        if notice or not initial.camp or self.start_recovery.get("game_reentry"):
            state = self.read()
            sessions = [s for s in state["sessions"].values()
                        if s["target_profile"] == self.profile and s["target_account"] == self.account]
            if len(sessions) > 1 or any(s.get("active_run") and s.get("controller") != "CMD" for s in sessions):
                raise EngineBlocked("工作階段未能確認，無法開始巡場")
            if notice and notice.kind=="STOP_CAP":
                self.io.wait(.30)
                frame,initial = self._capture()
                confirmation = self._notice(frame)
                if confirmation and confirmation.kind=="STOP_CAP" and confirmation.result==notice.result:
                    self._stop_at_cap(frame,confirmation)
                notice = confirmation
            if not protected_page and not any(s.get("pending_cycle_run") for s in sessions):
                if not notice and not initial.camp:
                    self._observe_bag_space(frame)
                frame,initial = self._recover_before_cycle(frame,initial)
        camp = initial.camp
        if not camp and not notice:
            self._observe_bag_space(frame)
        stamp = guard.now()
        with self.edit() as state:
            account = state["accounts"][self.account]
            sessions = state["sessions"]
            candidates = [sid for sid, s in sessions.items()
                          if s["target_profile"] == self.profile and s["target_account"] == self.account]
            if len(candidates) > 1:
                raise EngineBlocked("存在多個相符工作階段，請核對權威進度")
            sid = candidates[0] if candidates else "poco-usb-cmd"
            session = sessions.setdefault(sid, {"target_profile": self.profile,
                "target_account": self.account, "trigger_count": 0, "start_at": stamp})
            if session.get("active_run") and session.get("controller") != "CMD":
                raise EngineBlocked("LOCK_HELD：先前的工作階段仍持有輸入權")
            pending = session.get("pending_cycle_run")
            new_cycle = not pending
            refresh_due = drop_reload_ready(session, state["runs"], sid, stamp)
            history = None
            if pending:
                run = state["runs"].get(pending)
                if (not run or run["session_id"] != sid or run["purpose"] != "patrol"
                        or run.get("completed_at") or run["status"] == "COMPLETED"
                        or run["trigger_count"] != session["trigger_count"]):
                    raise EngineBlocked("未完成循環與啟動計數不一致")
                cycle_scene = self._cycle_scene_key(run)
                if not self.zoom_pending and self._scene_changed({"scene_key":cycle_scene}, initial):
                    # v17: the island was changed by hand while the program was
                    # paused or stopped. Recognise the current map after the
                    # farthest view (_step_once) and keep running.
                    cycle_scene = None
                history = run
            else:
                if not camp and not protected_page:
                    raise EngineBlocked("UNKNOWN_SCREEN：請在營地主畫面開始新循環")
                pending = "cmd-" + stamp[:19].replace("-", "").replace(":", "").replace("T", "-") + "-" + uuid.uuid4().hex[:8]
                count = session["trigger_count"] + 1
                run = {"run_id": pending, "cycle_id": pending, "session_id": sid, "purpose": "patrol",
                       "trigger_count": count, "social_result": None,
                       "direction_stages": [], "completed_laps": 0, "lap_evidence": [], "attempts": {},
                       "started_at": stamp, "completed_at": None}
                # v16b: decided after the farthest view when a zoom is still pending.
                cycle_scene = None if self.zoom_pending else self._scene_key(initial)
                previous = state["runs"].get(session.get("last_run"), {})
                old = previous.get("cmd_checkpoint", {})
                if previous.get("status") == "COMPLETED":
                    history = previous
                    source_cycle = previous.get("cycle_id") or previous.get("run_id") or session.get("last_run")
                    # A new cycle resets its patrol, not an unresolved item.
                    run["cmd_checkpoint"] = {
                        "station_seeds": copy.deepcopy(old.get("vertical_calibration",{})),
                        "pending_drops": [copy.deepcopy(t) for t in old.get("pending_drops", []) if t["state"] == "SEEN"],
                        "deferred_collection": copy.deepcopy(old.get("deferred_collection", [])[-12:]),
                        "tracks": [dict(copy.deepcopy(t), carried_from=t.get("carried_from",source_cycle))
                            for t in old.get("tracks", []) if t["kind"] in DROP and
                            t["state"] in ("PENDING","UNKNOWN","PRESENT") and not t.get("superseded_by_spawn")]}
                state["runs"][pending] = run
                session["trigger_count"] = count
            archive_old_runs(state, keep={pending})
            if session.get("controller") != "CMD":
                session.setdefault("migration_history", []).append({"at": stamp, "previous_schedule": session.get("schedule"),
                    "previous_parameters": session.get("parameters"), "previous_authorization": session.get("authorization")})
            params = {**session.get("parameters", {}), "interval_seconds": 0, "laps": LAPS,
                      "social_hours_taipei": list(social.HOURS),
                      "patrol_directions": list(DIRECTIONS),
                      "schedule_mode": "continuous", "run_timeout_seconds": None}
            if getattr(self,"observations",None) is not None and getattr(self.io.adapter,"landscape",False):
                params["vertical_route"]=["CENTER","TOP","CENTER","BOTTOM","CENTER"]
                params["station_visits"]=17
            for legacy in ("social_after_active_seconds", "social_max_per_launch", "social_repeat_every_active_seconds"):
                params.pop(legacy, None)
            params.pop("social_every_triggers", None)
            params.pop("social_interval_seconds", None)
            params.pop("preserve_phone_timezone", None)
            session.update(authorization="CMD 主動啟動／續作本機 USB 連續巡場，P 暫停，Q 停止。",
                           controller="CMD", cmd_session_owner=self.token, rules=info, interval=0, parameters=params,
                           schedule={"controller": "CMD", "mode": "continuous", "interval_seconds": 0, "next_trigger": None},
                           status="ACTIVE", pause_reason=None, active_run=pending, pending_cycle_run=pending,
                           last_run=pending, next_due_at=None)
            run.update(status="ACTIVE", segment_index=run.get("segment_index", 0) + 1, segment_started_at=stamp,
                       cmd_owner=self.token, rules=info, parameters=params, timeout_seconds=None)
            run.pop("ended_at", None)
            run.pop("stop_reason", None)
            cp = run.setdefault("cmd_checkpoint", {})
            if getattr(getattr(self.io, "adapter", None), "landscape", False):
                # Superseded portrait checkpoints cannot authorize a special
                # skill retry or stop a FullScreen service after a bag sale.
                cp.pop("stop_after_skill", None)
                cp.pop("retry_event", None)
            # Preserve the original cycle's scene, including UNKNOWN. A fresh
            # camp image must not retroactively validate old patrol evidence.
            cp["scene_key"] = cycle_scene
            observed_scene = self._scene_key(initial)
            cp["scene_verification"] = {"expected":cycle_scene, "observed":observed_scene,
                "result":"MATCH" if cycle_scene and cycle_scene == observed_scene else "UNKNOWN"}
            interrupted_reload = self._reconcile_page_checkpoint(cp, camp, notice)
            if getattr(getattr(self.io, "adapter", None), "landscape", False):
                for b_key in ("active_bag_event_id", "cmd_ingredient_blocked"):
                    b_eid = account.get(b_key)
                    b_ev = account.get("bag_events", {}).get(b_eid or "") if b_eid else None
                    if (isinstance(b_ev, dict) and b_ev.get("sale_phase")
                            and not b_ev.get("sale_budget_reserved")
                            and b_ev.get("sale_submission_status") == "NOT_SUBMITTED"):
                        b_ev["resumed_verify_space"] = True
                        if camp and b_ev.get("sale_phase") not in ("DISMISS", "OPEN", "RETURN"):
                            b_ev.update(sale_phase="OPEN", sale_item=None, expected_quantity=None,
                                        capacity_wait_looks=0, return_path=[])
            cp.setdefault("seek", SEEK_DIRECTIONS[0] if not (run["completed_laps"] or run["direction_stages"]) else None)
            cp.setdefault("tracks", [])
            cp.setdefault("pending_drops", [])
            schedule = social.tick(account, stamp)
            cp.setdefault("social_phase", "FINISHED" if run.get("social_result") else "START")
            if schedule.get("receipt"):
                # A confirmed visit survives even a fresh cycle. Only return/verify.
                run.update(social_due=not camp, social_result=schedule["receipt"], social_slot=schedule["last_attempt_slot"])
                cp.update(social_process=self.token, social_cleanup=False,
                          social_phase="FINISHED" if camp else "EXIT_PREVIOUS")
                if camp:
                    self._mark_camp_return(cp, "社群研究中斷後回營")
            elif (cp.get("social_phase")=="VERIFY_INTERRUPTED" or not run.get("social_result") and
                    (run.get("social_interruption",{}).get("result")=="UNCONFIRMED" or
                     cp.get("game_reentry") and cp.get("social_opened_at") and run.get("social_due"))):
                # A positive receipt is still owed; even a new process may
                # only observe the already-open page, never re-enter it.
                cp["social_process"] = self.token
                cp["social_phase"] = "VERIFY_INTERRUPTED"
                run["social_due"] = True
            elif cp.get("social_process") != self.token:
                # On a fresh launch, close a prior process's open visit without
                # entering research again. Its timestamps remain history only.
                cleanup = not camp and cp["social_phase"] not in ("START", "FINISHED")
                cp.update(social_phase="EXIT_PREVIOUS" if cleanup else "START",
                          social_cleanup=cleanup, social_process=self.token)
                run["social_due"] = cleanup
            cp.pop("blocker", None)
            cp.pop("collection_hold", None)
            if (new_cycle and refresh_due and getattr(self.io, "pokemon_reload_enabled", False)
                    and camp and not protected_page
                    and not getattr(getattr(self.io, "adapter", None), "landscape", False)
                    and "greengrass_isle" not in (cycle_scene, observed_scene)
                    and (observed_scene or not getattr(getattr(self.io, "adapter", None), "landscape", False))
                    and not drop_reload_blocked(account, schedule)
                    and run["completed_laps"] == 0
                    and not run["direction_stages"] and not interrupted_reload
                    and self.clock() - self.last_menu_refresh >= MENU_REFRESH_MIN_INTERVAL):
                carried = [t for t in cp["tracks"] if t.get("carried_from") and t["kind"] in DROP
                           and t.get("state") in ("PENDING", "UNKNOWN", "PRESENT")] + list(cp["pending_drops"])
                if carried or cp.get("deferred_collection"):
                    cp["pokemon_reload"] = {"phase": "OPEN", "at": stamp,
                                          "reason": f"上一循環留下 {len(carried)} 個未確認回收的掉落物／"
                                                    f"{len(cp.get('deferred_collection', []))} 處待複查"}
                    session["drop_reload_reserved_at"] = stamp
                    self.last_menu_refresh = self.clock()
            if cp.get("manual_recovery") and cp["manual_recovery"].get("phase") != "COMPLETED":
                cp["manual_recovery"].update(phase="EXPLICIT_RESUME", resumed_at=stamp)
            # A user may have panned while execution was suspended. Never carry a
            # first stationary swipe or an old screen/world coordinate across it.
            cp.update(still=0, unknown=0, last_start=None, position=[0, 0], home_position=None,
                      frame_changes=0, edges={}, home_search_index=0)
            cp.pop("home_helper_wait", None)
            if cp.get("station_route"):
                import sleep_station_route as stations
                stations.discard_positions(cp)
            # A fully re-verified new segment gets a fresh no-input
            # re-observation budget; drag attempt counters are kept (14.6).
            cp.pop("motion_recovery", None)
            home_note = ""
            old_home = {k: n for k, n in run["attempts"].items() if k.startswith(HOME_KEYS)}
            if run["completed_laps"] == LAPS and old_home:
                # Those camp-return drag counters measured edges in the
                # coordinate frame discarded just above. Patrol stages and
                # their counters are untouched (AGENTS 14.6).
                searches = run.setdefault("home_searches", [])
                if len(searches) + 1 < HOME_RETURN_SEARCHES:
                    searches.append({"ended_at": stamp, "attempts": old_home})
                    for k in old_home:
                        run["attempts"].pop(k)
                    home_note = (f"；返回營地中央的舊座標已失效，改以新座標重新搜尋"
                                 f"（第 {len(searches) + 1}/{HOME_RETURN_SEARCHES} 次，每方向仍限 24 次拖曳）")
            for track in cp["tracks"] + cp["pending_drops"]:
                if track.get("state") in ("UNKNOWN", "PENDING", "PRESENT", "SEEN"):
                    track["unlocated"] = True
            for owner in cp.get("feet_owners", {}).values():
                owner["unlocated"] = True
            for site in cp.get("bubble_reframe", {}).get("sites", []):
                site["unlocated"] = True
            if cp.get("stage_drop_recovery", {}).get("version") != 2:
                old_recovery = history.get("cmd_checkpoint", {}).get("stage_drop_recovery", {}) if history else {}
                recovery = self._recover_stage_drops(history, cp) if history and old_recovery.get("version") != 2 else {"status":"CURRENT"}
                cp["stage_drop_recovery"] = dict(recovery, version=2)
            cp["latest_evidence"] = self.io.evidence(frame, "cycle-start") if camp else cp.get("latest_evidence")
        self.session_id, self.cycle_id = sid, pending
        self.social_watch = (cp.get("social_opened_at") if run.get("social_due") and not run.get("social_result")
                             and cp["social_phase"] in ("RESULT","RESULT_RETRY","VERIFY_INTERRUPTED") else None)
        self.start_recovery = {}
        if self.patrol_since is None:
            self.patrol_since = self.clock()
        self.own_trigger = ""
        self.observation_baseline = (frame, initial)
        self.baseline_input_serial = self.latest_input_serial
        if camp and initial.targets:
            self.recent_view = self.captured_at, frame, initial
        return f"循環 {run['trigger_count']}，已完成 {run['completed_laps']}/{LAPS} 圈{home_note}"

    @staticmethod
    def _scene_key(view):
        key = getattr(view, "scene_key", None)
        return key if getattr(view, "camp", False) and key in VERIFIED_SCENES else None

    def _cycle_scene_key(self, run):
        cp = run.get("cmd_checkpoint", {})
        if "scene_key" in cp:
            return cp["scene_key"] if cp["scene_key"] in VERIFIED_SCENES else None
        paths = [cp.get("latest_evidence")]
        stages = run.get("direction_stages", [])
        if stages:
            paths.extend(reversed(stages[-1].get("evidence", [])))
        for path in dict.fromkeys(p for p in paths if p):
            source = self._source_view(path)
            key = self._scene_key(source)
            if key:
                return key
        return None

    def _scene_changed(self, cp, view):
        old, current = cp.get("scene_key"), self._scene_key(view)
        return bool(old in VERIFIED_SCENES and current and old != current)

    def _guard_scene(self, cp, view):
        """v17 (user rule 2026-11-30): changing island is always a manual action.
        The program only recognises which map it is on now and keeps running:
        after ISLAND_CHANGE_CONFIRMATIONS consecutive camp steps reading the
        other island (lighting never changes the island key), positions and
        drop memories of the old map are discarded and the current lap restarts
        from the default camera and a new bottom-edge search. Returns True
        when the switch was applied in this step."""
        if not self._scene_changed(cp, view):
            self.island_change_votes = 0
            return False
        old, current = cp.get("scene_key"), self._scene_key(view)
        self.island_change_votes = getattr(self, "island_change_votes", 0) + 1
        if self.island_change_votes < ISLAND_CHANGE_CONFIRMATIONS:
            return False
        self.island_change_votes = 0
        with self._update() as (_, checkpoint, __, ___):
            checkpoint["scene_key"] = current
            checkpoint["scene_verification"] = {"expected": current, "observed": current, "result": "ISLAND_CHANGED"}
            checkpoint.setdefault("island_changes", []).append({"from": old, "to": current, "at": guard.now()})
            checkpoint["island_changes"] = checkpoint["island_changes"][-10:]
            checkpoint["tracks"], checkpoint["pending_drops"] = [], []
            checkpoint.pop("bubble_reframe", None)
            checkpoint.pop("lap_far_reference", None)
            checkpoint.pop("lap_far_checked", None)
            if checkpoint.get("station_route"):
                # Keep all completed visits as history, but do not mix
                # partial stages across two actual research environments.
                checkpoint.setdefault("superseded_station_routes",[]).append(checkpoint.pop("station_route"))
                checkpoint.pop("station_seeds",None)
                checkpoint.pop("lower_obstruction",None)
            # A coordinate, swipe gain or edge image belongs to its scene.
            for field in ("pan_gain", "vertical_calibration", "edge_evidence", "last_vertical_path",
                          "station_watch","station_reset","field_binding","island_observations","field_check"):
                checkpoint.pop(field, None)
            checkpoint.update(position=[0, 0], edges={}, home_position=None)
        cp["scene_key"] = current
        if not self.restart_lap_from_start(f"偵測到地圖由 {old} 換成 {current}（人工換島），以新地圖繼續巡場"):
            self.zoom_pending = True
        return True

    def _expire_bag_blocks(self, account):
        """v17z: a full-bag event that sold nothing (skipped, hourly cap, older
        records) stops blocking after BAG_BLOCK_RETRY_SECONDS, so ingredients are
        tried again and a still-full bag opens a new event (and a new sale)."""
        if not self.cycle_id:
            return False
        now = datetime.now(guard.TZ)
        expired = []
        for key in ("cmd_ingredient_blocked", "active_bag_event_id"):
            event = account.get("bag_events", {}).get(account.get(key) or "", {})
            if not event or event.get("sale_phase") or event.get("sale_budget_reserved"):
                continue
            stamp = event.get("blocked_since") or event.get("last_seen_at") or event.get("opened_at")
            try:
                age = (now - datetime.fromisoformat(stamp)).total_seconds()
            except (TypeError, ValueError):
                age = BAG_BLOCK_RETRY_SECONDS
            if age >= BAG_BLOCK_RETRY_SECONDS:
                expired.append(key)
        if not expired:
            return False
        with self._update() as (_, __, current, ___):
            for key in expired:
                eid = current.get(key)
                if eid and eid in current.get("bag_events", {}):
                    current["bag_events"][eid].update(resolution_status="EXPIRED", resolved_at=guard.now())
                current[key] = None
        if BAG_BLOCK_RETRY_SECONDS <= 0:
            self._record_screen("已依 v24 規則解除先前未出售滿包事件的封鎖，重新嘗試收取食材")
        else:
            self._record_screen(f"滿包事件已超過 {BAG_BLOCK_RETRY_SECONDS/60:.0f} 分鐘未出售，解除封鎖，重新嘗試收取食材")
        return True

    def _observe_bag_space(self, frame):
        account = self.read()["accounts"].get(self.account, {})
        active = [account.get("bag_events", {}).get(account.get(key), {})
                  for key in ("active_bag_event_id","cmd_ingredient_blocked")]
        if any(e.get("sale_phase") not in (None,"MANUAL_REQUIRED") for e in active):
            return
        if not (account.get("active_bag_event_id") or account.get("cmd_ingredient_blocked")):
            return
        capacity = self.events.bag_space(frame)
        if not capacity:
            return
        self.io.wait(0.5)
        second = self.io.capture()
        if self.events.bag_space(second) != capacity:
            return
        if capacity[0] >= capacity[1]:
            # v17z: the sorted sale handles a full bag; never wait for P here.
            return
        proof = self.io.evidence(second, "ingredient-space")
        with self.edit() as state:
            account = state["accounts"][self.account]
            for key in ("cmd_ingredient_blocked", "active_bag_event_id"):
                event_id = account.get(key)
                if not event_id:
                    continue
                event = account.get("bag_events", {}).get(event_id)
                if event is None:
                    raise EngineBlocked("背包事件索引缺失，已保留原額度")
                event["available_space"] = {"at": guard.now(), "used": capacity[0], "total": capacity[1], "evidence": proof}
                # v17z: free space closes both kinds (B is no longer retried).
                event.update(resolution_status="RESOLVED", resolved_at=guard.now(), sale_phase=None)
                account[key] = None
        self._record_screen(f"已確認食材包包 {capacity[0]}/{capacity[1]} 有空間，結束滿包事件")

    @contextmanager
    def _active_edit(self):
        journal = getattr(self,"_active_journal",None)
        if journal is None:
            with self.edit() as state:
                yield state
            return
        started = time.perf_counter()
        try:
            with journal.edit(self.cycle_id) as state:
                yield state
        finally:
            self.state_seconds += time.perf_counter()-started

    @contextmanager
    def _update(self):
        with self._active_edit() as state:
            run = state["runs"][self.cycle_id]
            if run.get("cmd_owner") != self.token or run["status"] != "ACTIVE":
                raise EngineBlocked("LOCK_HELD：工作階段擁有權已改變")
            cp = run["cmd_checkpoint"]
            previous = len(run.get("direction_stages", ()))
            yield run, cp, state["accounts"][self.account], state["sessions"][self.session_id]
            count = len(run.get("direction_stages", ()))
        # Publish only after the journal commit. A page return, a repeated
        # seek or a new process cannot earn a direction completion.
        if count > previous:
            self.patrol_progress = [self.cycle_id, count]
        self.path_blocked = bool(cp.get("no_path"))

    def renew_blocked_stage(self, reason):
        """Only after protected cooldown and a verified resume, never on ordinary camp returns."""
        if not reason.startswith(("BOUNDARY_UNCONFIRMED", "CAMP_RETURN_UNCONFIRMED")):
            return
        with self._update() as (run, cp, _, __):
            home = run["completed_laps"] >= LAPS
            key = "home:search" if home else self._stage(run, cp)[0]
            old = {"at": guard.now(), "reason": reason, "stage": key, "attempts": {}}
            for name, count in list(run["attempts"].items()):
                if count >= 24 and (name == key or home and name.startswith(HOME_KEYS)):
                    old["attempts"][name] = run["attempts"].pop(name)
            for name, limit in (("zoom_realignments",6), ("edge_realignments",3)):
                if cp.get(name,0) >= limit and "回營" in reason:
                    old[name] = cp.pop(name)
            if home and run.get("home_searches"):
                old["home_searches"] = run.pop("home_searches")
            if "缺少對側邊界" in reason and cp.get("start_reinits"):
                old["start_reinits"] = cp.pop("start_reinits")
            if cp.get("station_route"):
                from sleep_station_route import cooldown
                cooldown(cp,old)
            run.setdefault("stage_recovery_history", []).append(old)
        self._record_screen(f"冷卻後重新核對 {key}，保留圈數、已確認方向及歷次嘗試 {old}")

    def suspend(self, reason):
        self._skill_zoom_token=self._skill_zoom_resume=None
        if not str(reason).startswith("PROTECTED_REGION_UNCERTAIN：水平連點未送出"):
            self._skill_zoom_waiting=None
        if self.patrol_since is not None:
            self.patrol_elapsed += self.clock() - self.patrol_since
            self.patrol_since = None
        self.zoom_pending = self.auto_zoom
        self.walking_target = None
        self.pending_sweep = None
        self.last_help_sweep = None
        self.skill_started = None
        self.skill_return = False
        self.recent_view = None
        self.camp_hint_until = 0.0
        stopped = reason in {"USER_STOP", "STOP", "Q", "CTRL_C", "SKILL_RECOVERED_STOP"} or str(reason).startswith("SKILL_CAP_70：")
        if not self.cycle_id:
            if self.session_id:
                with self.edit() as state:
                    session = state["sessions"][self.session_id]
                    if session.get("cmd_session_owner") == self.token and not session.get("active_run"):
                        session.update(status="STOPPED" if stopped else "PAUSED", pause_reason=str(reason),
                                       next_due_at=None)
            return
        if self.social_watch and self.social_images:
            # P/Q releases input promptly. Preserve the last two observations
            # for read-only replay if the interrupted visit needs verification.
            snapshots = [{"visit":visit,"id":f"{self.token}-{seq}","evidence":self.io.evidence(frame,"social-before-suspend")}
                         for visit,seq,frame in self.social_images[-2:] if visit==self.social_watch]
            if snapshots:
                with self._update() as (_,current,__,___):
                    unique = {r["id"]:r for r in current.get("social_snapshots",[]) if r["visit"]==self.social_watch}
                    unique.update({r["id"]:r for r in snapshots})
                    current["social_snapshots"] = list(unique.values())[-5:]
        self.social_watch = None
        self.social_images = []
        with self._update() as (run, cp, owner, session):
            self._defer_sweep(cp, "暫停或停止：" + str(reason)[:120])
            if (run.get("social_slot") and run.get("social_due") and not stopped
                    and str(reason).startswith(("LOAD_STAGE_TIMEOUT", "SOCIAL_UNCONFIRMED", "STALE_FRAME", "ADB_FAILED"))):
                social.fail(owner, guard.now(), reason, cp.get("latest_evidence"))
                if cp.get("social_phase") == "START":
                    # Nothing left camp. A retry must consume a fresh, bounded attempt.
                    run["social_due"] = False
                    cp["social_phase"] = "FINISHED"
            if reason == "SKILL_RECOVERED_STOP":
                cp.pop("stop_after_skill", None)
            run.update(status="PAUSED", stop_reason=str(reason), ended_at=guard.now(), cmd_owner=None)
            session.update(status="STOPPED" if stopped else "PAUSED", pause_reason=str(reason), active_run=None)
            cp.update(still=0, unknown=0, last_start=None)
            if str(reason).startswith("LOAD_STAGE_TIMEOUT"):
                # v18 (2026-12-03 06:15 live): the 120 s resume re-observed the
                # same stage with the spent counter and timed out on its first
                # look. A resumed run starts the stage's bounded wait afresh.
                cp["wait_stage"] = {}
            if (not stopped and getattr(getattr(self.io, "adapter", None), "landscape", False)
                    and str(reason).startswith(("LOAD_STAGE_TIMEOUT", "UNKNOWN_SCREEN", "STALE_FRAME"))):
                # v28d (2026-12-10): 防止未提交之出售前置階段原樣恢復後反覆進入同一無進展阻塞與 RESET 死循環；
                # 已保留額度或待核實（SUBMITTED / SALE_UNCERTAIN）之交易絕不清除，仍交由 AUDIT 查帳。
                from datetime import timedelta
                stamp_stall = guard.now()
                for b_key in ("active_bag_event_id", "cmd_ingredient_blocked"):
                    b_eid = owner.get(b_key)
                    b_ev = owner.get("bag_events", {}).get(b_eid or "") if b_eid else None
                    if not isinstance(b_ev, dict) or not b_ev.get("sale_phase"):
                        continue
                    if (b_ev.get("sale_budget_reserved") or b_ev.get("capacity_readback_only")
                            or b_ev.get("sale_submission_status") != "NOT_SUBMITTED"):
                        continue
                    stalls = int(b_ev.get("stall_recoveries") or 0) + 1
                    prior_phase = b_ev.get("sale_phase")
                    b_ev.setdefault("stall_history", []).append({
                        "at": stamp_stall, "phase": prior_phase, "reason": str(reason),
                    })
                    b_ev["stall_recoveries"] = stalls
                    b_ev["last_stall_reason"] = str(reason)
                    b_ev["resumed_verify_space"] = True
                    stall_why = f"出售階段 {prior_phase} 受阻（{reason}），退出回營避免無進展重試"
                    if stalls == 1 and prior_phase != "RETURN":
                        b_ev.update(sale_phase="RETURN", sale_skip_reason=stall_why,
                                    return_path=[], capacity_wait_looks=0)
                    else:
                        b_ev.update(sale_phase=None, resolution_status="SKIPPED",
                                    sale_skip_reason=stall_why, resolved_at=stamp_stall)
                        owner[b_key] = None
                        retry_until = (datetime.now(guard.TZ) + timedelta(seconds=120.0)).isoformat(timespec="milliseconds")
                        owner["last_sale_failure"] = {
                            "event_id": b_eid,
                            "candidate_item": b_ev.get("sale_item"),
                            "reason": stall_why,
                            "consecutive_count": stalls,
                            "retry_after": retry_until,
                            "at": stamp_stall,
                        }
        self.cycle_id = None
        self.own_trigger = ""

    def stop_session(self):
        """Call under the input locks; a newer CMD's session token always wins."""
        if not self.session_id:
            return False
        session = self.read()["sessions"][self.session_id]
        if session.get("cmd_session_owner") != self.token:
            return False
        self.suspend("USER_STOP")
        return True

    def _mark_camp_return(self, cp, reason):
        """Latch only a real FullScreen page return, including interrupted flows.

        Caller owns the checkpoint transaction. No input is sent here. Clear
        stale positions even if set_far later recognises the reference without
        performing a gesture. Keep lap progress and any owed help sweep.
        """
        if not getattr(getattr(self.io, "adapter", None), "landscape", False):
            return
        if cp.get("station_route"):
            import sleep_station_route as stations
            stations.discard_positions(cp)
        cp.update(zoom_required=True, position=[0, 0], home_position=None,
                  last_start=None, still=0, unknown=0, edges={})
        for record in (cp.get("tracks", []) + cp.get("pending_drops", []) +
                       list(cp.get("feet_owners", {}).values()) +
                       cp.get("bubble_reframe", {}).get("sites", [])):
            record["unlocated"] = True
        self.zoom_pending = True
        self.camp_return_reason = reason
        self.recent_view = self.harvest_observation = self.deferred_view = None
        self.planned_target = self.planned_swipe_view = self.walking_target = None
        self.candy_followup = None
        getattr(self, "registrations", {}).clear()
        self.away_page = None

    def _observe_camp_page(self, frame, view):
        """Remember a real menu or full-page change, never a skill/overlay.

        A full page replaces both outer strips with flat backgrounds. These
        witnesses may request a later zoom check, never authorise a tap or
        suppress an existing manual-intervention check.
        """
        if not getattr(getattr(self.io, "adapter", None), "landscape", False):
            return
        if view.camp or getattr(view, "hud_verified", False):
            self.away_streak = 0
            if getattr(self, "away_page", None):
                self.zoom_pending = True
            return
        if self.skill_return or self._skill_window() or getattr(view, "top_overlay", False):
            self.away_streak = 0
            return
        if getattr(self, "away_page", None) or not isinstance(frame, np.ndarray):
            return
        h, w = frame.shape[:2]
        if w <= h or h < 600:
            return
        # A dimmed camp still contains textured scenery on both sides. Test
        # spatial variance per channel rather than treating dark as loading.
        left = frame[h//8:7*h//8:32, w//20:w//4:32]
        right = frame[h//8:7*h//8:32, 3*w//4:19*w//20:32]
        flat = all(np.std(strip, axis=(0, 1)).max() < 5 for strip in (left, right))
        self.away_streak = getattr(self, "away_streak", 0) + 1 if flat else 0
        if self.away_streak >= 2:
            self.away_page = "一般頁面切換"

    def _request_center(self, frame, reason):
        run, cp, _ = self._state()
        if getattr(self,"session_id",None) and getattr(self,"read",None):
            from sleep_skill_zoom import locked
            if (cp.get("skill_zoom",{}).get("state")=="WAIT_PROTECTION"
                    or locked(self.read()["sessions"][self.session_id],run,guard.now())):
                return self._bounded_wait(frame,"camera-drift","技能回營受冷卻或重查保護，不重開頁面")
        active = getattr(self, "camera", None)
        if ((getattr(active, "env", {}).get("scene") == "greengrass_isle"
                or getattr(getattr(self.io,"adapter",None),"landscape",False))
                and getattr(active, "reference", None) is not None and not cp.get("camera_candidate")):
            # F.59. A scale excursion must actually block a fresh safety
            # check more than once. The stable pair is checked by the caller.
            # No history-only OPEN or automatic replacement of either centre.
            prior = getattr(self, "_green_block", None)
            key = (self.cycle_id, active.path.name, getattr(self.io, "input_serial", None))
            if not prior or prior[0] != key or prior[1] is frame or time.monotonic()-prior[2] > 35:
                self._green_block = (key, frame, time.monotonic())
                self.recent_view = None
                return self._bounded_wait(frame, "camera-drift", "倍率阻擋操作，等待獨立雙幀確認實際影響")
            self._green_block = None
        if cp.get("camera_attempts", 0) >= 3:
            self._halt(frame, "ZOOM_UNCONFIRMED：回營校正達上限")
        proof = self.io.evidence(frame, "camera-before-return")
        with self._update() as (_, state, __, ___):
            state["camera_attempts"] = state.get("camera_attempts", 0) + 1
            state["zoom_required"] = True
            state["pokemon_reload"] = dict(phase="OPEN", at=guard.now(), reason=reason,
                                           camera=True, evidence=proof)
        self.zoom_pending = False  # persistent latch still prevents movement
        return f"{reason}，待寶可夢頁面回營校正，證據 {proof}"

    def _confirm_camp_zoom(self, first, frame, view, defer_input=False):
        """Require stable current camp evidence before selecting an operational view."""
        from sleep_camera import Camera, aligned, environment, features, register, target_environment
        if not (first.camp and view.camp and self._scene_key(first) == self._scene_key(view)
                and self._scene_key(view) and self._collect_stationary(first, view)):
            return self._bounded_wait(frame, "default-camera", "等待兩幀穩定營地")
        env = environment(self._scene_key(view), self.io.profile)
        import sleep_field as island
        landscape = getattr(getattr(self.io, "adapter", None), "landscape", False)
        live = landscape and island.usable(first,view)
        if landscape and not live and hasattr(first,"hud_verified") and hasattr(view,"hud_verified"):
            return self._bounded_wait(frame,"field-observe","等待兩張獨立且無遮擋的橫向營地畫面")
        self._field_confirm=(first,frame,view,env) if live else None
        if live:
            run_now, journal, owner = self._state()
            if journal.get("seek_zoom"):
                import sleep_rebound as bottom
                if bottom.return_required(journal):
                    return bottom.verify_return(self,run_now,journal,first,frame,view,env)
            observed = island.zoom_result(self, run_now, journal, owner, first, frame, view, env)
            if observed is not None:
                return observed
            binding = journal.get("field_binding")
            if not binding and getattr(self, "session_id", None):
                binding = self.read()["sessions"][self.session_id].get("field_binding")
            if binding:
                result = island.verified_local(env,binding,first,view,engine=None if defer_input else self,
                                               cp=journal,frame=frame)
                if result:
                    self.camera, observed = result
                    return self._release_camera(self.camera,
                        f"現場雙幀核對已存局部視角 {self.camera.path.name} {observed}，保留垂直位置")
            if island.binding(getattr(self,"camera",None)):
                # Do not leak a failed local binding back into the preset path.
                self.camera=None
        target_env = target_environment(env) if hasattr(self.io, "native_pinch") else None
        if target_env:
            if getattr(getattr(self, "camera", None), "env", None) != target_env:
                self.camera = Camera(target_env)
            if self.camera.reference is not None:
                if live:
                    from sleep_camera import target_aligned
                    image = self.io.native_for(frame)
                    found = self.camera.measure(image)
                    if not target_aligned(found):
                        standard = getattr(self, "default_camera", None)
                        if getattr(standard, "env", None) != env:
                            self.default_camera = standard = Camera(env)
                        dm = standard.measure(image)
                        if aligned(dm) and aligned(standard.measure(first.image)) and not aligned(dm, True):
                            self.camera = standard
                            return self._release_camera(standard, f"灰褐洞窟預設比例可用 {dm}，保留垂直位置")
                        if not aligned(dm,True):
                            return (island.support(self,first,frame,view,env,defer=defer_input)
                                    or self._bounded_wait(frame,"field-observe","重新觀察目前地形，不因歷史失配開頁"))
                        if not aligned(standard.measure(first.image), True):
                            return self._bounded_wait(frame,"field-observe","灰褐洞窟目前雙幀倍率或中心待確認")
                return self._confirm_target_zoom(frame, env, self.camera, defer_input)
            # Calibration asset missing or for another game version: the
            # verified v25 page-return default camera stays in use.
        selected = getattr(self, "camera", None)
        if getattr(selected, "base_environment", getattr(selected, "env", None)) != env:
            self.camera = Camera(env)
        camera = self.camera
        cp = self._state()[1]
        native = self.io.native_for(frame)
        match = camera.measure(native)
        returned = cp.get("camera_return")
        if env.get("scene") == "greengrass_isle":
            if not aligned(match) and first is not view:
                from sleep_island import select_alternate, remember_alternate
                # A previously validated second layout is selected by two
                # current observations, never by the old map failing alone.
                if hasattr(camera, "base_environment"):
                    base = Camera(env)
                    a = base.measure(getattr(first, "image", None))
                    b = base.measure(native)
                    from sleep_island import _checked_match
                    if _checked_match(a,b):
                        self.camera = camera = base
                        match = b
                else:
                    choice = select_alternate(camera, getattr(first, "image", None), native)
                    if choice:
                        camera, match = choice
                        remember_alternate(camera)
                        self.camera = camera
            if live and not cp.get("camera_candidate"):
                earlier=camera.measure(first.image)
                if aligned(match) and not aligned(earlier):
                    return self._bounded_wait(frame,"field-observe","穩定地形與兩次倍率仍須同時核實")
                if not aligned(match):
                    # Use the present scene if it is demonstrably operable.
                    # A historical non-match must never initiate a page visit.
                    pose=island.support(self,first,frame,view,env,defer=defer_input)
                    if pose:
                        return pose
                    if not green_scale_changed(earlier,match) or not island.obstructed(first,view):
                        return self._bounded_wait(frame,"field-observe","複核當前地形與可操作範圍，未開啟頁面")
                    if returned:
                        return self._bounded_wait(frame,"field-observe","回營後仍須核實現場，不連續重開")
            # Vertical drift between visits is normal. The same horizontal
            # and scale safety checks still precede any map movement.
            if aligned(match):
                return self._release_camera(camera, f"萌綠之島預設倍率與水平中心已核對 {camera.path.name} {match}，保留垂直視角")
            if not returned and getattr(camera, "reference", None) is None:
                return self._request_center(frame, "萌綠之島首次建立預設倍率基準")
            # camera_return also marks a manual visit. With a known
            # reference, missing terrain after any return is not permission
            # for another visit or for replacing the reference.
            if not returned or getattr(camera, "reference", None) is not None:
                first_image = getattr(first, "image", None)
                previous = camera.measure(first_image) if first is not view and first_image is not None else None
                if not green_scale_changed(previous, match):
                    self.recent_view = None
                    return self._bounded_wait(frame, "camera-drift", "萌綠之島重新核對地形與水平中心，不因位置或缺證開頁")
                if not returned:
                    return self._request_center(frame, f"萌綠之島雙幀確認倍率偏差 {previous} / {match}")
            if returned and getattr(camera, "base_environment", None) is not None:
                self.recent_view = None
                return self._bounded_wait(frame, "camera-drift", "回營後未取得一致視角，保留原基準，不重開")
            # Only a real page return already initiated for scale calibration
            # may require its independent second reference. A mere lateral
            # shift at normal scale must not cause another page open.
            if match and .985 <= match["scale"] <= 1.015:
                self.recent_view = None
                return self._bounded_wait(frame, "camera-drift", "萌綠之島回營倍率正常，水平中心待核，不再開頁")
        elif live and not cp.get("camera_candidate"):
            earlier=camera.measure(first.image)
            if aligned(match) and aligned(earlier):
                return self._release_camera(camera,f"預設鏡頭已核對 {camera.path.name} {match}，保留垂直位置")
            pose=island.support(self,first,frame,view,env,defer=defer_input)
            if pose:
                return pose
            if returned or not green_scale_changed(earlier,match) or not island.obstructed(first,view):
                return self._bounded_wait(frame,"field-observe","核對可收穫區與雙側地標，未重開頁面")
        if returned:
            # A second independent return validates a new or changed reference.
            candidate = cp.get("camera_candidate")
            if not aligned(match, True):
                if not candidate:
                    with self._update() as (_, state, __, ___):
                        state["camera_candidate"] = self.io.evidence(frame, "default-candidate")
                        state.pop("camera_return", None)
                    return self._request_center(frame, "驗證第二次獨立回營")
                import cv2, numpy as np
                ref = cv2.imdecode(np.fromfile(candidate, np.uint8), 1)
                check = register(features(ref), features(native)) if ref is not None else None
                if not aligned(check, True):
                    self._halt(frame, "ZOOM_UNCONFIRMED：兩次回營比例或中心不一致")
                camera.save(candidate, {"second_return": check, "proof": returned})
                match = check
        elif not aligned(match, bool(getattr(self, "camp_return_reason", None) or cp.get("zoom_required"))):
            return self._request_center(frame, f"預設鏡頭待核對 {match}")
        return self._release_camera(camera, f"預設鏡頭已核對 {camera.path.name} {match}")

    # v26: at most this many calibrated pinches per page return; the page
    # return itself stays bounded by camera_attempts (3, ZOOM_UNCONFIRMED).
    TARGET_PINCH_LIMIT = 2

    def _confirm_target_zoom(self, frame, env, camera, defer_input=False):
        """v26 anti-rebound camera (taupe_hollow only, docs/FullScreen_v26_防回彈鏡頭校正.md).

        The latch is released only at the calibrated target zoom (0.870 of the
        page-return default, hard-clamped ends without spring-back or the -310
        sideways shift). From the verified, centred default camera one
        calibrated, centred pinch reaches it. Any other camera returns through
        the 寶可夢 page first. Never an unconditional farthest zoom."""
        from sleep_camera import Camera, aligned, target_aligned, target_pinch
        cp = self._state()[1]
        native = self.io.native_for(frame)
        match = camera.measure(native)
        if target_aligned(match):
            with self._update() as (_, state, __, ___):
                state.pop("target_pinches", None)
                state["target_camera"] = {"tag": camera.env.get("camera"), "match": match, "at": guard.now()}
            return self._release_camera(camera, f"防回彈目標鏡頭已核對 {camera.path.name} {match}")
        # The pinch must leave within 5 s of the capture (Phone stale check;
        # 22:05:07 live: a cold default camera + veto + evidence took longer).
        default = getattr(self, "default_camera", None)
        if getattr(default, "env", None) != env:
            default = self.default_camera = Camera(env)
        dm = default.measure(native) if default.reference is not None else None
        pinches = cp.get("target_pinches", 0)
        if aligned(dm, True) and pinches < self.TARGET_PINCH_LIMIT:
            if defer_input or getattr(self.io, "manual_wait", False):
                # Never zoom during the fixed manual wait or its confirmation:
                # the recovery check would read our own zoom as a camera move.
                with self._update() as (_, state, __, ___):
                    state["zoom_required"] = True
                self.zoom_pending = False
                return f"預設鏡頭已核對 {dm}；人工等待確認期間不縮放，恢復巡場前再縮至防回彈目標鏡頭"
            from sleep_zoom import landscape_zoom_veto
            plan = target_pinch(landscape_zoom_veto(self.vision, native))
            if plan is None:
                return self._bounded_wait(frame, "target-pinch", "防回彈縮放的雙指路徑暫被物件擋住，未送出操作，等待重新觀察")
            with self._update() as (_, state, __, ___):
                state["target_pinches"] = pinches + 1
                state["zoom_required"] = True
                state["intent"] = {"kind": "target_pinch", "start": plan[0], "end": plan[1],
                                   "default": dm, "at": guard.now()}
            def same_target(fresh_frame):
                current = self.io.native_for(fresh_frame)
                if current is None or not self.vision.inspect(fresh_frame).camp:
                    return False
                return (aligned(default.measure(current), True)
                        and target_pinch(landscape_zoom_veto(self.vision, current)) == plan)

            try:
                self.io.native_pinch(frame, *plan, recheck=same_target)
            except Exception as exc:
                if getattr(exc, "input_not_sent", False):
                    with self._update() as (_, state, __, ___):
                        state["target_pinches"] = pinches
                        state["intent"] = None
                raise
            proof = self.io.evidence(frame, "target-camera-before")
            with self._update() as (_, state, __, ___):
                state["intent"] = None
                state["target_camera_pinch"] = {"default": dm, "start": plan[0], "end": plan[1],
                                                "evidence": proof, "at": guard.now()}
            self.own_transition_pending = True
            self.recent_view = None
            self.io.wait(1.2)
            return (f"預設鏡頭已核對 {dm}，以校正雙指縮至防回彈目標鏡頭"
                    f"（第 {pinches + 1}/{self.TARGET_PINCH_LIMIT} 次，原生 {plan[0]}→{plan[1]}，證據 {proof}）")
        with self._update() as (_, state, __, ___):
            state.pop("target_pinches", None)
        return self._request_center(frame, f"防回彈目標鏡頭待核對（目標 {match}／預設 {dm}）")

    def _correct_night_scene(self, state, camera):
        """Repair an old false island change only after the target camera check.

        The earlier centre must independently register as the same cave.
        Keep the old checkpoint history, outstanding drops and legal progress.
        """
        if (state.get("scene_key") != "cyan_grass" or not getattr(camera, "target", False)
                or camera.env["scene"] != "taupe_hollow" or not state.get("island_changes")):
            return False
        last = state["island_changes"][-1]
        if last.get("from") != "taupe_hollow" or last.get("to") != "cyan_grass":
            return False
        from sleep_camera import Camera, environment, register
        old = Camera(environment("cyan_grass", self.io.profile))
        if (old.path.name != state.get("camera_key") or old.wide_reference is None
                or camera.wide_reference is None):
            return False
        match = register(camera.wide_reference, old.wide_reference, wide=True)
        if not match:
            return False
        state["scene_verification"] = dict(expected="taupe_hollow", observed="taupe_hollow",
            result="CORRECTED_NIGHT_SCENE", prior_key=old.path.name, prior_match=match, at=guard.now())
        state["scene_key"] = "taupe_hollow"
        for field in ("pan_gain", "edge_evidence", "vertical_calibration", "last_vertical_path", "no_path"):
            state.pop(field, None)
        self._mark_camp_return(state, "夜間場景校正")
        self.island_change_votes = 0
        return True

    def _release_camera(self, camera, message):
        self._social_origin_candidate=None
        self._green_block = None
        self._island_pending = None
        from sleep_field import log_init
        pair=getattr(self,"_field_confirm",None)
        self._field_confirm=None
        detail=log_init(self,camera,*pair) if pair else None
        outcome=None
        seek_result=None
        if getattr(self,"_confirm_seek_zoom",None):
            import sleep_skill_zoom as correction
            seek_result=correction.seek_outcome(self,camera,pair)
            if not seek_result or seek_result.get("state")!="VERIFIED":
                import sleep_rebound as bottom
                bottom.log(self,"回營鏡頭未驗證",ack=self._confirm_seek_zoom,
                           camera=camera.path.name,checked=bool(seek_result))
                self.zoom_pending=True
                self._halt(pair[1] if pair else self.io.capture(),
                           "CAMP_RETURN_UNCONFIRMED：切頁後缺預設倍率、水平中心或固定背景雙幀，保留進度","resume")
        if getattr(self,"_confirm_skill_zoom",None):
            import sleep_skill_zoom as correction
            outcome=correction.outcome(self,camera,pair)
        with self._update() as (active, state, account, session):
            prior_local=state.get("field_binding")
            if seek_result:
                correction.seek_finish(self,state,session,seek_result)
                message+="；尋邊受阻回營新視野核對 "+seek_result["state"]
            if outcome:
                correction.finish(self,state,session,outcome)
                message+="；主技能回營新視野核對 "+outcome["state"]
            corrected_cave = self._correct_night_scene(state, camera)
            if corrected_cave:
                message += "；雙側地形核實舊中心同屬灰褐洞窟，更正夜間場景誤記並保留進度"
            for k in ("camera_candidate","camera_return","camera_attempts","zoom_required"):
                state.pop(k, None)
            from sleep_field import binding
            if detail:
                state["field_check"]=detail
            key = binding(camera)
            if key:
                state["field_binding"] = key
                if isinstance(session,dict):
                    session["field_binding"] = key
            else:
                state.pop("field_binding",None)
                if isinstance(session,dict):
                    session.pop("field_binding",None)
            if (getattr(camera,"env",{}).get("scene") in VERIFIED_SCENES
                    and state.get("camera_key") not in (None,camera.path.name)):
                # Never project old tracks or marks. Preserve only the
                # provenance needed for a possible fresh, opposite-edge fit.
                # A confirmed sale can leave a checkpoint pointer. A social
                # return may keep an inert, worker-local source until the
                # receipt and the camp have both been committed. No positions.
                prior=state.pop("green_edge_link",None)
                debt=state.pop("green_motion_debt",None)
                if (camera.env["scene"]==state.get("scene_key")=="greengrass_isle"
                        and state.get("target_origin") and not state.get("seek")
                        and isinstance(active,dict) and active.get("run_id")
                        and 0<=active.get("completed_laps",LAPS)<LAPS):
                    from sleep_field import green_origin_seed
                    provenance=green_origin_seed(active,state,*self._stage(active,state),camera.path.name)
                    if provenance:
                        if key and key.get("mode")=="observed" and active.get("cmd_owner"):
                            provenance["local_scope"]=[active["cmd_owner"],active.get("segment_index")]
                        state["green_edge_link"]=provenance
                elif (prior and prior_local and not debt and not outcome and not seek_result and not key and detail
                        and state.get("scene_key")=="greengrass_isle"):
                    from sleep_field import sale_return_seed
                    hint=sale_return_seed(self,active,state,account,camera,detail,prior,prior_local)
                    if hint:
                        state["green_edge_link"]=hint
                    elif getattr(self,"camp_return_reason",None)=="社群研究":
                        from sleep_field import social_return_seed
                        self._social_origin_candidate=social_return_seed(
                            self,active,state,account,camera,detail,prior,prior_local)
                for field in ("pan_gain","vertical_calibration","edge_evidence","last_vertical_path","no_path",
                              "green_origin_proof","target_origin","first_boundary_evidence","station_watch",
                              "first_boundary_rebound","hud_pan_edges","island_observations"):
                    # The calibrated edge was proved on this same cave.
                    # Only its former label, not the island, has changed.
                    if field == "target_origin" and corrected_cave:
                        continue
                    state.pop(field,None)
                state.update(position=[0,0],home_position=None,edges={})
                for track in state.get("tracks",[]) + state.get("pending_drops",[]):
                    if track.get("state") in ("UNKNOWN","PENDING","PRESENT","SEEN"):
                        track["unlocated"] = True
                for owner in state.get("feet_owners",{}).values():
                    owner["unlocated"] = True
            if state.get("station_route",{}).get("camera") and (state.get("camera_key")!=camera.path.name
                    or outcome or seek_result):
                import sleep_station_route as stations
                stations.discard_positions(state)
            state["camera_key"] = camera.path.name
            state.pop("camera_misses",None)
            state.pop("turn_rechecks",None)
            state["wait_stage"] = {}
            for side in ("up", "down"):
                edge = camera.data.get("vertical", {}).get(side, {})
                image = guard.run_image(edge.get("evidence"))
                if image is not None:
                    state.setdefault("edge_evidence", {})[side] = str(image)
        self.zoom_pending = False
        self.force_zoom_pinch = False
        if isinstance(getattr(self, "boundary_views", None), dict):
            self.boundary_views.clear()
        reason = getattr(self, "camp_return_reason", None)
        self.away_page = self.camp_return_reason = None
        self.away_streak = 0
        if seek_result:
            import sleep_rebound as bottom
            bottom.log(self,"切頁回營鏡頭已核實",ack=seek_result["ack"],result=seek_result["state"],
                       camera=camera.path.name,terrain=seek_result["fits"],progress="待巡場實移")
        if reason:
            label="局部視角已核對" if key else "預設鏡頭已確認"
            self._record_screen(f"{reason}回營，{label}：{message}")
        return message

    def _capture(self):
        reuse_ref = getattr(self, "_capture_reuse_ref", None)
        self._capture_reuse_ref = None
        frame = self.io.capture()
        self.captured_at = time.monotonic()
        self.capture_number += 1
        started = time.perf_counter()
        reuse_fn = getattr(self.vision, "inspect_stationary_reuse", None) if reuse_ref is not None else None
        if callable(reuse_fn) and getattr(reuse_ref, "camp", False):
            view = reuse_fn(frame, reuse_ref)
        else:
            view = self.vision.inspect(frame)
        if getattr(view, "top_overlay", False):
            if not getattr(self, "overlay_streak", 0):
                note = getattr(self.io, "record", None)
                if note:
                    note("頂部出現手機系統通知橫幅（只遮住卡比獸標題），下方 HUD 正常，仍判定為營地，不視為人工操作")
            self.overlay_streak = getattr(self, "overlay_streak", 0) + 1
        else:
            self.overlay_streak = 0
        remember = getattr(self.vision,"remember_scene",None)
        if remember and view.camp and getattr(view,"scene_key",None) == "cyan_grass":
            # Only current phone observations may advance the single continuity
            # reference. Historical drop/evidence inspect() calls never do so.
            remember(view)
        if HIDDEN_BAND_BUBBLES and view.camp and hasattr(self.io, "native_for"):
            # v17: balloons in the native rows hidden by the virtual screen
            # become reframe hints (never taps).
            finder = getattr(self.vision, "hidden_band_bubbles", None)
            hints = finder(self.io.native_for(frame)) if finder else ()
            known = tuple(getattr(view, "reframe_bubbles", ()))
            hints = tuple(h for h in hints if not any(k == h[0] and near(c, h[1], 30) for k, c, _ in known))
            if hints:
                view.reframe_bubbles = known + hints
        if HIDDEN_BAND_DROPS and view.camp and hasattr(self.io, "native_for"):
            # v17d: drops in the hidden native rows join the observed drops, so
            # the existing drop recovery pans the camera to them (never a tap
            # from these coordinates).
            # v17k: kept apart from observed_drops. In the drop ledger their
            # extrapolated coordinates never matched again, so every scan added
            # new pending entries (51 in one cycle, 17:20) and each step spent
            # ~12 s per capture registering their evidence images.
            finder = getattr(self.vision, "hidden_band_drops", None)
            extra = finder(self.io.native_for(frame)) if finder else ()
            # v17s: dithered drops behind rocks / scenery (native taps).
            dither = getattr(self.vision, "dithered_drops", None)
            if dither:
                extra = tuple(extra) + tuple(dither(self.io.native_for(frame)))
            if extra:
                view.offscreen_drops = tuple(extra)
        self.vision_seconds = getattr(self, "vision_seconds", 0.0) + (time.perf_counter() - started)
        self._observe_camp_page(frame, view)
        self.latest_observation = (frame, view)
        # Only associate a source frame with this exact view, never substitute a neighbouring frame.
        if hasattr(view, "__dict__") and isinstance(frame, np.ndarray):
            import weakref
            view._source_frame = weakref.ref(frame)
            view._source_mono = self.captured_at
        self.latest_input_serial = getattr(self.io, "input_serial", None)
        if self.social_watch and not view.camp:
            self.social_images.append((self.social_watch,self.capture_number,frame))
            self.social_images = self.social_images[-5:]
        return frame, view

    def _background_change(self, before, after):
        # v24j: 若 after 已透過 inspect_stationary_reuse / inspect_body_preflight 之嚴格背景像素
        # 靜止門檻（median<=1, p80<=6, frac<=6>=0.78）驗證與 before 靜止，直接回傳 STABLE，
        # 省去 ~0.5s 冗餘 SIFT 並消除低紋理地形 SIFT 偶發將移動幫手誤判為 TRANSLATED 人工操作；
        # 任何真實鏡頭平移／縮放均會於前檢自動回退完整 inspect()，仍 100% 交由 SIFT 嚴格偵測人工操作。
        if (before.camp and after.camp and getattr(after, "_stationary_ref_id", None) == id(before)
                and (getattr(after, "stage_timing", None) or {}).get("pixel_stationary")):
            return {"kind": "STABLE", "shift": (0, 0), "scale": 1.0}
        reader = getattr(self.vision, "background_change", None)
        return reader(before, after) if reader else {"kind": "UNKNOWN", "shift": None, "scale": None}

    def _motion_proof(self, before, after, change):
        try:
            pair = []
            for v in (before, after):
                source = next((im for im, _ in getattr(self.io, "frames", ())
                               if im is getattr(v, "_source_frame", lambda: None)()), None)
                pair.append((getattr(v, "_source_mono", None),
                             self.io.evidence(source, "motion-guard") if source is not None else "unavailable"))
            self._record_screen(f"鏡頭保護雙幀 {pair} 背景分類 {change}")
        except Exception:
            pass  # Diagnostic I/O must never displace the 120 s protection.

    def _guard_geometry(self, before, after):
        if before.camp and after.camp:
            change = self._background_change(before, after)
            if change["kind"] == "TRANSLATED" and self._camera_settle(change):
                # FullScreen (2026-12-03 live measurement): when the landscape
                # camera rests between the top and bottom limits (after the
                # zoom-out pinch, a skill or a menu return) the game itself eases
                # it vertically at ~0.16 native px/s (8.4 px in 52 s with no
                # input; none at either limit). Like a main-skill camera move,
                # this game-caused motion is an expected transition, not a
                # person: the manual-operation rule (any other camera change ->
                # fixed 120-second wait) is unchanged.
                self._record_camera_settle(change)
                return dict(change, kind="CAMERA_SETTLE")
            if change["kind"] in ("TRANSLATED", "SCALE_CHANGED"):
                still = self._camera_unmoved(before, after)
                if still:
                    self._record_camera_override(change, still)
                    return dict(change, kind="STABLE", vision_kind=change["kind"], camera=still)
                self._motion_proof(before, after, change)
                raise HumanIntervention("非預期營地鏡頭變化：" + change["kind"])
            return change
        return {"kind": "UNKNOWN"}

    def _camera_unmoved(self, before, after):
        """v26 (18:35:57 false 120-second wait): the low-texture night scene
        with drifting leaves let the work-image estimate report TRANSLATED
        while the camera stood still (map registration dy -742 before and
        after the wait). Cross-check with the masked full-frame map
        registration; only a well-supported identity overrides. Any real pan
        or zoom keeps the unchanged manual-operation rule."""
        if not getattr(getattr(getattr(self, "io", None), "adapter", None), "landscape", False):
            return None
        a, b = getattr(before, "image", None), getattr(after, "image", None)
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
            return None
        from sleep_camera import features, register
        try:
            m = register(features(a), features(b))
        except cv2.error:
            return None
        if (m and m["inliers"] >= CAMERA_STILL_INLIERS and abs(m["scale"] - 1) <= CAMERA_STILL_SCALE
                and math.hypot(m["dx"], m["dy"]) <= CAMERA_STILL_SHIFT):
            return m
        return None

    def _record_camera_override(self, change, still):
        self.camera_overrides = getattr(self, "camera_overrides", 0) + 1
        note = getattr(self.io, "record", None)
        if note and (self.camera_overrides <= 3 or self.camera_overrides % 50 == 0):
            note(f"背景估計回報 {change['kind']}（{change.get('shift')}），全畫面地圖配準確認鏡頭未動 {still}，"
                 f"不視為人工操作（累計 {self.camera_overrides} 次）")

    # Bounds of the game's own slow vertical camera settle (virtual px): purely
    # vertical, at most ~2 minutes of the measured ease (0.16 native px/s).
    CAMERA_SETTLE_MAX_DY = 24.0
    CAMERA_SETTLE_MAX_DX = 3.0

    def _camera_settle(self, change):
        shift, scale = change.get("shift"), change.get("scale")
        if not shift or scale is None or abs(float(scale) - 1.0) > .01:
            return False
        dx, dy = (abs(float(v)) for v in shift)
        return dx <= self.CAMERA_SETTLE_MAX_DX and dy <= self.CAMERA_SETTLE_MAX_DY

    def _record_camera_settle(self, change):
        self.camera_settles = getattr(self, "camera_settles", 0) + 1
        if self.camera_settles in (1, 10, 100) or self.camera_settles % 500 == 0:
            note = getattr(self.io, "record", None)
            if note:
                note(f"橫向鏡頭在上下邊界之間的遊戲自動緩移（位移 {[round(float(v), 1) for v in change['shift']]} 虛擬 px），"
                     f"屬預期轉場，不視為人工操作（累計 {self.camera_settles} 次）")

    def _expected_transition(self, cp, account):
        if hasattr(self.io, "input_serial"):
            # Observe the result of one known command; a stale sale/social
            # checkpoint is not continuing evidence that every later change
            # was caused by this process.
            new_input = self.io.input_serial != self.baseline_input_serial
            recent_input = (self.io.last_input_at is not None and
                            time.monotonic() - self.io.last_input_at <= 8.0)
            # v16e (2026-11-29 07:53): while our own menu / social research flow is
            # open and our last input was recent, its pages (and the game's notice
            # over the menu, which can take a while to load) are expected, also
            # after more than 8 s. A stale social checkpoint alone is not enough.
            social_open = (cp.get("social_phase") not in (None, "START", "FINISHED") and
                           self.io.last_input_at is not None and
                           time.monotonic() - self.io.last_input_at <= SOCIAL_PAGE_WINDOW_SECONDS)
            # v17z: the same for our own bag / sale pages (menu, bag, sale sheet).
            sale_open = (any(account.get("bag_events", {}).get(account.get(k) or "", {}).get("sale_phase")
                             not in (None, "DONE", "MANUAL_REQUIRED", "FINISHED", "DISMISS")
                             for k in ("active_bag_event_id", "cmd_ingredient_blocked")) and
                         self.io.last_input_at is not None and
                         time.monotonic() - self.io.last_input_at <= SOCIAL_PAGE_WINDOW_SECONDS)
            returning = (cp.get("pokemon_reload", {}).get("phase") in ("PAGE", "CAMP") and
                         self.io.last_input_at is not None and
                         time.monotonic() - self.io.last_input_at <= SOCIAL_PAGE_WINDOW_SECONDS)
            return bool(returning or new_input and recent_input or self.skill_return or self._skill_window() or social_open or
                        sale_open or cp.get("game_reentry") and cp.get("wait_stage", {}).get("count", 0) < 90)
        active_sale = any(account.get("bag_events", {}).get(account.get(k), {}).get("sale_phase")
                          not in (None, "DONE", "MANUAL_REQUIRED", "FINISHED")
                          for k in ("active_bag_event_id", "cmd_ingredient_blocked"))
        return bool(self.own_transition_pending or self.skill_return or self._skill_window() or
                    cp.get("game_reentry") or cp.get("screen_recovery") or active_sale or
                    cp.get("social_phase") not in (None, "START", "FINISHED"))

    def _guard_patrol_pair(self, frame1, first, frame, view):
        baseline = self.observation_baseline
        try:
            previous = None
            if baseline:
                previous = self._guard_geometry(baseline[1], first)
                self._guard_manual_page(baseline[1], frame1, first)
            current = self._guard_geometry(first, view)
            self._guard_manual_page(first, frame, view)
            # Keep only the pair verified before planning. A later preflight
            # failure may leave latest_observation on an unverified frame.
            serial = getattr(self.io, "input_serial", None)
            if (previous and serial is not None and serial == self.baseline_input_serial
                    and getattr(getattr(self.io, "adapter", None), "landscape", False)
                    and all(c["kind"] in ("STABLE","CAMERA_SETTLE") and self._camera_settle(c)
                            for c in (previous, current))):
                self._checked_camp = (frame, view, serial)
            return True
        except HumanIntervention as exc:
            recent = getattr(self, "last_help_sweep", None)
            if (str(exc) != "非預期營地鏡頭變化：TRANSLATED" or not baseline or not recent
                    or not getattr(getattr(self.io, "adapter", None), "landscape", False)
                    or not (baseline[1].camp and first.camp and view.camp)
                    or recent.get("motion_rechecked")
                    or not 0 <= time.monotonic() - recent.get("swept_at", -1e6) <= SKILL_RESWEEP_SECONDS):
                raise
            from sleep_cmd import pinch_disagreement
            frames = (baseline[0], frame1, frame)
            # A cached first observation can be the very same baseline.
            if frames[0] is frames[1]:
                extra, extra_view = self._capture()
                if not extra_view.camp:
                    raise
                frames = (frame1, frame, extra)
            changes = [self._background_change(x,y) for x,y in ((baseline[1],first),(first,view))]
            self._record_screen(f"雙列後位移複核 {changes}")
            if (any(c["kind"] == "SCALE_CHANGED" for c in changes)
                    or not pinch_disagreement(frames)):
                self.io.evidence(frame1, "post-sweep-motion-first")
                self.io.evidence(frame, "post-sweep-motion-last")
                raise
            recent["motion_rechecked"] = True
            self.recent_view = None
            return False

    def _guard_manual_page(self, previous, frame, current):
        if not previous.camp or current.camp:
            return
        notice = self._manual_exit(frame)
        if notice and notice.kind in ("RECOVER_TAP", "RECOVER_BACK") and notice.result not in AUTOMATIC_NOTICES:
            raise HumanIntervention("非預期開啟遊戲頁面：" + notice.result)

    def _manual_exit(self, frame):
        notice = self._notice(frame, outside_camp=True)
        reader = getattr(self.events, "manual_exit", None)
        return notice or (reader(frame) if reader else None)

    @staticmethod
    def _is_error_001100(step):
        """確認辨識結果為 Pokémon Sleep 返回標題錯誤視窗且錯誤代碼確為 001100。"""
        return bool(step and step.kind == "RECOVER_TAP" and step.result == "GAME_NOTICE_TITLE"
                    and getattr(step, "error_code", None) == ERROR_001100_CODE)

    def _mark_001100_cleared(self):
        """確認前一次 001100 錯誤視窗已自畫面解除（保留 60 秒時間窗內之首筆確認紀錄）。"""
        st = self.error_001100_state
        if st["active"] or st["active_exempt"]:
            st["active"] = False
            st["active_exempt"] = False

    def _reset_001100_round(self, *, keep_existing_dialog=False):
        """清除本輪 001100 獨立事件計數與判定時間紀錄；必要時保留既有持續視窗豁免旗標。"""
        self.error_001100_state.update(
            active=bool(keep_existing_dialog),
            active_exempt=bool(keep_existing_dialog),
            first_at=None,
            count=0,
            last_confirmed_at=None,
            reenter_attempted=False,
            manual_wait_pending=False,
        )

    def _check_001100_confirmed(self, frame, step):
        """v24k: 評估兩幀核對通過的 001100 錯誤視窗。

        - 同一視窗尚未解除（含等待 120 秒結束後原本仍存在之視窗）回傳 'SAME_WINDOW'，不更新 T1 或遞增計數。
        - 第 1 次獨立事件回傳 'FIRST_EVENT'，記錄首次確認單調時間 T1 並允許按 OK 重登。
        - 第 2 次獨立事件且 ΔT <= 60 秒：不按 OK，立即拋出 HumanIntervention 進入固定 120 秒人工等待。
        - 第 2 次獨立事件且 ΔT > 60 秒：清除前次紀錄，以本次作為新一輪第 1 次事件，回傳 'NEW_ROUND'。
        """
        st = self.error_001100_state
        if st["active"]:
            return "SAME_WINDOW"
        now = self.clock()
        if st["count"] >= 1 and st["first_at"] is not None and st["reenter_attempted"]:
            delta = now - st["first_at"]
            if delta <= ERROR_001100_WINDOW_SECONDS:
                st.update(active=True, active_exempt=False, count=st["count"] + 1,
                          last_confirmed_at=now, manual_wait_pending=True)
                self._popup_archive(frame, "notice", {
                    "reason": step.reason, "result": step.result, "error_code": ERROR_001100_CODE,
                    "action": "MANUAL_WAIT_120S", "delta_seconds": round(delta, 3),
                })
                msg = (f"錯誤代碼 001100 於 {delta:.1f} 秒內連續發生第 2 次獨立錯誤事件"
                       f"（判定時間窗 {ERROR_001100_WINDOW_SECONDS:.0f} 秒），"
                       f"疑似另一台裝置登入造成登入衝突，不按 OK，立即停止操作並進入固定 120 秒人工操作等待")
                self._record_screen(msg)
                raise HumanIntervention(msg)
            self._record_screen(
                f"錯誤代碼 001100 距前次獨立事件已達 {delta:.1f} 秒"
                f"（超過 {ERROR_001100_WINDOW_SECONDS:.0f} 秒判定時間窗），"
                f"不判定人工操作，清除前次紀錄並以本次視為新一輪第 1 次事件")
            st.update(active=True, active_exempt=False, first_at=now, count=1,
                      last_confirmed_at=now, reenter_attempted=False, manual_wait_pending=False)
            return "NEW_ROUND"
        st.update(active=True, active_exempt=False, first_at=now, count=1,
                  last_confirmed_at=now, reenter_attempted=False, manual_wait_pending=False)
        self._record_screen("首次確認獨立錯誤事件（錯誤代碼：001100，第 1 次），按 OK 返回標題畫面並嘗試重新登入")
        return "FIRST_EVENT"

    def enter_manual_wait(self, reason):
        """Keep the same cycle and lock owner; freeze only active patrol time."""
        self._skill_zoom_token=self._skill_zoom_waiting=self._skill_zoom_resume=None
        if self.patrol_since is not None:
            self.patrol_elapsed += self.clock() - self.patrol_since
            self.patrol_since = None
        if self.cycle_id:
            with self._update() as (_, cp, __, ___):
                self._defer_sweep(cp, "人工保護，重新辨識殘留")
                cp["manual_recovery"] = {"phase": "WAITING", "reason": str(reason), "at": guard.now()}
                cp.update(position=[0, 0], home_position=None, edges={}, still=0, unknown=0,
                          last_start=None, frame_changes=0, wait_stage={})
                cp.pop("home_helper_wait", None)
                for item in (cp["tracks"] + cp["pending_drops"] + list(cp.get("feet_owners", {}).values()) +
                             cp.get("bubble_reframe", {}).get("sites", [])):
                    item["unlocated"] = True
        else:
            self.start_recovery["manual_recovery"] = {"phase": "WAITING", "reason": str(reason), "at": guard.now()}
        self.recent_view = self.observation_baseline = None
        self.pending_sweep = self.last_help_sweep = None
        self.planned_target = self.planned_swipe_view = self.harvest_observation = None
        self.walking_target = None
        self.skill_started = None
        self.skill_return = False
        self.own_trigger = ""
        self.own_transition_pending = False
        self.registrations.clear()
        self.zoom_pending = self.auto_zoom

    def on_manual_wait_finished(self):
        """v24k: 固定 120 秒人工操作等待結束時清除本輪 001100 計數與判定時間紀錄。

        若等待前係停留在 001100 錯誤視窗，則為該持續存在的既有視窗設定豁免旗標，
        確保等待結束後按 OK 重試登入時不會將原視窗重新計為一個新事件。
        """
        st = self.error_001100_state
        if st["manual_wait_pending"] or st["count"] > 0 or st["first_at"] is not None:
            keep_dialog = bool(st["active"])
            self._reset_001100_round(keep_existing_dialog=keep_dialog)
            self._record_screen("固定 120 秒人工操作等待結束，已清除本輪錯誤代碼 001100 計數與時間紀錄，重新辨識目前畫面")

    def observe_manual_recovery(self):
        return self._capture()

    def recover_manual_camp(self, first_frame, first_view, frame, view):
        """One verified exit, or camera verification; never harvest/sell/research."""
        if first_view.camp and view.camp:
            self._mark_001100_cleared()
            change = self._background_change(first_view, view)["kind"]
            if change in ("TRANSLATED", "SCALE_CHANGED"):
                raise HumanIntervention("恢復檢查期間鏡頭仍在移動")
            if change != "STABLE":
                return "UNKNOWN"
            if self.zoom_pending:
                self._confirm_camp_zoom(first_view, frame, view, defer_input=True)
                return "PROGRESS"
            self.observation_baseline = (frame, view)
            return "READY"
        notices = [self._manual_exit(image) for image in (first_frame, frame)]
        a, b = notices
        if not self._is_error_001100(a) and not self._is_error_001100(b):
            self._mark_001100_cleared()
        same = (a and b and a.kind == b.kind and a.result == b.result and
                b.kind in ("RECOVER_TAP", "RECOVER_BACK") and
                (b.kind == "RECOVER_BACK" or self._same_button(a, b)))
        if same and b.result in REENTRY_PAGES:
            # v24k: 120 秒人工等待結束後若畫面仍為原本持續存在的 001100 視窗，
            # 或已處於標題／斷線等重入畫面，依既有安全核對按一次 OK／開始後，
            # 安全交棒回標準重入流程（回營後核對橫向並核對預設鏡頭再恢復巡場）。
            is_001100 = self._is_error_001100(a) and self._is_error_001100(b)
            if is_001100:
                if self.error_001100_state["active_exempt"]:
                    self._record_screen("等待 120 秒後原本的 001100 錯誤視窗仍存在（不重新計為新事件），按 OK 嘗試重新登入")
                else:
                    now = self.clock()
                    self.error_001100_state.update(
                        active=True, active_exempt=False, first_at=now, count=1,
                        last_confirmed_at=now, reenter_attempted=False, manual_wait_pending=False)
                    self._record_screen("等待 120 秒後辨識到新的 001100 錯誤視窗（第 1 次），按 OK 嘗試重新登入")
            else:
                self._record_screen(f"等待 120 秒後辨識到 {b.reason}，依既有復原流程執行安全操作")
            self._exit_page(frame, b, self._manual_exit)
            if is_001100:
                self.error_001100_state["reenter_attempted"] = True
            self.game_restarted(b.reason)
            attempt_key = "ERROR_001100" if is_001100 else b.result
            self._save_recovery({"page": b.result, "action": b.kind, "at": guard.now(),
                                 "rechecks": 0, "attempts": {attempt_key: 1}})
            return "HANDOFF_REENTRY"
        if same and b.result not in REENTRY_PAGES:
            if self.cycle_id:
                with self._update() as (_, cp, __, ___):
                    recovery = cp["manual_recovery"]
                    attempts = recovery.setdefault("exit_attempts", {})
                    if attempts.get(b.result, 0) >= 2 or sum(attempts.values()) >= 6:
                        raise EngineBlocked("MANUAL_RECOVERY_UNCONFIRMED：安全退出已達有限重試上限")
                    attempts[b.result] = attempts.get(b.result, 0) + 1
                    self._mark_camp_return(cp, "人工等待後安全離頁")
            else:
                recovery = self.start_recovery.setdefault("manual_recovery", {})
                attempts = recovery.setdefault("exit_attempts", {})
                if attempts.get(b.result, 0) >= 2 or sum(attempts.values()) >= 6:
                    raise EngineBlocked("MANUAL_RECOVERY_UNCONFIRMED：安全退出已達有限重試上限")
                attempts[b.result] = attempts.get(b.result, 0) + 1
            self._exit_page(frame, b, self._manual_exit)
            return "PROGRESS"
        return "UNKNOWN"

    def handoff_manual_reentry(self):
        """v24k: 人工等待結束並已對重入頁面送出安全操作後，解除人工等待鎖定並交棒回標準登入／縮遠流程。"""
        if self.cycle_id:
            with self._update() as (_, cp, __, ___):
                cp.setdefault("manual_recovery", {}).update(
                    phase="COMPLETED", completed_at=guard.now(), handoff="REENTRY")
                cp["wait_stage"] = {}
        else:
            self.start_recovery.setdefault("manual_recovery", {}).update(
                phase="COMPLETED", completed_at=guard.now(), handoff="REENTRY")
        self.zoom_pending = self.auto_zoom
        self.own_transition_pending = True
        self.step_expected_transition = True
        self.baseline_input_serial = self.latest_input_serial
        if self.patrol_since is None:
            self.patrol_since = self.clock()

    def complete_manual_recovery(self):
        if self.zoom_pending or not self.observation_baseline or not self.observation_baseline[1].camp:
            raise EngineBlocked("MANUAL_RECOVERY_UNCONFIRMED：營地與預設鏡頭尚未確認")
        if self.cycle_id:
            with self._update() as (_, cp, __, ___):
                cp["manual_recovery"].update(phase="COMPLETED", completed_at=guard.now())
                cp.pop("screen_recovery", None)
                cp["wait_stage"] = {}
        else:
            self.start_recovery.setdefault("manual_recovery", {}).update(
                phase="COMPLETED", completed_at=guard.now())
            self.start_recovery.pop("screen_recovery", None)
        self.own_transition_pending = False
        self.step_expected_transition = False
        self.baseline_input_serial = self.latest_input_serial
        if self.patrol_since is None:
            self.patrol_since = self.clock()

    def _capture_with_reuse(self, reuse_ref=None):
        self._capture_reuse_ref = reuse_ref
        try:
            return self._capture()
        finally:
            self._capture_reuse_ref = None

    def _next_frame(self, spacing):
        # Classification and any screenshots written since the previous capture
        # already consumed some or all of the animation interval.
        self.io.wait(max(0, self.captured_at + spacing - time.monotonic()))
        return self._capture()

    def _next_frame_with_reuse(self, spacing, reuse_ref=None):
        self._capture_reuse_ref = reuse_ref
        try:
            return self._next_frame(spacing)
        finally:
            self._capture_reuse_ref = None

    def _first_observation(self):
        recent, self.recent_view = self.recent_view, None
        if recent and time.monotonic() - recent[0] <= 3.0:
            return recent
        frame, view = self._capture()
        return self.captured_at, frame, view

    def _halt(self, frame, reason, recovery=None):
        path = self.io.evidence(frame, "blocked")
        with self._update() as (run, cp, owner, __):
            cp.update(latest_evidence=path, blocker=reason)
            if run.get("social_slot") and (run.get("social_due") or owner.get("social_schedule", {}).get("receipt")):
                social.fail(owner, guard.now(), reason, path)
        raise blocked(reason, recovery)

    def _limit_recovery(self, key):
        """Bounded host recovery for a stage that used all 24 drags.

        A camp-return search that still has a fresh search left is resumed
        (start() archives its counters, AGENTS 14.6 patrol counters stay).
        Anything else can only be cleared like a CMD restart: archive this
        unfinished cycle and start a new 0/4 cycle (never marked complete)."""
        if key.startswith(HOME_KEYS):
            run = self._state()[0]
            if len(run.get("home_searches", [])) + 1 < HOME_RETURN_SEARCHES:
                return "resume"
        return "reset_cycle"

    def _state(self):
        journal = getattr(self,"_active_journal",None)
        if journal is None:
            state = self.read()
        else:
            started = time.perf_counter()
            try:
                state = journal.read(self.cycle_id)
            finally:
                self.state_seconds += time.perf_counter()-started
        run = state["runs"][self.cycle_id]
        return run, run["cmd_checkpoint"], state["accounts"][self.account]

    @staticmethod
    def _stage(run, cp):
        if "station_route" in cp and run["completed_laps"]<LAPS:
            import sleep_station_route as stations
            return stations.stage(run,cp)
        if run["completed_laps"] >= LAPS:
            raise EngineBlocked("四圈已完成，不能繼續新增巡場方向")
        if cp["seek"]:
            if cp["seek"] not in SEEK_DIRECTIONS:
                raise EngineBlocked("COORDINATE_INVALID：起點只允許向下尋邊")
            return "patrol:seek-" + cp["seek"], cp["seek"]
        lap = run["completed_laps"] + 1
        index = sum(s["lap"] == lap for s in run["direction_stages"])
        if index >= len(DIRECTIONS):
            raise EngineBlocked("巡場方向證據與圈數不一致")
        direction = DIRECTIONS[index]
        return f"patrol:lap-{lap}-{direction}", direction

    @staticmethod
    def _world(target, cp):
        return [float(val - offset) for val, offset in zip(target.point, cp["position"])]

    @staticmethod
    def _compact_history_view(view):
        """v24h (運行流暢性 O5): 建立歷史快取用輕量副本，剝離 15.2 MB _preflight_static 與
        2.2 MB gray/normal 緩衝（保留 SIFT signature 與 features），不影響線上活躍 View。"""
        if view is None:
            return None
        try:
            old_bg = getattr(view, "background_cache", None)
            compact_bg = ({k: old_bg[k] for k in ("signature", "ids", "features") if k in old_bg}
                          if isinstance(old_bg, dict) else {})
            compact = replace(view)
            # View 下列 init=False 欄位由 replace 重設為預設值，逐一複製並剝離 _preflight_static。
            compact.background_cache = compact_bg
            for attr in ("feet_regions", "sweep_block", "illumination", "island_match", "home_snorlax",
                         "top_overlay", "offscreen_drops", "unresolved_bubble_points", "stage_timing", "_verified_by"):
                if hasattr(view, attr):
                    setattr(compact, attr, getattr(view, attr))
            compact._preflight_static = None
            compact._drop_group_cache = None
            compact._historical_view = True
            return compact
        except Exception:
            return view

    def _retire_source_view(self):
        # Both a completed live observation and a history lookup can evict
        # a verified PNG. GreenHistory still rejects live and preflight views.
        if len(self.drop_references) >= SOURCE_VIEW_CACHE:
            key = next(iter(self.drop_references))
            retired = self.drop_references.pop(key)
            reserve = getattr(self, "green_history", None)
            if reserve is not None:
                reserve.retain(key, retired)
                work = getattr(self,"work_reserve",None)
                if work is not None:
                    if (getattr(self,"_history_lookup_depth",0)
                            and getattr(self,"_preflight_anchor",None) is None
                            and getattr(self,"planned_target",None) is None
                            and getattr(self,"planned_swipe_view",None) is None):
                        work.remember(key,retired,reserve.entries.get(key))
                    else:
                        work.discard(key)

    def _cache_source_view(self, filename, view):
        """v24e/v24h: 剛完成辨識並寫入證據檔的完整營地畫面以輕量副本預填入 LRU 快取。"""
        if (not isinstance(filename, (str, Path)) or not filename or view is None
                or not getattr(view, "camp", False)
                or (getattr(view, "stage_timing", None) or {}).get("fast_preflight")):
            return
        path = guard.run_image(filename)
        if path is None:
            return
        if hasattr(self.vision, "remember_history"):
            self.vision.remember_history(path, view)
        stored = self._compact_history_view(view)
        if getattr(self,"green_history",None) is not None:
            self.green_history.entries.pop(path,None)
            if getattr(self,"work_reserve",None) is not None:
                self.work_reserve.discard(path)
        if path in self.drop_references:
            self.drop_references[path] = stored
            self.drop_references[path] = self.drop_references.pop(path)
        else:
            self._retire_source_view()
            self.drop_references[path] = stored

    def _source_view(self, filename):
        if not isinstance(filename, (str,Path)) or not filename:
            return None
        path = guard.run_image(filename)
        if path is None:
            return None
        if path in self.drop_references:
            # LRU: unlocated tracks re-project from their source on every new
            # view. A FIFO of 8 thrashed once a cycle held >8 such sources
            # (each miss = PNG decode + full inspect, ~0.9 s).
            self.drop_references[path] = self.drop_references.pop(path)
        else:
            started = time.perf_counter()
            reserve = getattr(self, "green_history", None)
            history = None
            work = getattr(self,"work_reserve",None)
            if (work is not None and getattr(self,"_history_lookup_depth",0)
                    and getattr(self,"_preflight_anchor",None) is None
                    and getattr(self,"planned_target",None) is None
                    and getattr(self,"planned_swipe_view",None) is None):
                # During a lighting transition only decode a local, *existing*
                # GreenHistory entry faster. Require identity of the frozen
                # metadata and equality of every stored numerical plane.
                if (not getattr(self,"_reserve_exact_only",False)
                        or work.mirrors(path, reserve.entries.get(path))):
                    history = work.restore(path)
                if history is not None:
                    reserve.entries.pop(path,None)
            if history is None and reserve is not None:
                history = reserve.restore(path)
            self._retire_source_view()
            if history is None and hasattr(self.vision, "history_view"):
                history = self.vision.history_view(path)
            elif history is None:
                from sleep_vision import as_canvas
                image = as_canvas(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR))
                history = self.vision.inspect(image)
            compact = self._compact_history_view(history)
            if reserve is not None and compact is not history and getattr(compact,"_historical_view",False):
                compact._from_history_png = True
                compact._verified_png = getattr(history,"_verified_png",None)
            self.drop_references[path] = compact
            self.history_seconds = getattr(self, "history_seconds", 0.0) + time.perf_counter() - started
        return self.drop_references[path]

    def _recover_stage_drops(self, history, cp):
        """Upgrade an old cycle from its last verified boundary pair, never from input coordinates."""
        stages = history.get("direction_stages", [])
        paths = stages[-1].get("evidence", []) if stages else []
        if not isinstance(paths,(tuple,list)) or len(paths) != 2 or paths[0] == paths[1]:
            return {"status":"NO_BOUNDARY_PAIR"}
        before, after = (self._source_view(path) for path in paths)
        report = {"status":"UNVERIFIED", "sources":list(paths), "source_cycle":history.get("cycle_id") or history.get("run_id")}
        if before is None or after is None or not (before.camp and after.camp):
            return report
        if self.vision.motion(before,after,"up") != "NO_MOVEMENT_CONFIRMED":
            return report
        active = cp["tracks"] + cp["pending_drops"]
        prior = history.get("cmd_checkpoint", {})
        # A later confirmed departure must not be resurrected by replaying an
        # older photo. An exhausted item must retain its existing ID and budget.
        resolved = [dict(t,state="PENDING",unlocated=True) for t in prior.get("tracks",[]) + prior.get("pending_drops",[])
                    if t["kind"] in DROP and t["state"] in ("DEPARTED","NO_LONGER_VISIBLE")]
        ledger = dict(cp,tracks=active+resolved,pending_drops=[])
        candidates = []
        for target in after.targets:
            if target.kind not in DROP:
                continue
            old = matching(target,before.targets)
            if old is not None and matching(old,after.targets) == target:
                candidates.append((target,None))
        # Some older, tiny icons were recognised only at one camera angle.
        # Verify the original object itself against both later landmark frames.
        # This may create a search hint only. It can never produce an input.
        body_afters = [t["after"] for t in prior.get("tracks", []) if t["kind"] in BODY and t.get("after")]
        for path in list(dict.fromkeys(body_afters))[-4:]:
            origin = self._source_view(path)
            if origin is None or not origin.camp or not any(t.kind in DROP for t in origin.targets):
                continue
            shifts = [self.vision.register(origin,v) for v in (before,after)]
            if None in shifts:
                continue
            for item in origin.targets:
                if item.kind not in DROP:
                    continue
                found = [self._relocate_icon(origin,item.point,v,d) for v,d in zip((before,after),shifts)]
                if None in found or not near(*found,12):
                    continue
                target = replace(item,point=found[-1])
                if not any(t.kind==target.kind and t.label==target.label and near(t.point,target.point,22)
                           for t,_ in candidates):
                    candidates.append((target,path))
        added = []
        for target, origin_path in candidates:
            if self._track(target,ledger,after):
                continue
            item = self._new_drop(target,cp,after,paths[1],spawned=False)
            item.update(unlocated=True, source_pair=list(paths))
            if origin_path:
                item["recognised_source"] = origin_path
            cp["pending_drops"].append(item)
            added.append(item["id"])
        report.update(status="CHECKED", added=added)
        return report

    @staticmethod
    def _relocate_icon(source, point, view, shift):
        # Both image and source are the same calibrated working resolution.
        # Colour on plain ground alone is insufficient. Require a textured
        # object core and a strong match in its registered neighbourhood.
        native_w = VIRTUAL_SIZE_WH[0]
        scale = source.image.shape[1] / native_w
        x,y = (round(i*scale) for i in point)
        X,Y = (round((i+d)*scale) for i,d in zip(point,shift))
        r,margin = 7,4
        height,width = source.image.shape[:2]
        if not (r<=x<width-r and r<=y<height-r and
                r+margin<=X<width-r-margin and r+margin<=Y<height-r-margin):
            return None
        original = source.image[y-r:y+r+1,x-r:x+r+1]
        if np.std(cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)) < 21:
            return None
        area = view.image[Y-r-margin:Y+r+margin+1,X-r-margin:X+r+margin+1]
        _,score,_,(a,b) = cv2.minMaxLoc(cv2.matchTemplate(area,original,cv2.TM_CCOEFF_NORMED))
        observed = area[b:b+2*r+1,a:a+2*r+1]
        if score < .94 or np.mean(cv2.absdiff(observed,original)) > 11:
            return None
        return round((X+a-margin)/scale), round((Y+b-margin)/scale)

    @staticmethod
    def _source_point(track, reference):
        if track.get("source_point"):
            return track["source_point"]
        if reference is not None:
            options = [t.point for t in reference.targets if (t.kind,t.label) == (track["kind"],track["label"])]
            if len(options) == 1:
                return options[0]
        return None

    def _source_view_cached(self, filename):
        """僅回傳已在記憶體 LRU 快取的歷史證據圖，絕不觸發磁碟讀取或全圖辨識。"""
        if not isinstance(filename, (str, Path)) or not filename:
            return None
        path = guard.run_image(filename)
        if path is None:
            return None
        cache = getattr(self, "drop_references", None)
        if isinstance(cache, dict) and path in cache:
            cache[path] = cache.pop(path)
            return cache[path]
        return None

    def _project_track(self, track, cp, view):
        if not track.get("unlocated"):
            return tuple(a+b for a,b in zip(track["world"], cp["position"]))
        src = track.get("source") or track.get("before")
        if not src:
            return None
        # v24d 修正（18:13 夜景 STALE_FRAME）：跨光線時段連續對位失敗達上限的舊證據圖，
        # 不再每步重讀 3840×2400 PNG 與執行耗時 SIFT（換時段自動重置）。
        from sleep_vision import time_period
        period = time_period(time.localtime().tm_hour)
        misses = getattr(self, "unlocated_misses", None)
        miss_key = (str(src), period)
        if isinstance(misses, dict) and misses.get(miss_key, 0) >= UNLOCATED_REGISTER_MISS_LIMIT:
            return None
        # 5 秒鮮度核對內（before_swipe／before_harvest）：直接重用錨點對位＋delta，
        # 不重讀磁碟 PNG 亦不重新對歷史圖跑 SIFT，避免拖慢超過 5 秒觸發 STALE_FRAME。
        anchor = getattr(self, "_preflight_anchor", None)
        if anchor is not None and anchor[1] is view:
            anchor_view, _, delta = anchor
            ref = self._source_view_cached(src)
            if ref is None:
                return None
            point = self._source_point(track, ref)
            if point is None:
                return None
            cached = getattr(self, "registrations", {}).get((id(ref), id(anchor_view)))
            if cached is None or delta is None:
                return None
            # A recycled id must not lend an older pair's shift to a new
            # observation. Reject this input without re-reading history.
            if not self._registration_matches(cached, ref, anchor_view):
                raise FrameChanged("前檢的歷史圖與配準依據已改變，重新觀察")
            if cached[2] is None:
                return None
            return (point[0] + cached[2][0] + delta[0], point[1] + cached[2][1] + delta[1])
        reference = self._source_view(src)
        if reference is None:
            return None
        point = self._source_point(track, reference)
        if point is None:
            return None
        # A separate, observation-only drop search may prove a scale
        # mismatch before the expensive translation fallback. The normal
        # miss accounting stays intact. No new registration is installed.
        conflict = False
        if getattr(view, "_drop_scan", None) is not None and track["kind"] in DROP:
            from sleep_history import blocked_translation
            conflict = blocked_translation(self.vision, reference, view)
        shift = None if conflict else self._registered_shift(reference,view)
        if shift is None:
            if isinstance(misses, dict):
                misses[miss_key] = misses.get(miss_key, 0) + 1
            return None
        if isinstance(misses, dict) and miss_key in misses:
            misses.pop(miss_key, None)
        return tuple(a+b for a,b in zip(point,shift))

    def _cache_registration(self, reference, view, shift):
        """v24i: 統一以 (weakref_a, weakref_b, shift) 3 元組寫入對位快取，
        既防 Python 物件回收後重用 id() 碰撞、根除 2-tuple IndexError，
        亦不再強引用 48 對未壓縮 30.5 MB View（直接釋放 ~1.4 GB 私有記憶體）。"""
        if not hasattr(self, "registrations"):
            return
        key = (id(reference), id(view))
        try:
            ref_a, ref_b = weakref.ref(reference), weakref.ref(view)
        except TypeError:
            ref_a, ref_b = (lambda _a=reference: _a), (lambda _b=view: _b)
        if key in self.registrations:
            self.registrations.pop(key, None)
        elif len(self.registrations) >= REGISTRATION_CACHE:
            # 先清除已回收的死亡 weakref，仍滿額再淘汰最舊一筆
            dead = [k for k, entry in self.registrations.items()
                    if isinstance(entry, tuple) and len(entry) == 3 and (
                        (callable(entry[0]) and entry[0]() is None)
                        or (callable(entry[1]) and entry[1]() is None))]
            for k in dead:
                self.registrations.pop(k, None)
            while len(self.registrations) >= REGISTRATION_CACHE:
                del self.registrations[next(iter(self.registrations))]
        self.registrations[key] = (ref_a, ref_b, shift)

    @staticmethod
    def _registration_matches(entry, reference, view):
        if not isinstance(entry, tuple) or len(entry) != 3:
            return False
        ra, rb, _ = entry
        return ((ra() if callable(ra) else ra) is reference
                and (rb() if callable(rb) else rb) is view)

    def _registered_shift(self, reference, view):
        key = (id(reference), id(view))
        entry = self.registrations.get(key)
        if self._registration_matches(entry, reference, view):
            self.registrations[key] = self.registrations.pop(key)  # LRU
            return entry[2]
        started = time.perf_counter()
        shift = self.vision.register(reference, view)
        if getattr(reference, "_historical_view", False) or getattr(view, "_historical_view", False):
            self.history_seconds = getattr(self, "history_seconds", 0.0) + time.perf_counter() - started
        self._cache_registration(reference, view, shift)
        return shift

    def _collect_stationary(self, previous, current):
        # A tap requires a live stationary camp, not evidence of an impassable
        # patrol boundary. Fixed terrain may stay put while much of the camp
        # changes colour or helpers walk.
        a,b = getattr(previous,"image",None), getattr(current,"image",None)
        if a is None or b is None or not hasattr(self.vision,"register"):
            return self.vision.motion(previous,current,"up") == "NO_MOVEMENT_CONFIRMED"
        if a.shape != b.shape or np.count_nonzero(cv2.absdiff(a[::3,::3],b[::3,::3]) > 8) < 4:
            return False
        # v24l (運行流暢性 O9): 若 current 已對 previous 通過 inspect_stationary_reuse／
        # inspect_body_preflight 之嚴格背景像素靜止驗證（且已通過上方非凍結畫面檢查），
        # 直接判定靜止，免去重複執行耗時 SIFT register()。
        if (getattr(previous, "camp", False) and getattr(current, "camp", False)
                and getattr(current, "_stationary_ref_id", None) == id(previous)
                and (getattr(current, "stage_timing", None) or {}).get("pixel_stationary")):
            return True
        shift = self._registered_shift(previous,current)
        if shift is not None:
            # FullScreen: the game's slow vertical camera settle between the
            # limits (~0.2 virtual px/s) is not a camera move for collection;
            # every tap point is re-detected on the latest frame anyway.
            return math.hypot(*shift) <= 4 or (abs(shift[0]) <= 3 and abs(shift[1]) <= 12)
        return self.vision.motion(previous,current,"up") == "NO_MOVEMENT_CONFIRMED"

    def _same_harvest(self, target, old, new):
        candidate = matching(target,new.targets,body_tolerance=80)
        if candidate and matching(candidate,old.targets,body_tolerance=80) == target:
            return candidate
        if (target.kind not in BODY
                or self._unresolved_near(old, target.kind, target.bubble, 260)
                or self._unresolved_near(new, target.kind, target.bubble, 260)):
            return None
        # A walking helper carries its bubble with it. Relax displacement only
        # for a single independently recognised species/balloon on each frame.
        pair = []
        species_ok = True
        for view in (old,new):
            owners = [p for name,p in getattr(view,"helpers",()) if name==target.label]
            options = [t for t in view.targets if t.kind==target.kind and t.label==target.label]
            if len(owners)==1 and len(options)==1 and near(owners[0],options[0].point,24):
                pair.append(options[0])
                continue
            # Several helpers of one species (e.g. two Heracross): accept only
            # the single candidate near the planned target whose own body was
            # recognised, and only if every other same-species balloon is far
            # away, so walking cannot swap two individuals.
            local = [t for t in options if near(t.point,target.point,115) and near(t.bubble,target.bubble,108)]
            if (len(local)!=1 or not any(near(p,local[0].point,24) for p in owners) or
                    any(t is not local[0] and near(t.bubble,target.bubble,230) for t in options) or
                    any(not near(p,local[0].point,24) and near(p,local[0].point,230) for p in owners)):
                species_ok = False
                break
            pair.append(local[0])
        if species_ok and len(pair) == 2:
            previous,current = pair
            if previous==target and near(previous.point,current.point,115) and near(previous.bubble,current.bubble,108):
                body_delta = tuple(b-a for a,b in zip(previous.point,current.point))
                bubble_delta = tuple(b-a for a,b in zip(previous.bubble,current.bubble))
                if near(body_delta,bubble_delta,42):
                    return current
        # v24e (工作三): 通用 "helper"（由氣泡分割身體、未列於 view.helpers）以及轉身後
        # 暫時降級為 "helper" 的移動幫手安全重定位；嚴格隔離周圍 230 px 內無其他同類氣泡或無關幫手，絕不錯換個體。
        if target.bubble is not None and (
            target.label == "helper"
            or any(t.kind == target.kind and t.label == "helper" for t in new.targets)
        ):
            old_same = [t for t in old.targets if t.kind == target.kind and t.bubble is not None]
            new_same = [t for t in new.targets if t.kind == target.kind and t.bubble is not None]
            cands = [
                t for t in new_same
                if (t.label == target.label or "helper" in (t.label, target.label))
                and near(t.bubble, target.bubble, WALKING_BUBBLE_RADIUS)
                and near(t.point, target.point, WALKING_BODY_RADIUS)
            ]
            if len(cands) == 1:
                cand = cands[0]
                body_d = (cand.point[0] - target.point[0], cand.point[1] - target.point[1])
                bub_d = (cand.bubble[0] - target.bubble[0], cand.bubble[1] - target.bubble[1])
                coherent = (near(body_d, bub_d, WALKING_DELTA_TOLERANCE)
                            or (near(cand.bubble, target.bubble, 36) and near(cand.point, target.point, 140)))
                other_old_near = any(o != target and near(o.bubble, cand.bubble, WALKING_ISOLATION_RADIUS) for o in old_same)
                other_new_near_orig = any(n != cand and near(n.bubble, target.bubble, WALKING_ISOLATION_RADIUS) for n in new_same)
                other_new_near_dest = any(n != cand and near(n.bubble, cand.bubble, WALKING_ISOLATION_RADIUS) for n in new_same)
                other_body_near = any(
                    not near(p, cand.point, 40) and near(p, cand.point, WALKING_ISOLATION_RADIUS)
                    for _, p in getattr(new, "helpers", ())
                )
                if coherent and not (other_old_near or other_new_near_orig or other_new_near_dest or other_body_near):
                    return cand
        return None

    def _track(self, target, cp, view):
        # Do not allocate a reserve on a normal short ledger, a pending
        # dispatch or a preflight. A source is still matched anew every time.
        if (len(cp.get("tracks",()))+len(cp.get("pending_drops",())) < SOURCE_VIEW_CACHE
                or getattr(self,"green_history",None) is None
                or getattr(self,"_preflight_anchor",None) is not None
                or getattr(self,"planned_target",None) is not None
                or getattr(self,"planned_swipe_view",None) is not None
                or getattr(view,"scene_key",None)!="greengrass_isle"
                or not getattr(view,"camp",False) or not getattr(view,"hud_verified",False)
                or getattr(view,"top_overlay",False)
                or (getattr(view,"stage_timing",None) or {}).get("fast_preflight")):
            return self._lookup_track(target,cp,view)
        return self._history_read(view,self._lookup_track,target,cp,view)

    def _history_read(self,view,method,*args):
        exact_only = bool(getattr(view,"illumination",None))
        if getattr(self,"work_reserve",None) is None:
            if exact_only:
                return method(*args)
            from sleep_history import WorkReserve
            self.work_reserve=WorkReserve()
        prior = getattr(self,"_reserve_exact_only",False)
        self._reserve_exact_only = prior or exact_only
        self._history_lookup_depth=getattr(self,"_history_lookup_depth",0)+1
        try:
            return method(*args)
        finally:
            self._history_lookup_depth-=1
            self._reserve_exact_only=prior

    def _lookup_track(self, target, cp, view):
        candidates = [t for t in cp["tracks"] + cp.get("pending_drops", []) if t["kind"] == target.kind
                      and (t["label"] == target.label or (
                          target.kind in BODY and t["state"] == "PRESENT"
                          and "helper" in (t["label"], target.label)))
                      and t["state"] in ("UNKNOWN", "PRESENT", "PENDING", "SEEN")
                      and not t.get("superseded_by_spawn")]
        if (target.kind in DROP and len(candidates)>1
                and getattr(self, "green_history", None) is not None
                and getattr(self, "_preflight_anchor", None) is None
                and getattr(self, "planned_target", None) is None
                and getattr(self, "planned_swipe_view", None) is None
                and getattr(view, "scene_key", None) == "greengrass_isle"
                and getattr(view, "camp", False) and getattr(view, "hud_verified", False)
                and not getattr(view, "top_overlay", False) and not getattr(view, "illumination", None)
                and not (getattr(view, "stage_timing", None) or {}).get("fast_preflight")):
            from sleep_history import protect_ground_scan
            started = time.perf_counter()
            protect_ground_scan(getattr(self, "drop_references", None), SOURCE_VIEW_CACHE, candidates)
            self.history_seconds = getattr(self, "history_seconds", 0.0) + time.perf_counter() - started
        base_radius = 125 if target.kind in BODY else 28
        matched = []
        peers = [t for t in view.targets if t.kind == target.kind
                 and (t.label == target.label or (target.kind in BODY and "helper" in (t.label, target.label)))]
        for t in candidates:
            radius = 240 if target.kind in BODY and t["state"] == "PRESENT" else base_radius
            point = self._project_track(t, cp, view)
            if point is not None and t.get("possible_residual_worlds"):
                # Residual candidates share the source object's retry budget
                # after a pause/zoom too. Register the source first, then carry
                # each candidate's displacement into the new camera system.
                hints = [tuple(q+a-b for q,a,b in zip(point,p,t["world"]))
                         for p in t["possible_residual_worlds"]]
                if any(near(target.point, p, radius) for p in hints):
                    point = target.point  # quota association only; live recognition still owns the input point
            if point is None and t.get("unlocated"):
                anchor = getattr(self, "_preflight_anchor", None)
                src_path = t.get("source") or t.get("before")
                # The body fallback below can use only an explicit old
                # point to veto a duplicate. It never examines the old pixels
                # or neighbours. Keep the full lookup if the point is absent.
                if (target.kind in BODY and t.get("source_point") and getattr(self,"_history_lookup_depth",0)
                        and not getattr(self,"_reserve_exact_only",False)):
                    ref = None
                else:
                    ref = (self._source_view_cached(src_path) if anchor is not None and anchor[1] is view
                           else self._source_view(src_path))
                old_point = self._source_point(t, ref)
                compare_site = getattr(self.vision, "same_drop_site", None)
                verdict = None
                if ref is not None and old_point and target.kind in DROP and compare_site:
                    verdict = compare_site(ref, old_point, view, target.point)
                if verdict is True:
                    point = target.point
                elif verdict is None and old_point and (t["state"] == "PENDING" or
                        t["attempts"] + bool(t.get("possible_prior_ids")) >= 2):
                    # Protect a plausible exhausted site even if the terrain is
                    # too featureless for registration. The same neighbour and
                    # relative position can forbid a tap, never authorize one.
                    point = old_point
                    if target.kind in DROP and ref is not None:
                        aligned = []
                        for label, old_body in getattr(ref, "helpers", ()):
                            if math.dist(old_body,old_point) > 330:
                                continue
                            for new_label, new_body in getattr(view, "helpers", ()):
                                if label == new_label:
                                    projected = tuple(p+b-a for p,a,b in zip(old_point,old_body,new_body))
                                    if near(projected,target.point,radius):
                                        aligned.append(projected)
                        if len(aligned) == 1:
                            point = aligned[0]
            if point is None or not near(target.point, point, radius):
                continue
            distance = math.dist(target.point, point)
            if any(p != target and math.dist(p.point, point) < distance for p in peers):
                continue
            if (target.kind in BODY and t["state"] != "PENDING" and
                    (t["state"]=="UNKNOWN" or t["attempts"] >= 2) and self._old_bubble_cleared(t,cp)):
                continue
            matched.append((distance, -t["attempts"], t))
        return min(matched, key=lambda item: item[:2])[2] if matched else None

    def _old_bubble_cleared(self, track, cp):
        # The next submitted observation follows this track in the ledger.
        # A clock interval alone cannot turn an old bubble into a new one.
        i = next((index for index,t in enumerate(cp["tracks"]) if t["id"]==track["id"]),-1)
        start, after = track.get("before"),track.get("after")
        if not start or not after or i < 0:
            return None
        later = next((t.get("before") for t in cp["tracks"][i+1:] if t.get("before") and t["before"]!=after),None)
        if not later:
            return None
        key = (track["id"],start,after,later)
        if key not in self.bubble_clearance:
            origin = self._source_view(start)
            ends = [self._source_view(p) for p in (after,later)]
            proof = None
            ordered = False
            if origin and all(v is not None and v.camp for v in ends):
                try:
                    paths = [guard.run_image(p) for p in (start, after, later)]
                    if None in paths:
                        return None
                    a,b,c = (p.stat().st_mtime_ns for p in paths)
                    ordered = a < b < c
                except OSError:
                    pass
            if ordered:
                candidates = [t for t in origin.targets if t.label==track["label"] and t.kind==track["kind"]]
                if track.get("source_point"):
                    candidates = [t for t in candidates if near(t.point,track["source_point"],40)]
                if len(candidates)==1 and all(self._owner_without_bubble(origin,candidates[0],v) for v in ends):
                    proof = (str(paths[1]), str(paths[2]))
            if len(self.bubble_clearance)>=64:
                del self.bubble_clearance[next(iter(self.bubble_clearance))]
            self.bubble_clearance[key] = proof
        return self.bubble_clearance[key]

    def _owner_without_bubble(self, origin, old, view):
        shift = self._registered_shift(origin,view)
        if shift is None:
            return False
        expected = tuple(a+b for a,b in zip(old.point,shift))
        anchor = tuple(b+d for b,d in zip(old.bubble,shift))
        if (any(t.kind == old.kind and (near(t.point,expected,260) or near(t.bubble,anchor,160))
                for t in view.targets) or any(k == old.kind and near(p,anchor,160)
                for k,p,_ in getattr(view, "reframe_bubbles", ()))):
            return False
        owners = [p for label,p in getattr(view,"helpers",()) if label==old.label and near(p,expected,100)]
        # A generic segmented owner is intentionally absent from helpers once
        # its balloon has cleared. Require two registered, unobstructed views
        # at its own site rather than requiring an unrelated species template.
        generic = old.label == "helper" and not owners
        if (old.kind in self._unresolved(view) or (not generic and len(owners)!=1)
                or not tappable(anchor, 28) or not tappable(expected, 8)
                or geo.in_hud_native(geo.to_native(anchor), margin=24)
                or geo.in_hud_native(geo.to_native(expected), margin=8)):
            return False
        scale = origin.image.shape[1]/VIRTUAL_SIZE_WH[0]
        def white(image, point):
            x,y = (round(v*scale) for v in point)
            if x<10 or y<10 or x>=image.shape[1]-10 or y>=image.shape[0]-10:
                return None
            return image[y-9:y+10,x-9:x+10].min(axis=2)>218
        mask = white(origin.image,old.bubble)
        if mask is None or mask.mean()<.15:
            return False
        anchors = [anchor]
        if not generic:
            anchors.append(tuple(b+d-a for b,d,a in zip(old.bubble,owners[0],old.point)))
        for anchor in anchors:
            pixels = white(view.image,anchor)
            if pixels is None or (pixels & mask).sum() >= .28*mask.sum():
                return False
        return True

    def _possible_prior(self, target, cp, view):
        """Reserve one possible old input separately from this object's actual taps."""
        possible = []
        for old in cp["tracks"]:
            if (not old.get("unlocated") or not old["attempts"] or old.get("superseded_by_spawn")
                    or old["state"] not in ("UNKNOWN","PRESENT","PENDING")
                    or (old["kind"],old["label"]) != (target.kind,target.label)):
                continue
            if self._project_track(old, cp, view) is not None:
                continue  # a successful registration placed the old object elsewhere
            reference = self._source_view(old.get("source") or old.get("before"))
            point = self._source_point(old, reference)
            compare_site = getattr(self.vision, "same_drop_site", None)
            if reference is not None and point and compare_site and compare_site(reference, point, view, target.point) is False:
                continue
            possible.append(old["id"])
        return possible

    def _new_drop(self, target, cp, view, source, spawned):
        return {"id": uuid.uuid4().hex[:8], "kind":target.kind, "label":target.label,
                "world":self._world(target,cp), "source_point":list(target.point), "source":source,
                "attempts":0, "possible_prior_ids":[] if spawned else self._possible_prior(target,cp,view),
                "state":"SEEN", "rescan_count":0}

    def _ingredient_flight(self, target, before, early, late, badges):
        """Return only detached, transient observations. Never modify an existing track."""
        if (target.kind!="ingredient" or badges not in (("space",None),("space","space"))
                or not all(getattr(v,"camp",False) and getattr(v,"image",None) is not None
                           and v.image.shape==(geo.WORK[1],geo.WORK[0],3) for v in (before,early,late))
                or not getattr(before,"scene_key",None) or not before.scene_key==early.scene_key==late.scene_key
                or before is early or early is late or before is late):
            return ()
        def drops(v):
            return [t for t in (*v.targets,*getattr(v,"observed_drops",()),
                                *getattr(v,"blocked_sightings",())) if t.kind in DROP]
        other=drops(before)+drops(late)
        x0,y0=target.point
        found=[]
        for t in (*early.targets,*getattr(early,"observed_drops",())):
            if t.kind!="ingredient":
                continue
            x,y=t.point
            if (y0-y<145 or y<350 or abs(x-geo.VIRTUAL[0]/2)>abs(x0-geo.VIRTUAL[0]/2)+20
                    or abs(x-x0)>1.45*(y0-y) or any(near(t.point,o.point,110) for o in other)):
                continue
            # The same terrain patch must be visible before and after, and
            # clearly occluded only while the bag count is displayed.
            u,v=round(x*geo.WORK[0]/geo.VIRTUAL[0]),round(y*geo.WORK[1]/geo.VIRTUAL[1])
            tiles=[z.image[v-14:v+14,u-14:u+14] for z in (before,early,late)]
            if any(a.shape!=(28,28,3) or a.dtype!=np.uint8 for a in tiles):
                continue
            def changed(a,b):
                return np.count_nonzero(cv2.absdiff(tiles[a],tiles[b]).max(axis=2)>25)/784
            if changed(0,2)<=.025 and min(changed(0,1),changed(1,2))>=.75:
                found.append(t)
        if not found or not all(self._collect_stationary(a,b) for a,b in
                                ((before,early),(early,late),(before,late))):
            return ()
        return tuple(found)

    def _remember_drops(self, frame, view, *, source=None, spawned=(), skip=None, flight=()):
        """Observation only. A ledger entry never supplies input coordinates."""
        drops = [t for t in (*view.targets,*getattr(view,"observed_drops",())) if t.kind in DROP and
                 not (skip and t.kind == skip.kind and t.label == skip.label and near(t.point, skip.point, 22))]
        if not view.camp or not drops:
            return
        if flight and any(t is f for t in drops for f in flight):
            proof=self.io.evidence(frame,"ingredient-flight")
            if proof:
                moved=[(t.label,t.point) for t in drops if any(t is f for f in flight)]
                self._record_screen(f"非滿額食材飛行候選 {moved}，前後同地形未見，不據此折返或認定收進；原圖 {proof}")
                drops=[t for t in drops if not any(t is f for f in flight)]
                if not drops:
                    return
        _, cp, _ = self._state()
        additions = []
        for t in drops:
            track = self._track(t, cp, view)
            if not track or (t in spawned and track["attempts"]):
                # 避免同一世界座標的未收取掉落物重複寫入多筆 pending_drops 膨脹快取
                world = self._world(t, cp)
                if not track and any(
                    old["kind"] == t.kind and old["label"] == t.label and old["state"] == "SEEN"
                    and not old.get("unlocated") and old.get("world") and near(old["world"], world, 24)
                    for old in cp.get("pending_drops", [])
                ):
                    continue
                additions.append((t, track["id"] if track else None))
        if not additions:
            return
        source = source or self.io.evidence(frame, "ground-drops")
        self._cache_source_view(source, view)
        with self._update() as (_, cp, __, ___):
            for target, replaced in additions:
                if replaced:
                    previous = next(t for t in cp["tracks"] if t["id"] == replaced)
                    previous["superseded_by_spawn"] = source
                cp["pending_drops"].append(self._new_drop(target,cp,view,source,target in spawned))

    def before_swipe(self, before_frame, fresh_frame, points=None):
        """The ADB host calls this on its last capture, before dispatch."""
        if not self.cycle_id or self.planned_swipe_view is None:
            return
        t_vis0 = time.perf_counter()
        reuse_fn = getattr(self.vision, "inspect_stationary_reuse", None)
        if callable(reuse_fn) and getattr(self.planned_swipe_view, "camp", False):
            view = reuse_fn(fresh_frame, self.planned_swipe_view)
        else:
            view = self.vision.inspect(fresh_frame)
        self.vision_seconds = getattr(self, "vision_seconds", 0.0) + (time.perf_counter() - t_vis0)
        if not view.camp:
            self._guard_manual_page(self.planned_swipe_view, fresh_frame, view)
            raise FrameChanged("拖曳前營地已改變，重新觀察")
        fast_stationary = getattr(view, "_stationary_ref_id", None) == id(self.planned_swipe_view)
        if fast_stationary:
            self._cache_registration(self.planned_swipe_view, view, (0.0, 0.0))
            delta = (0.0, 0.0)
        else:
            self._guard_geometry(self.planned_swipe_view, view)
            delta = self._registered_shift(self.planned_swipe_view, view)
            if delta is None and static_world(self.planned_swipe_view, view):
                delta = (0.0, 0.0)
        run, cp, account = self._state()
        ignore_hud = getattr(self, "swipe_ignore_hud_target", None)
        ignore_bubble = getattr(ignore_hud, "bubble", None)
        verified_owner = None
        if ignore_hud is not None:
            verified_owner = self._same_harvest(ignore_hud, self.planned_swipe_view, view)
            extension = getattr(self,"_hud_extended",None)
            if extension:
                planned,original,old = extension
                if (planned is not self.planned_swipe_view or original is not ignore_hud
                        or not verified_owner or view.scene_key!=planned.scene_key or delta is None
                        or math.hypot(*delta)>4 or not self._collect_stationary(planned,view)
                        or not verified_owner.bubble or not near(verified_owner.bubble,ignore_bubble,30)):
                    raise FrameChanged("底部輪廓重取景前未能核實同一幫手及地形")
                measured = self.observations.lower_repeat(view,verified_owner,old)
                if not measured or self._hud_row_side(replace(verified_owner,owner_box=measured[1]))!="down":
                    raise FrameChanged("底部輪廓已變更，重新核實氣泡與身體")
            elif verified_owner is not None and self._hud_row_side(verified_owner) != self._hud_row_side(ignore_hud):
                verified_owner = None
            if verified_owner is None:
                cues = list(getattr(view, "unresolved_bubble_points", ()) or ())
                cues.extend((k, pt) for k, pt, _ in getattr(view, "reframe_bubbles", ()))
                same_cue = ignore_bubble and any(k == ignore_hud.kind and near(pt, ignore_bubble, 36) for k, pt in cues)
                neighbours = any(t.kind in BODY and near(t.point, ignore_hud.point, WALKING_ISOLATION_RADIUS)
                                 for t in view.targets)
                if not same_cue or neighbours:
                    raise FrameChanged("拖曳前出現氣泡或幫手歸屬改變，先重新核對")
        self._preflight_anchor = (self.planned_swipe_view, view, delta)
        try:
            available = any(PRIORITY[t.kind] <= self.swipe_priority
                            and t is not verified_owner
                            and self._eligible(t, run, cp, account, view)
                            for t in view.targets)
        finally:
            self._preflight_anchor = None
        unres_pts = getattr(view, "unresolved_bubble_points", None)
        if ignore_hud is not None and ignore_bubble is not None and unres_pts:
            unresolved = any(PRIORITY[k] <= self.swipe_priority
                             and not (k == ignore_hud.kind and near(pt, ignore_bubble, 36))
                             for k, pt in unres_pts)
        else:
            unresolved = any(PRIORITY[k] <= self.swipe_priority for k in self._unresolved(view))
        new_edge = any(PRIORITY[k] < self.swipe_priority
                       and not (ignore_hud is not None and ignore_bubble is not None
                                and k == ignore_hud.kind and near(pt, ignore_bubble, 36))
                       for k, pt, __ in getattr(view, "reframe_bubbles", ()))
        if ((available or unresolved or new_edge or (not self.observation_swipe and self._feet(view,account) == "DROPS"))
                and not self._deferred_swipe_allows(view,self.planned_swipe_view,account)):
            self._remember_drops(fresh_frame, view)
            if cp.get("frame_changes", 0) < 2:
                self.recent_view = time.monotonic(), fresh_frame, view
                raise FrameChanged("拖曳前出現氣泡、掉落物或腳邊遮擋，先重新核對")
            # Already re-observed twice without yielding a stable harvestable
            # target (e.g., flickering/occluded cue). Remember any drops and
            # allow the swipe below only if the corridor is still clear.
            self.deferred_reason = self.deferred_reason or "拖曳前反覆出現不穩定目標，保留複查並繼續巡場"
        if points is not None:
            shift = (0.0, 0.0) if fast_stationary else self._registered_shift(self.planned_swipe_view,view)
            if shift is None and static_world(self.planned_swipe_view, view):
                # v17x: few features (e.g. Snorlax filling the view) defeat the
                # registration although nothing moved; identical pixels in the
                # world band are proof enough of a still camera.
                shift = (0.0, 0.0)
            if getattr(self,"_station_dispatch",None) is not None:
                import sleep_station_route as stations
                token=self._station_dispatch
                if (token[:2]!=(id(before_frame),tuple(points)) or shift is None or math.hypot(*shift)>5
                        or not stations.field.usable(self.planned_swipe_view,view)
                        or not all(stations.secure(self.vision,v,points) for v in (self.planned_swipe_view,view))):
                    self.recent_view=time.monotonic(),fresh_frame,view
                    raise FrameChanged("定點巡場地形或路徑已變動，未送出")
                self.dispatched_path=tuple(points)
                return True
            if shift is not None and math.hypot(*shift)<=5 and not clear_path(self.vision,view,points):
                # Only the corridor failed (a leaf particle, a shade edge or a
                # helper crossing it). Use a trimmed/offset variant of the same
                # drag if it is fully clear on BOTH the planned and this fresh
                # frame; otherwise fall through and re-plan as before.
                replacement = self._dispatch_variant(self.planned_swipe_view, view, points)
                if replacement is not None:
                    self.dispatched_path = replacement
                    self.dispatch_variants = getattr(self, "dispatch_variants", 0) + 1
                    return replacement
            if shift is None or math.hypot(*shift)>5 or not clear_path(self.vision,view,points):
                self.recent_view = time.monotonic(),fresh_frame,view
                cause = ("背景無法對位" if shift is None else
                         f"背景位移 {math.hypot(*shift):.0f}px" if math.hypot(*shift)>5 else "路徑被遮擋")
                error = FrameChanged(f"營地鏡頭或拖曳路徑已變動，依目前地面重新選路：{cause}")
                error.coordinate_unconfirmed = shift is None or math.hypot(*shift)>5
                raise error
            self.dispatched_path = tuple(tuple(p) for p in points)
            return True

    def _dispatch_variant(self, planned, fresh, points):
        """Same-direction corridor variants for a drag whose exact line just failed.

        Each variant keeps the planned axis and direction, stays at least 70%
        of the planned length (never under 68 native px), and must pass the
        full clear_path test on both the planned frame and the fresh frame.
        A boundary retest keeps its required distinct start point.
        """
        (x1, y1), (x2, y2) = points
        length = math.dist((x1, y1), (x2, y2))
        if length < 1:
            return None
        ux, uy = (x2-x1)/length, (y2-y1)/length
        avoid = getattr(self, "swipe_avoid_start", None)
        options = []
        for trim in (.08, .15, .22, .30):
            for lateral in (0, 15, -15, 30, -30):
                keep = length * (1 - trim)
                if keep < 68:
                    continue
                # Trim symmetrically so the drag keeps its centre.
                cut = (length - keep) / 2
                ox, oy = -uy*lateral, ux*lateral
                a = (round(x1 + ux*cut + ox), round(y1 + uy*cut + oy))
                b = (round(x2 - ux*cut + ox), round(y2 - uy*cut + oy))
                options.append((trim + abs(lateral)/100, a, b))
        for _, a, b in sorted(options):
            if avoid is not None and near(a, avoid, 24):
                continue
            if clear_path(self.vision, planned, (a, b)) and clear_path(self.vision, fresh, (a, b)):
                return (a, b)
        return None

    def _fallback_yielded(self, target):
        """v32 (F.39): this bubble already cancelled one residual-drop fallback in the window."""
        now = getattr(self, "clock", time.monotonic)()
        point = target.bubble or target.point
        records = [r for r in getattr(self, "_fallback_yields", ()) if now - r[2] <= FALLBACK_YIELD_SECONDS]
        self._fallback_yields = records
        return any(kind == target.kind and near(where, point, FALLBACK_YIELD_RADIUS) for kind, where, _ in records)

    def _record_fallback_yield(self, targets):
        now = getattr(self, "clock", time.monotonic)()
        records = [r for r in getattr(self, "_fallback_yields", ()) if now - r[2] <= FALLBACK_YIELD_SECONDS]
        records.extend((t.kind, tuple(t.bubble or t.point), now) for t in targets)
        self._fallback_yields = records[-16:]

    def before_harvest(self, before_frame, fresh_frame):
        target = self.planned_target
        if target is None:
            return
        base_frame, old, _, _, _ = self.harvest_observation
        if before_frame is not base_frame:
            raise FrameChanged("採集依據已替換，重新核對")
        # v24e (工作三加速): 幫手身體點擊前檢優先使用快速靜止前檢（約 0.25 秒，非靜止／換頁／換光線自動回退完整 inspect）。
        started = time.perf_counter()
        if target.kind in BODY and hasattr(self.vision, "inspect_body_preflight"):
            view = self.vision.inspect_body_preflight(fresh_frame, old)
        elif (target.kind in DROP and getattr(old, "camp", False)
              and not (target.kind == "ingredient" and target.label == "pureoil")
              and callable(getattr(self.vision, "inspect_stationary_reuse", None))):
            view = self.vision.inspect_stationary_reuse(fresh_frame, old)
        else:
            view = self.vision.inspect(fresh_frame)
        self.vision_seconds = getattr(self, "vision_seconds", 0.0) + (time.perf_counter() - started)
        self.last_preflight_timing = dict(getattr(view, "stage_timing", None) or {})
        self.last_preflight_relocated = None
        self._guard_manual_page(old, fresh_frame, view)
        # v24f (工作三加速): 快速前檢已透過嚴格像素／特徵驗證與 old 靜止對位時，
        # 直接重用 (0, 0) 靜止結果，省去 0.6～1.2 秒冗餘 SIFT（非靜止或一般 inspect 仍完整執行 _guard_geometry 與 SIFT）。
        fast_stationary = bool(view.camp and getattr(view, "_stationary_ref_id", None) == id(old))
        if fast_stationary:
            self._cache_registration(old, view, (0.0, 0.0))
            delta = (0.0, 0.0)
        else:
            self._guard_geometry(old, view)
            delta = self._registered_shift(old, view) if hasattr(self.vision, "register") and getattr(old, "image", None) is not None else (0.0, 0.0)
        rank = PRIORITY[target.kind]
        current = self._same_harvest(target,old,view) if view.camp else None
        retry_event = getattr(self,"planned_skill_retry",None)
        if (current is None and not retry_event and target.kind=="ingredient" and target.label=="pureoil"
                and getattr(self.io.adapter,"landscape",False) and self.io.owns_input and not self.io.manual_wait
                and not self.alternate_touch and not fast_stationary):
            from sleep_oil_site import verify
            current=verify(self.vision,old,view,target,delta)
            if current is not None:
                self.last_preflight_timing["pureoil_box_recheck"]=True
        if retry_event:
            if current is None or not self._same_blocked_helper(current,view,retry_event):
                raise FrameChanged("送出技能重試前，無法再次辨認原受阻幫手")
            rank = -1  # The only authorized target in this step is the original helper.
        higher = [t for t in view.targets if PRIORITY[t.kind] < rank]
        available = False
        new_higher = False
        eligible_higher = []
        settled_yield = []
        fallback = getattr(self, "_drop_fallback_over_walking", False) and target.kind in DROP
        self._preflight_anchor = (old, view, delta)
        try:
            if current is not None and higher:
                run,cp,account = self._state()
                eligible_higher = [t for t in higher if self._eligible(t,run,cp,account,view)]
                if fallback and eligible_higher:
                    # 僅當該高優先氣泡已停止走動（可穩定對應）或是新出現的氣泡時才打斷殘留掉落物補收；
                    # 若 old 已於 unresolved_bubble_points 拍到該氣泡（例如底部按鈕列旁未歸屬氣泡），不誤判為新出現。
                    # v35e-03：View.unresolved_bubbles 只有種類字串，座標在 unresolved_bubble_points；
                    # 誤讀前者曾造成 ValueError（2026-12-18 5 次）。
                    prior_unres = getattr(old, "unresolved_bubble_points", ()) or ()
                    new_higher = any(
                        not (any(o.kind == h.kind and o.bubble and h.bubble and near(o.bubble, h.bubble, FALLBACK_YIELD_RADIUS)
                                 for o in old.targets)
                             or any(isinstance(item, (tuple, list)) and len(item) == 2
                                    and item[0] == h.kind and item[1] and h.bubble
                                    and near(item[1], h.bubble, FALLBACK_YIELD_RADIUS)
                                    for item in prior_unres))
                        for h in eligible_higher
                    )
                    settled = [h for h in eligible_higher if self._same_harvest(h, view, old) is not None]
                    # v32 (F.39): the planner already passed over these on its own frames.
                    # Each such bubble gets one renewed planning chance per window.
                    settled_yield = [h for h in settled if not self._fallback_yielded(h)]
                    available = new_higher or bool(settled_yield)
                    if new_higher:
                        settled_yield = []
                else:
                    available = bool(eligible_higher)
        finally:
            self._preflight_anchor = None
        if fallback:
            unres_higher = (
                "candy" in self._unresolved(view)
                or self._unresolved_near(view, "help", target.point, 350)
            )
        else:
            unres_higher = any(PRIORITY[k] < rank for k in self._unresolved(view))
        # Same decision as before; the detail only names which check failed.
        cause = ("目標無法在新畫面重新對應" if current is None else
                 "營地未確認靜止" if not (fast_stationary or self._collect_stationary(old,view)) else
                 "出現優先度更高的目標" if available else
                 "出現優先度更高且歸屬待確認的氣泡" if unres_higher else
                 "邊緣出現優先度更高的氣泡" if any(PRIORITY[k] < rank for k,_,__ in getattr(view,"reframe_bubbles", ())) else
                 None)
        if cause:
            if cause == "出現優先度更高的目標" and settled_yield:
                self._record_fallback_yield(settled_yield)
            self._remember_drops(fresh_frame, view)
            if not self.last_preflight_timing.get("fast_preflight"):
                self.recent_view = time.monotonic(), fresh_frame, view
            changed = FrameChanged(f"採集前的目標或優先順序改變，先重新核對：{cause}")
            if cause == "出現優先度更高的目標" and target.kind in DROP:
                # Save the missing preflight evidence only after rolling back
                # the unsent intent. No image I/O on the successful tap path.
                reason = ("ordinary" if not fallback else "new" if new_higher else "settled")
                prior = [(o.kind, o.label, o.bubble) for o in old.targets if o.kind in BODY]
                fresh = [(o.kind, o.label, o.bubble) for o in eligible_higher]
                charged = [(o.kind, o.bubble) for o in settled_yield]
                changed.drop_yield = (fresh_frame, reason, prior, fresh, charged)
            raise changed
        source, track_id = self.harvest_observation[3:]
        plan_source = source
        touch = current.point
        if target.kind in BODY and not near(current.point, target.point, 8):
            self.last_preflight_relocated = (tuple(target.point), tuple(current.point))
        if self.alternate_touch:
            touch = getattr(current,"alternate",None)
            if not touch or not in_action(touch,8) or not near(touch,target.alternate,10):
                raise FrameChanged("原果實第二處實心果肉無法重新確認")
        # v24 (#7 加速): 若最新目標與原目標距離在 18 虛擬像素以內且非替換果肉觸點，
        # 不重複寫入 3840×2400 的 fresh PNG 與 runtime.json，避免 5 秒核對時窗因硬碟寫入逾時。
        if (current != target and not near(current.point, target.point, 18)) or self.alternate_touch:
            source = self.io.evidence(fresh_frame,"fresh-"+target.kind)
            self._cache_source_view(source, view)
            with self._update() as (_, state_cp, __, ___):
                intent = state_cp.get("intent") or {}
                if intent.get("track") != track_id or intent.get("status") != "PLANNED":
                    raise FrameChanged("採集意圖已替換，重新核對")
                other = self._track(current,state_cp,view)
                if other and other["id"] != track_id and (other["state"]=="PENDING" or
                        other["attempts"]+bool(other.get("possible_prior_ids")) >= 2):
                    raise FrameChanged("新的點位與已有嘗試額度重疊，重新核對")
                track = next(t for t in state_cp["tracks"] if t["id"] == track_id)
                track.update(before=source,source=source,source_point=list(current.point),world=self._world(current,state_cp))
                if target.kind in BODY and current.label != track.get("label"):
                    track["label"] = current.label
                intent.update(point=list(touch),source=source)
                state_cp["latest_evidence"] = source
        if current.kind in BODY and getattr(self,"observations",None):
            measured_at = time.perf_counter()
            self.observations.bind(old,view,current,track_id,getattr(self,"camera",None))
            # Near relocations keep the historical ledger path. Retain the
            # actual preflight separately, with no file I/O before dispatch.
            pin = getattr(self.io,"pin_diagnostic",None)
            if source == plan_source and callable(pin) and getattr(self.observations,"bound",None):
                view._tap_proof = (track_id,view._field_token,pin(fresh_frame))
            self.vision_seconds += time.perf_counter() - measured_at
        self.harvest_observation = fresh_frame,view,current,source,track_id
        return touch

    @staticmethod
    def _unresolved(view):
        return tuple(k for k in getattr(view, "unresolved_bubbles", ()) if k in BODY)

    @staticmethod
    def _unresolved_near(view, kind, center, radius=260):
        """v24f: 橫向全畫面具多隻幫手時，僅以目標氣泡／點位半徑內的未歸屬氣泡判定局部衝突；
        若 view 未攜帶座標（舊式單元測試樁）則維持全域 unresolved_bubbles 檢查。"""
        pts = getattr(view, "unresolved_bubble_points", None)
        if pts is not None and (pts or not getattr(view, "unresolved_bubbles", ())):
            if center is None:
                return any(k == kind for k, _ in pts)
            return any(k == kind and near(p, center, radius) for k, p in pts)
        return kind in Engine._unresolved(view)

    def _feet(self, view, account):
        reader = getattr(self.vision, "feet_status", None)
        if reader is None:
            return "UNKNOWN" if getattr(view, "helpers", ()) else "CLEAR"
        return reader(view, skip_ingredients=bool(account.get("cmd_ingredient_blocked")))

    def _vacated(self, view, point, label):
        reader = getattr(self.vision,"vacated",None)
        return reader(view,point,label) if reader else self.vision.ground(view,point)

    @staticmethod
    def _residual_candidates(target, before, view):
        """Nearby residuals, excluding independently identified old neighbours."""
        candidates = [t for t in (*view.targets, *getattr(view, "observed_drops", ()))
                      if (t.kind, t.label) == (target.kind, target.label) and near(t.point, target.point, 80)]
        candidates = [t for t in candidates if not any(
            old != target and old.kind == target.kind and old.label == target.label and
            near(old.point, t.point, 28) for old in before.targets)]
        return candidates

    @classmethod
    def _moved_drop(cls, target, before, view):
        candidates = cls._residual_candidates(target, before, view)
        return candidates[0] if len(candidates) == 1 else None

    def _drop_locations(self, cp, account, frame, view):
        """Project sights only to plan observations or a safe reframe."""
        from sleep_history import ground_scan
        scope = None
        if (getattr(self, "_preflight_anchor", None) is None
                and getattr(self, "planned_target", None) is None
                and getattr(self, "planned_swipe_view", None) is None
                and not getattr(self,"pending_sweep",None)
                and not account.get("active_bag_event_id")):
            scope = ground_scan(view, sum(bool(i.get("unlocated")) for i in
                        cp.get("pending_drops", []) + cp["tracks"] if i["kind"] in DROP))
        if scope is None:
            return self._project_drop_locations(cp, account, frame, view)
        view._drop_scan = scope
        try:
            if (len(cp["tracks"])+len(cp.get("pending_drops",()))>=SOURCE_VIEW_CACHE
                    and getattr(self,"green_history",None) is not None
                    and getattr(view,"camp",False) and getattr(view,"hud_verified",False)
                    and not account.get("cmd_ingredient_blocked")):
                return self._history_read(view,self._project_drop_locations,cp,account,frame,view)
            return self._project_drop_locations(cp, account, frame, view)
        finally:
            del view._drop_scan

    def _project_drop_locations(self, cp, account, frame, view):
        left,top,right,bottom = ACTION_RECT
        w = right-left
        inside, outside = [], []
        registered = {}
        for item in cp.get("pending_drops", []) + cp["tracks"]:
            if (item["kind"] not in DROP or item["state"] not in ("SEEN","UNKNOWN","PRESENT")
                    or item.get("superseded_by_spawn")
                    or item["attempts"] + bool(item.get("possible_prior_ids")) >= 2
                    or (item["kind"] == "ingredient" and account.get("cmd_ingredient_blocked"))):
                continue
            point = self._project_track(item, cp, view)
            if point is None:
                continue
            x,y = point
            if item.get("unlocated"):
                # The saved landmark image located this site on the current
                # camera coordinate system. Reuse it until pause, zoom or an
                # unmeasured move explicitly invalidates that system.
                registered[item["id"]] = [x-cp["position"][0], y-cp["position"][1]]
            if in_action((x,y),8):
                inside.append(item)
            elif not item.get("reposition_count") and left-w*.65 < x < right+w*.65 and top-w*.65 < y < bottom+w*.65:
                dx, dy = x-(left+right)/2, y-(top+bottom)/2
                if left+8 <= x < right-8 and abs(dy) > 0:
                    # FullScreen: only vertical recovery pans exist.
                    outside.append((abs(dy), "down" if dy > 0 else "up", item["id"]))
        if registered:
            with self._update() as (_, state_cp, __, ___):
                for item in state_cp["pending_drops"] + state_cp["tracks"]:
                    if item["id"] in registered:
                        world = registered[item["id"]]
                        if item.get("possible_residual_worlds"):
                            item["possible_residual_worlds"] = [
                                [p+a-b for p,a,b in zip(candidate,world,item["world"])]
                                for candidate in item["possible_residual_worlds"]]
                        item.update(world=world, unlocated=False)
        return inside, outside

    def _same_blocked_helper(self, target, view, event):
        # Species alone cannot identify the original helper. Register its old
        # landmark frame, check the position and require an unambiguous match.
        original = event.get("original_target_evidence") or {}
        if target.kind != original.get("kind") or target.label != original.get("label"):
            return False
        if not original.get("before") or not original.get("point") or not original.get("bubble"):
            return False
        source = self._source_view(original["before"])
        if source is None:
            return False
        shift = self._registered_shift(source,view)
        if shift is None:
            return False
        dx,dy = shift
        point,bubble = original["point"],original["bubble"]
        visible = [t for t in view.targets if t.kind == target.kind and t.label == target.label
                   and near(t.point, (point[0]+dx,point[1]+dy), 48)
                   and near(t.bubble, (bubble[0]+dx,bubble[1]+dy), 48)]
        return len(visible) == 1 and visible[0] == target

    @staticmethod
    def _prior_helper_blocked(event, label):
        if BAG_BLOCK_RETRY_SECONDS <= 0:
            return False
        stamp = event.get("prior_helper_blocks", {}).get(label)
        if not stamp:
            return False
        try:
            age = (datetime.now(guard.TZ) - datetime.fromisoformat(stamp)).total_seconds()
        except (ValueError, TypeError):
            return True
        return age < BAG_BLOCK_RETRY_SECONDS

    def _eligible(self, target, run, cp, account, view):
        if not tappable(target.point,8) or target.bubble and not tappable(target.bubble,8):
            return False
        failed = cp.get("banner_mistap")
        if (failed and not account.get("banner_recovery") and target.kind in DROP
                and failed["label"] == target.label and math.dist(geo.to_native(target.point),failed["point"])<48):
            return False
        if account.get("cmd_ingredient_blocked") and target.kind == "ingredient":
            return False
        if account.get("active_bag_event_id") and target.kind in BODY:
            event = account.get("bag_events", {}).get(account["active_bag_event_id"], {})
            if Engine._prior_helper_blocked(event, target.label):
                return False
            if event.get("blocked_helper") in (None, target.label):
                if getattr(getattr(self.io, "adapter", None), "landscape", False):
                    return False  # Only ordinary patrol after SaleFlow releases the index.
                return (bool(event.get("available_space")) and not event.get("skill_retry_status")
                        and self._same_blocked_helper(target, view, event))
        track = self._track(target, cp, view)
        allowed = ("SEEN", "PRESENT", "UNKNOWN") if target.kind in DROP else ("PRESENT",)
        if track and (track["state"] not in allowed or track["attempts"] + bool(track.get("possible_prior_ids")) >= 2):
            return False
        if target.kind in BODY and not track:
            # Map old human-selected identifiers such as body:shuckle-west.
            # The original ledger remains intact, including unknown species.
            previous = self._legacy_body_attempts(run, target.label)
            if previous >= 2:
                return False
        return True

    @staticmethod
    def _legacy_body_attempts(run, label):
        if any(t["label"] == label and t["kind"] in BODY for t in run["cmd_checkpoint"]["tracks"]):
            return 0
        return sum(n for key, n in run["attempts"].items() if key.startswith("body:" + label + "-"))

    def _harvest(self, frame, target, before, previous_target=None):
        if not tappable(target.point,8) or target.bubble and not tappable(target.bubble,8):
            raise FrameChanged("採集目標已超出紅框，需重新取景")
        baseline_drop_targets = tuple(t for t in before.targets if t.kind in DROP)
        path = self.io.evidence(frame, "before-" + target.kind)
        self._cache_source_view(path, before)
        with self._update() as (run, cp, account, __):
            event_id = account.get("active_bag_event_id")
            event = account.get("bag_events", {}).get(event_id, {})
            retry = (not getattr(getattr(self.io, "adapter", None), "landscape", False)
                     and target.kind in BODY and event.get("blocked_helper") == target.label and event.get("available_space"))
            if retry:
                if event.get("skill_retry_status"):
                    raise EngineBlocked("原技能已保留一次重試額度")
                event.update(skill_retry_status="PLANNED", retry_at=guard.now())
            track = self._track(target, cp, before)
            alternate = getattr(target,"alternate",None)
            previous_alt = getattr(previous_target,"alternate",None)
            self.alternate_touch = bool(track and track["attempts"]==1 and alternate and previous_alt
                and in_action(alternate,8) and near(alternate,previous_alt,10))
            touch = alternate if self.alternate_touch else target.point
            if target.kind in BODY:
                for old in cp["tracks"]:
                    if old["label"]==target.label and old["kind"]==target.kind and old["state"] in ("UNKNOWN","PRESENT"):
                        proof = next((p for k,p in self.bubble_clearance.items() if k[0]==old["id"] and
                                      k[1]==old.get("before") and k[2]==old.get("after") and p),None)
                        if proof:
                            old.update(state="BUBBLE_CLEARED",clearance_evidence=list(proof))
            prior_track = copy.deepcopy(track)
            was_pending = bool(track and track["state"] == "SEEN")
            if was_pending:
                cp["pending_drops"].remove(track)
                cp["tracks"].append(track)
            if not track:
                track = {"id": uuid.uuid4().hex[:8], "kind": target.kind, "label": target.label,
                         "world": self._world(target, cp), "attempts": self._legacy_body_attempts(run, target.label)
                             if target.kind in BODY else 0}
                cp["tracks"].append(track)
            track.update(attempts=track["attempts"] + 1, state="PENDING", before=path,
                         source=path, source_point=list(target.point), world=self._world(target,cp), unlocated=False)
            track_id = track["id"]
            is_retap = bool(target.kind in BODY and track["attempts"] >= 2)
            cp.update(latest_evidence=path, intent={"kind": target.kind, "track": track_id,
                      "point": list(touch), "status": "PLANNED", "at": guard.now()})
        if (getattr(self,"observations",None) and target.kind in BODY
                and 0 <= time.monotonic()-getattr(self.io,"last_capture_at",0) <= .8):
            # Phone can dispatch a still-fresh view without another capture.
            # A later preflight always overwrites this provisional binding.
            measured_at = time.perf_counter()
            self.observations.bind(before,before,target,track_id,getattr(self,"camera",None))
            self.vision_seconds += time.perf_counter()-measured_at
        self.planned_target = target
        self.planned_skill_retry = event if retry else None
        self.harvest_observation = frame,before,target,path,track_id
        self.last_preflight_relocated = None
        self.last_preflight_timing = {}
        try:
            self.io.camp_harvest = True
            self.io.tap(frame, *touch)
            frame,before,target,path,_ = self.harvest_observation
            self.banner_tap = ((getattr(self.io,"input_serial",None),
                                dict(kind=target.kind,label=target.label,point=list(geo.to_native(target.point))))
                               if banner.nearby(target) else None)
        except Exception as exc:
            if not getattr(exc, "input_not_sent", False):
                raise
            if isinstance(exc,FrameChanged):
                exc.camp_preflight = True
                exc.moving_target = target
            with self._update() as (_, cp, account, ___):
                cp["tracks"] = [t for t in cp["tracks"] if t["id"] != track_id]
                if prior_track:
                    cp["pending_drops" if was_pending else "tracks"].append(prior_track)
                if retry:
                    account["bag_events"][event_id].pop("skill_retry_status", None)
                cp["intent"] = None
            if getattr(exc, "drop_yield", None):
                fresh_frame, reason, prior, fresh, charged = exc.drop_yield
                proof = self.io.evidence(fresh_frame, "drop-yield")
                self._record_screen(
                    f"DROP_YIELD {reason} 目標={target.label} 虛擬點={target.point} "
                    f"原氣泡={prior} 前檢可選={fresh} 本次記次={charged} 前後幀={[path, proof]}")
            raise
        finally:
            self.io.camp_harvest = False
            self.alternate_touch = False
            self.planned_target = None
            self.planned_skill_retry = None
            self.harvest_observation = None
        book = getattr(self,"observations",None) if target.kind in BODY else None
        actor = book.bound_actor(before,track_id) if book else None
        display_name = actor["display_name"] if actor and actor.get("species_id") else target.label
        # Reserve the sweep immediately after a submitted help tap, before
        # observing its outcome. The reference is the actual PRE-tap camp,
        # never a skill animation, a popup or a displaced post-tap camera.
        if target.kind == "help" and hasattr(self.io, "sweep"):
            self.pending_sweep = {"label": target.label, "point": list(target.point),
                                  "tap_ack": guard.now(), "source": path,
                                  "bubble": list(target.bubble) if target.bubble is not None else None,
                                  "view": before, "at": getattr(self.io,"last_input_at",None) or time.monotonic(), "skill": False,
                                  "track": track_id, "owner_box": getattr(target, "owner_box", None)}
            self.pending_sweep["tap_started"]=self.pending_sweep["at"]
            if actor:
                self.pending_sweep["_actor"] = actor
        self.own_trigger = "BODY" if target.kind in BODY else "DROP"
        self.skill_started = time.monotonic() if target.kind in BODY else None
        with self._update() as (_, cp, account, ___):
            cp["intent"]["status"] = "SUBMITTED"
            if target.kind == "help" and self.pending_sweep:
                cp["pending_sweep"] = self._sweep_record(self.pending_sweep)
            if retry:
                account["bag_events"][event_id]["skill_retry_status"] = "SUBMITTED"
                cp["retry_event"] = event_id
            else:
                cp.pop("retry_event", None)
        fs_drop = target.kind == "ingredient" and getattr(getattr(self.io, "adapter", None), "landscape", False)
        fast_help = bool(target.kind == "help" and self.pending_sweep and
                         getattr(getattr(self.io,"adapter",None),"landscape",False))
        early_result = ""
        if fs_drop:
            from sleep_full_hud import badge_state
            native_before = self.io.native_for(frame)
            before_badge = badge_state(native_before) if native_before is not None else None
            # Sample the transient badge before the flying ingredient covers it.
            self.io.wait(max(0, .72 - (time.monotonic() - self.io.last_input_at)))
        elif not fast_help:
            self.io.wait(0.5 if target.kind in BODY else 0.30)
        if fast_help and getattr(before, "camp", False):
            self._capture_reuse_ref = before
        f1, v1 = self._capture()
        if fast_help:
            # Keep the first observation for diagnostics only. Write it after
            # the residual inspection, outside the immediate two-row path.
            self._after_residual_capture = []
            try:
                if v1.camp and self._collect_stationary(before,v1):
                    early_result = self._sweep(f1,v1,target.label,target.point,immediate=True)
                else:
                    self.pending_sweep["skill"] = True
                    self.pending_sweep["_unconfirmed_transition"] = True
                    self.skill_return = True
                f2,v2 = self._capture_with_reuse(v1 if v1.camp else None)
            finally:
                diagnostics,self._after_residual_capture = self._after_residual_capture,None
                for write in diagnostics:
                    write()
        else:
            f2, v2 = self._next_frame_with_reuse(0.6 if target.kind in BODY else 0.45, v1 if v1.camp else None)
        if early_result and not self.pending_sweep:
            self._measure_sweep(track_id, f1, f2, v2)
        ground = None
        flight = ()
        if fs_drop and v1.camp and v2.camp:
            states = [(f, badge_state(self.io.native_for(f))) for f in (f1, f2)]
            badge = next((s for _, s in reversed(states) if s is not None), None)
            badge_frame = next((f for f, s in states if s == badge), None) if badge else None
            confirmed = stuck = False
            if badge=="space" and before_badge not in ("red","gray"):
                flight=self._ingredient_flight(target,before,v1,v2,tuple(s for _,s in states))
            if badge != "space":
                f1, v1, f2, v2 = self._settled_drop_frames()
                confirmed = v1.camp and v2.camp and all(self._collect_stationary(before, v) for v in (v1, v2))
                stuck = confirmed and same_blocked_ingredient(target, before, v1, v2)
            # Never promote a different nearby residual to a confirmed intake
            # or a bounce, even when we have seen a full badge before.
            ambiguous = confirmed and not stuck and any(
                t.kind == target.kind and t.label == target.label and near(t.point, target.point, 55)
                for v in (v1, v2) for t in (*v.targets, *getattr(v, "observed_drops", ())))
            ground = {"badge": badge, "before": before_badge, "frame": badge_frame, "stuck": stuck,
                      "settled_first_frame": f1 if stuck else None,
                      "ambiguous": ambiguous,
                      "item_in": bool(confirmed and not stuck and not ambiguous and matching(target, v2.targets) is None)}
        status = "UNKNOWN"
        spawned = []
        relocated = None
        if (target.kind in DROP and v2.camp and not matching(target,v2.targets) and
                self._vacated(v2,target.point,target.label) and self._collect_stationary(before,v2) and
                (not v1.camp or matching(target,v1.targets) or not self._vacated(v1,target.point,target.label))):
            # A fruit can still be flying in the first post-input image. Give
            # the newly visible ground one more independent confirmation.
            self._remember_drops(f1,v1,skip=target,flight=flight)
            flight=()
            f1,v1 = f2,v2
            f2,v2 = self._next_frame(.4)
        if v1.camp and v2.camp:
            stationary = self._collect_stationary(before,v2)
            if target.kind in BODY and not stationary:
                self.skill_return = True
            body_hits = ([walking_bubble_present(target, before, v) for v in (v1, v2)]
                         if target.kind in BODY else None)
            seen = ([h is not None for h in body_hits] if target.kind in BODY
                    else [matching(target, v.targets) is not None for v in (v1, v2)])
            if stationary and all(seen):
                status = "PRESENT"
                if target.kind in BODY:
                    relocated = body_hits[1]
            elif stationary and not any(seen):
                remains = [self._moved_drop(target, before, v) for v in (v1, v2)] if target.kind in DROP else []
                if (remains and all(remains) and near(remains[0].point, remains[1].point, 22)):
                    status = "PRESENT"
                    relocated = remains[1]
                elif (target.kind in DROP and not any(self._residual_candidates(target, before, v) for v in (v1, v2)) and
                        self._collect_stationary(v1,v2) and
                        all(self._vacated(v,target.point,target.label) for v in (v1,v2))):
                    status = "DEPARTED"
                elif target.kind in BODY:
                    new_drops = [t for t in v2.targets if t.kind in DROP and not matching(t, baseline_drop_targets)
                                 and matching(t, v1.targets) and near(t.point, target.point, 350)]
                    spawned = [t for t in new_drops if self.vision.ground(before, t.point)]
                    owner_still = all(any(label == target.label and near(point, target.point, 45)
                                          for label, point in getattr(v, "helpers", ())) for v in (v1, v2))
                    if not owner_still and target.label == "mew" and hasattr(self.vision, "mew_near"):
                        # A Mew found under its balloon is not a pose-crop
                        # helper; confirm the same body core in both views.
                        owner_still = all(self.vision.mew_near(v, target.point) for v in (v1, v2))
                    cleared = (not any(bubble_near(target,v) or walking_bubble_present(target, before, v) is not None
                                       or self._unresolved_near(v, target.kind, target.bubble, 260)
                                       for v in (v1,v2)) and bubble_patch_cleared(frame, (f1, f2), target.bubble))
                    if new_drops and cleared:
                        status = "HELP_WITH_DROPS" if target.kind == "help" else "BUBBLE_CLEARED"
                    elif owner_still and cleared:
                        status = "BUBBLE_CLEARED"
        if target.kind in BODY and status == "UNKNOWN" and v1.camp and v2.camp and not self.skill_return:
            # v12: 2026-11-25 runs left 70 % of bubble taps UNKNOWN (26/37):
            # the helper reacts (eyes open, turns, hops) so its pose no longer
            # matches, and drops often land after the 1.1 s frame. UNKNOWN body
            # tracks are never retried, so a real miss stayed missed. One more
            # observation (no input) settles the common cases.
            f3, v3 = self._next_frame_with_reuse(0.8, v2 if v2.camp else None)
            if v3.camp and self._collect_stationary(before, v3):
                same_kind_near = [t for t in v3.targets if t.kind == target.kind and near(t.point, target.point, 260)]
                hit2 = walking_bubble_present(target, before, v2)
                hit3 = walking_bubble_present(target, before, v3)
                # v24f: fast_help 的 f1 於送點後立即擷取（氣泡尚在消散中），
                # 兩張獨立連點後穩定幀 (f2, f3) 即可獨立證明氣泡已消散，不被 f1 動畫殘影干擾。
                check_frames = (f2, f3) if fast_help else (f1, f2, f3)
                check_views = (v2, v3) if fast_help else (v1, v2, v3)
                if hit2 and hit3:
                    status = "PRESENT"
                    relocated = hit3
                elif (bubble_patch_cleared(frame, check_frames, target.bubble) and not same_kind_near
                        and not any(bubble_near(target,v) or walking_bubble_present(target, before, v) is not None
                                    or self._unresolved_near(v, target.kind, target.bubble, 260)
                                    for v in check_views)):
                    late = [t for t in v3.targets if t.kind in DROP and not matching(t, baseline_drop_targets)
                            and near(t.point, target.point, 350) and self.vision.ground(before, t.point)]
                    # The bubble travels with its owner: a helper that simply
                    # walked/flew out of view also "clears" the patch. Require the
                    # owner still nearby (reacting in place) or new drops.
                    owner_near = any(label == target.label and near(point, target.point, 250)
                                     for label, point in getattr(v3, "helpers", ()))
                    if not owner_near and target.label == "mew" and hasattr(self.vision, "mew_near"):
                        owner_near = self.vision.mew_near(v3, target.point)
                    if not owner_near and target.label != "mew":
                        # Bubble-segmented helpers ("helper") have no pose crop
                        # to re-find once the balloon is gone. Walking helpers are
                        # slow (well under 450 px in 1.9 s); only fast Mew and a
                        # balloon close to the red frame could leave unseen.
                        # Horizontal drag corridors exclude much of the upper
                        # and lower world. Use actual world edges and HUD here.
                        x0, y0, x1, y1 = 0, 0, VIRTUAL_SIZE_WH[0], geo.to_virtual((0, geo.BOTTOM_BAR_TOP))[1]
                        bx, by = target.bubble or target.point
                        inside = (x0 + 220 <= bx <= x1 - 220 and y0 + 220 <= by <= y1 - 220
                                  and not geo.in_hud_native(geo.to_native((bx,by)), margin=24))
                        owner_near = inside and not [t for t in v3.targets if t.kind in BODY
                                                     and near(t.point, target.point, 450)]
                    if late or owner_near:
                        status = "HELP_WITH_DROPS" if late and target.kind == "help" else "BUBBLE_CLEARED"
                        spawned = spawned or late
                f1, v1, f2, v2 = f2, v2, f3, v3
        caption_sample = None
        if fast_help and not early_result and not retry and not v2.camp:
            caption_sample = self._caption_observation(track_id, f2)
        event = None if v2.camp else self.events.popup(f2, self.own_trigger)
        if (target.kind == "help" and event is not None and event.kind == "WAIT"
                and ("技能" in (event.reason or "") or event.result == "INGREDIENT_SKILL_CONFIRMED")):
            # v23b (user rule 2026-12-04, 07:05:34 live): this tap started a main
            # skill. Its camera move is the game's, not a person's, and the
            # sweep below the helper is done (again) in full once it settles.
            self.skill_return = True
            self.skill_started = time.monotonic()
            # The transition is still handled by the ordinary skill path.
            # A later, independently verified rank banner may instead explain
            # the letterbox. A marker has no effect on any input.
            marker = None
            if early_result and self.pending_sweep:
                from sleep_rank_residual import begin as start_rank_review
                marker = start_rank_review(self,event,v1,f2)
            self._confirm_interrupted_skill()
            if marker:
                self.pending_sweep["_rank_review"] = marker
            if early_result and self.pending_sweep is None and getattr(self, "last_help_sweep", None):
                if self._owe_skill_resweep(getattr(self, "last_help_sweep", None), "連點後才出現主技能動畫"):
                    early_result += "；隨即發動主技能，等待動畫結束、畫面回穩後重新完整補發雙列水平連點"
            self._remember_declared_skill(event,f2)
            self._check_extra_caption(event, caption_sample)
        if event and event.kind == "BAG_B":
            after = "skill_bag_full_user_20261116"
        else:
            after = self.io.evidence(f2, "after-" + target.kind)
            self._cache_source_view(after, v2)
        hud_evidence = {"energy_changed": False, "bag_changed": False, "collected": False}
        if target.kind in DROP and hasattr(self.vision, "harvest_hud_evidence"):
            h1 = self.vision.harvest_hud_evidence(frame, f1)
            h2 = self.vision.harvest_hud_evidence(frame, f2)
            hud_evidence = {
                "energy_changed": bool(h1["energy_changed"] or h2["energy_changed"]),
                "bag_changed": bool(h1["bag_changed"] or h2["bag_changed"]),
                "collected": bool(h1["collected"] or h2["collected"]),
            }
            if ground and ground.get("ambiguous"):
                # Snorlax's strength can change from a berry while oil is still
                # on the ground. It cannot resolve two nearby ingredients.
                hud_evidence["collected"] = False
                if status == "DEPARTED":
                    status = "UNKNOWN"
            if hud_evidence["collected"] and status == "UNKNOWN" and v2.camp and matching(target, v2.targets) is None:
                status = "DEPARTED"
        pile_continuing = False
        with self._update() as (run, cp, _, __):
            track = next(t for t in cp["tracks"] if t["id"] == track_id)
            track.update(state=status, after=after)
            if target.kind in DROP and hud_evidence["collected"]:
                track["hud_verified"] = True
                if status == "PRESENT":
                    pile_hits = track.get("pile_harvests", 0) + 1
                    track["pile_harvests"] = pile_hits
                    if pile_hits < 12:
                        # Confirmed real harvest from an overlapping pile; do not
                        # exhaust the 2-try failure budget so remaining drops are cleared.
                        track["attempts"] = max(0, track.get("attempts", 1) - 1)
                        pile_continuing = True
            if relocated:
                track.update(source=after, source_point=list(relocated.point),
                             world=self._world(relocated, cp), unlocated=False)
                if target.kind in BODY and relocated.label != track.get("label"):
                    track["label"] = relocated.label
                track.pop("possible_residual_worlds", None)
            elif target.kind in DROP and status == "UNKNOWN" and v2.camp:
                track["possible_residual_worlds"] = [self._world(t,cp)
                    for t in self._residual_candidates(target,before,v2)]
            if actor:
                from sleep_observations import short
                track["recognition"] = short(actor)
            cp.update(latest_evidence=after, last_target={"kind": target.kind, "label": target.label,
                      "track": track_id, "point": list(target.point), "bubble": target.bubble, "before": path}, intent=None)
            if target.kind in BODY and any(label == target.label and near(point, target.point, 80)
                    for label, point in getattr(before,"helpers", ())):
                # A disappearing pose is not an empty floor. Keep the original
                # owner until two independent views show its feet again.
                owners = cp.setdefault("feet_owners", {})
                # Two successful bubbles from the same still helper refer to
                # one floor region, not two independently outstanding tasks.
                world = self._world(target, cp)
                duplicate = [key for key, owner in owners.items() if owner["label"] == target.label and
                             not owner.get("unlocated") and near(owner["world"], world, 80)]
                for key in duplicate:
                    owners.pop(key)
                foot_boxes = [box for label, point, box in getattr(before, "feet_regions", ())
                              if label == target.label and near(point, target.point, 40)]
                owners[track_id] = {
                    "label": target.label, "point": list(target.point), "before": path,
                    "world": world, "unlocated": False, "checks": 0,
                    "foot_box": list(foot_boxes[0]) if len(foot_boxes) == 1 else None}
        # Keep skill_started active briefly (12s) even if camp is still visible
        # at 0.5s; main-skill animations can begin panning slightly later.
        if target.kind in BODY and self.skill_started is not None and not self.skill_return:
            if v1.camp and v2.camp and stationary and (time.monotonic() - self.skill_started > 12.0):
                self.skill_started = None
        if retry and not v1.camp and not v2.camp:
            self._verify_skill(self.events.popup(f1, "BODY"), event, event_id, f2)
        # Save the stable final batch first, including other drops in the SQ.
        # Early-only objects are hints for a later fresh match. Do not turn an
        # already-departed object's flight into a new ground target.
        self._remember_drops(f2, v2, source=after, spawned=spawned)
        # Pre-sweep objects are not residuals.
        if not early_result:
            self._remember_drops(f1, v1, skip=target if target.kind in DROP else None, flight=flight)
        if status != "UNKNOWN" and v2.camp:
            self.recent_view = self.captured_at, f2, v2
        suffix = "；" + early_result if early_result else ""
        if target.kind == "help" and self.pending_sweep and not early_result:
            # Even PRESENT and UNKNOWN require one sweep per actual tap.
            if self.skill_return or not (v1.camp and v2.camp):
                self.pending_sweep["skill"] = True
                suffix += "；主技能或介面轉場，待營地穩定重新定位後補發水平連點"
            elif self._collect_stationary(before, v2) and self._collect_stationary(v1, v2):
                suffix += "；" + self._sweep(f2, v2, target.label, target.point)
            else:
                suffix += "；畫面仍在變動，待營地穩定後補發水平連點"
        if target.kind == "help" and self.candy_followup and near(target.point, self.candy_followup["point"],
                                                                   CANDY_FOLLOWUP_RADIUS):
            self.candy_followup = None
        if target.kind == "candy" and status != "PRESENT":
            # A candy balloon can hide a help balloon of the same Pokémon:
            # look for it on the next fresh frames and take it first.
            self.candy_followup = {"label": target.label, "point": tuple(target.point), "at": time.monotonic()}
            suffix += "；接著檢查同一隻寶可夢是否出現幫忙氣泡"
        if target.kind in DROP and hud_evidence["collected"]:
            cues = [c for c, ok in (("食材背包變化", hud_evidence["bag_changed"]), ("卡比獸能量上升", hud_evidence["energy_changed"])) if ok]
            suffix = "（已確認" + "／".join(cues) + ("，同堆尚有殘留將續收" if pile_continuing else "") + "）"
        if target.kind in BODY:
            meta = []
            if is_retap:
                meta.append("補點（第 2 次）")
            reloc = getattr(self, "last_preflight_relocated", None)
            if reloc:
                meta.append(f"幫手移動動態重定位 {reloc[0]}→{reloc[1]}")
            tap_t = getattr(self.io, "last_tap_timing", None)
            pf_t = getattr(self, "last_preflight_timing", None) or {}
            if isinstance(tap_t, dict) and "capture_to_tap_s" in tap_t:
                mode = "快檢" if pf_t.get("fast_preflight") else "全檢"
                bub_s = pf_t.get("bubble_s")
                body_s = pf_t.get("body_s")
                detail = (f"氣泡 {bub_s:.2f}s／身體 {body_s:.2f}s／"
                          if isinstance(bub_s, (int, float)) and isinstance(body_s, (int, float)) else "")
                meta.append(f"點擊延遲（{mode}：{detail}前檢 {tap_t.get('preflight_verify_s', 0):.2f}s／"
                            f"送點 {tap_t.get('verify_to_tap_s', 0):.2f}s／截圖至送點 {tap_t['capture_to_tap_s']:.2f}s）")
            if early_result and v2.camp:
                rem_drops = [t for t in v2.targets if t.kind in DROP]
                meta.append(f"連點後殘留檢查見 {len(rem_drops)} 個掉落物" if rem_drops else "連點後殘留檢查暫未見掉落物")
            if meta:
                suffix += "；" + "；".join(meta)
        if ground is not None:
            ground["settled_evidence"] = after
            suffix += self._ground_full(target, ground, f2)
        if book and actor:
            book.receipt(before,track_id,path,after,status)
        return f"{target.kind} {display_name} 已送出單次點擊；結果 {status}{suffix}"

    @staticmethod
    def _parse_time(stamp):
        try:
            return datetime.fromisoformat(stamp)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _last_space_at(cls, account):
        """Latest time the bag was seen with free space (a sale or a space check)."""
        times = [cls._parse_time((event.get("available_space") or {}).get("at"))
                 for event in account.get("bag_events", {}).values() if isinstance(event, dict)]
        times = [t for t in times if t is not None]
        return max(times) if times else None

    @classmethod
    def _space_check_refused(cls, account):
        """v24 (#5): 已取消 30 分鐘拒賣封鎖，不再因先前查包有空間而抑止滿包重檢。"""
        if BAG_BLOCK_RETRY_SECONDS <= 0:
            return False
        now = datetime.now(guard.TZ)
        for event in account.get("bag_events", {}).values():
            if not (isinstance(event, dict) and event.get("full_check") and event.get("space_before_sale")):
                continue
            seen = cls._parse_time((event.get("available_space") or {}).get("at"))
            if seen is not None and (now - seen).total_seconds() < BAG_BLOCK_RETRY_SECONDS:
                return True
        return False

    @classmethod
    def _ground_state(cls, cp, account):
        """The persisted ground-full record, minus anything older than the
        last time the bag had free space or older than FULL_SEEN_SECONDS."""
        state = dict(cp.get("ground_full") or {})
        space_at = cls._last_space_at(account)
        now = datetime.now(guard.TZ)
        full_at = cls._parse_time(state.get("full_at"))
        if full_at is None or (space_at is not None and full_at <= space_at) \
                or (now - full_at).total_seconds() > FULL_SEEN_SECONDS:
            for key in ("full_at", "full_kind", "full_evidence"):
                state.pop(key, None)
        stuck_at = cls._parse_time(state.get("stuck_at"))
        if stuck_at is None or (space_at is not None and stuck_at <= space_at) \
                or (now - stuck_at).total_seconds() > FULL_SEEN_SECONDS:
            for key in ("stuck", "labels", "stuck_at"):
                state.pop(key, None)
        return state

    def _note_badge(self, badge, frame):
        """Remember a full bag badge seen anywhere (ground tap or sweep row);
        a gray count below 800 proves free space and clears the record."""
        if badge not in ("red", "gray", "space"):
            return
        account = self._state()[2]
        proof = None
        if badge != "space" and not self._ground_state(self._state()[1], account).get("full_at"):
            proof = self.io.evidence(frame, "bag-badge-" + badge)
        with self._update() as (_, cp, account, __):
            if badge == "space":
                cp["ground_full"] = {}
                return
            state = self._ground_state(cp, account)
            state.update(full_at=guard.now(), full_kind=badge)
            if proof:
                state["full_evidence"] = proof
            cp["ground_full"] = state

    def _settled_drop_frames(self):
        """Allow a flying ingredient to land before checking the target twice."""
        self.io.wait(max(0, 3.8 - (time.monotonic() - self.io.last_input_at)))
        first_frame, first = self._capture()
        if not first.camp:
            return first_frame, first, first_frame, first
        frame, second = self._next_frame(.35)
        return first_frame, first, frame, second

    def _ground_full(self, target, ground, frame):
        """Only a verified failure to collect can open the inventory check."""
        from sleep_events import EventStep
        account = self._state()[2]
        prior_state = self._ground_state(self._state()[1], account)
        full_badge = ground["badge"] if ground["badge"] in ("red", "gray") else (
            ground["before"] if ground["before"] in ("red", "gray") else None)
        if (ground["badge"] == "space" or ground["item_in"]
                or ground["before"] == "space" and ground["badge"] == "gray"):
            with self._update() as (_, cp, __, ___):
                cp["ground_full"] = {}
            return ""
        if ground.get("ambiguous"):
            return "；同種食材殘留歸屬未明，保留複查，不判定容量受阻"
        if full_badge and ground["stuck"]:
            self.recent_view = None
            with self._update() as (_, cp, __, ___):
                cp["ground_full"] = {}
            evidence = ground["frame"] if ground["frame"] is not None else frame
            check = ground["badge"] != "red"
            reason = ("食材在兩張穩定營地畫面仍留在原位，並辨識到食材包包"
                      + ("紅色滿額指示" if not check else " 800/800 滿額指示"))
            self._bag(EventStep("BAG_A", reason=reason), evidence, failed_drop=True, full_check=check,
                      blockage_basis="settled_ingredient_and_badge", settled_evidence=ground["settled_evidence"],
                      settled_first_frame=ground["settled_first_frame"],
                      transient_badge=ground["frame"] is not None, blocked_target=target)
            follow = "進入販售食材程序" if not check else "開啟包包確認 800/800 並進入販售食材程序"
            return f"；{reason}，{follow}"
        if ground["stuck"]:
            with self._update() as (_, cp, account, __):
                state = self._ground_state(cp, account)
                state["stuck"] = state.get("stuck", 0) + 1
                state["labels"] = (state.get("labels", []) + [target.label])[-max(2, GROUND_STUCK_LIMIT * 2):]
                state["stuck_at"] = guard.now()
                cp["ground_full"] = state
            count = state.get("stuck", 0)
            if prior_state.get("full_at") or (count >= GROUND_STUCK_LIMIT and not self._space_check_refused(account)):
                self.recent_view = None
                with self._update() as (_, cp, __, ___):
                    cp["ground_full"] = {}
                reason = f"地面食材彈回原位（{count} 次）"
                self._bag(EventStep("BAG_A", reason=reason), frame, failed_drop=True, full_check=True,
                          blockage_basis="settled_ingredient_for_capacity_check",
                          settled_evidence=ground["settled_evidence"],
                          settled_first_frame=ground["settled_first_frame"], blocked_target=target)
                return f"；食材彈回原位（{count} 次），開啟包包確認 800/800 並進入販售食材程序"
            return f"；食材彈回原位（累計 {count} 次，近期查包仍有空間，待看到 800/800 滿額指示再開啟包包）"
        return ""

    def _green_still_retry(self, cp, key, direction, before, early, late):
        if (direction != "down" or not re.fullmatch(r"patrol:lap-[1-4]-down", key)
                or cp.get("scene_key") != "greengrass_isle" or cp.get("seek") or cp.get("unknown")
                or not self._verified_edge(cp,"up") or self._crossed_from_opposite(cp,"down")
                or any(self._scene_key(v) != "greengrass_isle" for v in (before,early,late))
                or len({id(before),id(early),id(late)}) != 3):
            return False
        lower = cp["edges"].get("down")
        if lower is not None and cp["edges"]["up"] - lower <= 2 * VERIFIED_EDGE_TOLERANCE:
            return False
        verify = getattr(self.vision, "green_still_after_tag_motion", None)
        return bool(verify and verify(before, early, late, direction))

    @staticmethod
    def _home_route_ready(run, key, direction, interior):
        """Only the bounded return after the actual four laps, never a HUD detour."""
        if (run.get("purpose") != "patrol" or run.get("status") != "ACTIVE"
                or run.get("completed_laps") != LAPS
                or key != ("home-interior:up" if interior else "home:" + direction)
                or (interior and direction != "up")):
            return False
        stages = run.get("direction_stages") or []
        laps = run.get("lap_evidence") or []
        expected = [(lap,d) for lap in range(1,LAPS+1) for d in DIRECTIONS]
        if len(laps) != LAPS or len(stages) != len(expected):
            return False
        for stage, (lap,d) in zip(stages,expected):
            if (not isinstance(stage,dict) or (stage.get("lap"),stage.get("direction")) != (lap,d)
                    or not stage.get("help_checked") or not stage.get("candy_checked")
                    or not isinstance(stage.get("evidence"),list) or not any(stage["evidence"])):
                return False
            if d == DIRECTIONS[-1]:
                receipt = laps[lap-1]
                if (not isinstance(receipt,dict) or receipt.get("lap") != lap
                        or not receipt.get("evidence") or receipt["evidence"] not in stage["evidence"]):
                    return False
        return True

    def _move(self, first, frame, view, run, cp, key, direction, *, returning=False, distance=None, interior=False,
              recover_drops=(), observation_swipe=False, swipe_priority=3, ignore_hud_target=None,
              hud_receipt=None, hud_measurement=None, station=None):
        if direction not in DIRECTIONS:
            raise EngineBlocked("COORDINATE_INVALID：地圖只允許垂直拖曳")
        if key=="patrol:seek-down":
            import sleep_rebound as bottom
            bottom.advance(self,run,cp,key,frame)
        remaining = None
        native_frame = None
        if station is not None:
            import sleep_station_route as stations
            if (not getattr(self.io.adapter,"landscape",False) or not key.startswith("patrol:")
                    or direction!=station["plan"]["direction"] or not self.camera
                    or self.camera.path.name!=station["camera"] or distance is not None
                    or returning or interior or recover_drops or observation_swipe or hud_receipt or ignore_hud_target):
                raise EngineBlocked("COORDINATE_INVALID：定點移動工作不符")
            m=station["match"]
            native_frame=self.io.native_for(frame)
        elif getattr(self, "camera", None):
            from sleep_camera import aligned
            native_frame = self.io.native_for(frame)
            m = hud_measurement if hud_measurement is not None else self.camera.measure(native_frame)
            # A local reference may not overlap the final lower view. Use
            # the same two independent routes as patrol, solely for location.
            # Home still needs two fresh home views and the normal preflight.
            if (m is None and hud_measurement is None
                    and cp.get("scene_key") == "greengrass_isle" and not cp.get("zoom_required")
                    and not getattr(self, "zoom_pending", False)
                    and (not returning or (not observation_swipe and not recover_drops
                         and hud_receipt is None and ignore_hud_target is None
                         and self._home_route_ready(run, key, direction, interior)))):
                from sleep_field import confirmed_vertical_pose
                m = confirmed_vertical_pose(self,self.camera,cp,first,frame,view)
                if (not m and cp.get("unknown")==1 and not returning and not recover_drops
                        and not observation_swipe and hud_receipt is None and ignore_hud_target is None
                        and direction=="up" and key.startswith("patrol:lap-") and distance is None):
                    from sleep_vertical_evidence import retained_pan
                    m = retained_pan(self,self.camera,cp,run,key,direction,first,frame,view)
                    if m:
                        self._record_screen(f"四幀保留後首筆位移仍未知，兩條新雙幀路徑另核位置 "
                                            f"{m['retained_serial']} {m['retained_links']}，未新增端點或里程")
                if m:
                    self._record_screen(f"雙幀經兩處同布局中段地形核實垂直視野 {self.camera.path.name} "
                                        f"{m['via']} Y={m['dy']:.1f}，" +
                                        ("四圈後僅定位回營路徑，不判端或計圈" if returning else "仍按原規則判邊"))
            if not aligned(m):
                if not self._collect_stationary(first, view):
                    return self._bounded_wait(frame, "camera-drift", "等待鏡頭穩定")
                # Never decide drift from a skill animation or a single frame.
                old = self.camera.measure(first.image) if first.image is not None else None
                if aligned(old):
                    return self._bounded_wait(frame, "camera-drift", "等待複核水平位置")
                if old is None or m is None:
                    if cp.get("camera_misses",0)<2:
                        with self._update() as (_,current,__,___):
                            current["camera_misses"] = current.get("camera_misses",0)+1
                        self.recent_view = None
                        return "地標分布不足，保持原位重新取得雙幀"
                if getattr(getattr(self.io,"adapter",None),"landscape",False):
                    from sleep_field import usable,obstructed
                    if usable(first,view) and (not green_scale_changed(old,m) or not obstructed(first,view)):
                        self.zoom_pending=True
                        self.recent_view=None
                        with self._update() as (_,current,__,___):
                            current["zoom_required"]=True
                        return "移動前地形變動，保留本圈，先以現場雙幀重新定位"
                if (getattr(self.camera, "env", {}).get("scene") == "greengrass_isle"
                        or cp.get("scene_key") == "greengrass_isle"):
                    if (first is view or self._scene_key(first) != "greengrass_isle"
                            or self._scene_key(view) != "greengrass_isle"
                            or not green_scale_changed(old, m)):
                        self.recent_view = None
                        return self._bounded_wait(frame, "camera-drift", "萌綠之島移動前重新核對地形與水平中心，不因位置或缺證開頁")
                # Do not reset this counter on a successful page return. Only
                # reaching the next proven vertical edge earns a new budget.
                # v26 (13:15 / 17:01 archives): a main skill leaves the camera
                # at another zoom (1.058x measured). That game-caused change has
                # its own, larger bounded budget instead of exhausting the
                # three returns meant for an unproven map position.
                zoomed = all(x is not None and abs(x["scale"]-1) > .03 for x in (old, m))
                budget, limit = ("zoom_realignments", 6) if zoomed else ("edge_realignments", 3)
                if cp.get(budget,0) >= limit:
                    self._halt(frame, "BOUNDARY_UNCONFIRMED：同一方向已三次回營，仍無法確認地圖基準" if not zoomed
                               else "BOUNDARY_UNCONFIRMED：同一方向技能縮放回營已達 6 次，仍無法確認地圖基準")
                with self._update() as (_, current, __, ___):
                    current[budget] = current.get(budget,0)+1
                return self._request_center(frame, f"地圖移動前中心或倍率不符 {old} / {m}"
                                            + ("（遊戲技能縮放）" if zoomed else ""))
            if cp.get("camera_misses") or cp.get("turn_rechecks"):
                with self._update() as (_,current,__,___):
                    current.pop("camera_misses",None)
                    if not hasattr(self.camera,"remaining") or (self.camera.remaining(direction,m) or 0)>16:
                        current.pop("turn_rechecks",None)
            if hasattr(self.camera,"remaining"):
                remaining = self.camera.remaining(direction,m)
            if remaining is not None and remaining <= 16:
                proof = self.camera.turn_proof(direction,first.image,native_frame,m)
                if not proof or not self._collect_stationary(first,view):
                    self.recent_view = None
                    with self._update() as (_,state,__,___):
                        n = state["turn_rechecks"] = state.get("turn_rechecks",0)+1
                    if n>=3:
                        self._halt(frame,"BOUNDARY_UNCONFIRMED：端點雙幀與地形未能交叉核對")
                    return "端點待複核，不繼續外推"
                patrol = not (returning or recover_drops or observation_swipe) and key.startswith("patrol:")
                if not patrol:
                    if (returning and run.get("completed_laps") == LAPS
                            and key in ("home:" + direction, "home-interior:" + direction)
                            and not (observation_swipe or recover_drops or hud_receipt is not None)):
                        # A calibrated limit is already proven on two stationary
                        # frames. Consume that result as a return-search edge;
                        # otherwise the same missing edge is requested forever.
                        evidence = self.io.evidence(frame, "home-edge-" + direction)
                        with self._update() as (_, state, __, ___):
                            self._edge(state, direction)
                            if interior or direction == "up":
                                state["home_interior_closed"] = True
                            if distance is not None and state.get("home_position") is None:
                                # The current interior search point was beyond
                                # the observed limit. Advance the bounded scan.
                                state["home_search_index"] = state.get("home_search_index", 0) + 1
                            state.update(home_position=None, still=0, last_start=None, turn_rechecks=0,
                                         last_motion="CALIBRATED_LIMIT", latest_evidence=evidence)
                        self.recent_view = None
                        return f"回營雙幀確認{NAMES[direction]}端，更新搜尋範圍，下步重新定位營地，未送出操作"
                    if hud_receipt is not None:
                        hud_receipt["source"] = self.io.evidence(frame, "hud-reframe-edge")
                    with self._update() as (_,state,__,___):
                        if hud_receipt is not None:
                            state.setdefault("hud_pan_edges", {})[direction] = hud_receipt
                        state["last_motion"]="CALIBRATED_LIMIT"
                        for item in state["pending_drops"]+state["tracks"]:
                            if item["id"] in recover_drops:
                                item.update(reposition_count=1,visibility="AT_CALIBRATED_LIMIT")
                    return "已核對垂直端點，保留複查，不再向外拖曳"
                if (not cp.get("seek") and not self._crossed_from_opposite(cp,direction)
                        and not self._target_origin(cp,key,direction)):
                    return self._recover_missing_edge(frame,key)
                first_frame = getattr(first, "_source_frame", lambda: None)()
                if first_frame is not None and any(im is first_frame for im, _ in getattr(self.io, "frames", ())):
                    proof = self.io.evidence(first_frame, "centred-edge-first-"+direction)
                evidence = self.io.evidence(frame,"centred-edge-"+direction)
                with self._update() as (active,state,__,___):
                    state.update(first_boundary_evidence=proof, latest_evidence=evidence,
                                 last_motion="CALIBRATED_LIMIT",turn_rechecks=0)
                    self._record_boundary_view(state,direction,view,evidence)
                    self._advance(active,state,direction,evidence,"centred_edge_double_match")
                    laps = active["completed_laps"]
                return f"{key} 雙幀核對垂直端點 {direction} {m}，換向（{laps}/4 圈）"
        # A calibrated turn must go through the stationary pair above on a fresh step.
        calibrated_edge = remaining is not None
        count = run["attempts"].get(key, 0)
        if count >= 24:
            if station is not None:
                import sleep_station_zoom as zoomfix
                note = zoomfix.request(self, run, cp, first, frame, view, f"定點 {key} 已達 24 次")
                if note:
                    return note
                # v35e-03 (F.70): a same-cycle resume keeps this count at 24 and
                # must stop again at once. Use the existing bounded renewal of
                # the blocked stage (cycle-reset budget, history kept) instead.
                self._halt(frame,f"BOUNDARY_UNCONFIRMED：定點 {key} 已達 24 次，保留進度",
                           self._limit_recovery(key))
            if key.startswith("patrol:lap-") and self._restart_from_start(frame, key):
                return (f"{key} 已達 24 次拖曳仍未確認邊界：不轉向，改為重新初始化起點"
                        f"（核對預設鏡頭、找下緣起點）後重新開始本圈")
            self._halt(frame, f"BOUNDARY_UNCONFIRMED：{key} 已達 24 次拖曳", self._limit_recovery(key))
        path = None
        same_stage = cp.get("last_stage") == key
        reverse_probe = False
        corridor_view = view
        if getattr(first, "ground_mask", None) is not None and getattr(view, "ground_mask", None) is not None:
            corridor_view = replace(view, ground_mask=np.bitwise_and(first.ground_mask, view.ground_mask))
        vertical = direction in DIRECTIONS and getattr(getattr(self.io, "adapter", None), "landscape", False)
        taupe_down = (vertical and direction == "down" and
                      getattr(getattr(self, "camera", None), "env", {}).get("scene") == "taupe_hollow")
        if station is not None:
            last=(cp.get("station_route")or {}).get("last")or {}
            avoid=last["gesture"][0] if (last.get("motion") in ("UNKNOWN","NO_MOVEMENT_CONFIRMED")
                                         and last.get("key")==key) else None
            path=stations.corridor(self.vision,first,view,station["plan"],count,avoid)
        elif vertical and getattr(corridor_view, "ground_mask", None) is not None:
            # Equal-length strips used to sort by x, repeatedly picking x=21
            # and 82 native. Alternate the two inner flanks, preserving the
            # intersection of both eroded masks and the final live recheck.
            mask = corridor_view.ground_mask.copy()
            width = mask.shape[1]
            margin = width // 7
            mask[:, :margin] = 0
            mask[:, width-margin:] = 0
            side = mask.copy()
            # Taupe: right-side downward probes repeatedly shifted the entire
            # map ~310 px sideways. Use independent clear strips on the left.
            right = bool(count % 2)
            if (not taupe_down and cp.get("scene_key") == "greengrass_isle"
                    and self._scene_key(first) == self._scene_key(view) == "greengrass_isle"
                    and (hud_receipt is not None or key.startswith("patrol:"))
                    and (cp.get("last_stage") or "").startswith(("patrol:", "hud-reframe:"))):
                right = self._green_retry_right(cp, direction, right)
            if right and not taupe_down:
                side[:, :width//2] = 0
            else:
                side[:, width//2:] = 0
            corridor_view = replace(view, ground_mask=side)
            if not self.vision.drag(corridor_view, direction, 0):
                corridor_view = replace(view, ground_mask=mask)
        for offset in range(5 if station is None else 0):
            alternate = ((count//2 if vertical else count) + offset) % 5
            candidate = self.vision.drag(corridor_view, direction, alternate)
            if (not candidate or not clear_path(self.vision, first, candidate) or not clear_path(self.vision, view, candidate)
                    or same_stage and cp.get("still") and cp.get("last_start") and near(candidate[0], cp["last_start"], 24)):
                continue
            if vertical and distance is None:
                # Keep overlapping ground for registration. Use a measured
                # swipe gain when available, never extend the safe corridor.
                gain = max(.55, min(2., cp.get("pan_gain", {}).get(direction, 1.)))
                height = ACTION_RECT[3] - ACTION_RECT[1]
                limit = max(68, round(height * .32 / gain))
                if (key=="patrol:seek-down" and direction=="down" and not returning
                        and remaining is None and not (observation_swipe or recover_drops
                        or hud_receipt or ignore_hud_target) and getattr(self,"camera",None)
                        and cp.get("green_seek_miss")):
                    from sleep_vertical_evidence import seek_retry
                    cap = seek_retry(cp, self.camera, m, cp["green_seek_miss"],
                                     getattr(self.io,"input_serial",None), key, count, self.token)
                    if cap is not None:
                        limit = cap  # candidate itself remains the two-mask upper bound
                a, b = candidate
                if abs(b[1] - a[1]) > limit:
                    candidate = (a, (a[0], a[1] + (limit if b[1] > a[1] else -limit)))
            if distance is not None:
                # A return to a landmark is not a boundary trial. Approach it
                # using a fraction of the observed pixels-to-swipe ratio.
                gain = cp.get("pan_gain", {}).get(direction, 1.0)
                length = math.dist(*candidate)
                wanted = max(68, .80 * distance / gain)
                fraction = min(1.0, wanted / length)
                a, b = candidate
                candidate = (a, tuple(round(x + (y-x) * fraction) for x,y in zip(a,b)))
            if remaining is not None:
                # Speed control only. No position or lap is inferred from a drag.
                a,b=candidate
                length=min(abs(b[1]-a[1]),max(82,round((remaining+24)*1.16)))
                candidate=(a,(a[0],a[1]+(length if direction=="up" else -length)))
            elif taupe_down and m and m["dy"] < -760:
                # Measured lower overlap in this scene. Probe gently, without
                # assuming that this displacement itself proves a boundary.
                a,b = candidate
                candidate = (a, (a[0], max(b[1], a[1]-310)))
            if vertical and key.startswith("patrol:") and distance is None and not returning:
                from sleep_field import oscillating, short_after_reverse, usable
                if (key=="patrol:seek-down" and direction=="down" and not (calibrated_edge or
                        observation_swipe or recover_drops or hud_receipt or ignore_hud_target)
                        and usable(first,view) and view.scene_key==cp.get("scene_key")
                        and getattr(getattr(self,"camera",None),"path",None)
                        and self.camera.path.name==cp.get("camera_key")):
                    reverse_probe = short_after_reverse(cp,key,getattr(self.io,"input_serial",None),
                                                       count,getattr(self,"token",None),guard.now())
                if reverse_probe or oscillating(cp,key):
                    a,b=candidate
                    length=min(110,abs(a[1]-b[1]))
                    candidate=(a,(a[0],a[1]+(length if b[1]>a[1] else -length)))
                    cause="連續局部反向" if reverse_probe else "同階段反覆折返"
                    self._record_screen(f"{key} {cause}，改用短拖 {length}，仍須雙路徑判端")
            path = candidate
            break
        if not path:
            if recover_drops:
                with self._update() as (_, cp, __, ___):
                    for item in cp["pending_drops"] + cp["tracks"]:
                        if item["id"] in recover_drops:
                            item.update(reposition_count=1, visibility="NO_SAFE_RECOVERY_PATH")
                return "掉落物補掃沒有安全移動路徑，已保留待辦"
            if interior:
                with self._update() as (_, cp, __, ___):
                    cp["home_interior_closed"] = True
                return "營地內側搜尋目前無雙幀安全路徑，重新定位營地"
            # Near camp centre Snorlax can fill the action box; a helper
            # standing in the only open strip closes every corridor for a few
            # seconds. Re-observe a bounded number of times (no input) first.
            waited = cp.get("no_path", {})
            count = waited.get("count", 0) if waited.get("key") == key else 0
            if count < NO_PATH_REOBSERVE:
                with self._update() as (_, state_cp, __, ___):
                    state_cp["no_path"] = {"key": key, "count": count + 1}
                self.io.wait(1.5)
                return (f"{NAMES[direction]}方暫無可在兩張畫面驗證的安全拖曳路徑，"
                        f"未送出操作，等待後重新觀察（{count + 1}/{NO_PATH_REOBSERVE}）")
            with self._update() as (_, state_cp, __, ___):
                state_cp.pop("no_path", None)
            self._halt(frame, f"PROTECTED_REGION_UNCERTAIN：{NAMES[direction]}方沒有可在兩張畫面驗證的安全拖曳路徑")
        if hud_receipt is not None:
            hud_receipt["source"] = self.io.evidence(frame, "hud-reframe-owner")
        with self._update() as (run, cp, _, __):
            if hud_receipt is not None:
                hud_key = f"{direction}:{count + 1}"
                cp["hud_pan_receipts"][hud_key] = hud_receipt
                hud_stages = cp.setdefault("hud_pan_stage_counts", {})
                hud_stage = hud_receipt["stage"]
                hud_stages[hud_stage] = hud_stages.get(hud_stage, 0) + 1
            cp.pop("no_path", None)
            run["attempts"][key] = count + 1
            prior_still = cp.get("still", 0) if same_stage else 0
            prior_start = cp.get("last_start")
            prior_stage = cp.get("last_stage")
            for item in cp["pending_drops"] + cp["tracks"]:
                if item["id"] in recover_drops:
                    item["reposition_count"] = 1
            cp.update(still=0, last_start=None, last_stage=key, intent={"kind": "swipe", "stage": key, "path": path,
                      "attempt": count + 1, "status": "PLANNED", "at": guard.now()})
        self.planned_swipe_view = view
        self.observation_swipe = observation_swipe
        self.swipe_priority = swipe_priority
        self.swipe_ignore_hud_target = ignore_hud_target
        self.dispatched_path = None
        self.swipe_avoid_start = prior_start if same_stage and prior_still else None
        slow_before = self._is_slow_capture()
        try:
            planned_path = path
            before_serial = getattr(self.io, "input_serial", None)
            swipe_mono = time.monotonic()
            duration=station["ms"] if station is not None else (1050 if taupe_down or remaining is not None else 700)
            if station is not None:
                self._station_dispatch=(id(frame),tuple(path),duration)
            swipe_proof = self.io.swipe(frame, *path[0], *path[1],duration)
            if self.dispatched_path is not None:
                path = self.dispatched_path
            variant_used = tuple(map(tuple, path)) != tuple(map(tuple, planned_path))
        except Exception as exc:
            if not getattr(exc, "input_not_sent", False):
                raise
            if isinstance(exc,FrameChanged):
                exc.camp_preflight = True
            with self._update() as (run, cp, _, __):
                run["attempts"][key] = count
                if hud_receipt is not None:
                    cp["hud_pan_receipts"].pop(hud_key)
                    cp["hud_pan_stage_counts"][hud_stage] -= 1
                # A rejected input did not move the camera. Local animation or
                # a new candidate cannot erase the previous valid boundary trial.
                # A proved manual pan/zoom invalidates that coordinate evidence.
                invalidated = isinstance(exc, HumanIntervention) or getattr(exc, "coordinate_unconfirmed", False)
                cp.update(intent=None, last_start=None if invalidated else prior_start,
                          still=0 if invalidated else prior_still, last_stage=prior_stage)
                for item in cp["pending_drops"] + cp["tracks"]:
                    if item["id"] in recover_drops:
                        item["reposition_count"] = 0
            raise
        finally:
            self._station_dispatch=None
            self.planned_swipe_view = None
            self.observation_swipe = False
            self.swipe_priority = 3
            self.swipe_ignore_hud_target = None
            self.dispatched_path = None
            self.swipe_avoid_start = None
        self.own_trigger = "PATROL"
        self.walking_target = None
        self.skill_started = None
        # v24i/v24o: 亮螢幕高速狀態（< 1.6s/張）維持 0.65s 等待零額外開銷；
        # 偵測到慢截圖／低幀率狀態（>= 1.6s/張，如 Windows 關閉顯示器後 MuMu 省電降幀）時，
        # 改等 1.6s 並以有界停穩確認確保拖曳慣性完全煞停，杜絕半路基準引發假陽性 TRANSLATED。
        wait_s = VERTICAL_SWIPE_SETTLE_SLOW if (vertical and slow_before) else (0.65 if vertical else 0.45)
        self.io.wait(wait_s)
        after, next_view = self._capture()
        early_frame, early_view = after, next_view
        settled_reobserved = False
        self._field_measured_rebound = None
        observe_edges = (vertical and getattr(next_view,"hud_verified",False)
            and getattr(view,"hud_verified",False) and getattr(self,"camera",None)
            and (station is not None or cp.get("seek") or not cp.get("vertical_calibration",{}).get(direction)
                 or (remaining is not None and remaining<190) or cp.get("still") or cp.get("unknown")))
        if vertical and next_view.camp and (observe_edges or slow_before or self._is_slow_capture()):
            self._field_drag_observed = True
            self._field_drag_start = view
            try:
                after, next_view, settled_reobserved = self._settle_after_swipe(after, next_view, direction)
            finally:
                self._field_drag_observed = False
                self._field_drag_start = None
        motion = self.vision.motion(view, next_view, direction) if next_view.camp else "UNKNOWN"
        reobserved = settled_reobserved
        if motion == "UNKNOWN" and next_view.camp and not settled_reobserved:
            # Let scroll inertia and helper animations settle without spending
            # another gesture. Use the actual pre-swipe frame as the baseline.
            after, next_view = self._next_frame(0.65)
            reobserved = True
            if next_view.camp:
                motion = self.vision.motion(view, next_view, direction)
                if motion == "UNKNOWN" and self.vision.motion(first, view, direction) == "NO_MOVEMENT_CONFIRMED":
                    # An alternate pre-frame is equivalent only when both
                    # pre-input captures positively registered at rest.
                    motion = self.vision.motion(first, next_view, direction)
        elif (motion == "UNKNOWN" and next_view.camp and settled_reobserved
              and self.vision.motion(first, view, direction) == "NO_MOVEMENT_CONFIRMED"):
            motion = self.vision.motion(first, next_view, direction)
        rebound = None
        local_first=False
        reverse_evidence = {}
        local = None
        obstruction_log = None
        if vertical and observe_edges and early_view is not next_view and key.startswith("patrol:"):
            from sleep_field import local_drag_state,steady_sweep_ground
            local=local_drag_state(view,early_view,next_view,direction,evidence=reverse_evidence)
            self._record_screen(f"{key} 局部地形 {local}，原位移 {motion}")
            if local in ("MOVING","RETURNING","SCALE_CHANGED","INCONSISTENT","REVERSED"):
                motion="UNKNOWN"
            elif (local=="STILL_OR_MISSED" and motion=="UNKNOWN" and cp.get("seek")
                  and not cp.get("still") and self._collect_stationary(early_view,next_view) and steady_sweep_ground(view,early_view)
                  and steady_sweep_ground(early_view,next_view) and steady_sweep_ground(view,next_view)):
                local_first=True  # A distinct successful path must confirm.
                motion="NO_MOVEMENT_CONFIRMED"
        else:
            local=None
        rebound_reader = getattr(self.vision, "edge_rebound", None) if local in (None,"STILL_OR_MISSED","UNREGISTERED","INSUFFICIENT") else None
        if motion == "UNKNOWN" and reobserved and next_view.camp and early_view.camp and rebound_reader:
            # At a camera limit the clamped drag springs back AGAINST the
            # requested direction (06:37 stop, 2026-11-25). Count it as a
            # still boundary observation only when the early (0.45 s) and the
            # settled (1.1 s) frames show the same verified rebound.
            late = rebound_reader(view, next_view, direction)
            early = rebound_reader(view, early_view, direction) if late is not None else None
            if late is not None and early is not None and math.dist(late, early) <= 4:
                rebound = late
                motion = "NO_MOVEMENT_CONFIRMED"
        # Only a failed departure from a verified upper edge can qualify.
        # It must take the rejected_edge path below, never establish an edge.
        tag_retry = (motion == "UNKNOWN" and vertical and reobserved and rebound is None
                     and not (returning or calibrated_edge or observation_swipe or recover_drops or hud_receipt)
                     and self._green_still_retry(cp,key,direction,view,early_view,next_view))
        if tag_retry:
            motion = "NO_MOVEMENT_CONFIRMED"
            tag_before = self.io.evidence(frame,"green-tag-planned")
            tag_early = self.io.evidence(early_frame,"green-tag-early")
            self._record_screen(f"萌綠名牌漂移複核，上端未移動，拒絕計圈；規劃 {tag_before}，早幀 {tag_early}")
        shift = getattr(self.vision, "last_shift", None) if motion == "MOVED" else None
        evidence = self.io.evidence(after, "boundary-" + direction) if motion != "MOVED" else None
        if vertical and getattr(self.io, "frames", None) and hasattr(self, "captured_at"):
            # Keep original edge approach frames, not compressed or reconstructed substitutes.
            before_path = "unavailable"
            if isinstance(swipe_proof, tuple) and len(swipe_proof) == 2:
                swipe_mono, before_native = swipe_proof
                before_path = self.io.evidence(before_native, "vertical-before-native")
            paths = [before_path, self.io.evidence(after, "vertical-after")]
            self._record_screen(f"垂直位移 {key} 路徑={path} 距端={remaining} 動態={motion} 位移={shift} "
                                f"單調時間={swipe_mono:.3f}→{self.captured_at:.3f} 前後幀={paths}")
            if (motion == "MOVED" and direction == "down" and key.startswith("patrol:lap-")
                    and cp.get("scene_key") == "greengrass_isle" and shift is not None
                    and abs(shift[1]) <= 24):
                self._archive_pan_check("SHORT_VERTICAL_STEP", (native_frame,), stage=key,
                                        shift=[float(v) for v in shift], actual=paths)
        if station is not None:
            return stations.moved(self,station,key,path,count+1,before_serial,swipe_mono,first,view,early_view,
                next_view,after,paths if getattr(self.io,"frames",None) and hasattr(self,"captured_at") else [],
                local,reverse_evidence.get("geometry"),motion,rebound,reobserved)
        diagnostic = None
        tagged_origin = None
        retained = None
        rejected_edge = False
        boundary_matched = False
        # Match a previous same-side reference outside the state lock.
        hud_still = hud_receipt is not None and motion == "NO_MOVEMENT_CONFIRMED"
        hud_edge = hud_still and self._hud_edge_supported(cp, direction, next_view)
        contrary = None
        if (motion=="NO_MOVEMENT_CONFIRMED" and vertical and not calibrated_edge and not returning
                and not (observation_swipe or recover_drops or hud_receipt or ignore_hud_target)
                and key.startswith("patrol:") and getattr(self,"camera",None)
                and cp.get("scene_key")=="greengrass_isle"):
            from sleep_vertical_evidence import opposite_evidence
            contrary = opposite_evidence(cp,self.camera,m,direction)
            if (not contrary and key=="patrol:seek-down" and direction=="down"
                    and cp.get("seek")=="down" and run.get("completed_laps") and reobserved
                    and local=="STILL_OR_MISSED" and rebound is None and next_view.camp and view.camp
                    and m and native_frame is not None and not self.io.manual_wait and self.io.owns_input):
                from sleep_vertical_evidence import previous_top
                contrary = previous_top(run,cp,self.camera,native_frame,self.io.native_for(after),m)
                if contrary:
                    self._record_screen("GREEN_PRIOR_TOP_VETO "+json.dumps(contrary,separators=(",",":")))
        if motion == "UNKNOWN":
            diagnostic = {"stage": key, "attempt": count + 1, "gesture": path, "at": guard.now(),
                          "before": self.io.evidence(frame, "before-motion-" + direction), "after": evidence}
            if reobserved:
                diagnostic["early_after"] = self.io.evidence(early_frame, "early-motion-" + direction)
                # DEC-47. The swipe remains UNKNOWN and consumes its attempt.
                # This proof can only prevent discarding a prior opposite edge.
                if (vertical and not (returning or calibrated_edge or observation_swipe
                        or recover_drops or hud_receipt or cp.get("seek") or cp.get("unknown"))
                        and cp.get("scene_key")=="greengrass_isle" and next_view.camp and early_view.camp
                        and self._field_measured_rebound is None
                        and isinstance(swipe_proof,tuple) and len(swipe_proof)==2
                        and type(before_serial) is int and getattr(self.io,"frames",None)
                        and hasattr(self,"captured_at") and re.fullmatch(r"patrol:lap-[1-4]-(up|down)",key)):
                    from sleep_field import retained_origin
                    tagged_origin = retained_origin(self,run,cp,key,direction,
                            (diagnostic["before"],paths[0],diagnostic["early_after"],evidence),
                            (view,early_view,next_view),swipe_proof,before_serial+1)
        with self._update() as (run, cp, _, __):
            if hud_edge:
                cp.setdefault("hud_pan_edges", {})[direction] = hud_receipt
            prev_motion = cp.get("last_motion")
            cp.update(last_motion=motion, last_start=list(path[0]), intent=None)
            cp["last_vertical_path"] = [list(p) for p in path]
            if vertical and getattr(self,"camera",None) and getattr(view,"hud_verified",False):
                import sleep_field as island
                cp.setdefault("camera_key",self.camera.path.name)
                island.note_view(cp,view,m,sid=getattr(self.io,"input_serial",None),prior=first)
                island.motion_record(cp,key,getattr(self.io,"input_serial",None),
                    max(0.,getattr(self,"captured_at",swipe_mono)-swipe_mono),reobserved,
                    self._field_measured_rebound, proof=paths if getattr(self.io,"frames",None) and hasattr(self,"captured_at") else None)
                if (key=="patrol:seek-down" and direction=="down" and reobserved
                        and type(before_serial) is int and getattr(self.io,"input_serial",None)==before_serial+1
                        and cp.get("scene_key")=="greengrass_isle" and "geometry" in reverse_evidence
                        and local in ("REVERSED","STILL_OR_MISSED") and not (returning or calibrated_edge
                        or recover_drops or hud_receipt or observation_swipe or ignore_hud_target)):
                    recent = cp.get("island_observations",{}).get("settling",[])
                    if recent and recent[-1].get("serial")==before_serial+1:
                        recent[-1]["reverse_probe"]=dict(reverse_evidence,attempt=count+1,gesture=path,
                            owner=getattr(self,"token",None),camera=self.camera.path.name,
                            state=local,short=reverse_probe and abs(path[0][1]-path[1][1])<=110)
            if interior and motion != "MOVED":
                # End this exploratory route. One still gesture does not prove
                # a boundary, and a failed registration does not prove motion.
                cp["home_interior_closed"] = True
            if evidence:
                cp["latest_evidence"] = evidence
            if motion == "UNKNOWN":
                if tagged_origin:
                    from sleep_field import preserve_origin
                    retained=preserve_origin(self,run,cp,key,direction,tagged_origin)
                    if retained:
                        diagnostic["retained_opposite"]=tagged_origin
                cp["unresolved_motion"] = [*cp.get("unresolved_motion", [])[-1:], diagnostic]
                cp.update(still=0, unknown=cp.get("unknown", 0) + int(next_view.camp))
                for track in cp["tracks"] + cp["pending_drops"]:
                    if track["state"] in ("UNKNOWN", "PENDING", "PRESENT", "SEEN"):
                        track["unlocated"] = True
                for owner in cp.get("feet_owners", {}).values():
                    owner["unlocated"] = True
                for site in cp.get("bubble_reframe", {}).get("sites", []):
                    site["unlocated"] = True
                cp["home_position"] = None
                cp.update(edges=retained or {}, home_search_index=0)
            elif motion == "MOVED":
                cp.update(still=0, unknown=0)
                cp.pop("home_helper_wait", None)
                if shift is not None:
                    cp["position"] = [float(x + dx) for x, dx in zip(cp["position"], shift)]
                    if vertical and not (calibrated_edge or returning or recover_drops or observation_swipe):
                        Engine._confirm_green_motion(cp,key,direction,shift)
                    gain = math.hypot(*shift) / math.dist(*path)
                    if .55 <= gain <= 2.0:
                        cp.setdefault("pan_gain", {})[direction] = gain
                # v24b (2026-12-04 使用者定案): 橫向預設鏡頭下，拖曳後已從對側跨越且畫面與
                # 已紀錄之邊界畫面相似，直接換邊巡場，不需再重複確認邊界。
                if (vertical and not calibrated_edge and not returning and not recover_drops and not observation_swipe
                        and not cp.get("seek") and self._crossed_from_opposite(cp, direction)
                        and self._boundary_view_matches(cp, direction, next_view, early_view)):
                    evidence = evidence or self.io.evidence(after, "boundary-" + direction)
                    cp["first_boundary_evidence"] = evidence
                    cp["latest_evidence"] = evidence
                    self._record_boundary_view(cp, direction, next_view, evidence)
                    self._advance(run, cp, direction, evidence, "arrived_at_recorded_boundary")
                    boundary_matched = True
            else:
                if motion != "NO_MOVEMENT_CONFIRMED":
                    raise EngineBlocked("位移估算回傳無法辨識的結果")
                if rebound is not None:
                    # The camera did not advance, but its view sprang back a
                    # few measured pixels. Keep world coordinates consistent.
                    cp["position"] = [float(x + dx) for x, dx in zip(cp["position"], rebound)]
                    cp["edge_rebounds"] = [*cp.get("edge_rebounds", [])[-(EDGE_REBOUND_RECORDS - 1):],
                        {"stage": key, "attempt": count + 1, "shift": list(rebound), "at": guard.now(),
                         "evidence": evidence}]
                cp.update(still=prior_still + 1, unknown=0)
                matched_ref = vertical and not calibrated_edge and not returning and self._boundary_view_matches(cp, direction, next_view, early_view)
                if contrary:
                    cp.update(still=0, last_start=None)
                    rejected_edge = True
                    if (key=="patrol:seek-down" and direction=="down" and cp.get("seek")=="down"
                            and reobserved and local=="STILL_OR_MISSED" and rebound is None
                            and type(before_serial) is int and self.io.input_serial==before_serial+1
                            and getattr(self,"token",None)):
                        cp["green_seek_miss"]=dict(contrary,stage=key,attempt=count+1,serial=before_serial+1,
                            camera=cp["camera_key"],owner=self.token,evidence=evidence)
                elif tag_retry or (vertical and key.startswith("patrol:") and rebound is not None
                        and not (matched_ref and self._verified_edge(cp,direction)
                                 and self._crossed_from_opposite(cp,direction))):
                    # A displacement against the requested direction, even
                    # twice, cannot create a new edge or a crossing proof.
                    cp.update(still=0, last_start=None)
                    rejected_edge = True
                elif recover_drops or observation_swipe or (calibrated_edge and not returning):
                    cp["still"] = 0
                elif (vertical and not returning and not cp.get("seek")
                      and not (self._distinct_vertical_edge(cp, direction)
                               or (matched_ref and self._crossed_from_opposite(cp, direction)))):
                    # Do not overwrite a previously proven edge with a failed
                    # swipe on the opposite side. Attempts remain bounded.
                    cp.update(still=0, last_start=None)
                    rejected_edge = True
                elif prior_still == 0:
                    cp["first_boundary_evidence"] = evidence
                    cp["first_boundary_rebound"] = rebound is not None
                    if not returning and vertical:
                        # v24b: 橫向預設鏡頭下不重複確認三次：
                        # 1. 已紀錄邊界位置或邊界畫面相似；
                        # 2. 非 seek 且已確認從對側跨越，首次抵達新邊界；
                        # 3. seek-down 前一步剛向下移動，本步無位移即確認到底。
                        seek_moved = bool(cp.get("seek") and prev_motion == "MOVED")
                        first_turn_ok = (
                            self._verified_edge(cp, direction)
                            or matched_ref
                            or (not cp.get("seek") and cp.get("edges", {}).get(direction) is None)
                            or seek_moved
                        )
                        if first_turn_ok and not local_first:
                            self._record_boundary_view(cp, direction, next_view, evidence)
                            basis = ("one_still_plus_verified_edge"
                                     if (self._verified_edge(cp, direction) or matched_ref)
                                     else "one_still_vertical_boundary")
                            self._advance(run, cp, direction, evidence, basis)
                            boundary_matched = bool(matched_ref)
                    elif not returning and self._verified_edge(cp, direction):
                        # v15 (AGENTS 14.5, the only early turn kept): one valid
                        # still drag at a boundary this cycle already confirmed
                        # with two still drags, position still tracked.
                        self._advance(run, cp, direction, evidence, "one_still_plus_verified_edge")
                elif not returning:
                    if vertical:
                        self._record_boundary_view(cp, direction, next_view, evidence)
                    basis = ("two_valid_still_drags_incl_edge_rebound"
                             if rebound is not None or cp.get("first_boundary_rebound") else "two_valid_still_drags")
                    self._advance(run, cp, direction, evidence, basis)
                else:
                    if distance is None:
                        self._edge(cp, direction)
                    elif cp.get("home_position") is None:
                        cp["home_search_index"] = cp.get("home_search_index", 0) + 1
                    cp["home_position"] = None
                    cp["still"] = 0
            if (key=="patrol:seek-down" and direction=="down" and vertical
                    and getattr(self.io,"frames",None) and hasattr(self,"captured_at")
                    and next_view.camp and not (returning or observation_swipe or calibrated_edge
                    or recover_drops or hud_receipt or ignore_hud_target)
                    and type(before_serial) is int and getattr(self.io,"input_serial",None)==before_serial+1):
                import sleep_rebound as bottom
                obstruction_log=bottom.observe(self,run,cp,key,count+1,local,reverse_evidence.get("geometry"),
                    motion,shift,path,paths,before_serial+1)
                bottom.record_progress(self,cp,run,key)
            unknown = cp.get("unknown", 0)
        if obstruction_log:
            bottom.log(self,**obstruction_log)
        if not next_view.camp:
            return "拖曳後離開營地畫面，保留方向進度並重新辨識"
        if unknown >= 2:
            return self._recover_unknown_motion(key, after)
        if motion != "UNKNOWN" and next_view.camp:
            self.recent_view = self.captured_at, after, next_view
        self._remember_drops(after, next_view, source=evidence)
        note = "・改用同向替代路徑" if variant_used else ""
        if vertical:
            a,b=geo.to_native(path[0]),geo.to_native(path[1])
            size=getattr(getattr(self.io,"adapter",None),"actual",None)
            if isinstance(size,tuple) and len(size)==2 and geo.landscape_size(size):
                note += f"・原生路徑 {geo.device_point(a,size)}→{geo.device_point(b,size)}"
            note += f"・參考路徑 {a}→{b}・累積 Y {cp['position'][1]:.1f}（虛擬）"
        if boundary_matched:
            note += "・畫面符合已紀錄邊界，立即換邊"
        if retained:
            # Only this worker may recheck visibility following a tagged stall.
            # Keep the JSON representation identical to the durable receipt.
            self._retained_pan = (getattr(self,"token",None), run.get("segment_index"),
                                  json.loads(json.dumps(tagged_origin)))
            self._record_screen("GREEN_ORIGIN_RETAINED "+json.dumps(tagged_origin,ensure_ascii=False,separators=(",",":")))
            note += "・四幀僅保留已驗對側，耗用本次嘗試，未認新端、換向或計圈"
        if tag_retry:
            note += "・排除浮動名牌後三幀確認仍在上端"
        if hud_still and not hud_edge:
            note += "・萌綠取景無位移，未核實該側端點，不作介面邊界"
        if contrary:
            note += f"・同倍率有更遠視野 {contrary['method']} {contrary['y']:.1f}／{contrary['other']:.1f}，拒絕登記端點"
        if rejected_edge:
            note += "・未證明跨越至另一端，換路重試，不計圈"
        if rebound is not None:
            note += "・邊界回彈"
        return f"第 {run['trigger_count']} 循環・{key}・第 {count + 1} 次{note}・{motion}（{run['completed_laps']}/{LAPS} 圈）"

    def _is_slow_capture(self):
        """回傳最近一次單張截圖是否達慢截圖／低幀率門檻（如 Windows 關閉顯示器後 MuMu 省電降幀）。"""
        dur = getattr(self.io, "last_capture_duration", None)
        return isinstance(dur, (int, float)) and dur >= SLOW_CAPTURE_SECONDS

    def _is_swipe_residual(self, change, direction):
        """判斷慢截圖拖曳後之鏡頭變化是否為同方向垂直減速慣性或極微小邊界回彈。"""
        if change.get("kind") != "TRANSLATED":
            return False
        shift, scale = change.get("shift"), change.get("scale")
        if not shift or scale is None or abs(float(scale) - 1.0) > SWIPE_SETTLE_MAX_SCALE_DELTA:
            return False
        dx, dy = float(shift[0]), float(shift[1])
        if abs(dx) > SWIPE_SETTLE_MAX_DX:
            return False
        vy = 1.0 if direction == "up" else (-1.0 if direction == "down" else 0.0)
        if vy == 0.0:
            return False
        along = dy * vy
        if along > 0.0:
            return True
        return abs(dx) <= 12.0 and 0.0 < -along <= SWIPE_SETTLE_MAX_REBOUND_DY

    def _settle_after_swipe(self, after, next_view, direction):
        """v24o (O10): 慢截圖／低幀率模式下有界確認垂直拖曳已完全煞停，避免半路基準誤觸人工等待。"""
        reobserved = False
        cur_frame, cur_view = after, next_view
        for attempt in range(1, SWIPE_SETTLE_MAX_CHECKS + 1):
            self.io.wait(SWIPE_SETTLE_CHECK_WAIT)
            self._capture_reuse_ref = cur_view
            cand_frame, cand_view = self._capture()
            reobserved = True
            if not cand_view.camp:
                return cand_frame, cand_view, reobserved
            change = self._background_change(cur_view, cand_view)
            kind = change.get("kind")
            if kind == "STABLE" or (kind == "TRANSLATED" and self._camera_settle(change)):
                if kind == "TRANSLATED":
                    self._record_camera_settle(change)
                return cand_frame, cand_view, reobserved
            if kind == "TRANSLATED" and self._is_swipe_residual(change, direction):
                shift = [round(float(v), 1) for v in (change.get("shift") or (0.0, 0.0))]
                self._record_screen(
                    f"慢截圖模式偵測到拖曳殘餘慣性滑移（方向 {NAMES.get(direction, direction)}，"
                    f"殘餘位移 {shift} 虛擬 px，第 {attempt}/{SWIPE_SETTLE_MAX_CHECKS} 次確認），續等鏡頭停穩"
                )
                cur_frame, cur_view = cand_frame, cand_view
                continue
            if kind == "TRANSLATED" and getattr(self,"_field_drag_observed",False):
                from sleep_field import safe_rebound
                late = safe_rebound(self,self._field_drag_start,cur_view,cand_view,direction)
                if late:
                    return *late,True
            if kind in ("TRANSLATED", "SCALE_CHANGED"):
                self._motion_proof(cur_view, cand_view, change)
                raise HumanIntervention("非預期營地鏡頭變化：" + kind)
            return cand_frame, cand_view, reobserved
        return cur_frame, cur_view, reobserved

    def _recover_missing_edge(self, frame, key):
        if self._restart_from_start(frame, key, missing=True):
            return "邊界參考已失效，保留完整圈數，重新向下尋邊"
        self._halt(frame, "BOUNDARY_UNCONFIRMED：缺少對側邊界，已達重定位上限", self._limit_recovery(key))

    def _recover_unknown_motion(self, key, frame):
        """AGENTS 14.6: two consecutive unmeasurable drags stop the movement.

        Diagnose without input: wait, then let the next step take two fresh
        frames, re-verify camp/guards and re-locate everything (all tracks and
        edges were already invalidated). The stage keeps every spent attempt,
        so its 24-drag limit still bounds the search. Only after the bounded
        re-observations for this stage are used does the host get a block."""
        escalated=False
        with self._update() as (active, cp, __, ___):
            done = cp.get("motion_recovery", {}).get(key, 0)
            if done < MOTION_RECOVERY_PER_STAGE:
                cp.setdefault("motion_recovery", {})[key] = done + 1
                cp.update(unknown=0, still=0, last_start=None)
            if key=="patrol:seek-down" and cp.get("lower_obstruction"):
                import sleep_rebound as bottom
                escalated=bottom.recovery(active,cp,key,done+1,MOTION_RECOVERY_PER_STAGE)
                if escalated:
                    cp.update(unknown=0,still=0,last_start=None)
                    cause=bottom.summary(cp[bottom.EVENT])
        if escalated:
            self.recent_view=None
            bottom.log(self,"受阻待核實",**cause)
            return "下端同向重定位已達上限，暫停拖曳，待營地新雙幀核對一次切頁校正"
        if done >= MOTION_RECOVERY_PER_STAGE:
            self._halt(frame, f"BOUNDARY_UNCONFIRMED：相鄰兩次拖曳均無法可靠估算位移（{key} 已停止拖曳並重新觀察 "
                              f"{MOTION_RECOVERY_PER_STAGE} 次）", "resume")
        self.recent_view = None
        self.io.wait(MOTION_RECOVERY_WAIT)
        return (f"相鄰兩次拖曳無法可靠估算位移：停止拖曳，未送出操作，以新畫面重新定位後接續 {key}"
                f"（本方向第 {done + 1}/{MOTION_RECOVERY_PER_STAGE} 次）")

    def _target_origin(self, cp, key, direction):
        """v26 (22:31:51 live, also v25d 18:35:53): a 寶可夢-page return clears
        edges/position, so a stage interrupted by a main-skill zoom could never
        prove 'crossed from the opposite edge' and restarted its lap (2 per
        cycle, then BOUNDARY_UNCONFIRMED). With the calibrated target camera the
        vertical ends are absolute, hash-checked positions: the proof that this
        stage began at the opposite calibrated end survives the return."""
        origin = cp.get("target_origin") or {}
        return bool(getattr(getattr(self, "camera", None), "target", False)
                    and origin.get("stage") == key
                    and origin.get("side") == ("down" if direction == "up" else "up"))

    @staticmethod
    def _confirm_green_motion(cp,key,direction,shift):
        debt=cp.get("green_motion_debt")
        if (debt and not cp.get("seek") and debt.get("stage")==key
                and debt.get("direction")==direction and cp.get("camera_key")==debt.get("camera_key")
                and direction in DIRECTIONS and
                (shift[1] if direction=="up" else -shift[1])>2*VERIFIED_EDGE_TOLERANCE):
            proof=cp.get("green_origin_proof") or {}
            if proof.get("stage")==key and proof.get("side") in cp.get("edges",{}):
                proof["post_link_motion"]=dict(at=guard.now(),shift=list(shift),direction=direction)
                cp.pop("green_motion_debt",None)

    @staticmethod
    def _crossed_from_opposite(cp, direction):
        """確認目前垂直座標已自對側邊界跨越超過兩倍容差，排除剛到邊界被吸收的原地無位移。"""
        if cp.get("green_motion_debt"):
            return False
        other = cp.get("edges", {}).get("down" if direction == "up" else "up")
        if other is None:
            return False
        y = cp["position"][1]
        span = (y - other) if direction == "up" else (other - y)
        return span > 2 * VERIFIED_EDGE_TOLERANCE

    def _boundary_view_ref(self, cp, direction, scene=None):
        """取得目前島嶼於 direction（up／down）已紀錄的邊界參考畫面（先查記憶體，再由證據檔還原）。"""
        key = (scene or cp.get("scene_key") or "unknown", direction)
        cache = getattr(self, "boundary_views", None)
        if isinstance(cache, dict) and key in cache:
            return cache[key]
        path = (cp.get("edge_evidence") or {}).get(direction)
        if not path:
            return None
        loaded = self._source_view(path) if hasattr(self, "_source_view") else None
        if loaded is not None and isinstance(cache, dict):
            cache[key] = loaded
        return loaded

    def _record_boundary_view(self, cp, direction, view, evidence=None):
        """紀錄已確認之上下邊界參考畫面，供後續抵達同一邊界時比對相似立即換邊。"""
        scene = self._scene_key(view) if hasattr(self, "_scene_key") else cp.get("scene_key")
        key = (scene or cp.get("scene_key") or "unknown", direction)
        cache = getattr(self, "boundary_views", None)
        if cache is None:
            cache = self.boundary_views = {}
        cache[key] = self._compact_history_view(view)
        if evidence:
            cp.setdefault("edge_evidence", {})[direction] = evidence
            measured = cp.setdefault("vertical_calibration", {})
            measured[direction] = {"evidence": evidence, "at": guard.now(), "position_y": cp["position"][1],
                                   "gesture": cp.get("last_vertical_path"),
                                   "gain": cp.get("pan_gain", {}).get(direction)}
            opposite = "down" if direction == "up" else "up"
            other = cp.get("edges", {}).get(opposite)
            if other is not None:
                measured["span"] = abs(cp["position"][1] - other)
            if getattr(self, "camera", None) and self.camera.env["scene"] == scene:
                # A new continuous cycle may retain the live camera without
                # running _release_camera again. Bind only the verified camera
                # used for this fresh edge, never replace a conflicting key.
                if (cp.get("scene_key") == scene == "greengrass_isle"
                        and not getattr(self.camera, "target", True)
                        and getattr(self.camera, "wide_reference", None) is not None
                        and getattr(getattr(self.camera, "path", None), "name", None)):
                    cp.setdefault("camera_key", self.camera.path.name)
                    if cp.get("camera_key") == self.camera.path.name:
                        measured[direction]["camera_key"] = self.camera.path.name
                self.camera.boundary(measured)

    def _green_edge_image(self, cp, direction, view):
        from sleep_camera import greengrass_edge_match
        camera = getattr(self, "camera", None)
        source = getattr(view, "_source_frame", lambda: None)()
        evidence = (cp.get("edge_evidence") or {}).get(direction)
        if (not camera or not cp.get("camera_key") or camera.path.name != cp["camera_key"]
                or not evidence or source is None):
            return False
        return greengrass_edge_match(camera, evidence, self.io.native_for(source), direction)

    def _boundary_view_matches(self, cp, direction, view, early=None):
        """A visual shortcut must not contradict the tracked destination."""
        scene = self._scene_key(view) if hasattr(self, "_scene_key") else cp.get("scene_key")
        green = "greengrass_isle"
        if green in (scene, cp.get("scene_key")):
            if scene != green or cp.get("scene_key") != green:
                return False
            if cp.get("edges", {}).get(direction) is not None and not self._verified_edge(cp, direction):
                return False
            if not self._similar_boundary_view(cp, direction, view):
                return False
            if self._green_edge_image(cp, direction, view):
                return True
            if early is None or early is view:
                return False
            from sleep_field import local_edge_pair
            fit = local_edge_pair(self, cp, direction, early, view, same_side=True)
            if not fit:
                return False
            cp["local_edge_check"] = dict(at=guard.now(), side=direction, fit=fit)
            return True
        return self._similar_boundary_view(cp, direction, view)

    def _similar_boundary_view(self, cp, direction, view):
        """v24b：比對目前畫面是否與已紀錄之邊界參考畫面相似（確認已抵達該側邊界）。"""
        scene = self._scene_key(view) if hasattr(self, "_scene_key") else cp.get("scene_key")
        ref = self._boundary_view_ref(cp, direction, scene)
        if ref is None or not getattr(ref, "camp", False) or not getattr(view, "camp", False):
            return False
        if static_world(ref, view):
            return True
        if self.vision.motion(ref, view, direction) == "NO_MOVEMENT_CONFIRMED":
            return True
        reg = getattr(self, "_registered_shift", None)
        if callable(reg) and hasattr(self, "registrations") and callable(getattr(self.vision, "register", None)):
            shift = reg(ref, view)
            if shift is not None and math.hypot(*shift) <= BOUNDARY_MATCH_TOLERANCE:
                return True
        return False

    @staticmethod
    def _distinct_vertical_edge(cp, direction):
        if cp.get("green_motion_debt"):
            return False
        other = cp.get("edges", {}).get("down" if direction == "up" else "up")
        if other is None:
            return False
        y = cp["position"][1]
        span = (y - other) if direction == "up" else (other - y)
        # Opposing uncertainty bands must not overlap. A known destination
        # also has to agree with the measured position this time.
        known = cp["edges"].get(direction)
        return span > 2 * VERIFIED_EDGE_TOLERANCE and (
            known is None or abs(known - y) <= VERIFIED_EDGE_TOLERANCE)

    @staticmethod
    def _verified_edge(cp, direction):
        """A boundary recorded earlier in this cycle by two valid still drags
        (``edges`` is cleared whenever motion becomes unmeasurable), and the
        camera is back at that position along the same axis."""
        edge = cp.get("edges", {}).get(direction)
        if edge is None:
            return False
        return direction in DIRECTIONS and abs(cp["position"][1] - edge) <= VERIFIED_EDGE_TOLERANCE

    def _offscreen_drops(self, first, frame, view, cp):
        """v17f (user rule 2026-11-30 14:18: where a drop is, it is safe to tap;
        this overrides the red line): template-confirmed drops in the native
        rows outside the virtual screen (large helpers such as 土台龜 drop
        there) are tapped directly at their native pixel when seen on both
        observations of this step. Never on Snorlax, its mat or the berry box
        (vetoed by the detector). At most OFFSCREEN_TAPS_PER_SITE taps per
        drop site per cycle; afterwards the ordinary drop recovery (camera
        pan) still applies. A popup opened by mistake is closed by the generic
        notice handling on the next step."""
        if not OFFSCREEN_DROP_TAPS or not callable(getattr(type(self.io), "native_drop_taps", None)):
            return None
        if any(t.kind in BODY for t in view.targets):
            return None                     # help / candy balloons first (higher priority)
        # The hidden rows are scanned at most every 4 s, so the two step
        # observations rarely both carry them (15:04 live: a leppa berry stayed
        # ~60 s untapped). The second, independent observation is the forced
        # rescan of a fresh capture inside native_drop_taps().
        from sleep_vision import as_canvas, clear_drop_point
        stable = [t for t in getattr(view, "offscreen_drops", ()) if getattr(t, "native", None)
                  and (t.label != "dithered"
                       or clear_drop_point(getattr(view, "sweep_block", None), geo.to_virtual(t.native)))]
        if not stable:
            return None
        counts = dict(cp.get("offscreen_taps", {}))

        def site(t):
            wx, wy = (v - o for v, o in zip(t.point, cp["position"]))
            return f"{t.label}:{round(wx / 40)}:{round(wy / 40)}"
        chosen = [t for t in stable if counts.get(site(t), 0) < OFFSCREEN_TAPS_PER_SITE][:OFFSCREEN_TAPS_PER_STEP]
        if not chosen:
            return None
        proof = self.io.evidence(frame, "offscreen-drops")
        labels = {t.label for t in chosen}

        def verify(native):
            found = self.vision.hidden_band_drops(native, force=True)
            confirmed = [t.native for t in found if t.native and t.label in labels]
            if "dithered" in labels and hasattr(self.vision, "dithered_drops"):
                # A blob may still span a forbidden point. Require the exact
                # point to survive both the local scan and the fresh camp veto.
                fresh = {t.native for t in self.vision.dithered_drops(native, force=True)
                         if t.label == "dithered" and t.native}
                if fresh:
                    current = self.vision.inspect_stationary_reuse(as_canvas(native), view)
                    if not current.camp or not self._collect_stationary(view, current):
                        return []
                    confirmed += [t.native for t in chosen if t.label == "dithered" and t.native in fresh
                                  and clear_drop_point(current.sweep_block, geo.to_virtual(t.native))]
            return confirmed
        try:
            sent = self.io.native_drop_taps(frame, [t.native for t in chosen], verify)
        finally:
            with self._update() as (_, state_cp, __, ___):
                taps = state_cp.setdefault("offscreen_taps", {})
                for t in chosen:
                    taps[site(t)] = taps.get(site(t), 0) + 1
        where = "岩石等布景後方（網點狀）或畫面外" if "dithered" in labels else "畫面外（紅線外／隱藏列）"
        self._record_screen(f"{where}掉落物 {len(chosen)} 處，已直接點取 {sent} 次"
                            f"（{', '.join(sorted(labels))}；證據 {proof}）")
        self.io.wait(0.35)
        return f"已直接點取{where}的掉落物 {sent} 次（{'、'.join(sorted(labels))}）"

    def restart_lap_from_start(self, reason):
        """Check the default camera, then seek the bottom edge, then this
        lap from "up". Directions already finished in this lap are redone;
        completed laps are kept. Not counted against START_REINITS_PER_CYCLE."""
        if not self.cycle_id:
            return False
        with self._update() as (run, cp, _, __):
            if run.get("completed_laps", 0) >= LAPS:
                return False
            lap = run["completed_laps"] + 1
            dropped = [s["direction"] for s in run["direction_stages"] if s["lap"] == lap]
            run["direction_stages"] = [s for s in run["direction_stages"] if s["lap"] != lap]
            if cp.get("station_route"):
                import sleep_station_route as stations
                stations.discard_positions(cp)
            for k in [k for k in run["attempts"] if (k.startswith(f"patrol:lap-{lap}-") or k.startswith("patrol:seek-")) and not cp.get("station_route")]:
                run["attempts"].pop(k)
            cp.setdefault("reentry_restarts", []).append({"lap": lap, "reason": reason, "at": guard.now(),
                                                          "dropped": dropped})
            cp["reentry_restarts"] = cp["reentry_restarts"][-10:]
            cp.pop("green_edge_link",None)
            cp.pop("green_motion_debt",None)
            cp.update(seek=SEEK_DIRECTIONS[0], still=0, unknown=0, last_start=None, last_stage=None, edges={},
                      position=[0, 0], home_position=None, zoom_required=True)
            cp.pop("first_boundary_rebound", None)
        self.zoom_pending = True
        self.recent_view = None
        self.planned_target = self.planned_swipe_view = None
        self._record_screen(f"{reason}：先核對預設鏡頭，再向下找下緣起點，然後從第 {lap} 圈的「上」開始"
                            f"（本圈已作廢的方向 {dropped or '無'}）")
        return True

    def _restart_from_start(self, frame, key, missing=False):
        """v15 (user rule): a lap stage that used all 24 drags without a
        confirmed boundary never turns. Redo the start-point initialisation
        (default camera, then the bottom boundary) and restart this lap.
        Bounded: START_REINITS_PER_CYCLE per cycle, then the old halt applies."""
        proof = self.io.evidence(frame, "lap-stage-limit-reinit")
        with self._update() as (run, cp, _, __):
            done = len(cp.get("start_reinits", []))
            if done >= START_REINITS_PER_CYCLE:
                return False
            lap = run["completed_laps"] + 1
            run["direction_stages"] = [s for s in run["direction_stages"] if s["lap"] != lap]
            for k in [k for k in run["attempts"] if k.startswith(f"patrol:lap-{lap}-") or k.startswith("patrol:seek-")]:
                run["attempts"].pop(k)
            cp.setdefault("start_reinits", []).append({"stage": key, "lap": lap, "at": guard.now(), "evidence": proof})
            cp.pop("green_edge_link",None)
            cp.pop("green_motion_debt",None)
            cp.update(seek=SEEK_DIRECTIONS[0], still=0, unknown=0, last_start=None, last_stage=None, edges={},
                      position=[0, 0], home_position=None, zoom_required=True)
            cp.pop("first_boundary_rebound", None)
        self.zoom_pending = True
        self.recent_view = None
        self.planned_target = self.planned_swipe_view = None
        why = "邊界參考失效" if missing else "已達 24 次拖曳仍未確認邊界"
        self._record_screen(f"{key} {why}，依規則不轉向；重新初始化起點並重新開始第 {lap} 圈"
                            f"（本循環第 {done + 1}/{START_REINITS_PER_CYCLE} 次，證據 {proof}）")
        return True

    @staticmethod
    def _edge(cp, direction):
        if direction not in DIRECTIONS:
            raise EngineBlocked("COORDINATE_INVALID：邊界只接受上下方向")
        cp.setdefault("edges", {})[direction] = cp["position"][1]

    @staticmethod
    def _advance(run, cp, direction, evidence, basis="two_valid_still_drags"):
        if direction not in DIRECTIONS or direction != Engine._stage(run, cp)[1]:
            raise EngineBlocked("巡場方向證據與圈數不一致")
        cp.update(still=0, last_start=None)
        cp.pop("first_boundary_rebound", None)
        Engine._edge(cp, direction)
        cp.pop("edge_realignments", None)
        cp.pop("zoom_realignments", None)
        cp.pop("target_origin", None)
        cp.pop("green_edge_link",None)
        cp.pop("green_motion_debt",None)
        # An inferred opposite position must never become a shortcut to
        # another turn. Keep only the newly reached physical edge.
        linked=cp.get("green_origin_proof") or {}
        if (linked.get("fit",{}).get("method") in ("green_cross_scale_origin","green_same_scale_origin")
                and linked.get("stage")==Engine._stage(run,cp)[0] and linked.get("side")!=direction):
            cp["edges"].pop(linked["side"],None)
        if cp["seek"]:
            order = list(SEEK_DIRECTIONS)
            index = order.index(cp["seek"]) if cp["seek"] in order else len(order) - 1
            cp["seek"] = order[index + 1] if index + 1 < len(order) else None
            Engine._record_origin(run, cp, direction, evidence)
            return
        lap = run["completed_laps"] + 1
        result = {"lap": lap, "direction": direction, "help_checked": True, "candy_checked": True,
                  "boundary_basis": basis, "evidence": [cp["first_boundary_evidence"], evidence]}
        run["direction_stages"].append(result)
        if direction == DIRECTIONS[-1]:
            stages = [s["direction"] for s in run["direction_stages"] if s["lap"] == lap]
            if stages != list(DIRECTIONS):
                raise EngineBlocked("巡場方向證據與圈數不一致")
            run["lap_evidence"].append({"lap": lap, "evidence": evidence})
            run["completed_laps"] = lap
        Engine._record_origin(run, cp, direction, evidence)

    @staticmethod
    def _record_origin(run, cp, direction, evidence):
        """v26: the next stage starts at the end just proven. Unlike cp['edges'],
        this is not cleared by a 寶可夢-page return; it is only honoured with
        the calibrated target camera (see _target_origin)."""
        if run["completed_laps"] < LAPS:
            cp["target_origin"] = {"stage": Engine._stage(run, cp)[0], "side": direction,
                                   "evidence": evidence, "at": guard.now()}

    def _complete(self, frame, view):
        self._guard_scene(self._state()[1], view)
        evidence = self.io.evidence(frame, "camp-completed")
        with self._update() as (run, cp, _, session):
            if cp.get("station_route"):
                import sleep_station_route as stations
                if stations.validate(run,cp)["next"]!=17:
                    raise EngineBlocked("尚未核實最後一站中央")
            if (run["completed_laps"] != LAPS or len(run["lap_evidence"]) != LAPS
                    or cp.get("social_phase")=="VERIFY_INTERRUPTED"
                    or run["social_due"] and (not run["social_result"] or cp["social_phase"] != "FINISHED")):
                raise EngineBlocked("未達到四圈巡視與好友研究完成條件")
            for lap in range(1, LAPS + 1):
                stages = [s for s in run["direction_stages"] if s["lap"] == lap]
                if ([s["direction"] for s in stages] != list(DIRECTIONS) or
                        any(not s.get("help_checked") or not s.get("candy_checked") for s in stages)):
                    raise EngineBlocked("缺少巡場方向或氣泡檢查證據")
            stamp = guard.now()
            run.update(camp_return={"evidence": evidence, "at": stamp}, status="COMPLETED", completed_at=stamp,
                       ended_at=stamp, cmd_owner=None)
            cp["latest_evidence"] = evidence
            session.update(last_completed_at=stamp, pending_cycle_run=None, active_run=None, next_due_at=stamp)
        self.cycle_id = None
        # This expires across pauses. It can only trigger observation at the
        # uninterrupted next cycle, never authorize a tap using an old image.
        self.camp_hint_until = time.monotonic() + 8.0 if view.targets else 0.0
        gc.collect()
        return f"COMPLETED 第 {run['trigger_count']} 循環已完成四圈，下個循環立即開始"

    def _return_home(self, first, frame, view, run, cp):
        if first.home and view.home:
            return self._complete(frame, view)
        book = getattr(self,"observations",None)
        if (book and run.get("completed_laps")==LAPS and len(run.get("lap_evidence",()))==LAPS
                and len(run.get("direction_stages",()))==LAPS*len(DIRECTIONS)
                and not run.get("social_due") and cp.get("social_phase")!="VERIFY_INTERRUPTED"
                and not any(cp.get(k) for k in ("pending_sweep","intent","zoom_required"))
                and not any(not d.get("unlocated") and d.get("state") not in ("NO_LONGER_VISIBLE","COLLECTED")
                            for d in cp.get("pending_drops",()))
                and not getattr(self,"pending_sweep",None) and not getattr(self,"skill_return",None)):
            helper = book.home_pair(self,first,frame,view)
            if helper:
                return self._complete(frame,view) + f"；回營雙幀已核對卡比獸與「{helper}」"
        waited = cp.get("home_helper_wait", 0)
        if (getattr(first, "home_snorlax", False) and getattr(view, "home_snorlax", False)
                and waited < HOME_HELPER_REOBSERVE):
            # Snorlax itself is on screen; completion still needs a helper in
            # both fresh frames. Helpers walk around Snorlax, so look again
            # here (no input) instead of dragging the camera away from it.
            with self._update() as (_, current, __, ___):
                current["home_helper_wait"] = waited + 1
            self.io.wait(2.0)
            return (f"已在畫面中看到卡比獸，等待幫手寶可夢進入畫面再確認營地中央"
                    f"（{waited + 1}/{HOME_HELPER_REOBSERVE}），未送出操作")
        goal = cp.get("home_position")
        position = cp["position"]
        if goal is not None and abs(goal[1] - position[1]) <= 90:
            with self._update() as (_, current, __, ___):
                current["home_position"] = None
            goal = None
        edges = cp.get("edges", {})
        if goal is None and len(edges) < len(DIRECTIONS) and not cp.get("home_interior_closed"):
            # FullScreen: the last lap ends at the bottom edge ("down"); the
            # camp centre lies upward. These stage records suggest an inward
            # search direction; they do not establish the camp return.
            last_stages = [s["direction"] for s in run["direction_stages"] if s["lap"] == LAPS]
            tried = run["attempts"].get("home-interior:up", 0)
            if last_stages[-1:] == [DIRECTIONS[-1]] and tried < 4:
                return self._move(first, frame, view, run, cp, "home-interior:up",
                                  "up", returning=True, interior=True)
        if goal is None and all(d in edges for d in DIRECTIONS):
            # Once near a search point without seeing both subjects, scan
            # interior views along the only (vertical) axis.
            offsets = ((.50,.50), (.50,.32), (.50,.70), (.50,.20), (.50,.80))
            index = cp.get("home_search_index", 0)
            while index < len(offsets):
                fx, fy = offsets[index]
                goal = [position[0], edges["down"] + fy * (edges["up"] - edges["down"])]
                if not near(goal, position, 90):
                    break
                index += 1
            if index != cp.get("home_search_index", 0):
                with self._update() as (_, current, __, ___):
                    current["home_search_index"] = index
            if index >= len(offsets):
                self._halt(frame, "CAMP_RETURN_UNCONFIRMED：營地中央及周邊仍未同時定位卡比獸與幫手",
                           self._limit_recovery("home:search"))
        distance = None
        if goal is None:
            # After a pause the old coordinates are invalid. Reacquire each
            # missing axis limit using the usual two verified gestures.
            direction = next(d for d in ("up", "down") if d not in edges)
        else:
            dy = goal[1] - position[1]
            direction, distance = ("up" if dy > 0 else "down"), abs(dy)
        return self._move(first, frame, view, run, cp, "home:" + direction, direction,
                          returning=True, distance=distance)

    def _bag(self, event, frame, *, failed_drop=False, full_check=False, blockage_basis="game_prompt",
             settled_evidence=None, settled_first_frame=None, transient_badge=False, blocked_target=None,
             sweep_origin=None):
        from sleep_sale import SALE_QTY
        kind = event.kind[-1]
        stamp = guard.now()
        landscape = getattr(getattr(self.io, "adapter", None), "landscape", False)
        # A known prompt reuses its sample (AGENTS 15.3): no repeated screenshot.
        proof = (("skill_bag_full_landscape_20261204" if landscape else "skill_bag_full_user_20261116")
                 if kind == "B" else self.io.evidence(frame, "bag-full-a"))
        first_proof = (self.io.evidence(settled_first_frame, "blocked-ingredient-settled-first")
                       if settled_first_frame is not None else None)
        with self._update() as (_, cp, account, __):
            if kind == "B":
                cp.pop("pending_sweep", None)
                self.pending_sweep = self.last_help_sweep = None
                if landscape:
                    cp.pop("retry_event", None)
                    cp.pop("stop_after_skill", None)
            events = account.setdefault("bag_events", {})
            key = "active_bag_event_id" if kind == "B" else "cmd_ingredient_blocked"
            event_id = account.get(key)
            if event_id and event_id not in events:
                raise EngineBlocked("現有背包事件無法核對，請先檢查事件索引")
            # A refused helper must not consume a different helper's fresh prompt.
            # Carry its original timeout only until space is freed. Never replace
            # an in-flight, reserved or uncertain transaction.
            prior = {}
            if landscape and kind == "B" and event_id:
                old = events[event_id]
                target = cp.get("last_target") or {}
                actor = target.get("label")
                previous = old.get("blocked_helper")
                if (target.get("kind") in BODY and actor and previous and actor != previous
                        and not Engine._prior_helper_blocked(old, actor)
                        and old.get("skill_blocked") and old.get("blocked_since")
                        and old.get("sale_skip_reason") and not old.get("sale_phase")
                        and old.get("sale_submission_status") == "NOT_SUBMITTED"
                        and old.get("sale_budget_reserved") is False and not old.get("sale_intent_at")):
                    prior = dict(old.get("prior_helper_blocks", {}))
                    prior[previous] = old["blocked_since"]
                    old.update(resolution_status="SUPERSEDED", resolved_at=stamp)
                    event_id = None
            if not event_id:
                event_id = kind + "-" + uuid.uuid4().hex[:10]
                # Preserve previous cases. Missing sweep provenance must never
                # silently borrow the previous helper or ground target.
                origin = cp.get("last_target") if sweep_origin is None else sweep_origin
                events[event_id] = {"event_id": event_id, "kind": kind, "opened_at": stamp,
                    "prompt_evidence": proof, "resolution_status": "OPEN", "notification": {},
                    "original_target_evidence": origin, "sale_budget_total":SALE_QTY,
                    "sale_budget_reserved":False,"sale_submission_status":"NOT_SUBMITTED"}
                if kind == "B":
                    events[event_id]["blocked_helper"] = (cp.get("last_target") or {}).get("label")
                    if prior:
                        events[event_id]["prior_helper_blocks"] = prior
                account[key] = event_id
            item = events[event_id]
            item["last_seen_at"] = stamp
            original = item.get("original_target_evidence") or {}
            if (kind=="A" and not any(k in item for k in ("sale_submission_status","sale_quantity",
                    "sale_budget_reserved","sale_intent_at","sale_result_evidence"))):
                # The old ground-full policy recorded the event but never
                # issued a sale. Only a newly observed identical prompt gets here.
                item.update(sale_budget_total=SALE_QTY,sale_submission_status="NOT_SUBMITTED",sale_budget_reserved=False)
            # FullScreen: an actual failed ground ingredient tap (A), or, since
            # v23 (user P0, 2026-12-04), the confirmed prompt that the bag is too
            # full for a helper's main skill (B). A full bag seen alone never sells.
            if landscape and kind == "A" and (failed_drop or (
                    self.own_trigger == "DROP" and original.get("kind") == "ingredient")):
                item["failed_drop"] = True
                item["sale_cycle"] = self.cycle_id
                item["trigger_reason"] = event.reason
                item["collection_block_evidence"] = {"basis": blockage_basis, "at": stamp, "evidence": proof}
                if sweep_origin is not None:
                    item["collection_block_evidence"]["sweep_origin"] = copy.deepcopy(sweep_origin)
                if blocked_target is not None:
                    item["collection_block_evidence"].update(settled=settled_evidence,
                        ingredient=blocked_target.label, virtual_point=list(blocked_target.point))
                    if first_proof is not None:
                        item["collection_block_evidence"].update(settled_first=first_proof,
                            badge_evidence=proof if transient_badge else None)
                for older in events.values():
                    if older.get("kind") == "A" and older.get("resolution_status") == "AWAITING_FRESH_BLOCKAGE":
                        older.update(resolution_status="FRESH_BLOCKAGE_OBSERVED", needs_fresh_blockage=False,
                                     superseded_by=event_id, reobserved_at=stamp)
                # v23c: a trigger inferred from failed taps (no red badge plus
                # bounce on this very tap) sells only if the bag reads 800/800.
                item["full_check"] = bool(full_check)
            if landscape and kind == "B":
                item["skill_blocked"] = True
                item["sale_cycle"] = self.cycle_id
            del original
            other_key = "cmd_ingredient_blocked" if kind=="B" else "active_bag_event_id"
            other = events.get(account.get(other_key), {})
            if ((not landscape or item.get("failed_drop") or item.get("skill_blocked"))
                    and not item.get("sale_phase") and not item.get("sale_skip_reason")
                    and not (other.get("sale_budget_reserved") and other.get("sale_submission_status")
                             in ("SUBMITTED", "SALE_UNCERTAIN"))
                    and item.get("sale_submission_status") == "NOT_SUBMITTED" and not item.get("sale_budget_reserved")):
                item["sale_phase"] = "DISMISS"
            notify_state = (item.get("notification") or {}).get("status")
            notify = (notify_state not in ("submitted", "accepted", "delivered")
                      and item.get("sale_submission_status") == "NOT_SUBMITTED"
                      and not item.get("sale_budget_reserved"))
            if notify:
                item["notification"] = {"status": "PLANNED", "at": stamp}
        if notify:
            status = self.io.notify(kind)
            with self._update() as (_, cp, account, __):
                account["bag_events"][event_id]["notification"].update(status=status)
        return kind

    def _verify_skill(self, a, b, event_id, frame):
        from sleep_events import HELPER_DISPLAY_NAMES
        if a and b and a.result == b.result == "INGREDIENT_SKILL_CONFIRMED" and a.reason == b.reason:
            account = self._state()[2]
            event = account.get("bag_events",{}).get(event_id,{})
            actor = event.get("blocked_helper_name") or HELPER_DISPLAY_NAMES.get(event.get("blocked_helper"))
            if not actor or a.skill_actor != actor or b.skill_actor != actor:
                return
            proof = self.io.evidence(frame, "ingredient-skill-confirmed")
            with self._update() as (_, cp, account, __):
                if account.get("active_bag_event_id") == event_id:
                    event = account["bag_events"][event_id]
                    event.update(skill_retry_status="CONFIRMED", result_evidence=proof,
                        resolution_status="RESOLVED", resolved_at=guard.now())
                    cp["stop_after_skill"] = event_id
                    account["active_bag_event_id"] = None
                cp.pop("retry_event", None)

    @staticmethod
    def _same_button(a, b):
        return (a and b and a.kind == b.kind and a.point and b.point and
                getattr(a, "native", False) == getattr(b, "native", False) and
                near(a.point, b.point, 12) and a.next_phase == b.next_phase and a.result == b.result)

    def _await_automatic_notice(self, attempts=AUTOMATIC_NOTICE_LOOKS, interval=0.8):
        """Observe only: name of an automatic notice seen in two consecutive frames, else None."""
        previous = None
        for _ in range(attempts):
            self.io.wait(interval)
            frame, view = self._capture()
            if view.camp:
                return None
            notice = self._notice(frame, outside_camp=True)
            result = notice.result if notice and notice.result in AUTOMATIC_NOTICES else None
            if result and result == previous:
                self._record_screen(f"非營地畫面確認為遊戲自動事件 {result}（未送出操作），依一般流程處理")
                return result
            previous = result
        return None

    def _social_open(self):
        """v16e: our menu / social research flow is in progress; its own
        handler (including the 「通知」 sheet) owns those pages, not the
        generic notice handler (07:52 incident: generic grabbed a loading sheet)."""
        if not self.cycle_id:
            return False
        try:
            run, cp, _ = self._state()
        except Exception:
            return False
        return bool(run.get("social_due")) and cp.get("social_phase") not in (None, "START", "FINISHED")

    def _menu_notice_in_social(self, frame):
        """True when the main menu's 「通知」 sheet is up during our social flow;
        the social handler closes it (any other dialog keeps the generic path)."""
        if not self._social_open():
            return False
        import sleep_events
        native = sleep_events.NATIVE_LOOKUP(frame) if sleep_events.NATIVE_LOOKUP else None
        return sleep_events.notice_sheet_close(native if native is not None else frame) is not None

    def _notice(self, frame, *, outside_camp=False, allow_generic=True, sale_safe=False):
        events = self.events
        if outside_camp and hasattr(events, "observation_reader"):
            events = events.observation_reader()
        reader = getattr(events,"interruption",None)
        event = reader(frame) if reader else None
        if (not event and outside_camp and allow_generic and not sale_safe
                and not self._social_open() and hasattr(events, "manual_exit")
                and (not self.cycle_id or not getattr(self,"observation_baseline",None))):
            # At startup, leave only a verified menu/list. Never enter research
            # or accept a receipt through the manual-exit reader.
            safe = events.manual_exit(frame)
            if safe and safe.result in ("MAIN_MENU", "SOCIAL_PAGE"):
                event = safe
        if not event and outside_camp and hasattr(events,"reentry"):
            event = events.reentry(frame)
        if not event and outside_camp and hasattr(events,"generic_notice") and not self._menu_notice_in_social(frame):
            if allow_generic:
                # v15: any centred game notice, acknowledged by its OK / 關閉 button.
                event = events.generic_notice(frame)
            elif sale_safe:
                # v24 (#4): 販售途中僅放行明確的「回標題錯誤／跨日」與「下載資料更新」視窗，
                # 絕不放行一般 GAME_NOTICE，避免誤點出售回執 OK 或排序視窗 OK。
                cand = events.generic_notice(frame)
                if cand and cand.result in ("GAME_NOTICE_TITLE", "GAME_UPDATE"):
                    event = cand
        return event

    @staticmethod
    def _journalled_sale(account):
        rows = account.get("bag_events", {})
        return next((row for key in ("active_bag_event_id", "cmd_ingredient_blocked")
                     if (row := rows.get(account.get(key), {})).get("sale_phase")), None)

    def _sale_interruption(self, frame1, frame, both_camp, cp, *, fast_only=False):
        """v24 (#4): 販售進行中放行明確的系統中斷（斷線、標題、時區／跨日、70% 上限與主選單官方通知），
        同時維持不讓一般 generic_notice 誤觸出售視窗或回執 OK 的保護。"""
        if both_camp:
            return None
        inter_reader = getattr(self.events, "interruption", None)
        if inter_reader is not None:
            ia, ib = inter_reader(frame1), inter_reader(frame)
            if ia or ib:
                return self._interruptions(frame1, frame, False, cp, allow_generic=False,
                                           sale_safe=True, prefetched=(ia, ib))
        menu_reader = getattr(self.events, "menu_notice", None)
        if menu_reader is not None:
            ma, mb = (menu_reader(f, allow_ocr=not fast_only) for f in (frame1, frame))
            if ma and mb and self._same_button(ma, mb):
                self._record_screen("販售途中偵測到主選單官方「通知」頁，先點「關閉」後繼續販售流程")
                self._exit_page(frame, mb, lambda img: menu_reader(img, allow_ocr=not fast_only))
                return "已關閉主選單上的活動通知，繼續販售流程"
        if fast_only:
            return None
        a, b = (self._notice(f, outside_camp=True, allow_generic=False, sale_safe=True) for f in (frame1, frame))
        if a or b:
            return self._interruptions(frame1, frame, False, cp, allow_generic=False,
                                       sale_safe=True, prefetched=(a, b))
        return None

    def game_restarted(self, reason="遊戲程序已重新開啟"):
        """Called under the input locks before suspension, or on a verified in-game return prompt."""
        self._skill_zoom_token=self._skill_zoom_waiting=self._skill_zoom_resume=None
        record = {"phase":"LOADING","reason":reason,"at":guard.now()}
        if self.cycle_id:
            self._preserve_social_frames()
            with self._update() as (_,cp,__,___):
                self._defer_sweep(cp, "遊戲重入，重新辨識殘留")
                cp["game_reentry"] = record
        else:
            self.start_recovery["game_reentry"] = record
        self.recent_view = None
        self.pending_sweep = self.last_help_sweep = None
        self.planned_target = self.planned_swipe_view = None
        self.own_trigger = ""

    def _preserve_social_frames(self):
        """Read only frames acquired after entering this visit; never replay an entry."""
        run,cp,_ = self._state()
        opened = cp.get("social_opened_at")
        if not opened or run.get("social_result") or not hasattr(self.events,"social"):
            return
        seen = [r for r in cp.get("social_receipts",[]) if r["visit"]==opened]
        previous_count = len(seen)
        frames = [(visit,f"{self.token}-{seq}",frame,None) for visit,seq,frame in self.social_images]
        self.social_images = []
        in_memory = {obs for _,obs,__,___ in frames}
        for row in cp.get("social_snapshots",[]):
            if row["visit"]!=opened or row["id"] in in_memory or row["id"] in self.social_replayed:
                continue
            self.social_replayed.add(row["id"])
            source = guard.run_image(row["evidence"])
            if source is None:
                continue
            try:
                data = source.read_bytes()
            except OSError:
                continue
            if guard.digest(data)!=source.stem:
                continue
            image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if image is not None and image.shape[:2] in ((VIRTUAL_SIZE_WH[1],VIRTUAL_SIZE_WH[0]),(2400,3840)):
                if image.shape[:2]==(2400,3840):
                    image = cv2.resize(image, VIRTUAL_SIZE_WH, interpolation=cv2.INTER_LINEAR)
                frames.append((opened,row["id"],image,str(source)))
        for visit,observation,frame,source in frames:
            if visit!=opened or any(r["id"]==observation for r in seen):
                continue
            result = self.events.social(frame,"RESULT_RETRY",camp_ready=False)
            if result.kind=="CONFIRMED" and result.result in SOCIAL_RECEIPTS:
                proof = source or self.io.evidence(frame,"social-result-before-interruption")
                seen.append({"visit":visit,"id":observation,"result":result.result,"evidence":proof,"at":guard.now()})
        if len(seen)>previous_count:
            with self._update() as (_,current,__,___):
                current["social_receipts"] = seen[-5:]

    @staticmethod
    def _receipt_pair(cp):
        receipts = [r for r in cp.get("social_receipts",[]) if r.get("visit")==cp.get("social_opened_at")
                    and r.get("evidence") and r.get("result") in SOCIAL_RECEIPTS and r.get("id")]
        for r in reversed(receipts):
            matches = {s["id"]:s for s in receipts if s["result"]==r["result"]}
            if len(matches)>=2:
                return {"result":r["result"],"at":r["at"],"evidence":r["evidence"],
                        "observations":[s["evidence"] for s in list(matches.values())[-2:]]}
        return None

    def _reentry_camp(self, first, frame, view, event):
        if not first.camp or not view.camp:
            return self._bounded_wait(frame,"reentry-load","正在等待遊戲回到營地")
        if self.zoom_pending or self._state()[1].get("zoom_required"):
            return self._confirm_camp_zoom(first, frame, view)
        message = "已重新確認營地與視角，接續原巡場進度"
        if self._state()[1].get("social_snapshots"):
            self._preserve_social_frames()
        if event:
            if self.sale_flow is None:
                from sleep_sale_flow import SaleFlow
                self.sale_flow = SaleFlow(self)
            message = self.sale_flow.on_camp_after_reentry(event)
        with self._update() as (run,cp,account,__):
            if run.get("social_due") and cp["social_phase"] not in ("START","FINISHED"):
                receipt = run.get("social_result")
                if (not isinstance(receipt,dict) or receipt.get("result") not in SOCIAL_RECEIPTS
                        or not receipt.get("at") or not receipt.get("evidence")):
                    receipt = self._receipt_pair(cp)
                if receipt:
                    run["social_result"] = receipt
                    if run.get("social_interruption"):
                        run["social_interruption"].update(verified_at=receipt["at"],resolution=receipt["result"])
                    if run.get("social_slot"):
                        social.received(account, receipt)
                    run["social_due"] = False
                    cp["social_phase"] = "FINISHED"
                    self.social_watch = None
                    message += "；已核對本次進入社群後取得的研究結果"
                elif cp.get("social_opened_at") or cp["social_phase"]=="VERIFY_INTERRUPTED":
                    if not run.get("social_interruption"):
                        run["social_interruption"] = {"at":guard.now(),"result":"UNCONFIRMED","phase":cp["social_phase"],
                                                     "evidence":self.io.evidence(frame,"social-interrupted-at-camp")}
                    run["social_due"] = True
                    cp.update(social_phase="VERIFY_INTERRUPTED",social_cleanup=False)
                    self.social_watch = cp.get("social_opened_at")
                    message += "；本次社群結果未確認，保留原循環等待原結果頁"
                elif cp.get("social_cleanup"):
                    run["social_due"] = False
                    cp.update(social_phase="FINISHED",social_cleanup=False)
                else:
                    cp["social_phase"] = "START"
            cp.pop("game_reentry",None)
            cp.pop("screen_recovery",None)
            cp["wait_stage"] = {}
        self._record_screen(message)
        return message

    def _record_screen(self, message):
        if hasattr(self.io,"record"):
            self.io.record(message)

    def _save_recovery(self, recovery):
        if self.cycle_id:
            with self._update() as (_, current, __, ___):
                current["screen_recovery"] = recovery
        else:
            self.start_recovery["screen_recovery"] = recovery

    @staticmethod
    def _closest_camp_pair(a, b):
        """Two consecutive views of the camp HUD whose island is not recognised
        (closest view after a relaunch); no notice check here."""
        return all(v is not None and not getattr(v, "camp", False) and getattr(v, "hud_verified", False) is True
                   and getattr(v, "scene_status", None) == "UNSUPPORTED_CAMP_SCENE" for v in (a, b))

    def _recover_before_cycle(self, frame, view):
        # The device/account locks are held, but a new cycle is not charged
        # until two observations confirm that the camp is back.
        self.start_recovery = {key:value for key,value in self.start_recovery.items() if key=="game_reentry"}
        previous = frame
        started = time.monotonic()
        stage_started = started
        failures = 0
        current_page = None
        for index in range(90):
            self.io.wait(.45)
            current, observed = self._capture()
            both = view.camp and observed.camp
            pair = tuple(self._notice(f, outside_camp=not both) for f in (previous,current))
            current_page = pair[1].result if pair[1] else None
            serial = getattr(self.io, "input_serial", None)
            try:
                message = self._interruptions(previous,current,both,prefetched=pair)
            except FrameChanged as exc:
                failures += 1
                self._record_screen(f"啟動退出未送出 {current_page} 第 {failures} 次：{exc}")
                if failures >= 3:
                    proof = self.io.evidence(current, "startup-stale")
                    raise EngineBlocked(f"STALE_FRAME：啟動退出連續三次未核對 {current_page} {proof}") from exc
                # Neither half of the rejected pair can authorize another attempt.
                previous, view = self._capture()
                continue
            failures = 0
            if both and not any(pair):
                self.start_recovery.clear()
                return current,observed
            if message is None and not self.start_recovery.get("unknown"):
                proof = self.io.evidence(previous if not view.camp else current,"unknown-at-start")
                self._record_screen(f"啟動時遇到未知畫面，已保存 {proof}，重新觀察")
                self.start_recovery["unknown"] = proof
            prev_camp = bool(view.camp)
            previous_frame = previous
            previous,view = current,observed
            # A confirmed re-entry tap starts a distinct loading phase. Reading
            # a dialog, a refused tap or a duplicate frame cannot buy more time.
            now = time.monotonic()
            if (current_page in REENTRY_PAGES and serial is not None
                    and self.io.input_serial != serial):
                stage_started = now
            remaining = min(150 - (now-started), 60 - (now-stage_started))
            phase = (self.start_recovery.get("game_reentry") or {}).get("phase", "START")
            self._record_screen(f"啟動雙幀 {index+1}/90 phase={phase} camp={prev_camp}/{bool(observed.camp)} "
                                f"notice={[(getattr(n,'kind',None), n.result) if n else None for n in pair]} "
                                f"階段剩餘 {max(0,60-(now-stage_started)):.2f}s 總剩餘 {max(0,150-(now-started)):.2f}s")
            if remaining <= 0 or index == 89 or (index>=9 and not self.start_recovery.get("game_reentry")):
                self._record_screen(f"啟動逾時前幀 {self.io.evidence(previous_frame, 'startup-previous')}")
                break
        proof = self.io.evidence(previous,"unresolved-start-screen")
        if current_page:
            self._record_screen(f"啟動已辨識 {current_page} 但未安全回營，已保留 {proof}")
            raise EngineBlocked(f"LOAD_STAGE_TIMEOUT：已知頁面 {current_page} 未完成轉場")
        self._record_screen(f"啟動時未確認返回營地，已保留 {proof}")
        raise EngineBlocked("UNKNOWN_SCREEN：已保留啟動畫面並多次重新辨識，等待可安全恢復的遊戲頁面")

    def _stop_at_cap(self, frame, notice):
        reason = "SKILL_CAP_70：" + notice.reason
        proof = self.io.evidence(frame,"skill-cap-70")
        stamp = guard.now()
        if self.cycle_id:
            with self._update() as (_, cp, __, ___):
                cp.update(latest_evidence=proof,last_screen_stop={"reason":reason,"at":stamp})
        else:
            # Startup can find the cap over an unfinished sale/social run.
            # Stop before normal resume resets its navigation or starts a cycle.
            with self.edit() as state:
                for sid,session in state["sessions"].items():
                    if session["target_profile"]!=self.profile or session["target_account"]!=self.account:
                        continue
                    if session.get("active_run") and session.get("controller")!="CMD":
                        raise EngineBlocked("LOCK_HELD：工作階段擁有權已改變")
                    previous = state["runs"].get(session.get("pending_cycle_run"))
                    if previous and (previous.get("session_id")!=sid or previous.get("purpose")!="patrol"
                                     or previous.get("trigger_count")!=session.get("trigger_count")):
                        raise EngineBlocked("原循環與工作階段不一致，已停止，請核對既有進度")
                    session.update(status="STOPPED",pause_reason=reason,active_run=None,next_due_at=None)
                    if previous and not previous.get("completed_at"):
                        previous.update(status="PAUSED",stop_reason=reason,cmd_owner=None,ended_at=stamp)
                        previous.setdefault("cmd_checkpoint",{}).update(latest_evidence=proof,
                                                    last_screen_stop={"reason":reason,"at":stamp})
        self._record_screen(f"{reason}。已保留提示，證據 {proof}")
        raise SkillCapReached(reason)

    def _popup_archive(self, frame, kind, info):
        """v15: keep intercepted notices and unknown pages as samples (rate-limited by the saver)."""
        saver = getattr(self.io, "archive_popup", None)
        if saver is None:
            return None
        try:
            return saver(frame, kind, info)
        except Exception as exc:   # archiving must never block the recovery itself
            self._record_screen(f"彈窗截圖歸檔失敗（不影響操作）：{type(exc).__name__}: {exc}")
            return None

    def _interruptions(self, first, frame, both_camp, cp=None, *, allow_generic=True, sale_safe=False, prefetched=None):
        if prefetched is not None:
            a, b = prefetched
        else:
            a, b = (self._notice(image, outside_camp=not both_camp, allow_generic=allow_generic,
                                 sale_safe=sale_safe) for image in (first, frame))
        rank_pending = getattr(self,"pending_sweep",None)
        if rank_pending and rank_pending.get("_rank_review"):
            import sleep_rank_residual
            sleep_rank_residual.notice(rank_pending,a,b,both_camp)
        if not self._is_error_001100(a) and not self._is_error_001100(b):
            self._mark_001100_cleared()
        if not a and not b and not both_camp:
            # v15: unrecognised non-camp page: keep it as a sample (the saver skips
            # identical frames for 10 minutes), send nothing.
            self._popup_archive(frame, "unknown", {"reason": "未辨識的非營地畫面"})
        if cp is None:
            cp = self.start_recovery
        # v24m: 程式主動執行 --pokemon-reload-auto 期間，寶可夢頁面由 _pokemon_reload() 專責管理，不搶點。
        if cp.get("pokemon_reload") and any(n and n.result == "POKEMON_PAGE" for n in (a, b)):
            return None
        recovery = cp.get("screen_recovery", {})
        if not a and not b:
            reentry = cp.get("game_reentry")
            if reentry and reentry["phase"]=="LOADING":
                if not both_camp:
                    if self.cycle_id:
                        return self._bounded_wait(frame,"reentry-load","等待遊戲載入並確認營地主畫面")
                    return "正在等待遊戲回到營地"
                if self.cycle_id:
                    self._reset_skill_camera()
                    # A title re-entry can reset the camera. Always verify the
                    # farthest view (set_far first checks the stored reference
                    # and sends no gesture if landmarks already match).
                    self.zoom_pending = True
                    self.registrations.clear()
                    self.harvest_observation = self.deferred_view = None
                    with self._update() as (_,current,__,___):
                        self._mark_camp_return(current, "標題或重新連線")
                        current["game_reentry"]["phase"] = "CAMP"
                        current.pop("screen_recovery",None)
                    # v16 (user 2026-11-28): every return to camp from the title /
                    # a game restart re-does the start point before patrolling:
                    # default camera -> bottom boundary -> this lap from "up".
                    self.restart_lap_from_start("從標題／重開回到營地")
                    if getattr(self, "notice_pending", None):
                        self._popup_archive(frame, "camp_after_notice", {"result": "CAMP_REGAINED",
                                                                         "notice": self.notice_pending})
                        self.notice_pending = None
                    return "已從遊戲標題或重新連線返回營地，重新核對預設鏡頭"
            if recovery and both_camp:
                if rank_pending and rank_pending.get("_rank_review"):
                    sleep_rank_residual.returned(rank_pending,recovery,both_camp)
                if self.cycle_id:
                    with self._update() as (_, current, __, ___):
                        current.pop("screen_recovery",None)
                        current["wait_stage"] = {}
                        if recovery.get("page") not in (*RANK_UP_PAGES, "GAME_NOTICE", "GAME_NOTICE_TITLE"):
                            self._mark_camp_return(current, "異常復原")
                else:
                    self.start_recovery.pop("screen_recovery",None)
                message = "已確認回到營地主畫面，接續巡場"
                self._record_screen(message)
                return message
            return None
        if a and b and a.result == b.result and a.kind == b.kind == "STOP_CAP":
            self._stop_at_cap(frame,b)
        if cp.get("stop_after_skill") and not any(n and n.kind == "STOP_CAP" for n in (a,b)):
            return None
        wait_reason = f"正在重新確認{(b or a).reason}"
        same = (a and b and a.result == b.result and a.kind == b.kind
                and getattr(a, "error_code", None) == getattr(b, "error_code", None)
                and getattr(a, "native", False) == getattr(b, "native", False)
                and (a.kind == "RECOVER_BACK" or self._same_button(a,b)))
        if same and b.kind in ("RECOVER_TAP","RECOVER_BACK"):
            if (self.cycle_id and self.observation_baseline and self.observation_baseline[1].camp and
                    not self.step_expected_transition and not recovery and b.result not in AUTOMATIC_NOTICES):
                raise HumanIntervention("非預期開啟遊戲頁面：" + b.result)
            is_001100 = self._is_error_001100(a) and self._is_error_001100(b)
            attempts = dict(recovery.get("attempts", {}))
            attempt_key = "ERROR_001100" if is_001100 else b.result
            event_001100 = None
            if is_001100:
                # v24k: 001100 獨立事件判定必須優先於通用錯誤復原流程；
                # 60 秒內第 2 次獨立事件立即拋出 HumanIntervention，絕不搶先按 OK 或觸發通用冷卻。
                event_001100 = self._check_001100_confirmed(frame, b)
                if event_001100 in ("FIRST_EVENT", "NEW_ROUND"):
                    attempts.pop("ERROR_001100", None)
                    recovery = dict(recovery, attempts=attempts, rechecks=2)
            elif b.result in TITLE_ERROR_PAGES and attempts.get(b.result,0) >= TITLE_ERROR_ATTEMPTS:
                # v17u (user rule 2026-12-01 11:23): other title-return error dialogs
                # (non-001100 GAME_NOTICE_TITLE, NETWORK_NOTICE). After 2 OK/title
                # retries, no input for a fixed 120 s; then the retry budget is
                # cleared once (2 more retries) and the cycle repeats until the camp
                # is back, where the budget resets.
                until = recovery.get("cooldown_until")
                if until is None:
                    rounds = recovery.get("cooldowns", 0) + 1
                    until = time.time() + TITLE_ERROR_COOLDOWN
                    recovery = dict(recovery, cooldown_until=until, cooldowns=rounds)
                    self._save_recovery(recovery)
                    self._record_screen(f"{b.reason}：本輪已回標題重試 {TITLE_ERROR_ATTEMPTS} 次仍未回到營地，"
                                        f"停止按 OK，固定等待 {TITLE_ERROR_COOLDOWN:.0f} 秒（第 {rounds} 輪冷卻）")
                left = until - time.time()
                if left > 0:
                    self.io.wait(min(TITLE_ERROR_WAIT_STEP, left))
                    if self.cycle_id:
                        with self._update() as (_, current, __, ___):
                            current["wait_stage"] = {}
                    return f"錯誤視窗冷卻中，未送出操作（剩約 {max(0, left - TITLE_ERROR_WAIT_STEP):.0f} 秒）"
                recovery = dict(recovery, attempts={}, rechecks=2, cooldown_until=None)
                self._save_recovery(recovery)
                attempts = {}
                self._record_screen(f"{TITLE_ERROR_COOLDOWN:.0f} 秒已到，回標題重試額度清零，重新給予 "
                                    f"{TITLE_ERROR_ATTEMPTS} 次自動按 OK 回標題")
            last_page = recovery.get("page") == b.result and event_001100 not in ("FIRST_EVENT", "NEW_ROUND")
            if last_page and (recovery.get("rechecks",0) < 2 or attempts.get(attempt_key,0) >= 2):
                wait_reason = f"已送出{b.reason}的退出操作，等待頁面切換"
                if recovery.get("rechecks",0) < 2:
                    self._save_recovery(dict(recovery,rechecks=recovery.get("rechecks",0)+1))
            elif attempts.get(attempt_key,0) < 2 and sum(attempts.values()) < 6:
                if b.result in RANK_UP_PAGES:
                    # The per-visit budget above is cleared on every return to
                    # camp; a looping rank-up (2026-11-26 video bug) would be
                    # acknowledged forever. Bound it across visits too.
                    now = time.monotonic()
                    while self.rank_up_exits and now - self.rank_up_exits[0] > RANK_UP_WINDOW_SECONDS:
                        self.rank_up_exits.popleft()
                    if len(self.rank_up_exits) >= RANK_UP_EXIT_LIMIT:
                        proof = self.io.evidence(frame, "rank-up-repeating")
                        raise EngineBlocked(f"RANK_UP_UNRESOLVED：卡比獸評價提升畫面 {RANK_UP_WINDOW_SECONDS/60:.0f} 分鐘內"
                                            f"已確認 {len(self.rank_up_exits)} 次仍反覆出現，停止點擊並交由自動復原（{proof}）")
                intent = {"page":b.result,"action":b.kind,"at":guard.now(),"rechecks":0,
                          "attempts":{**attempts,attempt_key:attempts.get(attempt_key,0)+1}}
                rank_path = None
                if b.result in RANK_UP_PAGES and hasattr(self.io, "evidence"):
                    rank_path = self.io.evidence(frame, "rank-exit")
                    proof = rank_path
                    self._record_screen(f"升級雙幀核對 {b.result} 目標 {b.point}，證據 {proof}")
                if b.result in GENERIC_NOTICES:
                    # v15: archive the notice BEFORE tapping its OK / 關閉.
                    self._popup_archive(frame, "notice", {"reason": b.reason, "result": b.result,
                                                          "error_code": getattr(b, "error_code", None),
                                                          "tap": list(b.point), "tap_native": bool(b.native)})
                    self.notice_pending = b.result
                if b.result in REENTRY_PAGES:
                    self.game_restarted(b.reason)
                elif b.result == "POKEMON_PAGE":
                    self._record_screen("非主動校正：從原已開啟的寶可夢頁面返回，待回營核對")
                    self.zoom_pending = self.auto_zoom
                self._save_recovery(intent)
                via = ("標題畫面的開始提示" if b.result=="GAME_TITLE" else
                       "遊戲的重新連入按鈕" if b.result in REENTRY_PAGES else
                       "Android 返回鍵" if b.kind == "RECOVER_BACK" else "畫面上的安全退出按鈕")
                self._record_screen(f"{b.reason}，準備使用{via}")
                try:
                    self._exit_page(frame,b,lambda img: self._notice(img,outside_camp=b.result in REENTRY_PAGES
                                                                    or b.result in GENERIC_NOTICES
                                                                    or b.result in ("POKEMON_PAGE", "MAIN_MENU", "SOCIAL_PAGE"),
                                                                    allow_generic=allow_generic,
                                                                    sale_safe=sale_safe))
                except FrameChanged:
                    # The input primitive guarantees that this exception is
                    # pre-submission. Only this case may release the intent.
                    self._save_recovery(recovery)
                    self.recent_view = self._capture_reuse_ref = self.notice_pending = None
                    raise
                banner.remember_exit(self,b)
                if (getattr(self,"pending_sweep",None) and b.result not in REENTRY_PAGES
                        and (b.result in GENERIC_NOTICES or b.result in ("COOK","RECIPE_MENU","MAIN_MENU"))):
                    self.pending_sweep["needs_new_owner"]=True
                    self.zoom_pending=self.auto_zoom
                    self.observation_baseline=self.recent_view=None
                    self._record_screen("已送安全退出，等新營地與鏡頭核對後重辨剩餘收穫")
                if b.result in RANK_UP_PAGES:
                    if rank_pending and rank_pending.get("_rank_review"):
                        sleep_rank_residual.exited(rank_pending,a,b,self.io,rank_path)
                    self.rank_up_exits.append(time.monotonic())
                if is_001100:
                    self.error_001100_state["reenter_attempted"] = True
                if b.result in REENTRY_PAGES:
                    return f"已點擊{via}，等待遊戲載入並確認營地"
                return f"已使用{via}離開{b.reason}，等待確認返回營地"
        if self.cycle_id:
            return self._bounded_wait(frame,"notice",wait_reason)
        return wait_reason

    def _exit_page(self, frame, expected, reader):
        def fresh(image):
            checked = reader(image)
            if (checked and expected.kind == checked.kind == "RECOVER_BACK" and checked.result == expected.result
                    or (self._same_button(expected,checked)
                        and getattr(expected,"native",False) == getattr(checked,"native",False)
                        and getattr(expected,"error_code",None) == getattr(checked,"error_code",None))):
                return checked
            raise FrameChanged("退出前頁面或按鈕已變更，未送出操作")
        if hasattr(self.io,"exit_page"):
            self.io.exit_page(frame,fresh,android_back=expected.kind=="RECOVER_BACK")
        else:
            latest = self.io.capture()
            checked = fresh(latest)
            if checked.kind == "RECOVER_BACK":
                raise EngineBlocked("此輸入方式無法驗證 Android 返回鍵")
            self.io.tap(latest,*checked.point)
        self.own_transition_pending = True

    def _popup(self, frame1, frame2):
        # v17z: a full-bag prompt can follow a sweep or an off-screen drop tap
        # after the trigger was cleared; read it as our own patrol input.
        if not self.own_trigger:
            self.own_trigger = "PATROL"
        a = self.events.popup(frame1, self.own_trigger)
        b = self.events.popup(frame2, self.own_trigger)
        _, cp, account = self._state()
        if (not getattr(getattr(self.io, "adapter", None), "landscape", False)
                and self.own_trigger == "BODY" and cp.get("retry_event")
                and cp["retry_event"] == account.get("active_bag_event_id")):
            self._verify_skill(a, b, cp["retry_event"], frame2)
        if any(event and event.kind == "WAIT" for event in (a, b)):
            if self.own_trigger=="BODY":
                self.skill_return = True
                # v23b: the animation of a skill started by the last help tap
                # appeared only after its sweep had finished: redo it in full
                # once the camp is stable (bounded, never with old coordinates).
                recent = getattr(self, "last_help_sweep", None)
                skill = any(e and e.kind == "WAIT" and ("技能" in (e.reason or "")
                            or e.result == "INGREDIENT_SKILL_CONFIRMED") for e in (a, b))
                if skill:
                    self._confirm_interrupted_skill()
                if (skill and self.pending_sweep is None and recent and
                        time.monotonic() - recent.get("at", 0.0) <= SKILL_RESWEEP_SECONDS):
                    self._owe_skill_resweep(recent, "連點後才出現主技能動畫")
                for shown,picture in ((a,frame1),(b,frame2)):
                    self._remember_declared_skill(shown,picture)
            return self._bounded_wait(frame2, "popup", (b or a).reason)
        same_bag = a and b and a.kind == b.kind and b.kind in {"BAG_A", "BAG_B"}
        kind = self._bag(b, frame2) if same_bag else None
        if same_bag and not self._same_button(a, b):
            # v17z: re-observe (bounded) instead of a full pause.
            return self._bounded_wait(frame2, "popup", f"{b.reason}；已保存事件，等待確認安全關閉點")
        if not self._same_button(a, b):
            if self._skill_window() and not a and not b:
                self.skill_return = True
                return self._bounded_wait(frame2,"skill-transition","正在等待幫手技能動畫結束")
            return self._bounded_wait(frame2,"unknown-screen","UNKNOWN_SCREEN：正在重新辨識營地及可安全退出的畫面")
        if kind or b.kind == "TAP":
            with self._update() as (_, cp, __, ___):
                cp["intent"] = {"kind": b.kind, "point": list(b.point), "at": guard.now()}
            # The notification call can take time. A fresh frame must still
            # contain the same button before any dismiss input is sent.
            self._exit_page(frame2,b,lambda image: self.events.popup(image,self.own_trigger))
            if kind in ("A","B"):
                with self._update() as (_, cp, account, __):
                    key = "active_bag_event_id" if kind=="B" else "cmd_ingredient_blocked"
                    item = account["bag_events"][account[key]]
                    if item.get("sale_phase") == "DISMISS":
                        item["sale_phase"] = "OPEN"
            if kind == "B":
                # v23 (user P0): the blocked skill did not fire. After the sale the
                # patrol resumes from the farthest view; the original helper is not
                # sought again and no sweep is owed for this tap.
                self.pending_sweep = None
                self.last_help_sweep = None
                self.skill_return = False
                self.skill_started = None
            self.own_trigger = ""
            self.io.wait(0.8)
            return f"{b.reason}；已送出一次關閉操作"
        self._halt(frame2, b.reason)

    def _bounded_wait(self, frame, key, reason):
        with self._update() as (_, cp, __, ___):
            wait = cp.get("wait_stage", {})
            count = wait.get("count", 0) + 1 if wait.get("key") == key else 1
            now = time.monotonic()
            started = wait.get("started",now) if count>1 else now
            if started > now:
                started = now
            cp["wait_stage"] = {"key": key, "count": count, "started":started}
            if key in ("unknown-screen","reentry-load") and count == 1:
                proof = self.io.evidence(frame,key)
                cp["latest_evidence"] = proof
                self._record_screen(f"{reason}。已保留 {proof}")
        expired = (now-started >= 60 or count>=90) if key=="reentry-load" else count>=6
        if expired and not (key in ("popup","skill-transition","skill-camera","transition") and self._skill_window()):
            self._halt(frame, "LOAD_STAGE_TIMEOUT：" + reason)
        self.io.wait(0.8)
        return reason

    def _skill_window(self):
        limit = 60.0 if self.skill_return else 12.0
        return self.skill_started is not None and time.monotonic()-self.skill_started < limit

    def _reset_skill_camera(self):
        with self._update() as (_, cp, __, ___):
            cp.update(position=[0,0],edges={},home_position=None,last_start=None,still=0,unknown=0)
            records = cp["tracks"] + cp["pending_drops"] + list(cp.get("feet_owners",{}).values())
            for item in records + cp.get("bubble_reframe",{}).get("sites",[]):
                item["unlocated"] = True
            cp["wait_stage"] = {}
        self.recent_view = None
        self.walking_target = None
        self.skill_return = False
        self.skill_started = None
        self.zoom_pending = self.auto_zoom

    @staticmethod
    def _sweep_drops(view, body):
        """Recognised drops only widen a sweep, never enable it."""
        return [tuple(t.point) for t in (*view.targets, *getattr(view, "observed_drops", ()))
                if t.kind in DROP and near(t.point, body, SWEEP_DROP_RADIUS)]

    @staticmethod
    def _safe_sweep_points(view, points):
        """Check the full landscape mask and native HUD, including side strips."""
        from sleep_vision import reduced
        if not view.camp:
            return []
        mask = getattr(view, "sweep_block", None)
        if mask is None and getattr(view, "image", None) is not None:
            return []
        safe = []
        for point in points:
            x, y = point
            if not (0 <= x < geo.VIRTUAL[0] and 0 <= y < geo.VIRTUAL[1]):
                continue
            native = geo.to_native(point)
            if not geo.in_safe_zone_native(native) or geo.in_hud_native(native, margin=12):
                continue
            if mask is not None:
                wx, wy = reduced(point)
                if not (3 <= wy < mask.shape[0]-3 and 3 <= wx < mask.shape[1]-3):
                    continue
                if mask[wy-3:wy+4, wx-3:wx+4].any():
                    continue
            safe.append(point)
        return safe

    def _screen_sweep_points(self, view, points, audit=None):
        safe = self._safe_sweep_points(view, points)
        adapter = getattr(getattr(self, "io", None), "adapter", None)
        size = getattr(adapter, "actual", None)
        if not isinstance(size, tuple):
            # Logical-only callers have no device mapping. The Phone gate
            # separately rejects an unverified physical adapter.
            return [] if getattr(getattr(self, "io", None), "helper_observations", False) is True else safe
        return sweep_pixels.retain(safe, size, getattr(view, "sweep_block", None), audit)

    def before_sweep(self, frame, points):
        """The ADB host calls this on a fresh screenshot before each row."""
        started = time.perf_counter()
        try:
            reuse = frame is getattr(self, "_sweep_ready_frame", None)
            if reuse:
                current = self._sweep_view
            else:
                # v31: the strict-stationary path (v24h O4) re-detects every
                # helper, balloon, drop and corridor on this frame and falls
                # back to a full inspect() on any shift, zoom, light or popup.
                fast = getattr(self.vision, "inspect_stationary_reuse", None)
                reference = self._sweep_view
                current = (fast(frame, reference) if callable(fast) and getattr(reference, "camp", False)
                           else self.vision.inspect(frame))
            if not current.camp or (not reuse and not self._collect_stationary(self._sweep_view, current)):
                raise FrameChanged("連點前營地或鏡頭已改變")
            active = getattr(self,"_dynamic_rows",None)
            if active:
                refusal = self.observations.verify_rows(current,active,points)
                if refusal:
                    raise FrameChanged("動態連點 " + refusal)
            pending=getattr(self,"pending_sweep",None) or {}
            model=pending.get("skill_model")
            if model and getattr(model,"cue",())[1:2]==("verified_dress",):
                from sleep_skill_dress import current as check_dress
                if not check_dress(current,pending,model):
                    raise FrameChanged("沙奈朵新圖未核實同一軀幹與裙襬")
            safe = self._screen_sweep_points(current, points)
            # A refresh inside one row keeps that row's earlier probe and its
            # pre-row badge frame; it only adds ingredients near the rest.
            prior = self._sweep_probe if getattr(self.io, "sweep_refreshing", False) is True else None
            self._sweep_probe = None
            if len(safe) >= 2 and hasattr(self,"_sweep_observed"):
                for t in (*current.targets, *getattr(current,"observed_drops",())):
                    if (t.kind in DROP and any(near(t.point,p,40) for p in safe)
                            and not any(t.label == old.label and near(t.point,old.point,35)
                                        for old in self._sweep_observed)):
                        self._sweep_observed.append(t)
            if safe and getattr(getattr(self.io, "adapter", None), "landscape", False):
                ingredients = [t for t in (*current.targets, *getattr(current, "observed_drops", ()))
                               if t.kind == "ingredient" and any(near(t.point, p, 40) for p in safe)]
                if ingredients:
                    self._sweep_probe = (current, ingredients, frame)
            if prior:
                added = [t for t in (self._sweep_probe[1] if self._sweep_probe else ())
                         if not any(t.label == old.label and near(t.point, old.point, 35) for old in prior[1])]
                self._sweep_probe = (prior[0], [*prior[1], *added], prior[2])
            return safe
        finally:
            self.vision_seconds = getattr(self, "vision_seconds", 0.0) + (time.perf_counter() - started)

    def _sweep_origin(self):
        # _after_sweep_row can run before _harvest publishes last_target.
        # Its triggering help tap is the pending obligation, including redos.
        pending = self.pending_sweep or {}
        if not all(pending.get(k) for k in ("track", "tap_ack", "label", "point", "source")):
            return {}
        return {"kind": "help", "label": pending["label"], "track": pending["track"],
                "point": list(pending["point"]), "bubble": copy.deepcopy(pending.get("bubble")),
                "before": pending["source"], "tap_ack": pending["tap_ack"]}

    def _after_sweep_row(self, sent_points):
        """Keep the transient badge and verify that a tapped ingredient actually remained."""
        probe = self._sweep_probe
        self._sweep_probe = None
        if not probe:
            return False
        from sleep_full_hud import badge_state
        from sleep_events import EventStep
        before, ingredients, pre_frame = probe
        hit = [t for t in ingredients if any(near(t.point,p,40) for p in sent_points)]
        if not hit:
            return False
        self.io.wait(max(0, .72 - (time.monotonic() - self.io.last_input_at)))
        sample = self.io.capture()
        native_sample = self.io.native_for(sample)
        state = badge_state(native_sample)
        self._note_badge(state, sample)
        if state == "gray" and badge_state(self.io.native_for(pre_frame)) == "space":
            # Stock just grew to capacity. A remaining overlapping ingredient
            # requires a fresh collection attempt of its own.
            return False
        if state in ("red", "gray"):
            first_frame, first, settled_frame, final = self._settled_drop_frames()
            if not first.camp or not final.camp:
                # Let the normal popup/transition handler inspect fresh frames.
                return True
            if not all(self._collect_stationary(before, v) for v in (first, final)):
                return True
            remaining = next((t for t in hit
                              if same_blocked_ingredient(t, before, first, final, ingredients)), None)
            if remaining is None:
                return False
            check = state != "red"
            reason = ("水平連點命中的食材在兩張穩定營地畫面仍留在原位，並辨識到食材包包"
                      + ("紅色滿額指示" if not check else "滿額指示"))
            self._bag(EventStep("BAG_A", reason=reason), sample, failed_drop=True, full_check=check,
                      blockage_basis="settled_ingredient_and_badge",
                      settled_evidence=self.io.evidence(settled_frame, "blocked-sweep-ingredient"),
                      settled_first_frame=first_frame, transient_badge=True, blocked_target=remaining,
                      sweep_origin=self._sweep_origin())
            self._sweep_blocked = True
            return True
        if state == "space":
            return False
        # 若已非營地畫面，僅檢查是否出現 A 類滿包提示彈窗。
        started = time.perf_counter()
        current = self.vision.inspect(sample)
        self.vision_seconds = getattr(self, "vision_seconds", 0.0) + (time.perf_counter() - started)
        if current.camp:
            return False
        other, other_view = self._next_frame(.35)
        if not other_view.camp:
            a, b = (self.events.popup(f, "DROP") for f in (sample, other))
            if a and b and a.kind == b.kind == "BAG_A":
                self._bag(b, other, failed_drop=True, sweep_origin=self._sweep_origin())
                self._sweep_blocked = True
        return True

    @staticmethod
    def _model_grid(view, label, body, pending, extra):
        """Fresh model box or its camera-compensated pre-tap projection."""
        from sleep_vision import (_sweep_grid, SWEEP_SPACING, SWEEP_HALF_MAX,
                                  SWEEP_MAX_POINTS_LARGE)
        boxes = [t.owner_box for t in view.targets if t.kind == "help" and t.label == label
                 and getattr(t, "owner_box", None) and near(t.point, body, 90)]
        original = pending.get("owner_box")
        if len(boxes) == 1:
            box = boxes[0]
        elif pending.get("scaled_box"):
            box = pending["scaled_box"]
        elif original:
            dx, dy = (a-b for a,b in zip(body, pending["point"]))
            l,t,r,b = original
            box = (l+dx,t+dy,r+dx,b+dy)
        else:
            # Legacy fixtures and callers without measured bounds retain the
            # species-specific body profile. Live help targets carry a box.
            grid, cap = _sweep_grid(view, label, body, extra)
            return grid, cap, None
        left, top, right, bottom = box
        cx = (left+right)//2
        # All rows, including extensions, must be below the model. Use the
        # actual per-axis virtual scale, not the old portrait body offsets.
        below = [(x,y) for x,y in extra if bottom < y <= bottom + round(165 * geo.VIRTUAL_SCALE[1])
                 and abs(x-cx) <= SWEEP_HALF_MAX]
        # Round the bottom to the actual display first. Adding rounded virtual
        # offsets instead can miss a requested row by one native pixel.
        ny = geo.to_native((cx, bottom))[1]
        rows = [geo.to_virtual((0, ny + d))[1] for d in (40, 110)]
        model=pending.get("skill_model")
        if (getattr(model,"species",None)=="mew" and len(model.cue)==3
                and model.cue[1]=="floating_body"):
            from sleep_skill_identity import _body as floating_contact
            if (floating_contact(model)!=(tuple(body),tuple(box))
                    or len(model.cue[2])!=2 or not bottom<model.cue[2][0]<model.cue[2][1]):
                return [],0,None
            rows=list(model.cue[2])
        # Two rows only. Extra drops widen the rows, then residual taps take over.
        half = min(SWEEP_HALF_MAX, max(110,round((right-left)*.43),
                   max((abs(x-cx)+25 for x,_ in below),default=0)))
        steps = max(1, math.ceil(2*half/SWEEP_SPACING))
        xs = [round(cx-half+2*half*i/steps) for i in range(steps+1)]
        cap = SWEEP_MAX_POINTS_LARGE  # never truncate the second model row at 10
        return [(x,y) for y in rows for x in xs], cap, box

    def _measure_sweep(self, track_id, before, after, view):
        # Only measure visible, individually located sites. HUD changes are
        # independent evidence at the batch level, not counts of items.
        observed = getattr(self,"_sweep_observed",[])
        with self._update() as (_, cp, __, ___):
            if not cp.get("sweeps"):
                return
            row = cp["sweeps"][-1]
            if row["track"] != track_id or not row["sent"] or not view.camp:
                return
            sent = row["sent_native"]
            hits = [t for t in observed if any(near(geo.to_native(t.point),p,33) for p in sent)]
            remains = [t for t in hits if any(u.kind==t.kind and u.label==t.label
                       and near(t.point,u.point,65) for u in (*view.targets,*getattr(view,"observed_drops",())))]
            clear = [t for t in hits if t not in remains and self._vacated(view,t.point,t.label)]
            hud = getattr(self.vision,"harvest_hud_evidence",None)
            row.update(visible_hits=len(hits),vacated=len(clear),remaining=len(remains),
                       energy_changed=bool(hud and hud(before,after)["energy_changed"]))

    @staticmethod
    def _sweep_record(pending):
        # A durable obligation, never permission to replay a previous frame.
        return {k: pending[k] for k in ("track", "label", "source", "tap_ack",
                "redo_count", "partial_sent", "redo_reason", "needs_new_owner",
                "ordinary_interruption", "canvas_veto", "skill_observed") if k in pending}

    @staticmethod
    def _defer_sweep(cp, reason):
        owed = cp.pop("pending_sweep", None)
        if not owed:
            return
        # Reuse the bounded residual queue. No point, model or gesture is
        # carried across control loss, a re-entry or the resweep limit.
        task = dict(Engine._sweep_record(owed), at=guard.now(), reason=reason,
                    area=[], task_ids=[], kind="sweep_residual")
        # partial_sent describes the source of a retry. Once the retry
        # itself ends, carry its actual delivery, even at the retry cap.
        # Only an exact identity+ack+attempt match can update this record.
        if owed.get("track") and owed.get("tap_ack"):
            latest=next((a for a in reversed(cp.get("sweeps",()))
                         if a.get("track")==owed["track"] and a.get("tap_ack")==owed["tap_ack"]),None)
            if (latest and latest.get("result")=="INTERRUPTED" and
                    type(latest.get("sent")) is int and type(latest.get("planned")) is int
                    and 0 <= latest["sent"] <= latest["planned"]
                    and latest.get("redo_count")==owed.get("redo_count",0)):
                task["last_attempt"] = {k:latest[k] for k in
                        ("at","redo_count","result","sent","planned","sent_per_row","reason") if k in latest}
                if "partial_sent" in task:
                    task["prior_partial_sent"] = task["partial_sent"]
                task.update(partial_sent=latest["sent"], redo_reason=latest.get("reason",""))
        cp["deferred_collection"] = [*cp.get("deferred_collection", [])[-11:], task]

    @staticmethod
    def _sweep_subject(base, current, label, body, box, pending):
        """Texture alone can identify an empty flower bed twice. Require an actor.
        This is an additional veto, not a new route to a target or a new plan.
        """
        from sleep_field import find_row_owner
        from sleep_vision import reduced
        seen = []
        for v in (base,current):
            group = [(name,tuple(p)) for name,p in v.helpers if near(p,body,90)]
            targets = [t for t in v.targets if t.kind in BODY and near(t.point,body,90)]
            if (len(group)>1 or len(targets)>1 or any(t.label!=label or
                    (t.owner_box and tuple(t.owner_box)!=tuple(box)) for t in targets)):
                return None
            if label!="helper":
                if len(group)!=1 or group[0][0]!=label:
                    return None
                seen.append(group[0])
            elif group:
                seen.append(group[0])
        if label!="helper":
            return dict(method="two_named_owners",matches=[(name,list(map(int,p))) for name,p in seen])
        # A generic body without a surviving species cue must match the
        # acknowledged pre-tap owner, not two later crops of the same scenery.
        before=pending.get("view")
        original=pending.get("owner_box")
        point=pending.get("point")
        if (not before or before is base or before is current or not original or not point
                or not getattr(before,"camp",False) or getattr(before,"image",None) is None
                or tuple(original)!=tuple(box) or tuple(point)!=tuple(body)
                or len({name for name,_ in seen})>1):
            return None
        src=[t for t in before.targets if t.kind=="help" and t.label==label and
             tuple(t.point)==tuple(point) and t.owner_box and tuple(t.owner_box)==tuple(original)]
        if len(src)!=1:
            return None
        proofs=[]
        for v in (base,current):
            if (v.image is before.image or before.scene_key!=v.scene_key):
                return None
            proof=find_row_owner(before,v,original,point)
            if not proof or tuple(proof["point"])!=tuple(reduced(body)):
                return None
            proofs.append(proof)
        return dict(method="acknowledged_before_tap",matches=proofs)

    def _recheck_sweep(self, frame, requested, sent, anchor, *, replace_first=None):
        """F.60. Completely re-inspect a new row after the full-canvas veto.

        No new tap quota. The freshly generated two-row plan must agree
        with already sent points and independently contain this whole suffix.
        """
        from sleep_field import steady_sweep_ground, find_row_owner
        from sleep_vision import reduced
        started = time.perf_counter()
        try:
            pending = self.pending_sweep
            base = self._sweep_view
            if (not pending or not pending.get("track") or not pending.get("tap_ack")
                    or pending.get("full_bag_failure") or self._sweep_blocked
                    or time.monotonic() - pending["at"] > PENDING_SWEEP_SECONDS
                    or not getattr(self.io.adapter,"landscape",False) or self.io.manual_wait
                    or not requested or not getattr(base,"camp",False)):
                raise FrameChanged("連點重辨條件不足")
            label, body, box = anchor
            if label != pending["label"] or not box:
                raise FrameChanged("連點目標或模型不明")
            # A new full inspection, never a stationary preflight shortcut.
            current = self.vision.inspect(frame)
            row_scan=None
            if (pending.get("pixel_unsent") and pending.get("skill_only")
                    and not sent and replace_first is not None):
                # Scoped to this preflight only. B and C are still independently
                # inspected. No result carries into a refresh or another row.
                from sleep_skill_identity import RowScan
                row_scan=RowScan(self.vision,base,current)
                fit=row_scan.ground(self.vision,base,current)
            else:
                fit = steady_sweep_ground(base,current)
            if not fit or not self._collect_stationary(base,current):
                raise FrameChanged("連點重辨未核實營地、介面或固定地標")
            owner = find_row_owner(base,current,box,body)
            change=None
            if (not owner and current.sweep_block is not None and not sent
                    and replace_first is not None and pending.get("pixel_unsent")):
                from sleep_skill_identity import pixel_pair
                change=pixel_pair(self,pending,base,current,frame,body,box,sent,row=row_scan)
            # The one-pixel *lower bound* can differ even with zero motion.
            # Discard A+B only after full B+C silhouette and landmark proof.
            if (owner and not change and not sent and row_scan is not None
                    and pending.get("declared_skill")=="赫拉克羅斯" and current.sweep_block is not None):
                from sleep_skill_heracross import outline_pair
                change=outline_pair(self,pending,base,current,body,box,frame,sent,row_scan,owner)
            fixed = None
            if (not owner and not change and not sent and row_scan is not None
                    and pending.get("declared_skill") == "赫拉克羅斯"):
                from sleep_skill_heracross import fixed_feet
                fixed = fixed_feet(self,pending,base,current,body,box,frame,sent,row_scan)
                if fixed:
                    owner = fixed
            if (not owner and not change and not sent and row_scan is not None
                    and pending.get("declared_skill") == "壺壺"):
                from sleep_skill_shell import fixed_shell
                owner = fixed_shell(self,pending,base,current,body,box,frame,sent,row_scan)
            local=False
            if (not owner and not change and sent and not pending.get("unverified_delivery")
                    and not pending.get("skill_identity_conflict")):
                from sleep_field import local_row_owner
                owner=local_row_owner(base,current,box,body)
                local=bool(owner)
            if (not owner and not change) or current.sweep_block is None:
                raise FrameChanged("連點重辨無法唯一確認同一幫手的位置")
            proposed=pending
            if change:
                # The independent B+C model replaces A+B, including both rows.
                result,texture=change
                body,box=result["point"],result["box"]
                proposed=dict(pending,skill_model=result["pose"],owner_checks=result["proof"],scaled_box=box)
                fresh_plan=[tuple(v) for v in result["proof"][-1]["plan"]]
                old_request=tuple(requested)
                requested=[p for p in fresh_plan if p[1]==fresh_plan[0][1]]
                owner=dict(method=texture.get("method","DEC-48"),texture=texture,point=list(reduced(body)),
                           work_box=[*reduced(box[:2]),*reduced(box[2:])])
            if pending.get("skill_only"):
                from sleep_skill_identity import verify_live
                subject=fixed or verify_live(self.vision,current,proposed,body,box,row=row_scan)
                if not subject and local and sent and pending.get("declared_skill"):
                    from sleep_skill_identity import local_actor
                    subject=local_actor(self.vision,current,proposed,body,box)
            else:
                subject=self._sweep_subject(base,current,label,body,box,pending)
                if not subject and sent and label=="helper" and pending.get("declared_skill"):
                    # The just-started row was bound to this model. Verify the
                    # same core in the current camp, not the pre-zoom coordinates.
                    from sleep_field import local_row_owner
                    if (not any(t.kind in BODY and near(t.point,body,110) for t in current.targets)
                        and not any(near(pt,body,110) for _,pt in current.unresolved_bubble_points)
                        and len([p for _,p in current.helpers if near(p,body,110)])<=1):
                        subject=local_row_owner(base,current,box,body)
            if not subject and sent and label=="helper" and getattr(self,"_dynamic_rows",None):
                from sleep_sweep_review import local_body
                subject=local_body(pending,self._dynamic_rows,base,current,self.observations.viewport())
            if not subject:
                raise FrameChanged("連點重辨缺少同一幫手在場證據或出現競爭目標")
            # Preserve the exact virtual subpixel alignment only if all four
            # edges of the freshly detected body coincide at inspection resolution.
            work = [*reduced(box[:2]),*reduced(box[2:])]
            if local and any(reduced(p)[1]<=work[3]+max(0,owner["delta"][1]) for p in requested):
                raise FrameChanged("局部移動後連點會進入模型")
            if work != owner["work_box"]:
                raise FrameChanged("連點重辨模型已移動")
            dynamic = getattr(self,"_dynamic_rows",None)
            if dynamic:
                # Only the scoped v34 recheck above can establish that the
                # remaining row belongs to this actor on static terrain.
                failure = self.observations.verify_rows(current,dynamic,requested)
                if failure or change or dynamic["track"] != pending["track"]:
                    raise FrameChanged(failure or "動態連點綁定變更")
                # Immediate rows inherit the tap scale. After a transition
                # the anchor is the newly measured camp. Never switch back
                # to the pre-tap zoom when rechecking a subsequent row.
                if dynamic.get("immediate") is False:
                    from sleep_observations import refresh_zoom
                    refreshed = refresh_zoom(dynamic,fit,base,current)
                    if refreshed is None:
                        raise FrameChanged("轉場後連點缺少當前倍率核對")
                    grid, new_actor = self.observations.start_rows(current,body,box,proposed,
                        self._sweep_drops(current,body),getattr(self,"camera",None),False,
                        rechecked_zoom=refreshed)
                else:
                    grid, new_actor = self.observations.start_rows(current,body,box,proposed,
                        self._sweep_drops(current,body),getattr(self,"camera",None),True)
                if not new_actor or not grid.points:
                    raise FrameChanged("動態雙列缺當前身體或配準證據")
                fresh, live_box = self._row_plan(current,label,body,dict(proposed,scaled_box=tuple(box)),
                                                prediction=grid)
            else:
                fresh, live_box = self._row_plan(current,label,body,dict(proposed,scaled_box=tuple(box)))
            suffix=None
            if (dynamic and sent and not change and tuple(fresh)!=dynamic.get("plan")
                    and tuple(live_box or ())==tuple(box)):
                from sleep_sweep_review import same_suffix
                suffix=same_suffix(pending,dynamic,new_actor,grid,fresh,sent,requested,
                                   lambda pts:self._screen_sweep_points(current,pts))
                if suffix:
                    fresh=list(dynamic["plan"])
                elif dynamic.get("plan"):
                    raise FrameChanged("動態連點新舊雙列不符，拒絕改送")
            by_point = {p:p for p in fresh}
            if pending.get("skill_only"):
                proofs=proposed.get("owner_checks") or []
                if len(proofs)!=2 or any(t.get("plan")!=[list(p) for p in fresh] for t in proofs):
                    raise FrameChanged("主技能列前兩列與雙幀核實計畫不一致")
            if (not live_box or tuple(live_box)!=tuple(box) or len(by_point)!=len(fresh)
                    or len(set(sent))!=len(sent) or len(set(requested))!=len(requested)
                    or any(p not in by_point or p in sent for p in requested)
                    or any(p not in by_point for p in sent)
                    or any(tuple(geo.to_native(p)) in pending.get("completed_native",()) for p in requested)
                    or len({y for x,y in fresh}) != 2 or not all(
                        sum(y==row for x,y in fresh)>=2 for row in {y for x,y in fresh})
                    or time.monotonic()-pending["at"] > PENDING_SWEEP_SECONDS):
                raise FrameChanged("連點重辨雙列、時限或剩餘點不一致")
            # Delegate the usual per-row veto, evidence and ingredient checks
            # to the same method as the original immediate post-tap path.
            old_ready, old_view = self._sweep_ready_frame, self._sweep_view
            self.vision_seconds += time.perf_counter()-started
            started = None
            self._sweep_ready_frame, self._sweep_view = frame, current
            try:
                points = self.before_sweep(frame,[by_point[p] for p in requested])
            finally:
                self._sweep_ready_frame, self._sweep_view = old_ready, old_view
            if points != requested:
                raise FrameChanged("連點重辨安全點已改變")
            note=dict(terrain=fit,owner=owner,subject=subject,plan=[list(p) for p in fresh],track=pending["track"])
            if suffix:
                note["original_suffix"]=suffix
            if change:
                from sleep_skill_identity import FirstSkillRows
                def accept():
                    replace_first(result,frame,current)
                note["first_skill_shift"]=texture
                return FirstSkillRows(frame,pending["skill_serial"],pending["tap_started"]+PENDING_SWEEP_SECONDS,
                                      old_request,tuple(fresh),accept),note
            return points,note
        finally:
            if started is not None:
                self.vision_seconds += time.perf_counter()-started

    def _row_plan(self, view, label, body, pending, *, prediction=None, audit=None):
        grid, cap, box = self._model_grid(view, label, body, pending, self._sweep_drops(view, body))
        dynamic = bool(box and prediction and prediction.points)
        if dynamic:
            grid = prediction.points
        # Reserve each model row independently. A lone safe pixel is not a
        # horizontal sweep. Keep the other row intact and try a distinct safe
        # row below the same model for each obstructed primary row.
        points = []
        xs = sorted({x for x, _ in grid})
        rows = list(dict.fromkeys(y for _, y in grid))
        # A confirmed shell may be right above another helper's horn.
        # Only remove a row here. All alternatives below remain subject to
        # both original masks and every live owner/row check.
        ceiling = None
        pose = pending.get("skill_model")
        if getattr(pose, "species", None) == "shuckle" and pose.cue[1] == "visible_shell":
            from sleep_skill_shell import row_limit
            from sleep_vision import reduced
            ceiling = row_limit(view, pose, xs)
        bottom_limit = box[3] if box else None
        if box:
            if dynamic:
                bottom_native = prediction.details["bottom_y"]
                bottom_limit = geo.to_virtual((0,bottom_native))[1]
            else:
                bottom_native = geo.to_native((body[0], box[3]))[1]
            alternatives = [[geo.to_virtual((0, bottom_native+d))[1] for d in offsets]
                            for offsets in ((20, 8, 65, 90), (90, 65, 20, 8))]
        else:
            alternatives = [[body[1]+d for d in (150,100,60)] for _ in rows]
        used = set()
        for n, row in enumerate(rows):
            candidates = [row] + (alternatives[n] if n < len(alternatives) else [])
            for y in candidates:
                if y in used or (y != row and y in rows[:2]) or (box and y <= bottom_limit):
                    continue
                if ceiling is not None and reduced((0,y))[1] >= ceiling:
                    continue
                safe = self._screen_sweep_points(view, [(x,y) for x in xs], audit)[:cap-len(points)]
                if len(safe) >= 2:
                    points.extend(safe)
                    used.add(y)
                    break
        if dynamic:
            from sleep_drop_model import delivery_order
            points=delivery_order(points,prediction,audit)
        return points, box

    def _sweep(self, frame, view, label, tapped, *, immediate=False):
        from sleep_vision import SWEEP_TAP_INTERVAL
        body = tuple(tapped)
        moved = [p for l, p in getattr(view, "helpers", ()) if l == label and near(p, tapped, 250)]
        if label != "helper" and len(moved) == 1:
            body = tuple(moved[0])
        pending = self.pending_sweep or {}
        clock_start = time.perf_counter()
        observed = getattr(self,"observations",None)
        active = None
        display_name = label
        decision = None
        pin = getattr(self.io,"pin_diagnostic",None)
        diagnostic = pin(frame) if observed and callable(pin) else None
        if observed and not (pending.get("track") and pending.get("tap_ack") and pending.get("source")
                             and pending.get("label")==label and pending.get("point")):
            raise FrameChanged("缺少已送出幫忙的同一筆目標與回執")
        def unsent(reason, plan=()):
            if not (observed and decision):
                return
            report = dict(decision, outcome="NOT_SENT", refusal=str(reason),
                          device_dispatch=None, planning_ms=decision.get("planning_ms",
                          round(1000*(time.perf_counter()-clock_start),2)))
            duration = time.perf_counter()-clock_start
            def log_only():
                observed.rows_evidence(pending, report, frame, view, list(plan), [],
                                       duration, diagnostic)
            later = getattr(self, "_after_residual_capture", None)
            if immediate and later is not None:
                later.append(log_only)
            else:
                log_only()

        if observed:
            from sleep_observations import short
            subject = pending.get("_actor")
            if subject and subject.get("species_id"):
                display_name = subject["display_name"]
            extra = self._sweep_drops(view,body)
            _,_,anchor_box = self._model_grid(view,label,body,pending,extra)
            suggestion,measured = observed.start_rows(view,body,anchor_box,pending,extra,
                                                       getattr(self,"camera",None),immediate)
            decision = dict(suggestion.details, binding=short(subject), measured=short(measured), immediate=immediate)
            if decision.get("veto"):
                reason = "動態連點歸屬有矛盾 " + decision["reason"]
                unsent(reason)
                self._record_screen(f"{display_name} {pending['track']} {reason}")
                if pending.get("skill"):
                    return self._wait_for_sweep(frame,reason)
                pending["needs_new_owner"] = True
                return self._unbound_sweep(frame,reason)
            points, box = self._row_plan(view,label,body,pending,prediction=suggestion,audit=decision)
            if measured and suggestion.points:
                active = dict(body=body,box=box,actor=measured,view=view,scene=view.scene_key,
                              track=pending["track"],plan=tuple(points),
                              basis=decision["source"],reason=decision.get("reason"),immediate=immediate)
                display_name = measured["display_name"]
            decision["planning_ms"] = round((time.perf_counter()-clock_start)*1000,2)
            self.vision_seconds += decision["planning_ms"]/1000
        else:
            points, box = self._row_plan(view, label, body, pending)
        if pending.get("skill_only"):
            verified=pending.get("owner_checks",[])
            pose=pending.get("skill_model")
            from sleep_skill_identity import _body
            if (not pose or _body(pose)!=(body,tuple(box or ())) or len(verified)!=2
                    or any(item["plan"]!=[list(p)for p in points]for item in verified)
                    or any(geo.to_native(p) in pending.get("completed_native",())for p in points)
                    or time.monotonic()-pending["tap_started"]>PENDING_SWEEP_SECONDS):
                unsent("獨立模型與完整雙列已失效", points)
                return self._wait_for_sweep(frame,"獨立模型與完整雙列已失效")
        elif pending.get("needs_new_owner"):
            verified=pending.get("owner_checks",[])
            fresh=[list(p)for p in points]
            if (len(verified)!=2 or any(item["plan"]!=fresh for item in verified)
                    or tuple(body)!=pending.get("invalid_body") or not box
                    or tuple(box)!=pending.get("invalid_box") or pending.get("unverified_delivery")):
                unsent("新圖模型或完整雙列已改變", points)
                return self._unbound_sweep(frame,"新圖模型或完整雙列已改變")
            done=set(pending.get("completed_native",()))
            points=[p for p in points if tuple(geo.to_native(p)) not in done]
            rows={y for _,y in points}
            if (len(rows)!=2 or any(sum(y==r for _,y in points)<2 for r in rows)
                    or len({tuple(geo.to_native(p)) for p in points})!=len(points)
                    or time.monotonic()-pending["at"]>PENDING_SWEEP_SECONDS):
                unsent("排除已送點後無法證明兩列或超時", points)
                return self._unbound_sweep(frame,"排除已送點後無法證明兩列或超時")
        sent = 0
        self._sweep_blocked = False
        self._sweep_probe = None
        self.recent_view = None
        if points:
            self._sweep_view = view
            self._sweep_observed = []
            self._sweep_ready_frame = self.io.sweep_ready_frame = frame if immediate else None
            self.io.after_sweep_row = self._after_sweep_row
            self.io.sweep_require_owner = pending.get("needs_new_owner") is True or pending.get("skill_only") is True
            # OCR may miss the text of a real animation. The time budget
            # belongs to the original acknowledged tap, not the OCR result.
            # Ordinary landscape rechecks retain this same age limit as well.
            timed="tap_started" in pending
            if timed:
                self.io.skill_sweep_deadline=pending["tap_started"]+PENDING_SWEEP_SECONDS
            self.io.sweep_retry_info = (dict(track=pending.get("track"),tap_ack=pending.get("tap_ack"),
                    redo_count=pending["redo_count"],label=label)
                    if pending.get("redo_count") else None)
            replaced=False
            def replace_first(result,new_frame,new_view):
                nonlocal frame,view,body,box,points,replaced
                if (replaced or not pending.get("pixel_unsent") or self.pending_sweep is not pending
                        or self.io.input_serial!=own_start or self.io.sweep_sent
                        or self.io.manual_wait or not self.io.owns_input):
                    raise FrameChanged("主技能首列前控制或送點紀錄改變")
                # Do not retain the old frame/box/rows for the second row or journal.
                frame,view,body,box=new_frame,new_view,result["point"],result["box"]
                self._sweep_view=view
                points=[tuple(v) for v in result["proof"][-1]["plan"]]
                pending.update(owner_checks=result["proof"],skill_model=result["pose"],scaled_box=box,
                               pixel_unsent=False,_pixel_applied=True)
                replaced=True
            def recheck(current,requested,sent):
                anchor=(label,body,box)
                if not pending.get("pixel_unsent") or replaced or sent:
                    return self._recheck_sweep(current,requested,sent,anchor)
                return self._recheck_sweep(current,requested,sent,anchor,replace_first=replace_first)
            self.io.recheck_sweep = recheck
            own_start=getattr(self.io,"input_serial",None)
            self._dynamic_rows = active
            try:
                sent = self.io.sweep(frame, points, SWEEP_TAP_INTERVAL)
            except FrameChanged as exc:
                if not getattr(exc, "input_not_sent", True):
                    raise
                if (isinstance(own_start,int) and self.io.input_serial == own_start
                        and self.io.sweep_sent == [] and getattr(exc,"input_not_sent",False)):
                    unsent(exc, points)
                return self._wait_for_sweep(frame, str(exc))
            finally:
                self._dynamic_rows = None
                if getattr(self.io, "sweep_invalidated", False) is True and pending:
                    # Retain the first post-tap evidence only in memory. It can
                    # disqualify a later retry, never provide input coordinates.
                    pending.setdefault("invalid_view",view)
                    pending.setdefault("invalid_box",tuple(box) if box else None)
                    pending.setdefault("invalid_body",tuple(body))
                    if (not self.io.sweep_require_owner or
                            getattr(self.io, "sweep_canvas_veto", False) is True):
                        pending["canvas_veto"] = True
                    pending["needs_new_owner"] = True
                if timed:
                    self.io.skill_sweep_deadline=None
                self.io.sweep_require_owner = False
                self._sweep_view = self._sweep_probe = None
                self.io.after_sweep_row = None
                self.io.recheck_sweep = None
                self.io.sweep_retry_info = None
                self._sweep_ready_frame = self.io.sweep_ready_frame = None
            if not sent:
                if (isinstance(own_start,int) and self.io.input_serial == own_start
                        and self.io.sweep_sent == []):
                    unsent("送出前安全路徑改變", points)
                return self._wait_for_sweep(frame, "送出前安全路徑改變")
        elif decision:
            # This attempt proceeds through the ordinary audit and
            # retain_evidence(). Do not enqueue a second record for it.
            decision.update(outcome="NOT_SENT",refusal="沒有安全雙列",device_dispatch=None)
        interrupted = getattr(self.io, "sweep_interrupted", None) if sent else None
        # A planned row can disappear between the two live preflights.
        # Omission of individual unsafe points is fine if both rows still
        # contain at least two *distinct* safe taps. Never replay masked points.
        actual = list(getattr(self.io, "sweep_sent", ())) if sent else []
        planned_rows = list(dict.fromkeys(y for _,y in points))
        coverage = [len({x for x, py in actual if py == y}) for y in planned_rows]
        if sent and not interrupted and (sent < len(points) or actual):
            if len(actual) != sent or any(n < 2 for n in coverage):
                interrupted = "連點缺列或實送紀錄不完整"
        audit = {"tap_ack": pending.get("tap_ack"), "redo_count": pending.get("redo_count", 0),
                 "planned": len(points), "planned_rows_native": [geo.to_native((0, y))[1] for y in planned_rows],
                 "sent_per_row": coverage, "sent_native": [list(geo.to_native(p)) for p in actual]}
        if decision:
            audit["target_id"] = pending["track"]
            audit["display_name"] = display_name
            # Preserve the historical sent_native field for v34 retry guards.
            # Evidence for the real viewport comes from the issued commands.
            physical=getattr(self.io,"sweep_device",None)
            size=getattr(getattr(self.io,"adapter",None),"actual",None)
            decision["device_dispatch"] = None
            if (sent and isinstance(physical,list) and len(physical)==sent==len(actual)
                    and isinstance(size,tuple) and len(size)==2 and geo.landscape_size(size)
                    and all(isinstance(p,tuple) and len(p)==3 for p in physical)):
                decision["device_dispatch"]=dict(viewport=list(size),device_xy=[list(p[:2])for p in physical],
                    sent_mono=[p[2]for p in physical],reference_match=all(
                        tuple(p[:2])==geo.device_point(pos,size)
                        for p,pos in zip(physical,audit["sent_native"])))
            audit["row_strategy"] = decision
        def retain_evidence():
            if decision:
                duration = time.perf_counter()-clock_start
                def save_plan():
                    observed.rows_evidence(pending,decision,frame,view,points,actual,duration,diagnostic)
                later = getattr(self,"_after_residual_capture",None)
                if immediate and later is not None:
                    later.append(save_plan)
                else:
                    save_plan()
        timing = getattr(self.io, "sweep_timing", None)
        if isinstance(timing,list) and timing and sum(x["sent"] for x in timing)==sent:
            audit["row_seconds"] = [x.copy() for x in timing]
        if points and replaced:
            proofs=(timing or [{}])[0].get("fresh_plans",[])
            proof=proofs[0] if proofs else {}
            audit["first_skill_shift"]=dict(texture=proof.get("first_skill_shift"),
                      complete=bool(proof.get("complete") and len(proof.get("images",[]))==2))
            if audit["first_skill_shift"]["complete"]:
                for item,pic in zip(pending["owner_checks"],proof["images"]):
                    item["image"]=str(self.io.directory/"screenshots"/pic)
        if pending.get("owner_checks"):
            audit["verified_fresh_owner"] = pending["owner_checks"]
            if pending.get("skill_only"):
                audit["independent_skill"]=dict(actor=pending["skill_model"].species,
                    original_start=pending["tap_started"],deadline=pending["tap_started"]+PENDING_SWEEP_SECONDS)
        if interrupted and not self._sweep_blocked:
            # An interrupted ordinary landscape row is not itself a skill.
            # Keep its old geometry strictly as a veto and its delivered set
            # strictly as exclusions. Only fresh observations can authorize.
            if (pending.get("tap_ack") and pending.get("track") and
                    getattr(getattr(self.io,"adapter",None),"landscape",False) is True
                    and not pending.get("skill")):
                if not pending.get("needs_new_owner"):
                    pending["ordinary_interruption"] = True
                pending.setdefault("invalid_view",view)
                pending.setdefault("invalid_box",tuple(box) if box else None)
                pending.setdefault("invalid_body",tuple(body))
                pending["needs_new_owner"] = True
            if pending.get("declared_skill"):
                from sleep_skill_identity import interrupted as skill_cut
                skill_cut(pending,dict(audit,frame_check=getattr(self.io,"sweep_refusal",None)),
                          sent,own_start,getattr(self.io,"input_serial",None),
                          [geo.to_native(p) for p in points])
            if pending.get("needs_new_owner"):
                # Use old native points ONLY to prohibit duplicate delivery.
                prior = set(pending.get("completed_native",()))
                sent_now = set(map(tuple,audit["sent_native"]))
                if len(sent_now) != sent or prior.intersection(sent_now):
                    pending["unverified_delivery"] = True
                pending["completed_native"] = tuple(sorted(prior | sent_now))
            check = getattr(self.io, "sweep_refusal", None)
            if isinstance(check, dict) and check.get("sent") == sent and check.get("serial_after") == getattr(self.io, "input_serial", None):
                audit["frame_check"] = check
            # v23b (user rule 2026-12-04, 07:05:34 live): a main skill began
            # while the first row was being tapped (8 of 16 sent). Stop here,
            # wait for the animation and the camera to settle, then redo the
            # complete two-row sweep below the re-located helper.
            source = dict(pending, label=label) if pending else None
            with self._update() as (_, cp, __, ___):
                cp.setdefault("sweeps", []).append({"at": guard.now(), "label": label, "body": list(body),
                    "track": pending.get("track"), "skill": pending.get("skill", False), "model_box": box,
                    "immediate": immediate, "sent": sent, **audit,
                    "result": "INTERRUPTED", "reason": str(interrupted)[:200]})
                cp["sweeps"] = cp["sweeps"][-40:]
            owed = self._owe_skill_resweep(source, str(interrupted)[:200], sent=sent)
            retain_evidence()
            follow = ("新圖核對同幫手與雙列，排除已送點；無法核實轉殘留補收"
                      if owed and self.pending_sweep.get("needs_new_owner") and not self.pending_sweep.get("skill")
                      else "等待畫面回穩後重新完整補發雙列水平連點" if owed
                      else "已達重新補發上限，改由殘留掉落物逐一補收")
            return (f"在「{display_name}」身下水平連點只送出 {sent}/{len(points)} 點即中斷"
                    f"（{str(interrupted)[:60]}）；{follow}")
        if self._sweep_blocked:
            self.last_help_sweep = None
        elif pending and not pending.get("redo") and "view" in pending:
            # Remembered for a main skill whose animation only shows after
            # this sweep finished (see _popup / _harvest).
            self.last_help_sweep = dict(pending, label=label, swept_at=time.monotonic())
        self.pending_sweep = None
        outcome = ("BAG_BLOCKED" if self._sweep_blocked else "UI_BLOCKED" if not sent else
                   "UI_PARTIAL" if box and len(planned_rows) < 2 else
                   "SAFE_SUBSET" if sent < len(points) else "SENT")
        with self._update() as (_, cp, __, ___):
            if outcome in ("UI_BLOCKED", "UI_PARTIAL", "SAFE_SUBSET"):
                self._defer_sweep(cp, "連點安全避讓，重新辨識殘留：" + outcome)
            else:
                cp.pop("pending_sweep", None)
            cp.setdefault("sweeps", []).append({"at": guard.now(), "label": label, "body": list(body),
                "track": pending.get("track"), "skill": pending.get("skill", False),
                "model_box": box, "full_bag_failure": self._sweep_blocked,
                "immediate": immediate,
                "first_seconds": round(self.io.sweep_first_at-pending["at"],3)
                    if sent and getattr(self.io,"sweep_first_at",None) and "at" in pending else None,
                **audit,
                "rows": sorted({y - body[1] for x, y in points}), "points": [list(p) for p in points],
                "native_points": [], "sent": sent, "result": outcome})
            cp["sweeps"] = cp["sweeps"][-40:]
        retain_evidence()
        if not sent:
            return f"幫手「{display_name}」身下均為禁區或超出資訊欄，安全避讓，未水平連點"
        result = "食材滿包且收取失敗，銜接包包核對" if self._sweep_blocked else "接著辨識殘留掉落物逐一補收"
        if outcome == "UI_PARTIAL":
            result = "僅一列安全，未完成雙列；" + result
        elif outcome == "SAFE_SUBSET":
            result = "各列已避讓不安全點；" + result
        origin = f"模型底部參考 y={geo.to_native((body[0],box[3]))[1]}" if box else "身體偏移"
        if decision:
            y = decision.get("bottom_y",geo.to_native((body[0],box[3]))[1] if box else None)
            origin = f"模型底部參考 y={y}，{decision['source']}／{decision['reason']}"
        rows = f"規劃參考列 {sorted({geo.to_native(p)[1] for p in points})}"
        if decision and decision.get("device_dispatch"):
            ys=sorted({y for _,y in decision["device_dispatch"]["device_xy"]})
            rows += f"，實送原生列 {ys}"
        return (f"在「{display_name}」身下水平連點 {sent} 點（規劃 {len(points)} 點，{origin}，"
                f"{rows}）；{result}")

    def _confirm_interrupted_skill(self):
        """Called only from the actual skill WAIT branches, never from row text.
        A later positive skill observation routes a provisional interruption to
        F.16 after settling. A canvas veto still requires two new owner checks.
        Keep the same acknowledgement, original location deadline and redo count.
        """
        p = self.pending_sweep
        if p:
            p.pop("_rank_review",None)  # any further skill cue overrides the rank hypothesis
        if p and p.get("_unconfirmed_transition"):
            p["_skill_indication"]=True
        if not p or not p.get("needs_new_owner"):
            return
        p["skill"] = True
        with self._update() as (_, cp, __, ___):
            owed = cp.get("pending_sweep") or {}
            if any(owed.get(k) != p.get(k) for k in ("track", "tap_ack", "source", "redo_count")):
                p["unverified_delivery"] = True
                return
            if (p.get("ordinary_interruption") is True and not p.get("canvas_veto")
                    and not owed.get("canvas_veto") and not p.get("unverified_delivery")
                    and not p.get("full_bag_failure") and p.get("tap_ack") and p.get("track")
                    and p.get("redo_count") == 1):
                p.pop("needs_new_owner", None)
            p["skill_observed"] = True
            cp["pending_sweep"] = self._sweep_record(p)

    def _owe_skill_resweep(self, source, reason, sent=None):
        """v23b (user rule 2026-12-04): after a help tap that started a main
        skill, the sweep below that helper is (re)done in full once the skill
        animation has ended and the camp is stable. ``source`` is the pending
        record of the original tap (pre-tap view and point). Bounded."""
        if not source or "view" not in source:
            return False
        redo = source.get("redo_count", 0) + 1
        self.last_help_sweep = None
        if redo > SKILL_RESWEEP_LIMIT:
            with self._update() as (_, cp, __, ___):
                self._defer_sweep(cp, "達補發上限，重新辨識殘留")
            self.pending_sweep = None
            return False
        now = time.monotonic()
        # A row veto is not evidence of a main skill. Unrelated, previously
        # verified skill transitions retain their original return path.
        invalid = source.get("needs_new_owner") is True
        skill = (not invalid or sent is None or source.get("skill") is True)
        started = source["at"] if invalid and not skill else now
        if "tap_started" in source:
            started=source["tap_started"]
        self.pending_sweep = dict(source, at=started, skill=skill, redo=True, redo_count=redo,
                                  redo_reason=reason, partial_sent=sent)
        with self._update() as (_, cp, __, ___):
            cp["pending_sweep"] = self._sweep_record(self.pending_sweep)
        if skill:
            self.skill_return = True
            self.skill_started = now
        return True

    def _partial_to_ground(self, first, frame, view, pending):
        """Resolve a provisional transition after a delivered first row.

        A positive skill indication always takes the existing bounded route.
        The transfer only requests a fresh ground search, never another tap.
        """
        if not pending.get("_unconfirmed_transition") or not pending.get("partial_sent"):
            return None
        from sleep_sweep_review import partial_review,same_delivery
        start=pending.get("tap_started")
        if type(start) not in (int,float) or pending.get("at")!=start:
            return None
        fresh=partial_review(self,pending,first,view,time.monotonic()-start,PENDING_SWEEP_SECONDS)
        if not fresh:
            return None
        with self._update() as (run,cp,account,_):
            debt=cp.get("pending_sweep") or {}
            history=cp.get("sweeps") or []
            if (self.pending_sweep is not pending or run.get("run_id")!=self.cycle_id
                    or run.get("status")!="ACTIVE" or not self.io.owns_input or self.io.manual_wait
                    or self.io.input_serial!=fresh["serial"] or self.skill_return
                    or time.monotonic()-start>=PENDING_SWEEP_SECONDS
                    or not history or not same_delivery(pending,fresh,history[-1])
                    or debt!=self._sweep_record(pending)
                    or any(cp.get(k) for k in ("game_reentry","pokemon_reload","retry_event","intent",
                                               "screen_recovery","social_cleanup","acquisition"))
                    or cp.get("manual_recovery",{}).get("phase") not in (None,"COMPLETED","RESUMED","EXPLICIT_RESUME")
                    or account.get("active_bag_event_id") or account.get("cmd_ingredient_blocked")):
                return None
            self._defer_sweep(cp,"轉場未證實主技能，首列已實送，雙幀固定營地轉殘留補收")
            cp["deferred_collection"][-1]["camp_review"]=fresh
        self.pending_sweep=self.last_help_sweep=self.recent_view=None
        self.observation_baseline=(frame,view)
        return (f"轉場未證實主技能，已送 {fresh['sent']} 點，固定地形與幫手重辨通過，"
                "保留原回執轉新圖補收，未認定收清")

    def _unbound_sweep(self, frame, reason):
        """DEC-39. Only an ordinary veto after fresh observation can yield.
        Transfer the existing obligation, never a click or a claim of success.
        """
        p=self.pending_sweep
        if (not p.get("needs_new_owner") or p.get("skill") is not False
                or not p.get("track") or not p.get("tap_ack") or self.skill_return
                or p.get("full_bag_failure") or p.get("unverified_delivery")
                or getattr(self.io,"manual_wait",False)
                or getattr(getattr(self.io,"adapter",None),"landscape",False) is not True
                or time.monotonic()-p["at"]>PENDING_SWEEP_SECONDS):
            return self._wait_for_sweep(frame,reason)
        with self._update() as (_,cp,account,__):
            owed=cp.get("pending_sweep") or {}
            if (any(owed.get(k)!=p.get(k) for k in ("track","tap_ack","source"))
                    or owed.get("redo_count",0)!=p.get("redo_count",0)
                    or cp.get("game_reentry") or cp.get("pokemon_reload")
                    or cp.get("manual_recovery",{}).get("phase") not in (None,"RESUMED","COMPLETED","EXPLICIT_RESUME")
                    or account.get("active_bag_event_id")):
                return "連點待辦或控制狀態已變更，重新核實"
            cp["pending_sweep"]=self._sweep_record(p)
            self._defer_sweep(cp,"一般連點取消，轉新畫面逐一補收：" + str(reason)[:160])
        self.pending_sweep = self.last_help_sweep = self.recent_view = None
        return "一般連點停止，轉新畫面逐一檢查殘留，未認定收清：" + str(reason)

    def _wait_for_sweep(self, frame, reason):
        # Keep the obligation through transient preflight failures. Never
        # replay old coordinates or let a second help tap overwrite this one.
        self.recent_view = None
        if time.monotonic() - self.pending_sweep["at"] >= PENDING_SWEEP_SECONDS:
            if self.pending_sweep.get("zoom_evidence"):
                from sleep_skill_zoom import timeout
                timeout(self,self.pending_sweep)
            completed=self.pending_sweep.get("completed_native") or ()
            count=self.pending_sweep.get("partial_sent")
            if completed or (type(count) is int and count>0):
                delivery=f"已有 {len(completed)} 個不同點位實送" if completed else f"先前部分實送 {count} 點"
                if self.pending_sweep.get("unverified_delivery"):
                    delivery="部分送出，實送數待核實"
                self._halt(frame, f"PROTECTED_REGION_UNCERTAIN：水平連點{delivery}，" + reason)
            else:
                self._halt(frame, "PROTECTED_REGION_UNCERTAIN：水平連點未送出，" + reason)
        return "水平連點待補發，不用舊座標，重新核對營地與禁區：" + reason

    def _scaled_sweep_projection(self, pending, first, view):
        """Reproject the original model only after two consistent camp fits."""
        from sleep_vision import reduced, native
        box = pending.get("owner_box")
        source = pending["view"]
        if not box or not getattr(getattr(self.io, "adapter", None), "landscape", False):
            return None
        points = [pending["point"], box[:2], (box[2],box[1]), box[2:], (box[0],box[3])]
        coords = np.float64([(*reduced(p),1) for p in points])
        fits = []
        for current in (first, view):
            change = self._background_change(source, current)
            if (change["kind"] != "SCALE_CHANGED" or not .94 <= change["scale"] <= 1.06
                    or change.get("inliers",0) < 12 or change.get("patches",0) < 20):
                return None
            model = self.vision._sift_model(source, current)
            if model is None or abs(model[0][0,1]) > .01:
                return None
            mapped = coords @ model[0].T
            if not np.isfinite(mapped).all():
                return None
            fits.append(np.array([native(*p) for p in mapped]))
        return self._consistent_sweep_fit(pending, fits)

    @staticmethod
    def _consistent_sweep_fit(pending, fits):
        dx, dy = np.max(np.abs(fits[0]-fits[1]),axis=0)
        if dx > 6 or dy > 14:
            return None
        body = tuple(map(int, fits[1][0]))
        if not near(body, pending["point"], 300):
            return None
        corners = fits[1][1:]
        rect = tuple(map(int, (*corners.min(axis=0), *corners.max(axis=0))))
        if not (0 <= rect[0] < rect[2] < geo.VIRTUAL[0] and 0 <= rect[1] < rect[3] < geo.VIRTUAL[1]):
            return None
        return body, rect

    def _wide_skill_sweep(self, pending, first, view):
        """Cycle 337: sparse motion masks after a skill, both flanks still visible."""
        from sleep_camera import aligned, features, register, TARGET_TAG
        from sleep_vision import reduced
        camera = getattr(self, "camera", None)
        source, box = pending["view"], pending.get("owner_box")
        if (not pending.get("skill") or pending.get("full_bag_failure") or not box
                or not getattr(getattr(self.io, "adapter", None), "landscape", False)
                or not getattr(camera, "target", False) or camera.wide_reference is None
                or camera.env.get("camera") != TARGET_TAG or camera.env.get("scene") != "taupe_hollow"
                or camera.env != getattr(self.vision, "_scene_env", None)
                or any(self._scene_key(v) != "taupe_hollow" or getattr(v, "image", None) is None
                       for v in (source, first, view))
                or self._background_change(source, first)["kind"] != "UNKNOWN"):
            return None
        ref = features(source.image, wide=True)
        if not aligned(register(camera.wide_reference, ref, wide=True)):
            return None
        l, t = reduced(box[:2])
        r, b = reduced(box[2:])
        if not (0 <= l < r <= source.image.shape[1] and 0 <= t < b <= source.image.shape[0]):
            return None
        template = source.image[t:b, l:r]
        if np.std(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)) < 7:
            return None
        coords = np.float64([pending["point"], box[:2], box[2:]])
        centre = np.array(geo.VIRTUAL) / 2
        fits = []
        for current in (first, view):
            fit = register(ref, features(current.image, wide=True), wide=True)
            if not fit or not .94 <= fit["scale"] <= 1.06 or abs(fit["scale"] - 1) <= .035:
                return None
            # register reports centre displacement in Android pixels. Use it
            # only to search for the original helper in each current frame.
            shift = np.multiply((fit["dx"], fit["dy"]), geo.VIRTUAL_SCALE)
            mapped = (coords - centre) * fit["scale"] + centre + shift
            if not np.isfinite(mapped).all():
                return None
            projected = np.rint(mapped).astype(int)
            x, y = reduced(projected[1])
            model = cv2.resize(template, None, fx=fit["scale"], fy=fit["scale"])
            h, w = model.shape[:2]
            if x < 2 or y < 5 or x+w+2 > current.image.shape[1] or y+h+5 > current.image.shape[0]:
                return None
            # Search only inside the existing 6 x 14 virtual-pixel tolerance.
            patch = current.image[y-5:y+h+5, x-2:x+w+2]
            _, score, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(patch, model, cv2.TM_CCOEFF_NORMED))
            if not score >= .75:
                return None
            correction = np.multiply((px-2, py-5), np.divide(geo.VIRTUAL, geo.WORK))
            fits.append(np.rint(mapped + correction).astype(int))
        return self._consistent_sweep_fit(pending, fits)

    def _rebind_sweep(self, first, view, pending):
        """After an invalidated row, terrain by itself never re-authorizes a body.
        Return new measurements only if both independent inspections bind the
        acknowledged target and produce the same two full safe rows.
        """
        from sleep_field import find_row_owner, steady_sweep_ground
        from sleep_vision import reduced
        if pending.get("unverified_delivery"):
            return None
        old = pending.get("invalid_view")
        box = pending.get("invalid_box")
        point = pending.get("invalid_body")
        label = pending.get("label")
        if (not pending.get("track") or not pending.get("tap_ack") or not box or not point or not label
                or old is None or not getattr(old, "camp", False) or pending.get("full_bag_failure")
                or first is view or getattr(first,"image",None) is getattr(view,"image",None)
                or not getattr(self.io.adapter,"landscape",False) or self.io.manual_wait
                or time.monotonic()-pending["at"] > PENDING_SWEEP_SECONDS):
            return None
        found = []
        for current in (first,view):
            if (current is old or not getattr(current,"camp",False) or current.sweep_block is None
                    or getattr(current,"image",None) is old.image or not self._collect_stationary(old,current)):
                return None
            fit = steady_sweep_ground(old,current)
            if not fit:
                return None
            owner = find_row_owner(old,current,box,point)
            if (not owner or owner["work_box"] != [*reduced(box[:2]), *reduced(box[2:])]
                    or tuple(owner["point"]) != tuple(reduced(point))):
                return None
            subject=self._sweep_subject(old,current,label,point,box,pending)
            if not subject:
                return None
            nearby = [(name,p) for name,p in current.helpers if near(p,point,90)]
            if len(nearby)>1 or any(name!=label and label!="helper" for name,_ in nearby):
                return None
            if any(t.kind in BODY and near(t.point,point,90) and
                   (t.label!=label or (t.owner_box and tuple(t.owner_box)!=tuple(box)))
                   for t in current.targets):
                return None
            # No shifting after an ambiguous owner. This must also be the
            # anchor that _sweep would choose in the new view.
            if label!="helper":
                moved=[p for name,p in current.helpers if name==label and near(p,point,250)]
                if len(moved)>1 or moved and tuple(moved[0])!=tuple(point):
                    return None
            plan, live_box = self._row_plan(current,label,tuple(point),dict(pending,scaled_box=tuple(box)))
            rows = {y for _,y in plan}
            if (not live_box or tuple(live_box)!=tuple(box) or len(rows)!=2 or len(set(plan))!=len(plan)
                    or any(sum(y==j for _,y in plan)<2 for j in rows)):
                return None
            found.append(dict(terrain=fit,owner=owner,subject=subject,plan=[list(p)for p in plan]))
        if (found[0]["plan"]!=found[1]["plan"] or time.monotonic()-pending["at"] > PENDING_SWEEP_SECONDS):
            return None
        return dict(proof=found,point=tuple(point),box=tuple(box))

    def _caption_observation(self, track, frame):
        """Save one independent observation before a cold OCR start can miss
        a fading caption. This is never a camp position or a delivery receipt.
        """
        p, io = self.pending_sweep, self.io
        hint = getattr(self.events, "early_skill_caption", None)
        if (not p or not hint or self.own_trigger != "BODY" or p.get("track") != track
                or not track or not p.get("tap_ack") or not p.get("source")
                or not p.get("owner_box") or p.get("skill") is not True
                or not self.skill_return or not getattr(io.adapter, "landscape", False)
                or not getattr(io, "owns_input", False) or io.manual_wait
                or any(p.get(k) for k in ("caption_observed", "declared_skill", "skill_proof",
                        "skill_identity_conflict", "full_bag_failure", "unverified_delivery",
                        "partial_sent", "completed_native", "redo_count", "redo", "needs_new_owner"))
                or not getattr(io, "frames", None) or io.frames[-1][0] is not frame
                or io.native_for(frame) is None):
            return None
        start, serial = p.get("tap_started"), io.input_serial
        if (not serial or start != p.get("at") or start != io.last_input_at
                or type(start) not in (int, float) or not 0 <= time.monotonic()-start < 12
                or not hint(frame)):
            return None
        p["caption_observed"] = True
        shot, view = self._capture()
        if (self.pending_sweep is not p or shot is frame or view.camp
                or len(io.frames) < 2 or io.frames[-2][0] is not frame
                or io.frames[-1][0] is not shot or io.native_for(shot) is None
                or not io.owns_input or io.manual_wait or io.input_serial != serial
                or not 0 <= time.monotonic()-start < 12):
            self._record_screen(f"SKILL_CAPTION_SAMPLE {track} no_current_transition")
            return None
        return p, serial, start, shot

    def _check_extra_caption(self, origin, sample):
        """Use only explicit, unaltered caption text from this same tap.
        The native picture is retained even if no actor can be confirmed.
        """
        if not sample:
            return
        p, serial, start, shot = sample
        io = self.io
        def current():
            return (self.pending_sweep is p and self.skill_return and p.get("skill") is True
                    and p.get("at") == p.get("tap_started") == io.last_input_at == start
                    and 0 <= time.monotonic()-start < PENDING_SWEEP_SECONDS
                    and io.owns_input and not io.manual_wait and io.input_serial == serial
                    and not any(p.get(k) for k in ("skill_identity_conflict", "full_bag_failure",
                                  "unverified_delivery", "redo_count", "partial_sent", "completed_native")))
        if not current() or not getattr(origin, "caption_blank", False):
            return
        if (origin.kind != "WAIT" or origin.declared_skill or origin.result or origin.point
                or p.get("declared_skill") or not io.frames or io.frames[-1][0] is not shot):
            return
        seen = self.events.popup(shot, "BODY")
        if not current():
            return
        from sleep_skill_identity import ACTOR
        actor = getattr(seen, "declared_skill", None)
        if (actor in ACTOR and seen.kind == "WAIT" and not seen.point
                and p["label"] in ("helper", ACTOR[actor])):
            self._remember_declared_skill(seen, shot)
        elif actor:
            p["skill_identity_conflict"] = True
        path = p.get("skill_proof") or io.evidence(shot, "skill-caption-unconfirmed")
        self._record_screen(f"SKILL_CAPTION_SAMPLE {p['track']} serial={serial} "
                            f"actor={p.get('declared_skill') or '-'} source={path}")

    def _blocked_skill_sample(self, first, frame, view, cause):
        """Bound evidence to the first refused live pair for this skill.
        Never make a screenshot a fallback for a future operation.
        """
        p, io = self.pending_sweep, self.io
        if (not p or p.get("blocked_sample") or p.get("skill") is not True
                or not p.get("track") or not p.get("tap_ack") or not p.get("source")
                or p.get("at") != p.get("tap_started") or not p.get("at")
                or not 0 <= time.monotonic()-p["at"] < PENDING_SWEEP_SECONDS
                or not getattr(getattr(io, "adapter", None), "landscape", False)
                or not getattr(io, "owns_input", False) or io.manual_wait
                or len(getattr(io, "frames", ())) < 2):
            return
        a = getattr(first, "_source_frame", lambda: None)()
        if (a is None or a is frame or getattr(view, "_source_frame", lambda: None)() is not frame
                or io.frames[-2][0] is not a or io.frames[-1][0] is not frame
                or io.native_for(a) is None or io.native_for(frame) is None):
            return
        p["blocked_sample"] = True
        at = round(time.monotonic()-p["at"], 3)
        photos = [io.evidence(f, "skill-refused") for f in (a, frame)]
        self._record_screen("SKILL_PAIR_REFUSED " + json.dumps(dict(
                track=p["track"], ack=p["tap_ack"], age=at, cause=cause, serial=io.input_serial,
                source=p["source"], caption=p.get("skill_proof"), actor=p.get("declared_skill"),
                cameras=photos, redo=p.get("redo_count", 0)), ensure_ascii=False))

    def _remember_declared_skill(self,event,frame):
        """Record an explicit actor caption, never a transition or a row veto."""
        p=self.pending_sweep
        name=getattr(event,"declared_skill",None)
        if (not name or not p or not p.get("skill") or not p.get("tap_ack")
                or not p.get("track") or getattr(event,"kind",None)!="WAIT"
                or not getattr(getattr(self.io,"adapter",None),"landscape",False)):
            return
        first=p.get("tap_started",p["at"])
        p["at"]=first
        if ("declared_skill" in p and name!=p["declared_skill"]) or time.monotonic()-first>PENDING_SWEEP_SECONDS:
            p["skill_identity_conflict"]=True
            return
        if not p.get("declared_skill"):
            p["declared_skill"]=name
            p["skill_proof"]=self.io.evidence(frame,"skill-caption")
            p["tap_started"]=first
            p["skill_serial"]=self.io.input_serial

    def _skill_rescan(self,first,frame,view,reason):
        """DEC-43 only. Keep both the old deadline and the original delivery record."""
        from sleep_skill_identity import pair,serial_ok,journal_ok
        p=self.pending_sweep
        def failed(note):
            return self._wait_for_sweep(frame,note)
        if (not p or not p.get("declared_skill") or not p.get("skill_proof") or p.get("skill") is not True
                or p.get("skill_identity_conflict") or p.get("full_bag_failure") or p.get("unverified_delivery")
                or self.io.manual_wait or not getattr(self.io,"owns_input",False)
                or not getattr(self.io.adapter,"landscape",False) or self.skill_return
                or not p.get("track") or not p.get("tap_ack") or not p.get("source")
                or getattr(first,"_source_frame",lambda:None)() is None
                or getattr(view,"_source_frame",lambda:None)() is not frame
                or p.get("redo_count",0)>SKILL_RESWEEP_LIMIT):
            return failed(reason)
        start=p["tap_started"]
        if not 0<=time.monotonic()-start<=PENDING_SWEEP_SECONDS:
            return failed("主技能重辨已超過原定位時限")
        # Only a contiguous, individually receipted partial row of this
        # acknowledgement may explain a changed input serial. Other input
        # (e.g. rank-up) always invalidates the path.
        if not serial_ok(p,self.io.input_serial):
            return failed("主技能後另有輸入，不轉用舊畫面")
        a=first._source_frame()
        if a is frame or a is None:
            return failed("無兩張獨立營地畫面")
        p.pop("skill_model",None)
        p.pop("owner_checks",None)
        p.pop("scaled_box",None)
        p["skill_only"]=True
        result=pair(self,p,first,view)
        if (not result and p.get("declared_skill") in ("沙奈朵","夢幻","壺壺") and p.get("_actor")
                and not p.get("redo_count") and not p.get("completed_native")
                and 0<=time.monotonic()-start<PENDING_SWEEP_SECONDS):
            # Independent post-skill identification only. Never relax an old
            # projection, continue a previous row, or bypass the control gates.
            if p["declared_skill"]=="夢幻":
                from sleep_skill_float import verify
            elif p["declared_skill"]=="壺壺":
                from sleep_skill_shell import verify
            else:
                from sleep_skill_group import verify
            began=time.perf_counter()
            result=verify(self,p,first,view)
            if (not result and p["declared_skill"]=="沙奈朵" and
                    time.monotonic()-start<PENDING_SWEEP_SECONDS):
                from sleep_skill_dress import verify as check_dress
                result=check_dress(self,p,first,view)
            self.vision_seconds += time.perf_counter()-began
            if result and (not serial_ok(p,self.io.input_serial) or self.io.manual_wait
                    or not self.io.owns_input or time.monotonic()-start>=PENDING_SWEEP_SECONDS):
                return failed("技能重新辨識時控制狀態或原時限改變")
        if not result:
            from sleep_skill_zoom import blocked_pair
            if not p.get("redo_count"):
                blocked_pair(self,p,first,frame,view)
            self._blocked_skill_sample(first, frame, view, "identity_or_rows")
            return failed("主技能後無法獨立核實同一隻幫手、模型及安全雙列")
        pics=[self.io.evidence(f,"skill-recheck")for f in (a,frame)]
        if (not all(pics) or len(set(pics+[p["source"],p["skill_proof"]]))!=4
                or not serial_ok(p,self.io.input_serial) or self.io.manual_wait):
            return failed("主技能後新圖來源不完整")
        run,cp,account=self._state()
        debt=cp.get("pending_sweep") or {}
        if (run.get("status")!="ACTIVE" or run.get("run_id")!=self.cycle_id
                or any(debt.get(k)!=p.get(k) for k in ("track","label","tap_ack","source"))
                or debt.get("redo_count",0)!=p.get("redo_count",0)
                or account.get("active_bag_event_id") or account.get("banner_recovery")
                or any(cp.get(k) for k in ("intent","pokemon_reload","game_reentry","screen_recovery","retry_event"))
                or (cp.get("manual_recovery")or{}).get("phase") not in (None,"RESUMED","COMPLETED","EXPLICIT_RESUME")):
            return failed("主技能待辦、控制或交易狀態已改變")
        past=[m for m in cp.get("sweeps",()) if m.get("track")==p["track"]and m.get("tap_ack")==p["tap_ack"]]
        if not journal_ok(p,debt,past):
            return failed("主技能中斷的連點回執與實送明細不符")
        previous=set()
        for m in past:
            issued=set(map(tuple,m.get("sent_native",())))
            if len(issued)!=m.get("sent") or previous&issued:
                return failed("上次輸入未核實")
            previous.update(issued)
        if len(past)!=p.get("redo_count",0) or not set(p.get("completed_native",()))<=previous:
            return failed("補發序號或原點數不一致")
        point,box=result["point"],result["box"]
        actual={geo.to_native(v)for v in result["proof"][-1]["plan"]}
        if (actual&previous or any(geo.to_native(p["point"])==v for v in actual)
                or time.monotonic()-start>PENDING_SWEEP_SECONDS):
            return failed("主技能後新雙列與舊點重合或逾時")
        for item,path in zip(result["proof"],pics):
            item.update(image=path,caption=p["skill_proof"])
        p.update(at=start,skill_model=result["pose"],skill_only=True,
                 pixel_unsent=not past and not previous and not p.get("_pixel_applied"),
                 owner_checks=result["proof"],scaled_box=box,completed_native=tuple(sorted(previous)))
        message=self._sweep(frame,view,p["label"],point)
        if self.pending_sweep is p and not p.get("redo_count") and not getattr(self,"_sweep_blocked",False):
            from sleep_skill_zoom import blocked_pair
            blocked_pair(self,p,first,frame,view)
        return "主技能後兩張新圖獨立核實同一幫手及安全雙列，"+message

    def _pending_sweep(self, first, frame, view):
        pending = self.pending_sweep
        if "tap_started" in pending:
            pending["at"]=min(pending["at"],pending["tap_started"])
        if time.monotonic() - pending["at"] >= PENDING_SWEEP_SECONDS:
            return self._wait_for_sweep(frame, "已超過定位時限")
        if self.skill_return or not (first.camp and view.camp) or not self._collect_stationary(first, view):
            return self._wait_for_sweep(frame, "技能動畫或鏡頭尚未穩定")
        if pending.get("skill_identity_conflict"):
            return self._wait_for_sweep(frame,"主技能資訊衝突，不補發")
        if pending.get("skill_only") or (pending.get("declared_skill") and pending.get("needs_new_owner")):
            return self._skill_rescan(first,frame,view,"主技能需重新取得有效雙幀")
        if pending.get("needs_new_owner"):
            if pending.get("_rank_review"):
                from sleep_rank_residual import residual
                transferred = residual(self,pending,first,frame,view,PENDING_SWEEP_SECONDS)
                if transferred:
                    return transferred
            partial=self._partial_to_ground(first,frame,view,pending)
            if partial:
                return partial
            pending.pop("owner_checks",None)
            pending.pop("scaled_box",None)
            bound=self._rebind_sweep(first,view,pending)
            if not bound:
                return self._unbound_sweep(frame,"新畫面未能獨立核實原幫手和雙列")
            pending["owner_checks"]=bound["proof"]
            pending["scaled_box"]=bound["box"]
            return "雙幀重新核實同一幫手與完整雙列，" + self._sweep(frame,view,pending["label"],bound["point"])
        label, point = pending["label"], tuple(pending["point"])
        change = self._background_change(pending["view"], view)
        pending.pop("scaled_box", None)
        projected = None
        if change["kind"] == "SCALE_CHANGED":
            fit = self._scaled_sweep_projection(pending, first, view)
            if fit:
                projected, pending["scaled_box"] = fit
                self._record_screen(f"雙幀確認連點前後倍率 {change['scale']:.4f}，重新定位模型 {pending['scaled_box']}")
        elif change["kind"] == "UNKNOWN" and label == "helper" and pending.get("skill"):
            fit = self._wide_skill_sweep(pending, first, view)
            if fit:
                projected, pending["scaled_box"] = fit
                self._record_screen(f"技能後雙幀核對兩側地形與幫手模型，重新定位 {pending['scaled_box']}")
        if change["kind"] == "STABLE":
            projected = point
        elif change["kind"] == "TRANSLATED" and change.get("shift") is not None:
            dx, dy = change["shift"]
            projected = (round(point[0] + dx), round(point[1] + dy))
        if projected is not None and pending.get("declared_skill"):
            from sleep_skill_identity import projected_pose_conflict
            if projected_pose_conflict(pending,first,view,projected):
                self._record_screen("主技能後地形雖可對位，幫手模型有矛盾，棄用投影")
                projected=None
        if projected is None and pending.get("declared_skill"):
            # No helper or box may be derived from the old screen on this route.
            pending["skill_only"]=True
            return self._skill_rescan(first,frame,view,"已確認技能，等待重新辨識")
        if projected is None and change["kind"]=="SCALE_CHANGED":
            from sleep_field import steady_sweep_ground
            if (not steady_sweep_ground(first,view) or self.io.manual_wait
                    or not pending.get("tap_ack") or pending.get("unverified_delivery")
                    or pending.get("full_bag_failure") or pending.get("declared_skill")
                    or first.scene_key!=getattr(pending.get("view"),"scene_key",None)):
                return self._wait_for_sweep(frame,"倍率改變，尚無穩定的新營地定位")
            def fresh_target(v):
                return [t for t in v.targets if t.kind=="help" and t.label==label and t.owner_box]
            a,b=fresh_target(first),fresh_target(view)
            if (label!="helper" and len(a)==len(b)==1 and near(a[0].point,b[0].point,12)
                    and a[0].owner_box==b[0].owner_box and not pending.get("redo_count")
                    and all(sum(name==label for name,_ in v.helpers)==1 for v in (pending["view"],first,view))):
                pending["scaled_box"]=tuple(b[0].owner_box)
                return self._sweep(frame,view,label,tuple(b[0].point))
            # Same camp, no unique actor. Discard old touch geometry, retain
            # residual work. No fabricated skill or artificial protection.
            with self._update() as (run,cp,account,_):
                debt=cp.get("pending_sweep") or {}
                if (run.get("status")!="ACTIVE" or run.get("run_id")!=self.cycle_id
                        or any(debt.get(k)!=pending.get(k) for k in ("track","tap_ack","source","redo_count"))
                        or account.get("active_bag_event_id") or cp.get("intent")
                        or cp.get("pokemon_reload") or cp.get("game_reentry")):
                    return "倍率改變，待辦或控制狀態已改變，重新觀察"
                self._defer_sweep(cp,"雙幀已重定位營地，個體未核實，轉新圖補收")
                cp.pop("pan_gain",None)
                cp.pop("vertical_calibration",None)
                cp["still"]=0
            self.pending_sweep=self.last_help_sweep=self.recent_view=None
            self.observation_baseline=(frame,view)
            return "倍率改變後已重定位營地，轉新圖補收，不推定技能或收清"
        found = [p for l, p in getattr(view, "helpers", ())
                 if l == label and near(p, projected or point, 300)]
        if label != "helper" and len(found) == 1:
            body = tuple(found[0])
        elif projected is not None:
            body = projected
        else:
            return self._wait_for_sweep(frame, f"尚未定位「{label}」或其地面位置")
        # The same settle path handles a skill, a moved helper or a frame veto.
        # An interrupted row alone is not evidence of a skill activation.
        prefix = "畫面穩定，重新完整補發：" if pending.get("redo") else "畫面穩定後，"
        return prefix + self._sweep(frame, view, label, body)

    def _pokemon_reload(self, frame1, first, frame, view):
        """Camp -> bottom-left 寶可夢 page (Now Loading) -> back -> camp.

        2026-11-26 user correction: the 選單 open/close does NOT make unclaimed
        drops reappear; reloading the camp through the 寶可夢 page does. An
        auxiliary recovery only, never part of a normal harvest. Taps only the
        calibrated 寶可夢 nav button and the page's bottom-left back button.
        Afterwards the default camera check is mandatory (``zoom_required`` survives
        restarts) before any patrol or harvest, and every old coordinate is
        invalidated; normal recognition then collects the reappeared drops."""
        run, cp, account = self._state()
        reload_ = cp["pokemon_reload"]
        phase = reload_.get("phase", "OPEN")
        if (phase=="OPEN" and getattr(getattr(self.io,"adapter",None),"landscape",False)
                and not reload_.get("station") and not reload_.get("camera")
                and str(reload_.get("reason","")).startswith("上一循環留下 ")):
            with self._update() as (_,s,__,___):
                s.pop("pokemon_reload",None)
            return "舊版殘留請求未核實同幫手站位受阻，保留待辦，不重新開頁"
        skill_ack=reload_.get("skill_zoom")
        seek_ack=reload_.get("seek_zoom")
        new_pair=None
        if phase=="OPEN" and seek_ack:
            import sleep_skill_zoom as correction
            new_pair=None if skill_ack else correction.seek_open(self,run,cp,account,first,frame,view)
            if not new_pair:
                with self._update() as (_,state,__,session):
                    if state.get("pokemon_reload")==reload_:
                        correction.seek_cancel(self,state,session)
                return "尋邊倍率或安全條件未重新核實，取消開頁"
        if phase=="OPEN" and skill_ack:
            import sleep_skill_zoom as correction
            new_pair=correction.open_check(self,run,cp,account,first,frame,view)
            if not new_pair:
                correction._cancel(self,"開頁前條件已改變")
                return "主技能倍率重查條件已改變，保留冷卻，不開頁"
        if phase=="OPEN" and reload_.get("station"):
            from sleep_field import safe_to_open_position
            if not safe_to_open_position(self,run,cp,account,first,view):
                with self._update() as (_,s,__,___):
                    s.pop("pokemon_reload",None)
                    s.setdefault("station_reset",{})["status"]="CANCELLED_CHANGED"
                return "站位重查條件已改變，保留冷卻，不開啟頁面"
        a = self.events.pokemon_reload(frame1, phase, camp_ready=first.camp)
        b = self.events.pokemon_reload(frame, phase, camp_ready=view.camp)
        if phase == "CAMP" and a.kind == b.kind == "DONE" and first.camp and view.camp:
            stamp = guard.now()
            proof = self.io.evidence(frame, "pokemon-reload-camp")
            with self._update() as (_, current, __, session):
                current.pop("pokemon_reload", None)
                if seek_ack:
                    from sleep_skill_zoom import seek_return
                    seek_return(self,current,session,seek_ack,proof)
                if skill_ack:
                    from sleep_skill_zoom import on_return
                    on_return(self,current,session,skill_ack,proof)
                if seek_ack or skill_ack:
                    for key in ("target_origin","green_edge_link","green_motion_debt","station_watch","last_vertical_path"):
                        current.pop(key,None)
                    self.pending_sweep=self.last_help_sweep=None
                    self.observation_baseline=self._checked_camp=self._capture_reuse_ref=None
                if reload_.get("station"):
                    current.setdefault("station_reset",{}).update(status="RETURNED",after=proof)
                    current.pop("station_watch",None)
                self._mark_camp_return(current, "寶可夢頁面")
                current["camera_return"] = proof
                current["zoom_required"] = True
                current.update(wait_stage={}, intent=None, still=0, unknown=0, last_start=None,
                               position=[0, 0], home_position=None, edges={})
                for track in current["tracks"] + current.get("pending_drops", []):
                    if track.get("state") in ("UNKNOWN", "PENDING", "PRESENT", "SEEN"):
                        track["unlocated"] = True
                for owner in current.get("feet_owners", {}).values():
                    owner["unlocated"] = True
                current.setdefault("pokemon_reload_log", []).append(
                    {"started_at": reload_.get("at"), "camp_at": stamp, "reason": reload_.get("reason"),
                     "before": reload_.get("before"), "evidence": proof})
                current["pokemon_reload_log"] = current["pokemon_reload_log"][-8:]
            self.zoom_pending = True
            self.registrations.clear()
            self.harvest_observation = self.deferred_view = self.recent_view = None
            self.planned_target = self.planned_swipe_view = None
            message = "已從「寶可夢」頁面重新載入營地，舊座標全部作廢；先核對預設鏡頭，再重新辨識掉落物"
            self._record_screen(message + f"，已保存 {proof}")
            if seek_ack:
                import sleep_rebound as bottom
                bottom.log(self,"主動切頁已回營",ack=seek_ack,proof=proof,verified=False)
            return message
        if any(e.kind == "BLOCKED" for e in (a, b)):
            self._halt(frame, "UNKNOWN_SCREEN：寶可夢頁面重新載入途中" + (b if b.kind == "BLOCKED" else a).reason)
        if b.kind == "TAP" and self._same_button(a, b) and b.point:
            nxt = b.next_phase
            before = self.io.evidence(frame, "pokemon-reload-" + phase.lower()) if phase == "OPEN" else reload_.get("before")
            with self._update() as (active, current, owner, session):
                if seek_ack and phase=="OPEN":
                    if current.get("pokemon_reload")!=reload_:
                        return "尋邊校正預約變動，未開頁"
                    if not correction.seek_begin(self,active,current,owner,session,new_pair,first,view):
                        correction.seek_cancel(self,current,session)
                        return "尋邊校正條件改變，未開頁"
                if skill_ack and phase=="OPEN":
                    if (current.get("pokemon_reload")!=reload_ or
                            not correction.begin(self,active,current,owner,session,new_pair,first,view)):
                        current.pop("pokemon_reload",None)
                        return "主技能校正預約變動，未開頁"
                current["pokemon_reload"] = dict(reload_, phase=nxt, before=before)
                current["intent"] = {"kind": "pokemon_reload", "phase": phase, "point": list(b.point), "at": guard.now()}
            try:
                (self.io.tap_native if b.native else self.io.tap)(frame, *b.point)
                self.own_transition_pending = True
            except Exception as exc:
                if not getattr(exc, "input_not_sent", False):
                    raise
                with self._update() as (_, current, __, session):
                    if seek_ack and phase=="OPEN":
                        current.pop("pokemon_reload",None)
                        current["seek_zoom"]["state"]="CANCELLED"
                        session["skill_zoom_visit"]["state"]="CANCELLED"
                    elif skill_ack and phase=="OPEN":
                        current.pop("pokemon_reload",None)
                        current["skill_zoom"]["state"]="CANCELLED"
                        session["skill_zoom_visit"]["state"]="CANCELLED"
                    else:
                        current["pokemon_reload"] = reload_
                    current["intent"] = None
                raise
            if seek_ack:
                import sleep_rebound as bottom
                bottom.log(self,"主動點擊寶可夢入口" if phase=="OPEN" else "已確認寶可夢頁面並點擊返回",
                           ack=seek_ack,serial=self.io.input_serial,stage=phase,
                           cycle=run.get("trigger_count"),laps=run.get("completed_laps"))
            self.io.wait(0.25)
            return "重新載入營地：" + ("點左下角「寶可夢」" if phase == "OPEN" else "從寶可夢頁面返回營地")
        if phase=="OPEN" and seek_ack:
            with self._update() as (_,state,__,session):
                if state.get("pokemon_reload")==reload_:
                    correction.seek_cancel(self,state,session)
            return "尋邊校正未核實唯一按鈕，取消開頁"
        if phase=="OPEN" and skill_ack:
            correction._cancel(self,"按鈕未獨立確認")
            return "主技能校正按鈕未核實，取消本次開頁"
        if phase == "OPEN" and first.camp and view.camp and b.kind == "WAIT":
            if reload_.get("camera"):
                return self._bounded_wait(frame, "camera-open", "等待核對寶可夢按鈕")
            # Button not confirmed: abandon this optional aid instead of blocking patrol.
            with self._update() as (_, current, __, ___):
                current.pop("pokemon_reload", None)
            return "未能確認左下角「寶可夢」按鈕，略過本次重新載入，繼續巡場"
        return self._bounded_wait(frame, "pokemon-reload-" + phase.lower(),
                                  "重新載入營地：" + (b.reason or "等待載入"))

    def _record_social_decision(self, visit, first, second, proof, result):
        """Archive the actual confirmed pair after committing the receipt.

        The observation IDs come only from _capture on this visit. This log
        is never read for game decisions, including interruption recovery.
        """
        if not visit or self.social_watch != visit or first is second:
            return
        captures = [(seq, image) for opened, seq, image in self.social_images
                    if opened == visit and (image is first or image is second)]
        if (len(captures) != 2 or captures[0][1] is not first or captures[1][1] is not second
                or not 0 < captures[0][0] < captures[1][0] <= self.capture_number):
            return
        try:
            first_proof = self.io.evidence(first, "social-first-confirmed")
            pair = [{"id":f"{self.token}-{seq}", "evidence":path}
                    for (seq, _),path in zip(captures,(first_proof, proof))]
            self._record_screen("社群決策雙幀 " + json.dumps(
                dict(visit=visit, result=result, observations=pair), ensure_ascii=False))
        except (OSError, guard.GuardError) as exc:
            self._record_screen(f"社群取證未完整，原回執已登記：{exc}")

    def _ticket_visit(self, run, cp, account):
        """Bind a one-use close to the same slot, receipt, worker and visit."""
        receipt = run.get("social_result") or {}
        schedule = account.get("social_schedule", {})
        slot, opened = run.get("social_slot"), cp.get("social_opened_at")
        if (not slot or not opened or cp.get("social_cleanup") or not run.get("social_due")
                or cp.get("social_process") != self.token
                or schedule.get("last_attempt_slot") != slot or schedule.get("result") != "RETURN_PENDING"
                or receipt.get("result") != "REWARD_CONFIRMED" or not receipt.get("evidence")
                or schedule.get("receipt") != receipt):
            return None
        try:
            if not (social.taipei(schedule["last_attempt_at"]) <= social.taipei(opened)
                    <= social.taipei(receipt["at"])):
                return None
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        return dict(process=self.token, slot=slot, opened=opened,
                    receipt=receipt["at"], proof=receipt["evidence"])

    def _close_social_growth(self, frame1, first, frame, view, step, phase):
        """Reserve once per receipt before ADB. Never reopen or complete a visit here."""
        import sleep_social_growth as notice

        def read(run, cp, account, expected_phase):
            if cp.get("social_phase") != expected_phase or self._journalled_sale(account):
                return None
            return notice.visit(run, cp, account, self.token)

        visit = read(*self._state(), phase)
        if (not visit or first.camp or view.camp or frame is frame1 or first is view
                or not step.native or step.next_phase != "CAMP"):
            return self._bounded_wait(frame, "social-" + phase, "社群回營通知缺同訪次回執或獨立雙幀")
        slot = visit["slot"]
        if slot in self._state()[2].get("social_growth_closes", {}):
            return self._bounded_wait(frame, "social-" + phase, "此時段已有回營通知關閉紀錄，禁止重送")
        proof = [self.io.evidence(im, "social-growth") for im in (frame1, frame)]
        reservation = dict(visit, phase=phase, at=guard.now(), proof=proof)
        with self._update() as (run, cp, account, _):
            saved = account.setdefault("social_growth_closes", {})
            if read(run, cp, account, phase) != visit:
                raise FrameChanged("社群回營通知的訪次已改變，未送出")
            if slot in saved:
                duplicate = True
            else:
                duplicate = False
                saved[slot] = reservation
                previous = cp.get("intent")
                intent = dict(kind="social", phase=phase, next="CAMP", point=list(step.point),
                              result=notice.RESULT, slot=slot)
                cp.update(intent=intent, wait_stage={})
        if duplicate:
            return self._bounded_wait(frame, "social-" + phase, "此時段已有回營通知關閉紀錄，禁止重送")

        def fresh(image):
            if image is frame1 or image is frame:
                raise FrameChanged("社群回營通知缺少送出前新圖")
            checked = self.events.social(image, phase, camp_ready=False)
            run, cp, account = self._state()
            if (not self._same_button(step, checked) or read(run, cp, account, phase) != visit
                    or account.get("social_growth_closes", {}).get(slot) != reservation
                    or cp.get("intent") != intent):
                raise FrameChanged("社群回營通知、唯一按鈕或原回執已變動，未送出")
            return checked

        try:
            self.io.exit_page(frame, fresh, android_back=False)
            self.own_transition_pending = True
        except Exception as exc:
            if getattr(exc, "input_not_sent", False):
                with self._update() as (run, cp, account, _):
                    saved = account.get("social_growth_closes", {})
                    if (saved.get(slot) == reservation and cp.get("intent") == intent
                            and read(run, cp, account, phase) == visit):
                        del saved[slot]
                        cp.update(social_phase=phase, intent=previous)
            raise
        with self._update() as (run, cp, account, _):
            if (account.get("social_growth_closes", {}).get(slot) == reservation
                    and cp.get("intent") == intent and cp.get("social_phase") == phase):
                cp["social_phase"] = "CAMP"
        self.io.wait(.25)
        return step.reason

    def _close_research_update(self, frame1, first, frame, view, step, phase):
        """The open list refreshed. Never enter research or settle a receipt here."""
        def visit(run, cp, account):
            schedule = account.get("social_schedule") or {}
            opened, slot = cp.get("social_opened_at"), run.get("social_slot")
            if (not opened or not slot or slot!=schedule.get("last_attempt_slot")
                    or not schedule.get("last_attempt_at") or cp.get("social_phase")!=phase
                    or cp.get("social_process")!=self.token or not run.get("social_due")
                    or cp.get("social_interruption") or run.get("social_interruption")
                    or not (1 <= (schedule.get("attempts") or 0) <= 3)
                    or cp.get("social_ticket_gate") or account.get("active_bag_event_id")
                    or self._journalled_sale(account) or cp.get("pending_sweep")
                    or cp.get("game_reentry") or cp.get("pokemon_reload")
                    or schedule.get("receipt") or run.get("social_result")
                    or not ((phase=="EXIT_PREVIOUS" and cp.get("social_cleanup"))
                            or (phase in ("RESULT","RESULT_RETRY") and not cp.get("social_cleanup")))):
                return None
            try:
                if social.taipei(opened)<social.taipei(schedule["last_attempt_at"]):
                    return None
            except (ValueError,TypeError,KeyError,AttributeError):
                return None
            return {"slot":slot,"opened":opened}

        key = visit(*self._state())
        def hold():
            return self._bounded_wait(frame,"social-"+phase,"社群更新通知缺訪次、獨立雙幀或已登記本次操作")
        if (not key or frame1 is frame or first is view or first.camp or view.camp
                or not step.native or step.next_phase!=phase or not self.io.adapter.landscape
                or (isinstance(frame1,np.ndarray) and np.shares_memory(frame1,frame))):
            return hold()
        field = "social_update_close"
        if (self._state()[1].get(field) or {}).get("visit")==key:
            return hold()
        proof = [self.io.evidence(v,"social-update") for v in (frame1,frame)]
        if not all(proof):
            return hold()
        record = dict(visit=key, at=guard.now(), phase=phase, proof=proof)
        intent = dict(kind="social",phase=phase,next=phase,result=step.result,point=list(step.point))
        with self._update() as (run, cp, account, _):
            prior = cp.get(field)
            previous = cp.get("intent")
            if (visit(run,cp,account)!=key or (prior or {}).get("visit")==key
                    or previous and (previous.get("kind")!="social" or previous.get("next")!=phase)):
                raise FrameChanged("社群更新訪次、登記或前一操作已改變")
            cp[field] = record
            cp.update(intent=intent,wait_stage={})

        def fresh(image):
            if image is frame or image is frame1 or (isinstance(image,np.ndarray) and
                    any(np.shares_memory(image,v) for v in (frame1,frame))):
                raise FrameChanged("社群更新缺少送出前獨立新圖")
            checked = self.events.social(image,phase,camp_ready=False)
            run,cp,account = self._state()
            if (not self._same_button(step,checked) or visit(run,cp,account)!=key
                    or cp.get(field)!=record or cp.get("intent")!=intent):
                raise FrameChanged("社群通知、按鈕或訪次已改變")
            return checked

        try:
            self.io.exit_page(frame,fresh,android_back=False)
            self.own_transition_pending = True
        except Exception as exc:
            if getattr(exc,"input_not_sent",False):
                with self._update() as (run,cp,account,_):
                    if visit(run,cp,account)==key and cp.get(field)==record and cp.get("intent")==intent:
                        if prior is None:
                            cp.pop(field)
                        else:
                            cp[field]=prior
                        cp["intent"]=previous
            raise
        return "已按一次社群更新通知 OK，保留同訪次與原排程，待新畫面核對"

    def _social(self, frame1, first, frame, view, run, cp):
        phase = cp["social_phase"]
        observe_only = phase=="VERIFY_INTERRUPTED"
        read_phase = "RESULT_RETRY" if observe_only else phase
        a = self.events.social(frame1, read_phase, camp_ready=first.camp)
        b = self.events.social(frame, read_phase, camp_ready=view.camp)
        if observe_only and not (a.kind==b.kind=="CONFIRMED" and a.result==b.result and b.result in SOCIAL_RECEIPTS):
            return self._bounded_wait(frame,"social-unconfirmed",
                "本次社群已經進入，仍缺少可核對的研究結果。請在原本已開的結果頁續作")
        if a.kind == b.kind == "DONE" and first.camp and view.camp and (run["social_result"] or cp.get("social_cleanup")):
            with self._update() as (run, cp, __, ___):
                cp.pop("social_cleanup", False)
                self._mark_camp_return(cp, "社群研究")
                cp.update(social_phase="FINISHED", wait_stage={})
                run["social_due"] = False
            return "已從社群研究返回營地，待核對預設鏡頭與中央位置"
        if a.kind == b.kind == "WAIT":
            return self._bounded_wait(frame, "social-" + phase,
                f"社群 {phase} 雙幀皆無有效頁面或操作，未送出輸入：{a.reason}／{b.reason}")
        if (a.kind != b.kind or
                (b.kind == "TAP" and not self._same_button(a, b)) or
                (b.kind == "CONFIRMED" and a.result != b.result)):
            if (a.kind=="CONFIRMED" or b.kind=="CONFIRMED") and self.social_watch:
                self._preserve_social_frames()
            return self._bounded_wait(frame, "social-" + phase,
                f"社群 {phase} 等待雙幀一致，未送出操作：{a.kind}/{a.result}/{a.point} → "
                f"{b.kind}/{b.result}/{b.point}（{b.reason}）")
        if a.kind == b.kind == "CONFIRMED" and b.result in SOCIAL_RECEIPTS and a.result == b.result:
            proof = self.io.evidence(frame, "social-result")
            stamp = guard.now()
            with self._update() as (run, cp, account, _):
                run["social_result"] = {"at": stamp, "result": b.result, "evidence": proof}
                if run.get("social_interruption"):
                    run["social_interruption"].update(verified_at=stamp,resolution=b.result)
                if run.get("social_slot"):
                    social.received(account, run["social_result"])
                if not cp.get("social_opened_at"):
                    # A visit inherited from the cycle-based scheduler has no
                    # reliable entry timestamp. Its observed result is a safe bound.
                    account["last_social_opened_at"] = stamp
                cp.update(social_phase=b.next_phase, latest_evidence=proof, wait_stage={})
            self._record_social_decision(cp.get("social_opened_at"), frame1, frame, proof, b.result)
            self.social_watch = None
            self.social_images = []
            return "好友研究結果已確認：" + b.result
        if b.kind == "TAP" and self._same_button(a, b):
            if b.result == "SOCIAL_UPDATE_NOTICE":
                return self._close_research_update(frame1,first,frame,view,b,phase)
            if b.result == "SOCIAL_GROWTH_168":
                return self._close_social_growth(frame1, first, frame, view, b, phase)
            ticket = b.result == "SOCIAL_TICKET_LIST"
            if ticket:
                visit = self._ticket_visit(run, cp, self._state()[2])
                if (phase != "AFTER_FRIENDSHIP" or not visit or cp.get("social_ticket_gate") != visit
                        or frame1 is frame or first.camp or view.camp or not b.native):
                    return self._bounded_wait(frame, "social-" + phase,
                        "未確認同訪次回執、友誼度提升與獨立清單雙幀，未送出操作")
            entry = (phase, b.next_phase) in (("MENU", "RESULT"), ("RESULT", "RESULT_RETRY"))
            if entry and phase=="RESULT" and any(r["visit"]==cp.get("social_opened_at") for r in cp.get("social_receipts",[])):
                with self._update() as (_,current,__,___):
                    current["social_phase"] = "VERIFY_INTERRUPTED"
                return "先前已觀察到本次的研究結果頁，保留原進度等待核實"
            with self._update() as (_, cp, account, ___):
                if ticket:
                    if (cp.get("social_phase") != phase or cp.get("social_ticket_gate") != visit
                            or self._ticket_visit(run, cp, account) != visit):
                        raise FrameChanged("社群訪次已改變，未送出操作")
                    cp.pop("social_ticket_gate")
                if entry:
                    # Persist before input. An uncertain ADB outcome consumes
                    # this visit; only a verified rejection can roll it back.
                    prior_open, prior_visit = account.get("last_social_opened_at"), cp.get("social_opened_at")
                    account["last_social_opened_at"] = cp["social_opened_at"] = guard.now()
                cp.update(social_phase=b.next_phase, wait_stage={},
                          intent={"kind": "social", "phase": phase, "next": b.next_phase, "point": list(b.point)})
            try:
                if getattr(b, "native", False):
                    # v16d: a main-menu / research button read on the native
                    # emulator screen; re-verify it on a fresh frame and tap natively.
                    def fresh(image, expected=b, read_phase=read_phase):
                        if ticket and (image is frame or image is frame1):
                            raise FrameChanged("食材券清單缺少送出前新畫面")
                        ready = read_phase == "START" and self.vision.inspect(image).camp
                        checked = self.events.social(image, read_phase, camp_ready=ready)
                        if not self._same_button(expected, checked):
                            raise FrameChanged("社群／選單按鈕已變動，未送出操作")
                        return checked
                    self.io.exit_page(frame, fresh, android_back=False)
                else:
                    self.io.tap(frame, *b.point)
                self.own_transition_pending = True
            except Exception as exc:
                if not getattr(exc, "input_not_sent", False):
                    raise
                with self._update() as (current_run, cp, account, ___):
                    if entry:
                        account["last_social_opened_at"], cp["social_opened_at"] = prior_open, prior_visit
                    if ticket and self._ticket_visit(current_run, cp, account) == visit:
                        cp["social_ticket_gate"] = visit
                    cp.update(social_phase=phase, intent=None)
                raise
            if (b.result == "SOCIAL_FRIENDSHIP_DIALOG" and b.native and frame1 is not frame
                    and b.next_phase == "AFTER_FRIENDSHIP" and phase in ("ACK","RETURN","AFTER_FRIENDSHIP")):
                with self._update() as (confirmed_run, current, account, ___):
                    visit = self._ticket_visit(confirmed_run, current, account)
                    if visit and current.get("social_phase") == "AFTER_FRIENDSHIP":
                        current["social_ticket_gate"] = visit
            if entry:
                self.social_watch = self._state()[1].get("social_opened_at")
                self.social_images = []
            self.io.wait(0.25)
            return b.reason
        self._halt(frame, "SOCIAL_UNCONFIRMED：" + b.reason)

    def step(self):
        self._checked_camp = None
        self.deferred_view = None
        self.deferred_reason = ""
        try:
            result = self._step_once()
        except FrameChanged as exc:
            checked, self._checked_camp = self._checked_camp, None
            if (checked and exc.input_not_sent and getattr(exc, "camp_preflight", False)
                    and not getattr(exc, "coordinate_unconfirmed", False)
                    and self.io.input_serial == self.baseline_input_serial == checked[2]):
                self.observation_baseline = checked[:2]
                self.baseline_input_serial = checked[2]
                self.recent_view = None
                self._record_screen("營地操作未送出，改用本步已核對的雙幀末張作為鏡頭比對基準")
            with self._update() as (_, cp, __, ___):
                cp["frame_changes"] = cp.get("frame_changes", 0) + 1
                retries = cp["frame_changes"]
            if getattr(exc, "coordinate_unconfirmed", False):
                self.alignment_failures = getattr(self, "alignment_failures", 0) + 1
                if self.alignment_failures >= ALIGN_FAIL_RECOVER:
                    return self._recover_alignment(str(exc).strip())
            else:
                self.alignment_failures = 0
            self.io.wait(0.5)
            if retries >= 2 and getattr(exc,"moving_target",None) is not None:
                self.walking_target = exc.moving_target
            if retries >= 3 and not getattr(exc,"camp_preflight",False):
                run = self._state()[0]
                if run.get("social_slot") and run.get("social_due") and self.latest_observation:
                    self._halt(self.latest_observation[0], "STALE_FRAME：社群按鈕連續三次無法核對")
                if self.latest_observation and hasattr(self.io, "evidence"):
                    proof = self.io.evidence(self.latest_observation[0], "stale-rejected")
                    self._record_screen(f"第三次重新定位失敗：{exc}，證據 {proof}")
                raise EngineBlocked("STALE_FRAME：三次重新定位仍無法在輸入前確認畫面") from exc
            detail = str(exc).strip()
            outcome = "本次未送出操作" if exc.input_not_sent else "手勢已送出，結果待核對"
            return f"畫面已變動，{outcome}，重新觀察" + (f"（{detail}）" if detail else "")
        if (self.latest_observation is not None and
                (self.latest_observation[1].camp or self.step_expected_transition or self.own_transition_pending)):
            self.observation_baseline = self.latest_observation
            self.baseline_input_serial = self.latest_input_serial
        if self.cycle_id and self._state()[1].get("frame_changes"):
            with self._update() as (_, cp, __, ___):
                cp["frame_changes"] = 0
        self.alignment_failures = 0
        return result + ("；已保留局部複查：" + self.deferred_reason if self.deferred_reason else "")

    def _recover_alignment(self, detail):
        """v17x (user rule 2026-12-01 15:03, 14:17 live): the planned and fresh
        frames could not be registered for ALIGN_FAIL_RECOVER steps in a row
        (「背景無法對位」 every 5 s for 80 s, then a false 「疑似人工操作」 and a
        final stop). Self-rescue instead: drop every stale reference, pull the
        camera out with Ctrl + mouse wheel (fallback only, cursor on open
        floor), and let the farthest-view check re-anchor the patrol."""
        self.alignment_failures = 0
        self.alignment_recoveries = getattr(self, "alignment_recoveries", 0) + 1
        wheeled = False
        self.registrations.clear()
        self.observation_baseline = None
        self.recent_view = None
        self.zoom_pending = True
        with self._update() as (_, cp, __, ___):
            cp["frame_changes"] = 0
            cp.update(still=0, unknown=0, last_start=None)
            cp.setdefault("alignment_recoveries", []).append({"at": guard.now(), "detail": detail,
                                                              "wheel": wheeled})
            cp["alignment_recoveries"] = cp["alignment_recoveries"][-10:]
        self.io.wait(1.0)
        return "背景無法對位，捨棄舊參考並核對預設鏡頭"

    def _defer_collection(self, frame, view, reason):
        self.deferred_view = view
        self.deferred_reason = reason
        _,cp,_ = self._state()
        hints = [(t.kind,t.label,*t.point) for t in view.targets]
        # Walking helpers are not harvest tasks. Only post-trigger owners or
        # actually observed unresolved objects justify a persistent recheck.
        hints.extend(("feet",owner["label"],*owner["point"]) for owner in cp.get("feet_owners", {}).values())
        x,y = cp["position"]
        world = [[kind,label,round((px-x)/120),round((py-y)/120)] for kind,label,px,py in hints]
        saved = cp.get("deferred_collection", [])
        task_ids = sorted(cp.get("feet_owners", {}))
        task_ids += sorted(item["id"] for item in cp["tracks"] + cp["pending_drops"]
                           if item["kind"] in DROP and item["state"] in ("SEEN", "UNKNOWN", "PRESENT", "PENDING"))
        if any(t["reason"]==reason and (t.get("task_ids")==task_ids if task_ids else t["area"]==world) for t in saved):
            return
        evidence = self.io.evidence(frame,"revisit-camp")
        with self._update() as (_, current, __, ___):
            current["deferred_collection"] = [*current.get("deferred_collection",[])[-11:],
                {"at":guard.now(),"reason":reason,"area":world,"source":evidence,"task_ids":task_ids}]

    def _deferred_swipe_allows(self, current, planned, account):
        if self.deferred_view is not planned or not current.camp:
            return False
        if any(not any(self._same_harvest(t,planned,current) == fresh for t in planned.targets)
               for fresh in current.targets if not (fresh.kind=="ingredient" and account.get("cmd_ingredient_blocked"))):
            return False
        if set(self._unresolved(current)) - set(self._unresolved(planned)):
            return False
        return all(any(k==kind and near(point,old,90) for k,old,_ in getattr(planned,"reframe_bubbles",()))
                   for kind,point,_ in getattr(current,"reframe_bubbles",()))

    @staticmethod
    def _hud_row_side(target):
        """v23 (user rule 2026-12-04): which camp HUD row a helper hides behind.

        "down": the lower part of the helper's model lies in the 任務／睡眠票證／
        商店／下一個目標 button row (or below it); "up": the model or its balloon
        reaches the top row (卡比獸能量列、研究階級、相機鈕). Native pixels."""
        if target.kind not in BODY:
            return None
        box = getattr(target, "owner_box", None)
        if box:
            (nl, nt), (nr, nb) = geo.to_native(box[:2]), geo.to_native(box[2:])
        else:
            (nl, nt) = (nr, nb) = geo.to_native(target.point)
        x0, y0, x1, y1 = HUD_ROW_BOTTOM
        # A help cue on the flanks may clear the central buttons while every
        # sweep row is already behind the full-width bar. Only request the
        # usual bounded vertical reframe. Never enable a touch here.
        if (target.kind == "help" and box and
                (nb + 8 >= geo.BOTTOM_BAR_TOP - 12 or nb + 8 > geo.SAFE_ZONE_NATIVE["y1"])):
            return "down"
        if nr >= x0 and nl <= x1 and nb >= y0 - 20:
            return "down"
        x0, y0, x1, y1 = HUD_ROW_TOP
        tops = [nt] + ([geo.to_native(target.bubble)[1]] if getattr(target, "bubble", None) else [])
        if nr >= x0 and nl <= x1 and min(tops) <= y1 + 20:
            return "up"
        return None

    @staticmethod
    def _hud_owner(target, view):
        """Geometric evidence only. This record never supplies a touch point."""
        neighbours = [t for t in view.targets if t != target and t.kind in BODY and t.bubble]
        isolated = bool(target.bubble and not any(near(t.bubble, target.bubble, WALKING_ISOLATION_RADIUS)
                                                   for t in neighbours))
        if isolated:
            isolated = not any(not near(point, target.point, 40) and near(point, target.point, WALKING_ISOLATION_RADIUS)
                               for _, point in getattr(view, "helpers", ()))
        apart = bool(target.bubble and all(not near(t.bubble, target.bubble, 60) for t in neighbours))
        peers = [{"label": t.label, "kind": t.kind, "body": list(t.point), "bubble": list(t.bubble)}
                 for t in neighbours if target.bubble and not near(t.point, target.point, 100)
                 and not near(t.bubble, target.bubble, 90)]
        box = getattr(target, "owner_box", None)
        if box and not (box[0] <= target.point[0] <= box[2] and box[1] <= target.point[1] <= box[3]):
            box = None
        return {"label": target.label, "kind": target.kind, "body": list(target.point), "apart": apart,
                "bubble": list(target.bubble) if target.bubble else None, "isolated": isolated, "peers": peers,
                "box": list(box) if box else None}

    def _hud_camera(self, native):
        camera = getattr(self, "camera", None)
        if native is None or camera is None:
            return None, None
        match = camera.measure(native)
        from sleep_camera import aligned
        reference = getattr(camera, "data", {}).get("sha256")
        if not reference or not aligned(match):
            return match, None
        return match, {"reference": reference, "offset": geo.to_virtual((match["dx"], match["dy"]))}

    def _hud_history(self, filename):
        if not filename:
            return None
        prior = self._source_view_cached(filename)
        if prior is not None:
            return prior
        path = guard.run_image(filename)
        if path is None:
            return None
        # A historical inspect must not replace the current lighting, inspection
        # or scene reference. The template arrays can be shared read-only.
        started = time.perf_counter()
        observer = getattr(self, "_hud_history_observer", None)
        if observer is None:
            observer = self._hud_history_observer = copy.copy(self.vision)
            observer._pair_cache = {}
        observer._inspection_view = observer._inspection_key = None
        observer._lighting_reference = observer._scene_reference = None
        observed = observer.history_view(path)
        observer._inspection_view = observer._inspection_key = observer._lighting_reference = None
        self.history_seconds = getattr(self, "history_seconds", 0.0) + time.perf_counter() - started
        if observed is not None:
            self._cache_source_view(path, observed)
        return observed

    def _hud_shift(self, receipt, anchor, view):
        old = receipt.get("camera")
        if anchor and old and old["reference"] == anchor["reference"]:
            return tuple(new - prior for new, prior in zip(anchor["offset"], old["offset"]))
        reference = self._hud_history(receipt.get("source"))
        return self._registered_shift(reference, view) if reference is not None else None

    @staticmethod
    def _hud_boxes_agree(left, right, shift):
        if not left or not right:
            return False
        x, y, r, b = [p + d for p, d in zip(left, (*shift, *shift))]
        xx, yy, rr, bb = right
        if not (xx <= (x + r) / 2 <= rr and yy <= (y + b) / 2 <= bb
                and x <= (xx + rr) / 2 <= r and y <= (yy + bb) / 2 <= b):
            return False
        intersection = max(0, min(r, rr) - max(x, xx)) * max(0, min(b, bb) - max(y, yy))
        union = (r - x) * (b - y) + (rr - xx) * (bb - yy) - intersection
        return union > 0 and intersection >= 0.45 * union

    @staticmethod
    def _hud_matches(owner, other, shift):
        if owner["label"] != other["label"] and "helper" not in (owner["label"], other["label"]):
            return False
        if shift is None:
            return None
        def distance(key):
            if not owner.get(key) or not other.get(key):
                return math.inf
            return math.dist([p + dx for p, dx in zip(owner[key], shift)], other[key])
        body, bubble = distance("body"), distance("bubble")
        if owner.get("isolated") and other.get("isolated"):
            if owner["kind"] == other["kind"] and bubble <= 36 and body <= 160:
                return True
            if owner["label"] == other["label"] and owner["label"] != "helper" and body <= 36:
                return True
            # Different torso tap points after a pose/classification change.
            # The same isolated bubble and mutually overlapping body models are
            # independent observations. They never replace the live touch point.
            if (owner["kind"] == other["kind"] and bubble <= 8
                    and Engine._hud_boxes_agree(owner.get("box"), other.get("box"), shift)):
                return True
        # A walking helper can occupy two far-apart positions over time. Prove
        # separation with a second simultaneously visible body AND its bubble.
        def corroborates(first, second):
            compatible = first["label"] == second["label"] or "helper" in (first["label"], second["label"])
            return compatible and first["kind"] == second["kind"] and all(
                first.get(key) and second.get(key) and near([p + d for p, d in zip(first[key], shift)],
                                                           second[key], tolerance)
                for key, tolerance in (("body", 85), ("bubble", 36)))
        if body > 100 and bubble > 90 and (
                any(corroborates(peer, other) for peer in owner.get("peers", ()))
                or any(corroborates(owner, peer) for peer in other.get("peers", ()))):
            return False
        if (owner["label"] == other["label"] and owner["label"] != "helper"
                and owner["kind"] == other["kind"] and body <= 20 and bubble <= 16
                and owner.get("apart") and other.get("apart")):
            return True
        return None

    @staticmethod
    def _hud_stage_order(stage):
        if stage == "patrol:seek-down":
            return 0
        match = re.fullmatch(r"patrol:lap-(\d+)-(up|down)", stage or "")
        if match:
            return 2 * int(match[1]) - int(match[2] == "up")
        return 2 * LAPS + 1

    @staticmethod
    def _legacy_hud_sources(run, cp):
        """Pair an actual drag with its next result in the same session file/cycle."""
        start = str(run.get("started_at") or "")
        if not start or not run.get("trigger_count"):
            return {}
        bases = (guard.DATA / "runs", guard.DATA.parent / "PMSleep_runs_archive")
        folders = {folder for base in bases if base.resolve() == base
                   for day in base.glob("????-??-??") if day.name >= start[:10] and day.resolve() == day
                   for folder in day.glob("cmd-*") if folder.resolve() == folder}
        # A long-running segment may have started on an earlier calendar day.
        for source in [cp.get("latest_evidence"), *(item.get("source") for item in cp.get("tracks", []))]:
            image = guard.run_image(source)
            if image is not None and image.parent.name == "screenshots":
                folders.add(image.parent.parent)
        result = {}
        pattern = re.compile(rf"第 {int(run['trigger_count'])} 循環・hud-reframe:(up|down)・第 (\d+) 次")
        for folder in folders:
            path = folder / "summary.txt"
            if path.resolve() != path or not path.is_file():
                continue
            pending = stage = None
            try:
                with path.open(encoding="utf-8-sig") as stream:
                    for line in stream:
                        if line[:len(start)] < start:
                            continue
                        patrol = re.search(r"垂直位移 (patrol:(?:seek-down|lap-\d+-(?:up|down))) ", line)
                        if patrol:
                            stage = patrol[1]
                        elif f"循環 {run['trigger_count']}，已完成" in line:
                            delta = datetime.fromisoformat(line.split()[0]) - datetime.fromisoformat(start)
                            stage = "patrol:seek-down" if 0 <= delta.total_seconds() < 10 and "已完成 0/4" in line else None
                        elif "重新初始化起點" in line:
                            stage = None
                        elif "換向（" in line or "立即換邊" in line:
                            turn = re.search(r"第 (\d+) 圈向(上|下)", line)
                            if "尋找起始邊界向下" in line:
                                stage = "patrol:lap-1-up"
                            elif turn:
                                lap = int(turn[1])
                                stage = (f"patrol:lap-{lap}-down" if turn[2] == "上" else
                                         f"patrol:lap-{lap + 1}-up" if lap < LAPS else "return-home")
                            else:
                                stage = None
                        match = pattern.search(line)
                        if pending and match and match[1] == pending[0]:
                            key = f"{match[1]}:{int(match[2])}"
                            # Conflicting segment evidence cannot assign this drag.
                            result[key] = pending[1] if key not in result or result[key] == pending[1] else {}
                        pending = None
                        evidence = re.search(r"垂直位移 hud-reframe:(up|down) .*?前後幀=\[[^,]*?([0-9a-f]{64}\.png)'", line)
                        if evidence:
                            candidate = guard.run_image(folder / "screenshots" / evidence[2])
                            pending = (evidence[1], {"source": str(candidate) if candidate else None,
                                                     "stage": stage})
            except (OSError, ValueError):
                continue
        return result

    def _hud_receipts(self, run, cp, current_stage):
        receipts = cp.get("hud_pan_receipts")
        if receipts is not None:
            return receipts
        totals = {side: run["attempts"].get("hud-reframe:" + side, 0) for side in DIRECTIONS}
        sources = self._legacy_hud_sources(run, cp) if any(totals.values()) else {}
        receipts, stages = {}, {}
        for side, count in totals.items():
            for number in range(1, count + 1):
                key = f"{side}:{number}"
                row = receipts[key] = dict(sources.get(key) or {}, side=side, legacy=True)
                if row.get("stage"):
                    stages[row["stage"]] = stages.get(row["stage"], 0) + 1
        # The old consecutive counter also charged no-path waits. Only a real
        # receipt can prove the stage cap and allow a normal fresh harvest.
        with self._update() as (_, state, __, ___):
            cp["hud_pan_receipts"] = state["hud_pan_receipts"] = receipts
            cp["hud_pan_stage_counts"] = state["hud_pan_stage_counts"] = stages
            if receipts:
                cp["hud_pan_legacy_through"] = state["hud_pan_legacy_through"] = self._hud_stage_order(current_stage)
        return receipts

    def _hud_owner_counts(self, receipts, owner, anchor, view):
        known = possible = 0
        identified = {}
        for key, receipt in receipts.items():
            if receipt.get("source") and "owners" not in receipt and receipt.get("legacy"):
                # Old releases wrote the real pre-swipe frame, but no owner ID.
                # Inspect at most one such image per call, and persist its candidates.
                if not getattr(self, "_hud_decoded_this_step", False):
                    self._hud_decoded_this_step = True
                    owners, camera = [], None
                    historical = self._hud_history(receipt["source"])
                    if historical is not None and historical.camp:
                        owners = [self._hud_owner(t, historical) for t in historical.targets
                                  if self._hud_row_side(t) == receipt["side"]]
                        _, camera = self._hud_camera(historical.image)
                    receipt = receipts[key] = dict(receipt, owners=owners, camera=camera)
                    with self._update() as (_, state, __, ___):
                        state["hud_pan_receipts"][key] = receipt
            candidates = receipt.get("owners") or []
            compatible = [old for old in candidates if old["label"] == owner["label"]
                          or "helper" in (old["label"], owner["label"])]
            if candidates and not compatible:
                continue
            shift = self._hud_shift(receipt, anchor, view) if compatible else None
            comparisons = [self._hud_matches(old, owner, shift) for old in compatible]
            if len(candidates) == 1 and comparisons == [True]:
                known += 1
                if candidates[0]["label"] == "helper" and owner["label"] != "helper":
                    updated = dict(candidates[0], label=owner["label"])
                    identified[key] = dict(receipt, owners=[updated])
            elif not candidates or any(match is not False for match in comparisons):
                possible += 1
        if identified:
            receipts.update(identified)
            with self._update() as (_, state, __, ___):
                state["hud_pan_receipts"].update(identified)
        return known, possible

    @staticmethod
    def _green_retry_right(cp, direction, prefer_right):
        # A patrol and a HUD reframe have independent attempt counters.
        # A still swipe near the opposite end must not bias both to the same strip.
        if cp.get("scene_key") != "greengrass_isle" or cp.get("last_motion") != "NO_MOVEMENT_CONFIRMED":
            return prefer_right
        try:
            (x, y), (other_x, end_y) = cp["last_vertical_path"]
            if (x != other_x or not 0 <= x < VIRTUAL_SIZE_WH[0]
                    or not (0 <= y < VIRTUAL_SIZE_WH[1] and 0 <= end_y < VIRTUAL_SIZE_WH[1])):
                return prefer_right
            if (direction == "down" and y > end_y) or (direction == "up" and y < end_y):
                return x < VIRTUAL_SIZE_WH[0] / 2
        except (KeyError, TypeError, ValueError):
            pass
        return prefer_right

    def _hud_edge_supported(self, cp, side, view):
        # A HUD receipt is only an observation, not proof of its named side.
        # This also filters pre-v33i receipts after a handover.
        if cp.get("scene_key") != "greengrass_isle":
            return True
        if self._scene_key(view) != "greengrass_isle":
            return False
        if self._verified_edge(cp, side):
            return True
        opposite = "up" if side == "down" else "down"
        if self._verified_edge(cp, opposite):
            return False
        if not (cp.get("edge_evidence") or {}).get(side):
            return False
        return self._boundary_view_matches(cp, side, view)

    def _hud_reframe(self, first, frame, view, run, cp, target):
        if not getattr(getattr(self.io, "adapter", None), "landscape", False):
            return None
        side = self._hud_row_side(target)
        model = None
        if not side and getattr(self,"observations",None):
            model = self.observations.lower_pair(self,first,view,target)
            if model:
                side = "down"
        if side is None:
            return None
        edge = cp.get("edges", {}).get(side)
        if edge is not None and abs(cp["position"][1] - edge) <= VERIFIED_EDGE_TOLERANCE:
            return None
        try:
            stage = self._stage(run, cp)[0]
        except (EngineBlocked, KeyError, IndexError, TypeError):
            stage = "return-home"
        total = sum(run["attempts"].get("hud-reframe:" + direction, 0) for direction in DIRECTIONS)
        if total >= HUD_REFRAME_PER_CYCLE:
            return None
        receipts = self._hud_receipts(run, cp, stage)
        stage_count = cp["hud_pan_stage_counts"].get(stage, 0)
        if stage_count >= HUD_REFRAME_PER_STAGE:
            return None
        if self._hud_stage_order(stage) <= cp.get("hud_pan_legacy_through", -1):
            unknown = sum(r.get("legacy", False) and not r.get("stage") for r in receipts.values())
            if stage_count + unknown >= HUD_REFRAME_PER_STAGE:
                return HUD_OWNER_UNCERTAIN
        native_for = getattr(self.io, "native_for", None)
        measured = getattr(view, "_hud_camera_result", None)
        if measured is None:
            measured = self._hud_camera(native_for(frame) if native_for else None)
            view._hud_camera_result = measured
        measurement, camera = measured
        edge_receipt = cp.get("hud_pan_edges", {}).get(side)
        if edge_receipt and self._hud_edge_supported(cp, side, view):
            shift = self._hud_shift(edge_receipt, camera, view)
            if shift is not None and math.hypot(*shift) <= VERIFIED_EDGE_TOLERANCE:
                return None
        owner = self._hud_owner(target, view)
        known, possible = self._hud_owner_counts(receipts, owner, camera, view)
        if known >= HUD_REFRAME_PER_TARGET:
            return None
        if known + possible >= HUD_REFRAME_PER_TARGET:
            return HUD_OWNER_UNCERTAIN
        receipt = {"stage": stage, "side": side, "owners": [owner], "camera": camera}
        key = "hud-reframe:" + side
        if model:
            from sleep_observations import short
            receipt["measured_outline"] = short(model[0])
        self._hud_extended = (view,target,model[0]) if model else None
        try:
            message = self._move(first, frame, view, run, cp, key, side, returning=True, observation_swipe=True,
                                 ignore_hud_target=target, hud_receipt=receipt, hud_measurement=measurement)
        finally:
            self._hud_extended = None
        where = "下方按鈕列" if side == "down" else "上方資訊列"
        goal = "最下方" if side == "down" else "最上方"
        return f"幫手位於{where}，先把地圖拉到{goal}再點氣泡與水平連點：{message}"

    def _reframe_bubble(self, earlier, first, frame, view, run, cp, rank):
        left, top, right, bottom = ACTION_RECT
        w = right-left
        record = cp.get("bubble_reframe", {})
        sites = record.get("sites", [])
        # Older checkpoints recorded only a count, with no object identity.
        # It still counts toward the overall uninterrupted recovery limit.
        consecutive = record.get("consecutive",record.get("count",0))
        stable, options = {}, []
        capped = False
        for kind, center, body in getattr(view,"reframe_bubbles", ()):
            if PRIORITY[kind] != rank:
                continue
            matched = False
            for old in reversed(earlier):
                if not any(k==kind and near(c,center,30) for k,c,_ in getattr(old,"reframe_bubbles",())):
                    continue
                if id(old) not in stable:
                    stable[id(old)] = self._collect_stationary(old,view)
                if stable[id(old)]:
                    matched = True
                    break
            if not matched:
                continue
            nearby = []
            for site in sites:
                if site["kind"] != kind:
                    continue
                projected = self._project_track(site,cp,view)
                if projected is not None and near(projected,center,80):
                    nearby.append((math.dist(projected,center),site))
            site = min(nearby,key=lambda pair:pair[0])[1] if nearby else None
            if site and site["count"] >= 2:
                capped = True
                continue
            options.append((kind,center,body,site))
        if options:
            if consecutive >= 8:
                return self._defer_collection(frame,view,"連續局部調整仍無法確認邊緣氣泡")
            # A long cycle with many edge bubbles must not reach _move's
            # 24-gesture stop for this observation key. Keep the bubble for a
            # later lap instead.
            options = [o for o in options if run["attempts"].get("reframe-bubble-"+o[0], 0) < REFRAME_PANS_PER_CYCLE]
            if not options:
                return self._defer_collection(frame,view,"本循環的邊緣氣泡調整平移已達上限，留待下次巡回")
            # v17z (2026-12-03 03:30 live): after each patrol drag the same edge
            # balloon projected to a new site, so the per-site limit never applied;
            # 20 reframes undid 20 down-drags and lap 1 "down" used all 24 drags.
            # Bound the reframes within one patrol stage as well.
            try:
                stage = self._stage(run, cp)[0]
            except (EngineBlocked, KeyError, IndexError, TypeError):
                stage = None
            per_stage = cp.get("reframe_stage") or {}
            stage_count = per_stage.get("count", 0) if per_stage.get("stage") == stage else 0
            if stage_count >= REFRAME_PANS_PER_STAGE:
                return self._defer_collection(frame,view,"本巡場方向的邊緣氣泡調整平移已達上限，留待下次巡回")
            kind,center,body,site = next((o for o in options if o[3] and o[3]["id"]==record.get("last")), options[0])
            if site is None:
                site = {"id":uuid.uuid4().hex[:8],"kind":kind,"count":0,"source_point":list(center),
                        "source":self.io.evidence(frame,"edge-bubble"),
                        "world":[a-b for a,b in zip(center,cp["position"])]}
            points = [center,body] if body else [center]
            # v25: horizontal map movement is prohibited even if the scene permits it.
            margins = [(top+96-y,"up") for x,y in points] + [(y-bottom+96,"down") for x,y in points]
            distance,direction = max(margins)
            if distance <= 0 and all(top+96 <= y <= bottom-96 for x,y in points):
                return self._defer_collection(frame,view,"邊緣氣泡位於畫面左右邊緣，不作水平拖曳，留待幫手移動後再收")
            if body is None and center[1] > bottom-w*.18:
                # The balloon is visible, but its owner is below the square.
                # Move the camera down even if the balloon is also near a side.
                distance,direction = w*.18,"down"
            message = self._move(first, frame, view, run, cp, "reframe-bubble-"+kind, direction,
                                 distance=max(110,distance), observation_swipe=True, swipe_priority=rank)
            with self._update() as (_, state_cp, __, ___):
                site = dict(site, count=site["count"]+1)
                if state_cp.get("last_motion") == "UNKNOWN":
                    site["unlocated"] = True
                old_sites = state_cp.get("bubble_reframe",{}).get("sites",[])
                state_cp["bubble_reframe"] = {"last":site["id"], "consecutive":consecutive+1,
                    "sites":[saved for saved in old_sites if saved["id"]!=site["id"]] + [site]}
                state_cp["reframe_stage"] = {"stage": stage, "count": stage_count + 1}
            return message
        if capped:
            return self._defer_collection(frame,view,"兩次局部調整後氣泡仍超出採集範圍")
        return None

    def _check_feet(self, first, frame, view, run, cp, account, obstructed):
        before, after = self._feet(first, account), self._feet(view, account)
        if cp.get("feet_owners"):
            resolved, retired, pending = {}, {}, {}
            for owner_id, owner in cp["feet_owners"].items():
                expected = dict(owner, source_point=owner["point"])
                confirmed = before == after == "CLEAR"
                floor_clear = True
                for image in (first, view):
                    point = self._project_track(expected, cp, image)
                    helpers = [p for label,p in getattr(image,"helpers", ()) if label == owner["label"]]
                    if point is None or sum(near(point,p,125) for p in helpers) != 1:
                        confirmed = False
                    floor_clear = floor_clear and point is not None and self._old_feet_clear(owner, point, image)
                if confirmed or floor_clear:
                    resolved[owner_id] = "OWNER_FEET_CLEAR" if confirmed else "OLD_FOOT_REGION_CLEAR"
                elif owner.get("checks", 0) >= 1:
                    # Missing body ownership is not evidence of a missing item.
                    # Another clipped/walking helper must not prevent this
                    # bounded observation task from expiring as UNKNOWN.
                    # Recognised drops keep their independent ledger and budget.
                    retired[owner_id] = dict(owner, status="UNLOCATED_AFTER_RECHECK", result="UNKNOWN")
                else:
                    pending[owner_id] = dict(owner, checks=owner.get("checks", 0) + 1,
                                             last_result="OWNER_MOVED_OR_OCCLUDED")
            with self._update() as (_, state_cp, __, ___):
                state_cp["feet_owners"] = pending
                history = [{"id":key, **owner} for key,owner in retired.items()]
                if history:
                    state_cp["retired_feet"] = [*state_cp.get("retired_feet", [])[-11:], *history][-12:]
                if resolved or retired:
                    # A record can mention owners resolved on different steps.
                    # Retain it only while some referenced task remains active.
                    active = set(pending)
                    active.update(item["id"] for item in state_cp["tracks"] + state_cp["pending_drops"]
                        if item["kind"] in DROP and item["state"] in ("SEEN", "UNKNOWN", "PRESENT", "PENDING"))
                    state_cp["deferred_collection"] = [task for task in state_cp.get("deferred_collection", [])
                        if not task.get("task_ids") or active.intersection(task["task_ids"])]
            if pending:
                return self._defer_collection(frame,view,"幫手已走動，原位置的腳邊待有限複查")
        if before == after == "CLEAR" and not obstructed:
            return None
        if after == "DROPS":
            return self._defer_collection(frame,view,"腳邊仍有掉落物，缺少安全點取條件或已達本物件嘗試上限")
        if before != after or after == "CLEAR":
            return self._defer_collection(frame,view,"腳邊兩張觀察不一致或前次掉落物的位置仍被遮住")
        if cp.get("feet_reframe"):
            return self._defer_collection(frame,view,"調整視角後仍有局部遮擋，留待下次巡回")
        helpers = getattr(view,"helpers", ())
        if not helpers:
            return self._defer_collection(frame,view,"目前無法辨識幫手腳邊")
        # feet_reframe is cleared whenever one step sees both feet views clear,
        # so a helper clipped at the screen edge re-armed this pan every other
        # step and undid the patrol direction's progress. Bound it per stage,
        # and stay well below _move's per-cycle 24-gesture halt for this key.
        stage = self._feet_stage(run, cp)
        used = cp.get("feet_pans", {}).get(stage, 0)
        if used >= FEET_PANS_PER_STAGE or run["attempts"].get("recheck-feet", 0) >= FEET_PANS_PER_CYCLE:
            return self._defer_collection(frame,view,"本階段的腳邊複查平移已達上限，留待下次巡回")
        h,w = frame.shape[:2] if isinstance(frame,np.ndarray) else (VIRTUAL_SIZE_WH[1], VIRTUAL_SIZE_WH[0])
        _, (x,y) = max(helpers, key=lambda hpos: abs(hpos[1][1] - h/2))
        dy = y-h/2
        direction = "down" if dy>0 else "up"            # FullScreen: vertical only
        # A single short pan can expose a clipped helper. This is never a
        # patrol-stage swipe or permission to tap a projected point.
        message = self._move(first, frame, view, run, cp, "recheck-feet", direction,
                             distance=165, observation_swipe=True)
        with self._update() as (_, cp, __, ___):
            cp["feet_reframe"] = True
            # Only the current stage is kept, so this record stays bounded.
            cp["feet_pans"] = {stage: cp.get("feet_pans", {}).get(stage, 0) + 1}
        return message

    def _feet_stage(self, run, cp):
        if run["completed_laps"] >= LAPS:
            return "home"
        try:
            return self._stage(run, cp)[0]
        except EngineBlocked:
            return "unknown"

    @staticmethod
    def _old_feet_clear(owner, projected, view):
        box = owner.get("foot_box")
        floor = getattr(view, "visible_floor", None)
        image = getattr(view, "image", None)
        if not box or floor is None or image is None:
            return False
        dx, dy = (a-b for a,b in zip(projected, owner["point"]))
        native_box = (box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy)
        if any(native_box[0] <= t.point[0] < native_box[2] and native_box[1] <= t.point[1] < native_box[3]
               for t in (*view.targets, *getattr(view, "observed_drops", ())) if t.kind in DROP):
            return False
        scale = image.shape[1] / VIRTUAL_SIZE_WH[0]
        left, top, right, bottom = (round(v*scale) for v in native_box)
        if not (0 <= left < right <= floor.shape[1] and 0 <= top < bottom <= floor.shape[0]):
            return False
        visible = floor[top:bottom, left:right] > 0
        if visible.mean() < .96:
            return False
        # No object-sized unexplained hole may hide in the mostly visible ROI.
        holes = np.pad((~visible).astype(np.uint8), 1)
        return cv2.distanceTransform(holes, cv2.DIST_L2, 3).max() < 3

    def _step_once(self):
        if not self.cycle_id:
            return self.start()
        run, cp, account = self._state()
        if cp.get("manual_recovery", {}).get("phase") not in (None, "COMPLETED", "RESUMED", "EXPLICIT_RESUME"):
            raise EngineBlocked("MANUAL_RECOVERY_ACTIVE：人工等待或恢復尚未完成，禁止巡場輸入")
        if run.get("cmd_owner") != self.token:
            raise EngineBlocked("LOCK_HELD：工作階段擁有權已改變")
        now = guard.now()
        schedule = account.get("social_schedule", {})
        if "social_schedule" in account and schedule.get("pending_slot") != social.due(schedule, now):
            with self._update() as (_, __, owner, ___):
                social.tick(owner, now)
        self.step_expected_transition = self._expected_transition(cp, account)
        sale_active_fast = any(
            account.get("bag_events", {}).get(account.get(k) or "", {}).get("sale_phase") not in (None, "DISMISS")
            for k in ("active_bag_event_id", "cmd_ingredient_blocked")
        )
        observed_at, frame1, first = self._first_observation()
        field_book = getattr(self,"observations",None)
        if field_book and not sale_active_fast and not self.pending_sweep and not self.skill_return:
            observed_start = time.perf_counter()
            field_book.field(first, None if self.zoom_pending else getattr(self,"camera",None), self.cycle_id)
            self.vision_seconds += time.perf_counter() - observed_start
        pair_gap = 0.15 if sale_active_fast else 0.30
        self.io.wait(max(0, pair_gap - (time.monotonic() - observed_at)))
        frame, view = self._capture_with_reuse(first if first.camp else None)
        if field_book:
            field_book.pair(first,view)
        if getattr(view, "scene_status", None) == "UNSUPPORTED_CAMP_SCENE":
            from sleep_field import observation_only
            observation_only(self,frame,view)
            self._halt(frame, "UNSUPPORTED_CAMP_SCENE：目前營地地形尚未通過此辨識器校準")
        if getattr(view, "camp", False):
            self.unsupported_zoom_tries = 0
        if first.camp and view.camp and getattr(self, "away_page", None):
            with self._update() as (_, current, __, ___):
                self._mark_camp_return(current, self.away_page)
            cp["zoom_required"] = True
        if not (self.zoom_pending or cp.get("zoom_required")):
            # v16b: right after a game restart the camera sits at the closest zoom and
            # the scene classifier can misread the lighting (17:31: cyan_grass read as
            # canyon). Check the scene once the farthest view is confirmed.
            if cp.get("scene_key") is None and self._scene_key(view):
                # v17: also after an island change during a pause (laps kept).
                with self._update() as (_, current, __, ___):
                    current["scene_key"] = self._scene_key(view)
                    current["scene_verification"] = {"expected": current["scene_key"],
                                                     "observed": current["scene_key"], "result": "AFTER_CAMERA_CHECK"}
                cp["scene_key"] = self._scene_key(view)
            if self._guard_scene(cp, view):
                return f"已辨識目前地圖為 {cp['scene_key']}，先核對預設鏡頭並重新定位起點"
        if not self.step_expected_transition:
            if not self._guard_patrol_pair(frame1, first, frame, view):
                return "雙列後三幀分散地標均未移動，本步不觸控，重新觀察"
            if (self.observation_baseline and self.observation_baseline[1].camp and not first.camp and not view.camp):
                a, b = [self._notice(f, outside_camp=True) for f in (frame1, frame)]
                automatic = a and b and a.result == b.result and b.result in AUTOMATIC_NOTICES
                if not automatic:
                    # v12: Snorlax's rank-up plays a dimmed-camp animation for
                    # ~3 s before its own dialog appears, without any input of
                    # ours. Look (no input) a few seconds for a recognised
                    # automatic game notice before attributing the change to a
                    # person; anything else keeps the original manual wait.
                    seen = self._await_automatic_notice()
                    if not seen:
                        # v12 diagnostics: 2026-11-25 19:54 had no saved image of the
                        # screen that started the manual wait. Keep one (no input).
                        proof = self.io.evidence(frame, "left-camp-before-manual-wait")
                        self._record_screen(f"非營地畫面未辨識為遊戲自動事件，已保存 {proof}")
                        raise HumanIntervention("非預期離開營地主畫面，等待人工操作結束")
                    self.step_expected_transition = True
                    return f"遊戲自動事件（{seen}）的動畫中，未送出操作，等待其確認畫面"
        self.own_transition_pending = False
        # During a journalled sale, the receipt OK and sort OK belong to
        # SaleFlow. A generic dialog handler must never click either first.
        if (getattr(getattr(self.io, "adapter", None), "landscape", False)
                and not cp.get("game_reentry") and not cp.get("screen_recovery")):
            active = next((item for key in ("active_bag_event_id", "cmd_ingredient_blocked")
                           if (item := account.get("bag_events", {}).get(account.get(key), {})).get("sale_phase")
                           not in (None, "DISMISS")), None)
            if active:
                sale_note = self._sale_interruption(frame1, frame, first.camp and view.camp, cp, fast_only=True)
                if sale_note is not None:
                    return sale_note
                if self.sale_flow is None:
                    from sleep_sale_flow import SaleFlow
                    self.sale_flow = SaleFlow(self)
                return self.sale_flow.step(active, frame1, first, frame, view)
        # The generic OK detector also recognises the candy receipt. Preserve
        # title/update/001100 handling while the specific reader owns this page.
        if (getattr(getattr(self.io, "adapter", None), "landscape", False) and Engine._journalled_sale(account)
                or run.get("social_due") and cp.get("social_phase") not in (None, "START", "FINISHED")):
            notice = self._interruptions(frame1, frame, first.camp and view.camp, cp,
                                         allow_generic=False, sale_safe=True)
        else:
            notice = self._interruptions(frame1,frame,first.camp and view.camp,cp)
        if notice is not None:
            return notice
        if cp.get("stop_after_skill"):
            raise SkillFinished("已確認原受阻技能發動，依設定停止巡場")
        if self._expire_bag_blocks(account):
            run, cp, account = self._state()
        bag_events = account.get("bag_events", {})
        pending_sale = next((bag_events[eid] for eid in (account.get("active_bag_event_id"),
                      account.get("cmd_ingredient_blocked")) if bag_events.get(eid,{}).get("sale_phase")),None)
        if cp.get("pokemon_reload", {}).get("camera") and not pending_sale:
            return self._pokemon_reload(frame1, first, frame, view)
        if cp.get("game_reentry",{}).get("phase")=="CAMP":
            return self._reentry_camp(first,frame,view,pending_sale)
        if pending_sale:
            if self.sale_flow is None:
                from sleep_sale_flow import SaleFlow
                self.sale_flow = SaleFlow(self)
            return self.sale_flow.step(pending_sale,frame1,first,frame,view)
        if run["social_due"] and cp["social_phase"] not in ("START", "FINISHED"):
            if cp["social_phase"]=="VERIFY_INTERRUPTED" and first.camp and view.camp:
                if cp.get("social_snapshots"):
                    self._preserve_social_frames()
                    _,cp,_ = self._state()
                if self._receipt_pair(cp):
                    return self._reentry_camp(first,frame,view,None)
            if cp["social_phase"] != "VERIFY_INTERRUPTED" or not (first.camp and view.camp):
                return self._social(frame1, first, frame, view, run, cp)
            if run.get("social_slot"):
                proof = self.io.evidence(frame, "social-unconfirmed-return")
                with self._update() as (current, checkpoint, owner, _):
                    social.fail(owner, guard.now(), "中斷回營後缺少原結果頁證據", proof)
                    current["social_due"] = False
                    checkpoint.update(social_phase="FINISHED", social_opened_at=None)
                    current.pop("social_interruption", None)
                self.social_watch = None
                return "社群回營缺少領取證據，未登記成功，依排程冷卻與次數上限再檢查"
            if run["completed_laps"]==LAPS and first.home and view.home:
                self._halt(frame,"SOCIAL_UNCONFIRMED：本次社群已進入，缺少原結果頁證據，保留巡場進度等待核實")
        if cp.get("pokemon_reload"):
            return self._pokemon_reload(frame1, first, frame, view)
        if not view.camp and not first.camp:
            return self._popup(frame1, frame)
        if not view.camp or not first.camp:
            return self._bounded_wait(frame, "transition", "等待營地轉場穩定")
        if self.skill_return:
            if not self._collect_stationary(first,view):
                return self._bounded_wait(frame,"skill-camera","正在等待營地鏡頭停止移動，再重新定位")
            self._reset_skill_camera()
            return "營地鏡頭已穩定，將以新畫面重新定位"
        if self.pending_sweep:
            return self._pending_sweep(first, frame, view)
        if account.get("banner_recovery"):
            return banner.resume(self,run,cp,account,frame1,first,frame,view)
        if self.zoom_pending or cp.get("zoom_required"):
            return self._confirm_camp_zoom(first, frame, view)
        if account.get("social_schedule", {}).get("receipt") and not cp.get("pokemon_reload"):
            if not self._collect_stationary(first, view):
                return self._bounded_wait(frame, "social-return", "等待社群回營後鏡頭穩定")
            return self._complete_social(frame)
        if cp.get("social_priority_after_sale") and not self._skill_window():
            if not hasattr(getattr(self, "events", None), "social"):
                with self._update() as (_, state_cp, __, ___):
                    state_cp.pop("social_priority_after_sale", None)
                _, cp, _ = self._state()
            elif run.get("social_due") and cp.get("social_phase") == "START":
                with self._update() as (_, state_cp, __, ___):
                    state_cp.pop("social_priority_after_sale", None)
                _, cp, _ = self._state()
                return self._social(frame1, first, frame, view, run, cp)
            if not run.get("social_due") and "social_schedule" in account:
                if not social.ready(account.get("social_schedule", {}), guard.now()):
                    with self._update() as (_, state_cp, __, ___):
                        state_cp.pop("social_priority_after_sale", None)
                    _, cp, _ = self._state()
                else:
                    note = self._social_due(frame1, first, frame, view, account)
                    if note:
                        with self._update() as (_, state_cp, __, ___):
                            state_cp.pop("social_priority_after_sale", None)
                        return note
        if getattr(getattr(self.io, "adapter", None), "landscape", False) and not run.get("social_due"):
            import sleep_field as island
            if island.usable(first,view):
                if cp.get("seek")=="down":
                    from sleep_skill_zoom import propose_seek
                    note=propose_seek(self,run,cp,account,first,frame,view)
                    if note:
                        return note
                reset = island.maybe_reset_position(self,run,cp,account,first,frame,view)
                if reset:
                    return reset
                plan = (None if cp.get("skill_zoom",{}).get("state")=="WAIT_PROTECTION"
                        else island.eligible_zoom(self,run,cp,account,first,view))
                if plan:
                    step = island.zoom_step(self,run,cp,account,first,frame,view,plan)
                    if step:
                        return step
        note = self._offscreen_drops(first, frame, view, cp)
        if note:
            return note
        if cp.get("wait_stage") or cp.get("intent") or view.home and first.home and cp.get("home_position") != cp["position"]:
            with self._update() as (_, current, __, ___):
                current.update(wait_stage={}, intent=None)
                if first.home and view.home:
                    current["home_position"] = list(current["position"])
            _, cp, _ = self._state()
        earlier = [first]
        self._remember_drops(frame1, first)
        self._remember_drops(frame, view)
        if any(task.get("kind") == "sweep_residual" for task in cp.get("deferred_collection", [])):
            # Evidence of a new scan, not a claim that all items disappeared.
            # Any visible items now use the normal pending_drops safeguards.
            with self._update() as (_, current, __, ___):
                tasks = current["deferred_collection"]
                scanned = [dict(task, checked_at=guard.now(), result="RESCANNED_UNCONFIRMED")
                           for task in tasks if task.get("kind") == "sweep_residual"]
                current["sweep_rescans"] = (current.get("sweep_rescans", []) + scanned)[-12:]
                current["deferred_collection"] = [task for task in tasks if task.get("kind") != "sweep_residual"]
        _, cp, account = self._state()
        if cp.get("skill_zoom",{}).get("state")=="WAIT_PROTECTION":
            from sleep_skill_zoom import propose
            note=propose(self,run,cp,account,first,frame,view)
            if note:
                return note
        inside, outside = None, []
        local_rescan = set()
        self._hud_decoded_this_step = False
        prior_ranks = [PRIORITY[t.kind] for t in first.targets if self._eligible(t, run, cp, account, first)]
        prior_ranks.extend(PRIORITY[k] for k in self._unresolved(first))
        prior_ranks.extend(PRIORITY[k] for k,_,__ in getattr(first,"reframe_bubbles", ()))
        recent_rank = min(prior_ranks, default=3)
        best_seen = recent_rank
        saw_candidate = bool(local_rescan) or time.monotonic() < self.camp_hint_until or best_seen < 3
        self.camp_hint_until = 0.0
        followup = self.candy_followup
        if followup and time.monotonic() - followup["at"] > CANDY_FOLLOWUP_SECONDS:
            followup = self.candy_followup = None
        saw_candidate = saw_candidate or bool(followup)
        for observation in range(3):
            eligible = [t for t in view.targets if self._eligible(t, run, cp, account, view)]
            hidden_help = [t for t in eligible if followup and t.kind == "help"
                           and near(t.point, followup["point"], CANDY_FOLLOWUP_RADIUS)]
            if hidden_help:
                # The help bubble that was under the candy bubble: same owner,
                # processed immediately (then its horizontal sweep follows).
                eligible = hidden_help + [t for t in eligible if t not in hidden_help]
                for target in hidden_help:
                    for previous in reversed(earlier):
                        previous_target = self._same_harvest(target, view, previous)
                        if previous_target is not None and self._collect_stationary(previous, view):
                            pan = self._hud_reframe(first, frame, view, run, cp, target)
                            if pan is HUD_OWNER_UNCERTAIN:
                                break
                            if pan:
                                return pan
                            return self._harvest(frame, target, view, previous_target)
            unresolved = self._unresolved(view)
            edges = getattr(view,"reframe_bubbles", ())
            rank = min([PRIORITY[t.kind] for t in eligible] + [PRIORITY[k] for k in unresolved] +
                       [PRIORITY[k] for k,_,__ in edges], default=3)
            best_seen = min(best_seen, rank)
            # Two fresh observations already cover a passing helper. Extra
            # frames need actual harvest evidence; UNKNOWN feet stay UNKNOWN.
            foot_work = bool(cp.get("feet_owners") or first.targets or view.targets or
                             getattr(first,"observed_drops",()) or getattr(view,"observed_drops",()))
            foot_work = foot_work or any(item["kind"] in DROP and
                item["state"] in ("SEEN", "UNKNOWN", "PRESENT", "PENDING") and
                not item.get("superseded_by_spawn") for item in cp["tracks"] + cp["pending_drops"])
            feet = self._feet(view, account)
            # v24l (運行流暢性 O8): 若已執行過腳邊平移（feet_reframe）或本階段／本循環腳邊平移額度已滿，
            # 且目前無氣泡、無掉落物目標、無走動幫手腳邊追蹤、腳邊亦非 DROPS，則僅憑舊 pending_drops
            # 搭配 UNKNOWN 腳邊在額外幀中無法產生動作（_check_feet 必直接延後），避免每步多拍 2 張無效截圖。
            feet_stage = self._feet_stage(run, cp)
            feet_can_pan = (not cp.get("feet_reframe")
                            and cp.get("feet_pans", {}).get(feet_stage, 0) < FEET_PANS_PER_STAGE
                            and run["attempts"].get("recheck-feet", 0) < FEET_PANS_PER_CYCLE)
            feet_needs_extra = bool(
                feet == "DROPS"
                or (feet != "CLEAR" and (cp.get("feet_owners") or (foot_work and feet_can_pan)))
            )
            saw_candidate = saw_candidate or rank < 3 or feet_needs_extra
            motion = {}
            # An intermittent candy/help candidate gets a bounded chance to
            # reappear before processing a lower class. An unresolved visible
            # higher-class bubble always blocks lower-class input.
            for target in eligible:
                if PRIORITY[target.kind] != rank or rank > (best_seen if observation < 2 else recent_rank):
                    continue
                if (self.walking_target and target.kind==self.walking_target.kind and
                        target.label==self.walking_target.label and near(target.point,self.walking_target.point,125)):
                    continue
                for previous in reversed(earlier):
                    # A changing pose moves the safest torso point. Both frames
                    # must still identify the same owner and bubble. Only the
                    # point selected independently on the latest frame is used.
                    previous_target = self._same_harvest(target,view,previous)
                    if previous_target is None:
                        continue
                    if id(previous) not in motion:
                        motion[id(previous)] = self._collect_stationary(previous,view)
                    if motion[id(previous)]:
                        if cp.get("collection_hold"):
                            with self._update() as (_, state_cp, __, ___):
                                state_cp.pop("collection_hold", None)
                        pan = self._hud_reframe(first, frame, view, run, cp, target)
                        if pan is HUD_OWNER_UNCERTAIN:
                            break
                        if pan:
                            return pan
                        return self._harvest(frame, target, view, previous_target)
            if inside is None:
                # Only local recovery needs every old ground image registered.
                # A verified target on this view can be processed immediately.
                inside,outside = self._drop_locations(cp,account,frame,view)
                local_rescan = {item["id"] for item in inside if not item.get("rescan_count")}
                saw_candidate = saw_candidate or bool(local_rescan)
            recent_rank = rank
            if not saw_candidate or observation == 2:
                break
            frame1, first = frame, view
            earlier.append(first)
            frame, view = self._next_frame_with_reuse(0.35, first if first.camp else None)
            if not view.camp:
                return self._bounded_wait(frame, "transition", "採集複查時出現轉場，等待畫面穩定")
            self._remember_drops(frame, view)
            _, cp, account = self._state()
        if followup:
            # Checked on fresh frames: no help bubble under the candy (or it is
            # not yet safely selectable); normal patrol continues.
            self.candy_followup = None
        if rank < 3:
            correction = self._reframe_bubble(earlier, first, frame, view, run, cp, rank)
            if correction:
                return correction
            # v24e/v24f (工作二防漏收): 若無糖果未歸屬氣泡阻擋、且移動中或遠處不可調視角之較高優先氣泡
            # 連續觀察仍無法送點，則優先逐一補收同畫面已穩定確認且遠離局部未歸屬氣泡的殘留掉落物，避免滑走漏收。
            # F.39 keeps a higher-priority edge cue as a hard veto, even for
            # residual drops. Never create an intent that the current frame
            # already rules out. A capped reframe falls through to the usual
            # deferred checks and guarded vertical patrol. The input preflight
            # still vetoes any edge cue that appears after planning.
            edge_veto = any(PRIORITY[k] < 2 for k, _, __ in edges)
            if rank < 2 and "candy" not in unresolved and not edge_veto:
                for drop_target in eligible:
                    if drop_target.kind not in DROP:
                        continue
                    if self._unresolved_near(view, "help", drop_target.point, 350):
                        continue
                    for previous in reversed(earlier):
                        prev_drop = self._same_harvest(drop_target, view, previous)
                        if prev_drop is not None and self._collect_stationary(previous, view):
                            self._drop_fallback_over_walking = True
                            try:
                                return self._harvest(frame, drop_target, view, prev_drop)
                            finally:
                                self._drop_fallback_over_walking = False
            if self.deferred_view is None:
                reason = ("邊緣氣泡仍優先，保留掉落待辦並依原規則核對巡場"
                          if edge_veto and any(t.kind in DROP for t in eligible)
                          else "幫手走動或目標歸屬待確認，留待下次巡回")
                self._defer_collection(frame,view,reason)
        local = banner.begin(self,run,cp,account,frame1,first,frame,view)
        if local:
            return local
        if local_rescan:
            evidence = self.io.evidence(frame, "local-drop-rescan")
            stable = self.vision.motion(first, view, "up") == "NO_MOVEMENT_CONFIRMED"
            absent = set()
            for item in inside:
                if not stable or item["id"] not in local_rescan:
                    continue
                point = self._project_track(item,cp,view)
                if point is not None and all(self._vacated(v,point,item["label"]) and not any(t.kind in DROP and near(point,t.point,28)
                       for t in v.targets) for v in (first,view)):
                    absent.add(item["id"])
            with self._update() as (_, cp, __, ___):
                for item in cp["pending_drops"] + cp["tracks"]:
                    if item["id"] in local_rescan:
                        item.update(rescan_count=1, visibility="UNCONFIRMED", rescan_evidence=evidence)
                        if item["id"] in absent:
                            item.update(state="NO_LONGER_VISIBLE", visibility="GROUND_CLEAR")
            return f"已複查 {len(local_rescan)} 個掉落位置；{len(absent)} 處可見空地，收取結果未確認"
        # A known location that was obscured during its local rescan remains an
        # observation task. Re-examine it after each independent camera view.
        obstructed = False
        newly_clear = set()
        for item in inside:
            if item.get("visibility") != "UNCONFIRMED":
                continue
            point = self._project_track(item, cp, view)
            if (not point or not all(self._vacated(v,point,item["label"]) and not any(
                    t.kind in DROP and near(t.point,point,28) for t in v.targets) for v in (first,view))):
                obstructed = True
            else:
                newly_clear.add(item["id"])
        if newly_clear:
            if self.vision.motion(first,view,"up") != "NO_MOVEMENT_CONFIRMED":
                obstructed = True
            else:
                proof = self.io.evidence(frame, "previous-drop-site-now-visible")
                with self._update() as (_, state_cp, __, ___):
                    for item in state_cp["tracks"] + state_cp["pending_drops"]:
                        if item["id"] in newly_clear:
                            item.update(state="NO_LONGER_VISIBLE", visibility="GROUND_CLEAR", rescan_evidence=proof)
        if outside and rank>=2:
            distance, direction, item_id = min(outside)
            group = [item for _,d,item in outside if d == direction]
            return self._move(first, frame, view, run, cp, "recover-drop:"+item_id, direction,
                              distance=distance, recover_drops=group, observation_swipe=True, swipe_priority=2)
        hold = self._check_feet(first, frame, view, run, cp, account, obstructed)
        if hold:
            return hold
        if self.deferred_view is view and not self._collect_stationary(first,view):
            return self._bounded_wait(frame,"camp-camera","等待營地鏡頭穩定後再選擇安全地面")
        if self.deferred_view is None and (cp.get("collection_hold") or cp.get("feet_reframe") or cp.get("bubble_reframe")):
            with self._update() as (_, state_cp, __, ___):
                state_cp.pop("collection_hold", None)
                state_cp.pop("feet_reframe", None)
                state_cp.pop("bubble_reframe", None)
        if run["social_due"] and cp["social_phase"] == "START":
            return self._social(frame1, first, frame, view, run, cp)
        if not run["social_due"] and "social_schedule" in account and not self._skill_window():
            note = self._social_due(frame1, first, frame, view, account)
            if note:
                return note
        if (first.camp and view.camp and not run["social_due"] and account.get("bag_events")
                and getattr(getattr(self.io, "adapter", None), "landscape", False)
                and not self._skill_window()):
            from sleep_sale_flow import SaleFlow
            stamp = guard.now()
            eid = SaleFlow.due_capacity_recheck(account, stamp)
            if eid and self._collect_stationary(first, view):
                note = SaleFlow.start_capacity_recheck(self, eid, stamp)
                if note:
                    return note
        if run["completed_laps"] == LAPS:
            if cp.get("station_route"):
                import sleep_station_route as stations
                return stations.patrol(self,first,frame,view,run,cp)
            return self._return_home(first, frame, view, run, cp)
        return self._patrol_move(first, frame, view, run, cp)

    def _archive_pan_check(self, label, frames, **facts):
        """Record decision frames after a veto or an observed move. Never synthesize a replacement."""
        if getattr(getattr(self.io, "adapter", None), "landscape", False) is not True:
            return
        note = dict(facts, images=[], complete=False, input_serial=getattr(self.io,"input_serial",None))
        try:
            for im in frames:
                if (not isinstance(im, np.ndarray) or im.shape != (2400,3840,3)
                        or im.dtype != np.uint8):
                    raise ValueError("missing native")
                path = Path(self.io.evidence(im, label))
                if path.stem != guard.digest(path.read_bytes()):
                    raise ValueError("raw digest")
                note["images"].append(str(path))
            note["complete"] = len(set(note["images"])) == len(frames)
        except (OSError, ValueError, cv2.error) as exc:
            note["error"] = type(exc).__name__
        self._record_screen(label+" "+json.dumps(note,ensure_ascii=False,separators=(",",":")))

    def _restore_cross_scale(self, first, frame, view, run, cp, key, direction, *, social=False):
        """Only re-establish Y. Require subsequent real motion before any turn."""
        from sleep_field import cross_scale_origin, _green_stage_open, verify_origin_pair
        link=self._social_origin_candidate if social else cp["green_edge_link"]
        returned=bool(link.get("returned"))
        if social and not returned:
            return None
        if returned:
            from sleep_field import returned_origin_fit,returned_origin_valid
            serial=self.io.input_serial
            fit=returned_origin_fit(self,run,cp,key,direction,first,frame,view,social=social)
        else:
            fit=cross_scale_origin(self,run,cp,key,direction,first,frame,view)
        if not fit:
            return None
        dy=fit["dy"]*geo.VIRTUAL_SCALE[1]
        if (dy if direction=="up" else -dy)<-VERIFIED_EDGE_TOLERANCE:
            return None
        before=first._source_frame()
        if before is None or before is frame:
            return None
        pair=[self.io.evidence(x,"green-cross-origin-"+link["side"]) for x in (before,frame)]
        if not verify_origin_pair(self.io,(before,frame),pair):
            return None
        if social and any(p in (link["source"],fit["camp"],link["returned"]["receipt"]["evidence"])
                          for p in pair):
            return None
        with self._update() as (active,state,account,__):
            if returned and (self.io.input_serial!=serial or fit.get("serial")!=serial
                    or not returned_origin_valid(self,active,state,account,self.camera,link,social=social)):
                return None
            if social and (account["social_schedule"]["camp_evidence"]!=fit["camp"]
                           or account["social_schedule"]["last_success_at"]!=fit["completed"]):
                return None
            if (self._stage(active,state)!=(key,direction) or active.get("run_id")!=link["run"]
                    or state.get("scene_key")!="greengrass_isle" or state.get("green_motion_debt")
                    or state.get("green_edge_link")!=(None if social else link)
                    or state.get("camera_key")!=link["current"]
                    or state.get("position")!=cp.get("position") or not _green_stage_open(state)
                    or any(state.get(k) for k in ("edges","seek","zoom_required","game_reentry",
                            "target_origin","pokemon_reload","unknown","intent","pending_sweep"))
                    or self.io.manual_wait or self.zoom_pending):
                return None
            side=link["side"]
            y=state["position"][1]-dy
            state.update(edges={side:y},still=0,last_start=None,last_stage=None)
            state.pop("first_boundary_rebound",None)
            state["green_origin_proof"]=dict(stage=key,side=side,at=guard.now(),
                    evidence=link["source"],frames=pair,fit=fit,edge_y=y,provenance=link)
            state["green_motion_debt"]=dict(stage=key,direction=direction,camera_key=link["current"])
            if not social:
                state.pop("green_edge_link")
        method="社群回營同預設視角" if social else "售後同預設視角" if returned else "跨倍率"
        return (f"萌綠之島{method}雙幀核實原端點 {key}，相對原生 Y {fit['dy']}，"
                "僅重建垂直位置，等待本方向實移，不送點、不計圈")

    def _restore_green_origin(self, first, frame, view, run, cp, key, direction):
        """Recover just the opposite edge Y, never pre-transition touch coordinates."""
        from sleep_camera import greengrass_offset
        green = "greengrass_isle"
        camera = getattr(self, "camera", None)
        side = "up" if direction == "down" else "down"
        if getattr(self,"_social_origin_candidate",None):
            # Only one recovery attempt in this worker. A missing, changed or
            # conflicting proof falls back to the normal bounded search.
            try:
                if not cp.get("target_origin") and not cp.get("green_edge_link"):
                    return self._restore_cross_scale(first,frame,view,run,cp,key,direction,social=True)
            finally:
                self._social_origin_candidate=None
        if cp.get("green_edge_link") and not cp.get("target_origin"):
            return self._restore_cross_scale(first,frame,view,run,cp,key,direction)
        origin = cp.get("target_origin") or {}
        source = origin.get("evidence")
        if (cp.get("scene_key") != green or self._scene_key(first) != green or self._scene_key(view) != green
                or not camera or camera.env.get("scene") != green or camera.path.name != cp.get("camera_key")
                or cp.get("zoom_required") or cp.get("seek") or cp.get("intent") or cp.get("unknown")
                or cp.get("pending_sweep") or cp.get("game_reentry") or cp.get("pokemon_reload")
                or getattr(self, "zoom_pending", False) or getattr(self.io,"manual_wait",False)
                or not source or origin.get("stage") != key or origin.get("side") != side
                or source != (cp.get("edge_evidence") or {}).get(side)
                or source != ((cp.get("vertical_calibration") or {}).get(side) or {}).get("evidence")
                or not self._collect_stationary(first,view)):
            return None
        before = getattr(first,"_source_frame",lambda: None)()
        if before is None or before is frame:
            return None
        native_pair = self.io.native_for(before), self.io.native_for(frame)
        offset = greengrass_offset(camera, source, *native_pair)
        if not offset and getattr(view, "_source_frame", lambda: None)() is frame:
            from sleep_field import local_edge_pair
            offset = local_edge_pair(self, cp, side, first, view, stage_run=run)
        if not offset:
            self._archive_pan_check("ORIGIN_UNVERIFIED", native_pair, stage=key, side=side,
                                    camera_key=camera.path.name, reference=source)
            return None
        dy = offset["dy"] * geo.VIRTUAL_SCALE[1]
        if (dy if side == "down" else -dy) < -VERIFIED_EDGE_TOLERANCE:
            return None
        proofs = [self.io.evidence(im,"green-origin-"+side) for im in (before,frame)]
        bridge = offset.get("method") == "green_same_scale_origin"
        if bridge:
            from sleep_field import _green_stage_open, verify_origin_pair
            if not verify_origin_pair(self.io,(before,frame),proofs):
                return None
        with self._update() as (active, state, _, __):
            if (self._stage(active,state) != (key,direction) or state.get("target_origin") != origin
                    or state.get("position") != cp.get("position") or state.get("intent")
                    or state.get("edges") or state.get("zoom_required")):
                return None
            if bridge:
                route=offset["route"]
                if (active.get("run_id")!=route["run"] or active.get("status")!="ACTIVE"
                        or route["stage"]!=key or route["origin_at"]!=origin.get("at")
                        or state.get("camera_key")!=offset["key"] or not _green_stage_open(state)
                        or self.io.manual_wait or self.zoom_pending or self.skill_return or self.pending_sweep
                        or any(state.get(k) for k in ("seek","unknown","pending_sweep","game_reentry",
                                "pokemon_reload","green_edge_link","green_motion_debt"))
                        or any(state.get(k)!=cp.get(k) for k in ("scene_key","field_binding","last_motion",
                              "island_observations","vertical_calibration","edge_evidence"))):
                    return None
                state["green_motion_debt"]=dict(stage=key,direction=direction,camera_key=offset["key"])
            edge = state["position"][1] - dy
            state.update(edges={side:edge}, still=0, last_start=None, last_stage=None)
            state.pop("first_boundary_rebound",None)
            state["green_origin_proof"] = dict(stage=key, side=side, at=guard.now(), evidence=source,
                                               frames=proofs, fit=offset, edge_y=edge)
        if bridge:
            return (f"萌綠之島同倍率雙路核實起點 {key}，相對原生 Y {offset['dy']}，"
                    "只重建對側位置，待本方向實移，未送操作、未換向或計圈")
        return (f"萌綠之島雙幀核實本方向起點 {key}，相對原生 Y {offset['dy']}，"
                "只重建對端垂直位置，未送操作、未換向或計圈")

    def _patrol_move(self, first, frame, view, run, cp):
        if (getattr(getattr(self.io,"adapter",None),"landscape",False)
                and (getattr(self,"observations",None) is not None or "station_route" in cp)):
            import sleep_station_route as stations
            return stations.patrol(self,first,frame,view,run,cp)
        key, direction = self._stage(run, cp)
        if (direction=="up" and not cp.get("seek") and cp.get("scene_key")=="greengrass_isle"
                and cp.get("target_origin") and (cp.get("start_reinits") or run.get("stage_recovery_history"))
                and not self._crossed_from_opposite(cp,direction)):
            from sleep_vertical_evidence import stale_start
            mismatch = stale_start(self,run,cp,key,direction)
            if mismatch:
                self._record_screen(f"{key} 已存下緣與同倍率實拍位置矛盾 {mismatch}，撤銷起點，不計圈")
                return self._recover_missing_edge(frame,key)
        if (not cp.get("seek") and getattr(getattr(self.io, "adapter", None), "landscape", False)
                and ("down" if direction == "up" else "up") not in cp.get("edges", {})
                and not self._target_origin(cp, key, direction)):
            # v26c (22:56:44 live): this pre-move check, not only the end
            # branch, must honour the stage origin after a 寶可夢-page return.
            restored = self._restore_green_origin(first,frame,view,run,cp,key,direction)
            if restored:
                return restored
            return self._recover_missing_edge(frame, key)
        return self._move(first, frame, view, run, cp, key, direction)
