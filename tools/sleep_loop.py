"""Three-lap camp patrol. Android I/O and keyboard ownership belong to the CMD host."""
from __future__ import annotations

import copy
from collections import deque
import json
import math
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import patrol_guard as guard
from sleep_vision import ACTION_RECT, in_action, tappable



# v17q: runtime.json held all 156 cycles since 2026-11-23 (6.6 MB); every state
# read/write (4-10 per step) cost ~0.1-0.4 s, about 2 s of each ~9 s patrol
# step. Only recent cycles stay in the authoritative state; older ones are
# appended unchanged to patrol_data/state/runs_archive/runs-YYYYMM.jsonl.
RUNTIME_KEEP_RUNS = 12


def archive_old_runs(state, keep=(), limit=RUNTIME_KEEP_RUNS, archive_dir=None):
    """Move all but the newest ``limit`` runs (and any run referenced by a
    session, account or device, or named in ``keep``) to monthly JSONL files.
    Returns the number of archived runs."""
    runs = state.get("runs", {})
    if len(runs) <= limit:
        return 0
    referenced = set(keep)
    text = json.dumps({k: state.get(k) for k in ("sessions", "accounts", "devices")}, ensure_ascii=False)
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
    CMD restart, start a fresh 0/3 cycle). None keeps the original P stop.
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


DIRECTIONS = ("up", "right", "down", "left")
NAMES = {"up": "上", "right": "右", "down": "下", "left": "左"}
BODY = {"help", "candy"}
DROP = {"berry", "ingredient"}
PRIORITY = {"candy": 0, "help": 1, "berry": 2, "ingredient": 2}
# v13h (2026-11-26 user correction of the harvest strategy)
SWEEP_DROP_RADIUS = 500        # native px: drops counted as "around this helper"
PENDING_SWEEP_SECONDS = 90.0   # settle + re-locate budget after a main skill
SKILL_DROP_CHECKS = 3          # settled observations before "reliably no drops"
SWEEP_DROP_VIEW_DEPTH = 300    # the area below the body must be inside the red frame
CANDY_FOLLOWUP_SECONDS = 15.0  # look for a help bubble hidden under a candy bubble
CANDY_FOLLOWUP_RADIUS = 260
# LRU sizes for re-projecting unlocated tracks. One cycle can hold a few dozen
# unconfirmed tracks; each cached source view is a few MB (bounded memory).
SOURCE_VIEW_CACHE = 32
REGISTRATION_CACHE = 128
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
# Evidence of a verified edge rebound kept for diagnosis (bounded).
EDGE_REBOUND_RECORDS = 8
SOCIAL_AFTER_SECONDS = 3 * 60 * 60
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
UNSUPPORTED_ZOOM_TRIES = 6
# v17x: consecutive 「背景無法對位」 steps before the self-rescue.
ALIGN_FAIL_RECOVER = 3
# v15 patrol: one valid still drag turns only where this cycle already confirmed
# the same boundary (two still drags) and the tracked position is within this
# many virtual px of it (AGENTS 14.5 as revised 2026-11-28).
VERIFIED_EDGE_TOLERANCE = 40.0
# v16e: our own menu / social pages stay "expected" this long after our last input.
SOCIAL_PAGE_WINDOW_SECONDS = 120.0
# v15: a lap stage that used all 24 drags redoes the start point instead of turning.
START_REINITS_PER_CYCLE = 2
# v17 (2026-11-30): input-free farthest-view check at the start of every lap.
LAP_FAR_CHECK = True
# v17: balloons in native rows hidden by the virtual screen -> reframe hints.
HIDDEN_BAND_BUBBLES = True
# v17d: drops in the hidden native rows -> observed drops (drop recovery pans to them).
HIDDEN_BAND_DROPS = True
# v17f (user rule 2026-11-30 14:18): tap drops outside the virtual screen directly.
OFFSCREEN_DROP_TAPS = True
OFFSCREEN_TAPS_PER_SITE = 2
OFFSCREEN_TAPS_PER_STEP = 10
# v17s: post-help sweep rows below the virtual screen continue in native px.
SWEEP_NATIVE_ROWS = True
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
# 30 minutes. Mandatory farthest-view check afterwards (zoom_required).
MENU_REFRESH_MIN_INTERVAL = 1800.0
SOCIAL_RECEIPTS = {"NO_NEW_RESEARCH","RESEARCH_LIST_VERIFIED","REWARD_CONFIRMED"}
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


def bubble_gone_after(frame, after, center):
    """The tapped balloon's patch no longer shows a balloon in the latest frame."""
    return isinstance(after, np.ndarray) and bubble_patch_cleared(frame, (after,), center)


def bubble_patch_cleared(frame, afters, center):
    """Check that the original white bubble interior cleared in both captures."""
    if not isinstance(frame, np.ndarray):
        return False
    x, y = center
    radius = max(8, frame.shape[1] // 45)
    roi = np.s_[y-radius:y+radius, x-radius:x+radius]
    before = frame[roi].min(axis=2) > 218
    if before.size == 0 or before.mean() < .15:
        return False
    return all(np.count_nonzero(before & (image[roi].min(axis=2) > 210)) < .28 * before.sum()
               for image in afters)


class Engine:
    """Caller holds both guard.input_locks for start, all steps and suspend."""

    def __init__(self, vision, io, *, state_edit=None, state_read=None,
                 profile=guard.PROFILE, account=guard.ACCOUNT, events=None, clock=time.monotonic, auto_zoom=None):
        self.vision, self.io = vision, io
        if events is None:
            from sleep_events import EventReader
            events = EventReader()
        self.events = events
        base_edit, base_read = state_edit or guard.state_edit, state_read or guard.state_read
        # v17q: time spent on the authoritative state file and on recognition,
        # reported per step in summary.txt (efficiency measurements).
        self.state_seconds = 0.0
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
        self.drop_references = {}
        self.registrations = {}
        self.bubble_clearance = {}
        self.io.before_swipe = self.before_swipe
        self.io.before_harvest = self.before_harvest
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
        self.rank_up_exits = deque()
        self.last_menu_refresh = float("-inf")
        self.pending_sweep = None
        self.candy_followup = None
        self.observation_baseline = None
        self.latest_observation = None
        self.own_transition_pending = False
        self.step_expected_transition = False
        self.baseline_input_serial = getattr(io, "input_serial", None)
        self.latest_input_serial = self.baseline_input_serial

    @property
    def auto_zoom(self):
        return hasattr(self.io, "pinch") if self._auto_zoom is None else bool(self._auto_zoom and hasattr(self.io, "pinch"))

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

    def start(self):
        if self.cycle_id:
            return "循環已啟動"
        self.social_replayed.clear()
        self.recent_view = None
        info = guard.rules()
        if info["sha256"] != self.rules["sha256"]:
            raise EngineBlocked("RULES_CHANGED：請重新啟動 CMD 載入新規則")
        frame, initial = self._capture()
        if getattr(initial, "scene_status", None) == "UNSUPPORTED_CAMP_SCENE":
            raise EngineBlocked("UNSUPPORTED_CAMP_SCENE：目前營地地形尚未通過此辨識器校準，已停止輸入")
        notice = self._notice(frame, outside_camp=not initial.camp)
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
            if not any(s.get("pending_cycle_run") for s in sessions):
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
                if not camp:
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
            params = {**session.get("parameters", {}), "interval_seconds": 0, "laps": 3,
                      "social_after_active_seconds": SOCIAL_AFTER_SECONDS, "social_max_per_launch": 1,
                      "schedule_mode": "continuous", "run_timeout_seconds": None}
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
            # Preserve the original cycle's scene, including UNKNOWN. A fresh
            # camp image must not retroactively validate old patrol evidence.
            cp["scene_key"] = cycle_scene
            observed_scene = self._scene_key(initial)
            cp["scene_verification"] = {"expected":cycle_scene, "observed":observed_scene,
                "result":"MATCH" if cycle_scene and cycle_scene == observed_scene else "UNKNOWN"}
            if self.start_recovery.get("game_reentry"):
                cp["game_reentry"] = dict(self.start_recovery["game_reentry"])
            cp.setdefault("seek", "left" if not (run["completed_laps"] or run["direction_stages"]) else None)
            cp.setdefault("tracks", [])
            cp.setdefault("pending_drops", [])
            cp.setdefault("social_phase", "FINISHED" if run.get("social_result") else "START")
            if (cp.get("social_phase")=="VERIFY_INTERRUPTED" or not run.get("social_result") and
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
            if (getattr(self.io, "pokemon_reload_enabled", False) and camp and run["completed_laps"] == 0
                    and not run["direction_stages"] and not cp.get("pokemon_reload")
                    and self.clock() - self.last_menu_refresh >= MENU_REFRESH_MIN_INTERVAL):
                carried = [t for t in cp["tracks"] if t.get("carried_from") and t["kind"] in DROP
                           and t.get("state") in ("PENDING", "UNKNOWN", "PRESENT")] + list(cp["pending_drops"])
                if carried or cp.get("deferred_collection"):
                    cp["pokemon_reload"] = {"phase": "OPEN", "at": stamp,
                                          "reason": f"上一循環留下 {len(carried)} 個未確認回收的掉落物／"
                                                    f"{len(cp.get('deferred_collection', []))} 處待複查"}
                    self.last_menu_refresh = self.clock()
            if cp.get("manual_recovery") and cp["manual_recovery"].get("phase") != "COMPLETED":
                cp["manual_recovery"].update(phase="EXPLICIT_RESUME", resumed_at=stamp)
            # A user may have panned while execution was suspended. Never carry a
            # first stationary swipe or an old screen/world coordinate across it.
            cp.update(still=0, unknown=0, last_start=None, position=[0, 0], home_position=None,
                      frame_changes=0, edges={}, home_search_index=0)
            cp.pop("home_helper_wait", None)
            # A fully re-verified new segment gets a fresh no-input
            # re-observation budget; drag attempt counters are kept (14.6).
            cp.pop("motion_recovery", None)
            home_note = ""
            old_home = {k: n for k, n in run["attempts"].items() if k.startswith(HOME_KEYS)}
            if run["completed_laps"] == 3 and old_home:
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
        return f"循環 {run['trigger_count']}，已完成 {run['completed_laps']}/3 圈{home_note}"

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
        from the farthest view and the bottom-left start point. Returns True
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
        cp["scene_key"] = current
        if not self.restart_lap_from_start(f"偵測到地圖由 {old} 換成 {current}（人工換島），以新地圖繼續巡場"):
            self.zoom_pending = True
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
            raise EngineBlocked(f"食材包包 {capacity[0]}/{capacity[1]} 仍滿，請手動整理後按 P 核對")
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
                if key == "cmd_ingredient_blocked":
                    event.update(resolution_status="RESOLVED", resolved_at=guard.now())
                    account[key] = None
                elif event.get("sale_phase") == "MANUAL_REQUIRED":
                    event["sale_phase"] = "SKILL"
        raise EngineBlocked(f"已確認食材包包 {capacity[0]}/{capacity[1]}，請返回營地主畫面，再按 P 續作")

    @contextmanager
    def _update(self):
        with self.edit() as state:
            run = state["runs"][self.cycle_id]
            if run.get("cmd_owner") != self.token or run["status"] != "ACTIVE":
                raise EngineBlocked("LOCK_HELD：工作階段擁有權已改變")
            yield run, run["cmd_checkpoint"], state["accounts"][self.account], state["sessions"][self.session_id]

    def suspend(self, reason):
        if self.patrol_since is not None:
            self.patrol_elapsed += self.clock() - self.patrol_since
            self.patrol_since = None
        self.zoom_pending = self.auto_zoom
        self.walking_target = None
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
        with self._update() as (run, cp, _, session):
            if reason == "SKILL_RECOVERED_STOP":
                cp.pop("stop_after_skill", None)
            run.update(status="PAUSED", stop_reason=str(reason), ended_at=guard.now(), cmd_owner=None)
            session.update(status="STOPPED" if stopped else "PAUSED", pause_reason=str(reason), active_run=None)
            cp.update(still=0, unknown=0, last_start=None)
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

    def _capture(self):
        frame = self.io.capture()
        self.captured_at = time.monotonic()
        self.capture_number += 1
        started = time.perf_counter()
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
        self.vision_seconds += time.perf_counter() - started
        self.latest_observation = (frame, view)
        self.latest_input_serial = getattr(self.io, "input_serial", None)
        if self.social_watch and not view.camp:
            self.social_images.append((self.social_watch,self.capture_number,frame))
            self.social_images = self.social_images[-5:]
        return frame, view

    def _background_change(self, before, after):
        reader = getattr(self.vision, "background_change", None)
        return reader(before, after) if reader else {"kind": "UNKNOWN", "shift": None, "scale": None}

    def _guard_geometry(self, before, after):
        if before.camp and after.camp:
            change = self._background_change(before, after)
            if change["kind"] in ("TRANSLATED", "SCALE_CHANGED"):
                raise HumanIntervention("非預期營地鏡頭變化：" + change["kind"])
            return change
        return {"kind": "UNKNOWN"}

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
            return bool(new_input and recent_input or self.skill_return or self._skill_window() or social_open or
                        cp.get("game_reentry") and cp.get("wait_stage", {}).get("count", 0) < 90)
        active_sale = any(account.get("bag_events", {}).get(account.get(k), {}).get("sale_phase")
                          not in (None, "DONE", "MANUAL_REQUIRED", "FINISHED")
                          for k in ("active_bag_event_id", "cmd_ingredient_blocked"))
        return bool(self.own_transition_pending or self.skill_return or self._skill_window() or
                    cp.get("game_reentry") or cp.get("screen_recovery") or active_sale or
                    cp.get("social_phase") not in (None, "START", "FINISHED"))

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

    def enter_manual_wait(self, reason):
        """Keep the same cycle and lock owner; freeze only active patrol time."""
        if self.patrol_since is not None:
            self.patrol_elapsed += self.clock() - self.patrol_since
            self.patrol_since = None
        with self._update() as (_, cp, __, ___):
            cp["manual_recovery"] = {"phase": "WAITING", "reason": str(reason), "at": guard.now()}
            cp.update(position=[0, 0], home_position=None, edges={}, still=0, unknown=0,
                      last_start=None, frame_changes=0, wait_stage={})
            cp.pop("home_helper_wait", None)
            for item in (cp["tracks"] + cp["pending_drops"] + list(cp.get("feet_owners", {}).values()) +
                         cp.get("bubble_reframe", {}).get("sites", [])):
                item["unlocated"] = True
        self.recent_view = self.observation_baseline = None
        self.planned_target = self.planned_swipe_view = self.harvest_observation = None
        self.walking_target = None
        self.skill_started = None
        self.skill_return = False
        self.own_trigger = ""
        self.own_transition_pending = False
        self.registrations.clear()
        self.zoom_pending = self.auto_zoom

    def observe_manual_recovery(self):
        return self._capture()

    def recover_manual_camp(self, first_frame, first_view, frame, view):
        """One verified exit, or camera verification; never harvest/sell/research."""
        if first_view.camp and view.camp:
            change = self._background_change(first_view, view)["kind"]
            if change in ("TRANSLATED", "SCALE_CHANGED"):
                raise HumanIntervention("恢復檢查期間鏡頭仍在移動")
            if change != "STABLE":
                return "UNKNOWN"
            if self.zoom_pending:
                from sleep_zoom import set_far
                set_far(self, first_view, frame, view)
                self.zoom_pending = False
                return "PROGRESS"
            self.observation_baseline = (frame, view)
            return "READY"
        notices = [self._manual_exit(image) for image in (first_frame, frame)]
        a, b = notices
        if (a and b and a.kind == b.kind and a.result == b.result and
                b.kind in ("RECOVER_TAP", "RECOVER_BACK") and b.result not in REENTRY_PAGES and
                (b.kind == "RECOVER_BACK" or self._same_button(a, b))):
            with self._update() as (_, cp, __, ___):
                recovery = cp["manual_recovery"]
                attempts = recovery.setdefault("exit_attempts", {})
                if attempts.get(b.result, 0) >= 2 or sum(attempts.values()) >= 6:
                    raise EngineBlocked("MANUAL_RECOVERY_UNCONFIRMED：安全退出已達有限重試上限")
                attempts[b.result] = attempts.get(b.result, 0) + 1
            self._exit_page(frame, b, self._manual_exit)
            return "PROGRESS"
        return "UNKNOWN"

    def complete_manual_recovery(self):
        if self.zoom_pending or not self.observation_baseline or not self.observation_baseline[1].camp:
            raise EngineBlocked("MANUAL_RECOVERY_UNCONFIRMED：營地與最遠視角尚未確認")
        with self._update() as (_, cp, __, ___):
            cp["manual_recovery"].update(phase="COMPLETED", completed_at=guard.now())
            cp.pop("screen_recovery", None)
            cp["wait_stage"] = {}
        self.own_transition_pending = False
        self.step_expected_transition = False
        self.baseline_input_serial = self.latest_input_serial
        if self.patrol_since is None:
            self.patrol_since = self.clock()

    def _next_frame(self, spacing):
        # Classification and any screenshots written since the previous capture
        # already consumed some or all of the animation interval.
        self.io.wait(max(0, self.captured_at + spacing - time.monotonic()))
        return self._capture()

    def _first_observation(self):
        recent, self.recent_view = self.recent_view, None
        if recent and time.monotonic() - recent[0] <= 3.0:
            return recent
        frame, view = self._capture()
        return self.captured_at, frame, view

    def _halt(self, frame, reason, recovery=None):
        path = self.io.evidence(frame, "blocked")
        with self._update() as (_, cp, _, __):
            cp.update(latest_evidence=path, blocker=reason)
        raise blocked(reason, recovery)

    def _limit_recovery(self, key):
        """Bounded host recovery for a stage that used all 24 drags.

        A camp-return search that still has a fresh search left is resumed
        (start() archives its counters, AGENTS 14.6 patrol counters stay).
        Anything else can only be cleared like a CMD restart: archive this
        unfinished cycle and start a new 0/3 cycle (never marked complete)."""
        if key.startswith(HOME_KEYS):
            run = self._state()[0]
            if len(run.get("home_searches", [])) + 1 < HOME_RETURN_SEARCHES:
                return "resume"
        return "reset_cycle"

    def _state(self):
        state = self.read()
        run = state["runs"][self.cycle_id]
        return run, run["cmd_checkpoint"], state["accounts"][self.account]

    @staticmethod
    def _stage(run, cp):
        if cp["seek"]:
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

    def _source_view(self, filename):
        if not isinstance(filename, (str,Path)) or not filename:
            return None
        path = guard.local_path(filename).resolve()
        if not path.is_relative_to((guard.DATA / "runs").resolve()) or not path.is_file():
            return None
        if path in self.drop_references:
            # LRU: unlocated tracks re-project from their source on every new
            # view. A FIFO of 8 thrashed once a cycle held >8 such sources
            # (each miss = PNG decode + full inspect, ~0.9 s).
            self.drop_references[path] = self.drop_references.pop(path)
        else:
            if len(self.drop_references) >= SOURCE_VIEW_CACHE:
                del self.drop_references[next(iter(self.drop_references))]
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            self.drop_references[path] = self.vision.inspect(image)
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
        native_w = 1220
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

    def _project_track(self, track, cp, view):
        if not track.get("unlocated"):
            return tuple(a+b for a,b in zip(track["world"], cp["position"]))
        reference = self._source_view(track.get("source") or track.get("before"))
        if reference is None:
            return None
        point = self._source_point(track, reference)
        if point is None:
            return None
        shift = self._registered_shift(reference,view)
        return None if shift is None else tuple(a+b for a,b in zip(point,shift))

    def _registered_shift(self, reference, view):
        key = (id(reference), id(view))
        if key in self.registrations:
            self.registrations[key] = self.registrations.pop(key)  # LRU
        else:
            if len(self.registrations) >= REGISTRATION_CACHE:
                del self.registrations[next(iter(self.registrations))]
            self.registrations[key] = reference, view, self.vision.register(reference, view)
        return self.registrations[key][2]

    def _collect_stationary(self, previous, current):
        # A tap requires a live stationary camp, not evidence of an impassable
        # patrol boundary. Fixed terrain may stay put while much of the camp
        # changes colour or helpers walk.
        a,b = getattr(previous,"image",None), getattr(current,"image",None)
        if a is None or b is None or not hasattr(self.vision,"register"):
            return self.vision.motion(previous,current,"up") == "NO_MOVEMENT_CONFIRMED"
        if a.shape != b.shape or np.count_nonzero(cv2.absdiff(a[::3,::3],b[::3,::3]) > 8) < 4:
            return False
        shift = self._registered_shift(previous,current)
        if shift is not None:
            return math.hypot(*shift) <= 4
        return self.vision.motion(previous,current,"up") == "NO_MOVEMENT_CONFIRMED"

    def _same_harvest(self, target, old, new):
        candidate = matching(target,new.targets,body_tolerance=80)
        if candidate and matching(candidate,old.targets,body_tolerance=80) == target:
            return candidate
        if target.kind not in BODY or target.kind in self._unresolved(old) or target.kind in self._unresolved(new):
            return None
        # A walking helper carries its bubble with it. Relax displacement only
        # for a single independently recognised species/balloon on each frame.
        pair = []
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
                return None
            pair.append(local[0])
        previous,current = pair
        if previous!=target or not near(previous.point,current.point,115) or not near(previous.bubble,current.bubble,108):
            return None
        body_delta = tuple(b-a for a,b in zip(previous.point,current.point))
        bubble_delta = tuple(b-a for a,b in zip(previous.bubble,current.bubble))
        return current if near(body_delta,bubble_delta,42) else None

    def _track(self, target, cp, view):
        candidates = [t for t in cp["tracks"] + cp.get("pending_drops", []) if t["kind"] == target.kind
                      and t["label"] == target.label and t["state"] in ("UNKNOWN", "PRESENT", "PENDING", "SEEN")
                      and not t.get("superseded_by_spawn")]
        radius = 125 if target.kind in BODY else 28
        matched = []
        peers = [t for t in view.targets if (t.kind,t.label) == (target.kind,target.label)]
        for t in candidates:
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
                ref = self._source_view(t.get("source") or t.get("before"))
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
                    a,b,c = (Path(p).stat().st_mtime_ns for p in (start,after,later))
                    ordered = a < b < c
                except OSError:
                    pass
            if ordered:
                candidates = [t for t in origin.targets if t.label==track["label"] and t.kind==track["kind"]]
                if track.get("source_point"):
                    candidates = [t for t in candidates if near(t.point,track["source_point"],40)]
                if len(candidates)==1 and all(self._owner_without_bubble(origin,candidates[0],v) for v in ends):
                    proof = (after,later)
            if len(self.bubble_clearance)>=64:
                del self.bubble_clearance[next(iter(self.bubble_clearance))]
            self.bubble_clearance[key] = proof
        return self.bubble_clearance[key]

    def _owner_without_bubble(self, origin, old, view):
        shift = self._registered_shift(origin,view)
        if shift is None or any(t.label==old.label and t.kind==old.kind for t in view.targets):
            return False
        expected = tuple(a+b for a,b in zip(old.point,shift))
        owners = [p for label,p in getattr(view,"helpers",()) if label==old.label and near(p,expected,100)]
        if len(owners)!=1 or old.kind in self._unresolved(view):
            return False
        scale = origin.image.shape[1]/1220
        def white(image, point):
            x,y = (round(v*scale) for v in point)
            if x<10 or y<10 or x>=image.shape[1]-10 or y>=image.shape[0]-10:
                return None
            return image[y-9:y+10,x-9:x+10].min(axis=2)>218
        mask = white(origin.image,old.bubble)
        if mask is None or mask.mean()<.15:
            return False
        anchors = [tuple(b+d for b,d in zip(old.bubble,shift)),
                   tuple(b+d-a for b,d,a in zip(old.bubble,owners[0],old.point))]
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

    def _remember_drops(self, frame, view, *, source=None, spawned=(), skip=None):
        """Observation only. A ledger entry never supplies input coordinates."""
        drops = [t for t in (*view.targets,*getattr(view,"observed_drops",())) if t.kind in DROP and
                 not (skip and t.kind == skip.kind and t.label == skip.label and near(t.point, skip.point, 22))]
        if not view.camp or not drops:
            return
        _, cp, _ = self._state()
        additions = []
        for t in drops:
            track = self._track(t, cp, view)
            if not track or (t in spawned and track["attempts"]):
                additions.append((t, track["id"] if track else None))
        if not additions:
            return
        source = source or self.io.evidence(frame, "ground-drops")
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
        view = self.vision.inspect(fresh_frame)
        if not view.camp:
            self._guard_manual_page(self.planned_swipe_view, fresh_frame, view)
            raise FrameChanged("拖曳前營地已改變，重新觀察")
        self._guard_geometry(self.planned_swipe_view, view)
        run, cp, account = self._state()
        available = any(PRIORITY[t.kind] <= self.swipe_priority and self._eligible(t, run, cp, account, view)
                        for t in view.targets)
        unresolved = any(PRIORITY[k] <= self.swipe_priority for k in self._unresolved(view))
        new_edge = any(PRIORITY[k] < self.swipe_priority for k,_,__ in getattr(view,"reframe_bubbles", ()))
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
            shift = self._registered_shift(self.planned_swipe_view,view)
            if shift is None and static_world(self.planned_swipe_view, view):
                # v17x: few features (e.g. Snorlax filling the view) defeat the
                # registration although nothing moved; identical pixels in the
                # world band are proof enough of a still camera.
                shift = (0.0, 0.0)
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

    def before_harvest(self, before_frame, fresh_frame):
        target = self.planned_target
        if target is None:
            return
        base_frame, old, _, _, _ = self.harvest_observation
        if before_frame is not base_frame:
            raise FrameChanged("採集依據已替換，重新核對")
        view = self.vision.inspect(fresh_frame)
        self._guard_manual_page(old, fresh_frame, view)
        self._guard_geometry(old, view)
        rank = PRIORITY[target.kind]
        current = self._same_harvest(target,old,view) if view.camp else None
        retry_event = getattr(self,"planned_skill_retry",None)
        if retry_event:
            if current is None or not self._same_blocked_helper(current,view,retry_event):
                raise FrameChanged("送出技能重試前，無法再次辨認原受阻幫手")
            rank = -1  # The only authorized target in this step is the original helper.
        higher = [t for t in view.targets if PRIORITY[t.kind] < rank]
        available = False
        if higher:
            run,cp,account = self._state()
            available = any(self._eligible(t,run,cp,account,view) for t in higher)
        # Same decision as before; the detail only names which check failed.
        cause = ("目標無法在新畫面重新對應" if current is None else
                 "營地未確認靜止" if not self._collect_stationary(old,view) else
                 "出現優先度更高的目標" if available else
                 "出現優先度更高且歸屬待確認的氣泡" if any(PRIORITY[k] < rank for k in self._unresolved(view)) else
                 "邊緣出現優先度更高的氣泡" if any(PRIORITY[k] < rank for k,_,__ in getattr(view,"reframe_bubbles", ())) else
                 None)
        if cause:
            self._remember_drops(fresh_frame, view)
            self.recent_view = time.monotonic(), fresh_frame, view
            raise FrameChanged(f"採集前的目標或優先順序改變，先重新核對：{cause}")
        source, track_id = self.harvest_observation[3:]
        touch = current.point
        if self.alternate_touch:
            touch = getattr(current,"alternate",None)
            if not touch or not in_action(touch,8) or not near(touch,target.alternate,10):
                raise FrameChanged("原果實第二處實心果肉無法重新確認")
        if current != target or self.alternate_touch:
            source = self.io.evidence(fresh_frame,"fresh-"+target.kind)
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
                intent.update(point=list(touch),source=source)
                state_cp["latest_evidence"] = source
        self.harvest_observation = fresh_frame,view,current,source,track_id
        return touch

    @staticmethod
    def _unresolved(view):
        return tuple(k for k in getattr(view, "unresolved_bubbles", ()) if k in BODY)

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
                direction = ("right" if dx > 0 else "left") if abs(dx)>abs(dy) else ("down" if dy>0 else "up")
                outside.append((max(abs(dx),abs(dy)),direction,item["id"]))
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

    def _eligible(self, target, run, cp, account, view):
        if not tappable(target.point,8) or target.bubble and not tappable(target.bubble,8):
            return False
        if account.get("cmd_ingredient_blocked") and target.kind == "ingredient":
            return False
        if account.get("active_bag_event_id") and target.kind in BODY:
            event = account.get("bag_events", {}).get(account["active_bag_event_id"], {})
            if event.get("blocked_helper") in (None, target.label):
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
        path = self.io.evidence(frame, "before-" + target.kind)
        with self._update() as (run, cp, account, __):
            event_id = account.get("active_bag_event_id")
            event = account.get("bag_events", {}).get(event_id, {})
            retry = target.kind in BODY and event.get("blocked_helper") == target.label and event.get("available_space")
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
            cp.update(latest_evidence=path, intent={"kind": target.kind, "track": track_id,
                      "point": list(touch), "status": "PLANNED", "at": guard.now()})
        self.planned_target = target
        self.planned_skill_retry = event if retry else None
        self.harvest_observation = frame,before,target,path,track_id
        try:
            self.io.camp_harvest = True
            self.io.tap(frame, *touch)
            frame,before,target,path,_ = self.harvest_observation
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
            raise
        finally:
            self.io.camp_harvest = False
            self.alternate_touch = False
            self.planned_target = None
            self.planned_skill_retry = None
            self.harvest_observation = None
        self.own_trigger = "BODY" if target.kind in BODY else "DROP"
        self.skill_started = time.monotonic() if target.kind in BODY else None
        with self._update() as (_, cp, account, ___):
            cp["intent"]["status"] = "SUBMITTED"
            if retry:
                account["bag_events"][event_id]["skill_retry_status"] = "SUBMITTED"
                cp["retry_event"] = event_id
            else:
                cp.pop("retry_event", None)
        self.io.wait(0.5 if target.kind in BODY else 0.30)
        f1, v1 = self._capture()
        f2, v2 = self._next_frame(0.6 if target.kind in BODY else 0.45)
        status = "UNKNOWN"
        spawned = []
        relocated = None
        if (target.kind in DROP and v2.camp and not matching(target,v2.targets) and
                self._vacated(v2,target.point,target.label) and self._collect_stationary(before,v2) and
                (not v1.camp or matching(target,v1.targets) or not self._vacated(v1,target.point,target.label))):
            # A fruit can still be flying in the first post-input image. Give
            # the newly visible ground one more independent confirmation.
            self._remember_drops(f1,v1,skip=target)
            f1,v1 = f2,v2
            f2,v2 = self._next_frame(.4)
        if v1.camp and v2.camp:
            stationary = self._collect_stationary(before,v2)
            if target.kind in BODY and not stationary:
                self.skill_return = True
            seen = [matching(target, v.targets) is not None for v in (v1, v2)]
            if stationary and all(seen):
                status = "PRESENT"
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
                    new_drops = [t for t in v2.targets if t.kind in DROP and not matching(t, before.targets)
                                 and matching(t, v1.targets) and near(t.point, target.point, 350)]
                    spawned = [t for t in new_drops if self.vision.ground(before, t.point)]
                    owner_still = all(any(label == target.label and near(point, target.point, 45)
                                          for label, point in getattr(v, "helpers", ())) for v in (v1, v2))
                    if not owner_still and target.label == "mew" and hasattr(self.vision, "mew_near"):
                        # A Mew found under its balloon is not a pose-crop
                        # helper; confirm the same body core in both views.
                        owner_still = all(self.vision.mew_near(v, target.point) for v in (v1, v2))
                    cleared = bubble_patch_cleared(frame, (f1, f2), target.bubble)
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
            f3, v3 = self._next_frame(0.8)
            if v3.camp and self._collect_stationary(before, v3):
                same_kind_near = [t for t in v3.targets if t.kind == target.kind and near(t.point, target.point, 260)]
                if matching(target, v2.targets) is not None and matching(target, v3.targets) is not None:
                    status = "PRESENT"
                elif (bubble_patch_cleared(frame, (f1, f2, f3), target.bubble) and not same_kind_near
                        and not any(k == target.kind for k in self._unresolved(v3))):
                    late = [t for t in v3.targets if t.kind in DROP and not matching(t, before.targets)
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
                        x0, y0, x1, y1 = ACTION_RECT
                        bx, by = target.bubble or target.point
                        inside = x0 + 220 <= bx <= x1 - 220 and y0 + 220 <= by <= y1 - 220
                        owner_near = inside and not [t for t in v3.targets if t.kind in BODY
                                                     and near(t.point, target.point, 450)]
                    if late or owner_near:
                        status = "HELP_WITH_DROPS" if late and target.kind == "help" else "BUBBLE_CLEARED"
                        spawned = spawned or late
                f1, v1, f2, v2 = f2, v2, f3, v3
        event = None if v2.camp else self.events.popup(f2, self.own_trigger)
        if event and event.kind == "BAG_B":
            after = "skill_bag_full_user_20261116"
        else:
            after = self.io.evidence(f2, "after-" + target.kind)
        hud_evidence = {"energy_changed": False, "bag_changed": False, "collected": False}
        if target.kind in DROP and hasattr(self.vision, "harvest_hud_evidence"):
            h1 = self.vision.harvest_hud_evidence(frame, f1)
            h2 = self.vision.harvest_hud_evidence(frame, f2)
            hud_evidence = {
                "energy_changed": bool(h1["energy_changed"] or h2["energy_changed"]),
                "bag_changed": bool(h1["bag_changed"] or h2["bag_changed"]),
                "collected": bool(h1["collected"] or h2["collected"]),
            }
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
                track.pop("possible_residual_worlds", None)
            elif target.kind in DROP and status == "UNKNOWN" and v2.camp:
                track["possible_residual_worlds"] = [self._world(t,cp)
                    for t in self._residual_candidates(target,before,v2)]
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
        self._remember_drops(f1, v1, skip=target if target.kind in DROP else None)
        if status != "UNKNOWN" and v2.camp:
            self.recent_view = self.captured_at, f2, v2
        suffix = ""
        if target.kind == "help" and status != "PRESENT" and hasattr(self.io, "sweep") and not (
                event and event.kind == "BAG_B"):
            triggered = status in ("HELP_WITH_DROPS", "BUBBLE_CLEARED") or bubble_gone_after(frame, f2, target.bubble)
            # v13h (2026-11-26 user correction): the sweep is the primary first
            # collection after every triggered help bubble and is never decided
            # by how many drops were recognised (normal help can carry a large
            # backlog after a first start, a pause, a stop or a Reset).
            #   * no main skill (camp visible, camera still): sweep now;
            #   * main skill (cut-in screen or the camera moved): wait until the
            #     animation and camera settle, re-locate the helper, then sweep
            #     when drops are present (a dropping skill always drops many);
            #     no sweep only when two settled checks reliably show none.
            if triggered and (self.skill_return or not v2.camp):
                self.pending_sweep = {"label": target.label, "point": list(target.point), "view": v2,
                                      "at": time.monotonic(), "skill": True, "checks": 0}
                suffix += "；已發動主技能，等動畫與鏡頭穩定、重新定位幫手並檢查掉落物後再水平連點"
            elif triggered and self._collect_stationary(before, v2):
                suffix += "；" + self._sweep(f2, v2, target.label, target.point)
            elif triggered:
                self.pending_sweep = {"label": target.label, "point": list(target.point), "view": v2,
                                      "at": time.monotonic(), "skill": False, "checks": 0}
                suffix += "；畫面仍在變動，穩定並重新定位幫手後一定水平連點"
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
        return f"{target.kind} {target.label} 已送出單次點擊；結果 {status}{suffix}"

    def _move(self, first, frame, view, run, cp, key, direction, *, returning=False, distance=None, interior=False,
              recover_drops=(), observation_swipe=False, swipe_priority=3):
        count = run["attempts"].get(key, 0)
        if count >= 24:
            if key.startswith("patrol:lap-") and self._restart_from_start(frame, key):
                return (f"{key} 已達 24 次拖曳仍未確認邊界：不轉向，改為重新初始化起點"
                        f"（拉到最遠、找左下角）後重新開始本圈")
            self._halt(frame, f"BOUNDARY_UNCONFIRMED：{key} 已達 24 次拖曳", self._limit_recovery(key))
        path = None
        same_stage = cp.get("last_stage") == key
        corridor_view = view
        if getattr(first, "ground_mask", None) is not None and getattr(view, "ground_mask", None) is not None:
            corridor_view = replace(view, ground_mask=np.bitwise_and(first.ground_mask, view.ground_mask))
        for offset in range(5):
            alternate = (count + offset) % 5
            candidate = self.vision.drag(corridor_view, direction, alternate)
            if (not candidate or not clear_path(self.vision, first, candidate) or not clear_path(self.vision, view, candidate)
                    or same_stage and cp.get("still") and cp.get("last_start") and near(candidate[0], cp["last_start"], 24)):
                continue
            if distance is not None:
                # A return to a landmark is not a boundary trial. Approach it
                # using a fraction of the observed pixels-to-swipe ratio.
                gain = cp.get("pan_gain", {}).get(direction, 1.0)
                length = math.dist(*candidate)
                wanted = max(68, .80 * distance / gain)
                fraction = min(1.0, wanted / length)
                a, b = candidate
                candidate = (a, tuple(round(x + (y-x) * fraction) for x,y in zip(a,b)))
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
        with self._update() as (run, cp, _, __):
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
        self.dispatched_path = None
        self.swipe_avoid_start = prior_start if same_stage and prior_still else None
        try:
            planned_path = path
            self.io.swipe(frame, *path[0], *path[1], 700)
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
            self.planned_swipe_view = None
            self.observation_swipe = False
            self.swipe_priority = 3
            self.dispatched_path = None
            self.swipe_avoid_start = None
        self.own_trigger = "PATROL"
        self.walking_target = None
        self.skill_started = None
        self.io.wait(0.45)
        after, next_view = self._capture()
        motion = self.vision.motion(view, next_view, direction) if next_view.camp else "UNKNOWN"
        early_frame, early_view = after, next_view
        reobserved = False
        if motion == "UNKNOWN" and next_view.camp:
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
        rebound = None
        rebound_reader = getattr(self.vision, "edge_rebound", None)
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
        shift = getattr(self.vision, "last_shift", None) if motion == "MOVED" else None
        evidence = self.io.evidence(after, "boundary-" + direction) if motion != "MOVED" else None
        diagnostic = None
        if motion == "UNKNOWN":
            diagnostic = {"stage": key, "attempt": count + 1, "gesture": path, "at": guard.now(),
                          "before": self.io.evidence(frame, "before-motion-" + direction), "after": evidence}
            if reobserved:
                diagnostic["early_after"] = self.io.evidence(early_frame, "early-motion-" + direction)
        with self._update() as (run, cp, _, __):
            cp.update(last_motion=motion, last_start=list(path[0]), intent=None)
            if interior and motion != "MOVED":
                # End this exploratory route. One still gesture does not prove
                # a boundary, and a failed registration does not prove motion.
                cp["home_interior_closed"] = True
            if evidence:
                cp["latest_evidence"] = evidence
            if motion == "UNKNOWN":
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
                cp.update(edges={}, home_search_index=0)
            elif motion == "MOVED":
                cp.update(still=0, unknown=0)
                cp.pop("home_helper_wait", None)
                if shift is not None:
                    cp["position"] = [float(x + dx) for x, dx in zip(cp["position"], shift)]
                    gain = math.hypot(*shift) / math.dist(*path)
                    if .55 <= gain <= 2.0:
                        cp.setdefault("pan_gain", {})[direction] = gain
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
                if recover_drops or observation_swipe:
                    cp["still"] = 0
                elif prior_still == 0:
                    cp["first_boundary_evidence"] = evidence
                    cp["first_boundary_rebound"] = rebound is not None
                    if not returning and self._verified_edge(cp, direction):
                        # v15 (AGENTS 14.5, the only early turn kept): one valid
                        # still drag at a boundary this cycle already confirmed
                        # with two still drags, position still tracked.
                        self._advance(run, cp, direction, evidence, "one_still_plus_verified_edge")
                elif not returning:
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
            unknown = cp.get("unknown", 0)
        if not next_view.camp:
            return "拖曳後離開營地畫面，保留方向進度並重新辨識"
        if unknown >= 2:
            return self._recover_unknown_motion(key, after)
        if motion != "UNKNOWN" and next_view.camp:
            self.recent_view = self.captured_at, after, next_view
        self._remember_drops(after, next_view, source=evidence)
        note = "・改用同向替代路徑" if variant_used else ""
        if rebound is not None:
            note += "・邊界回彈"
        return f"第 {run['trigger_count']} 循環・{key}・第 {count + 1} 次{note}・{motion}（{run['completed_laps']}/3 圈）"

    def _recover_unknown_motion(self, key, frame):
        """AGENTS 14.6: two consecutive unmeasurable drags stop the movement.

        Diagnose without input: wait, then let the next step take two fresh
        frames, re-verify camp/guards and re-locate everything (all tracks and
        edges were already invalidated). The stage keeps every spent attempt,
        so its 24-drag limit still bounds the search. Only after the bounded
        re-observations for this stage are used does the host get a block."""
        with self._update() as (_, cp, __, ___):
            done = cp.get("motion_recovery", {}).get(key, 0)
            if done < MOTION_RECOVERY_PER_STAGE:
                cp.setdefault("motion_recovery", {})[key] = done + 1
                cp.update(unknown=0, still=0, last_start=None)
        if done >= MOTION_RECOVERY_PER_STAGE:
            self._halt(frame, f"BOUNDARY_UNCONFIRMED：相鄰兩次拖曳均無法可靠估算位移（{key} 已停止拖曳並重新觀察 "
                              f"{MOTION_RECOVERY_PER_STAGE} 次）", "resume")
        self.recent_view = None
        self.io.wait(MOTION_RECOVERY_WAIT)
        return (f"相鄰兩次拖曳無法可靠估算位移：停止拖曳，未送出操作，以新畫面重新定位後接續 {key}"
                f"（本方向第 {done + 1}/{MOTION_RECOVERY_PER_STAGE} 次）")

    @staticmethod
    def _verified_edge(cp, direction):
        """A boundary recorded earlier in this cycle by two valid still drags
        (``edges`` is cleared whenever motion becomes unmeasurable), and the
        camera is back at that position along the same axis."""
        edge = cp.get("edges", {}).get(direction)
        if edge is None:
            return False
        axis = 0 if direction in ("left", "right") else 1
        return abs(cp["position"][axis] - edge) <= VERIFIED_EDGE_TOLERANCE

    def _lap_far_check(self, run, cp, frame, view):
        """v17 (user rule 2026-11-30): once at the start of every lap (at the
        start point, before the lap's first "up" drag) verify without input
        that the camera is still at the farthest view. Zoomed in -> zoom out
        first (Ctrl + wheel or pinch), then the lap starts. The first lap's
        start frame is the same-place reference for later laps."""
        lap = run["completed_laps"] + 1
        if lap > 3 or any(s["lap"] == lap for s in run["direction_stages"]):
            return None
        if run["attempts"].get(f"patrol:lap-{lap}-{DIRECTIONS[0]}"):
            return None
        marker = [self.cycle_id, lap]
        if cp.get("lap_far_checked") == marker:
            return None
        from sleep_zoom import lap_far_status
        reference = cp.get("lap_far_reference")
        status, scale = lap_far_status(self, frame, view, reference) if reference else ("NO_REFERENCE", None)
        proof = None
        if status in ("NO_REFERENCE",) or (status == "FAR" and lap == 1):
            proof = self.io.evidence(frame, "lap-start-far-reference")
        # v17p (user rule 2026-11-30): background period by local clock
        # (06-16 白天, 16-18 黃昏, 18-06 夜晚; no 凌晨) beside the lighting of the
        # matched panorama; panorama-only islands are marked 未實機驗證.
        from sleep_vision import LIVE_UNVERIFIED_SCENES, time_period
        period = time_period(time.localtime().tm_hour)
        match = getattr(view, "island_match", None)
        island = self._scene_key(view)
        with self._update() as (_, current, __, ___):
            current["lap_far_checked"] = marker
            if proof:
                current["lap_far_reference"] = proof
            current.setdefault("lap_far_checks", []).append(
                {"lap": lap, "status": status, "scale": scale, "at": guard.now(), "period": period,
                 "lighting": match[1] if match else None, "island": island,
                 "verification": "未實機驗證" if island in LIVE_UNVERIFIED_SCENES else None})
            current["lap_far_checks"] = current["lap_far_checks"][-12:]
            if status == "NOT_FAR":
                current["zoom_required"] = True
        if status == "NOT_FAR":
            self.zoom_pending = True
            self._record_screen(f"第 {lap} 圈開始前檢查：鏡頭比起點參考圖近（倍率 {scale:.3f}），先拉回最遠再開始本圈")
            return f"第 {lap} 圈開始前鏡頭不是最遠，先拉回最遠"
        text = {"FAR": f"倍率 {scale:.3f}，維持最遠" if scale is not None else "維持最遠",
                "UNKNOWN": "與參考圖重疊不足，無法量測，維持目前視角",
                "NO_REFERENCE": "已保存本循環起點的最遠參考圖"}[status]
        note = f"；背景時段 {period}" + (f"，全景比對 {match[1]}" if match else "")
        if island in LIVE_UNVERIFIED_SCENES:
            note += f"；{island} 為未實機驗證設定"
        self._record_screen(f"第 {lap} 圈開始前檢查最遠鏡頭：{text}{note}")
        return None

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
        stable = [t for t in getattr(view, "offscreen_drops", ()) if getattr(t, "native", None)]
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
                # v17s: a dithered pile is re-confirmed by its blob, not a sprite.
                self.vision.dithered_drops(native, force=True)
                boxes = getattr(self.vision, "last_dither_boxes", ())
                confirmed += [t.native for t in chosen if t.label == "dithered" and
                              any(l - 10 <= t.native[0] <= r + 10 and u - 10 <= t.native[1] <= b + 10
                                  for l, u, r, b in boxes)]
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
        """v16: farthest zoom first, then the bottom-left start search, then this
        lap from "up". Directions already finished in this lap are redone;
        completed laps are kept. Not counted against START_REINITS_PER_CYCLE."""
        if not self.cycle_id:
            return False
        with self._update() as (run, cp, _, __):
            if run.get("completed_laps", 0) >= 3:
                return False
            lap = run["completed_laps"] + 1
            dropped = [s["direction"] for s in run["direction_stages"] if s["lap"] == lap]
            run["direction_stages"] = [s for s in run["direction_stages"] if s["lap"] != lap]
            for k in [k for k in run["attempts"] if k.startswith(f"patrol:lap-{lap}-") or k.startswith("patrol:seek-")]:
                run["attempts"].pop(k)
            cp.setdefault("reentry_restarts", []).append({"lap": lap, "reason": reason, "at": guard.now(),
                                                          "dropped": dropped})
            cp["reentry_restarts"] = cp["reentry_restarts"][-10:]
            cp.update(seek="left", still=0, unknown=0, last_start=None, last_stage=None, edges={},
                      position=[0, 0], home_position=None, zoom_required=True)
            cp.pop("first_boundary_rebound", None)
        self.zoom_pending = True
        self.recent_view = None
        self.planned_target = self.planned_swipe_view = None
        self._record_screen(f"{reason}：先拉到最遠，再向左、向下找左下角，然後從第 {lap} 圈的「上」開始"
                            f"（本圈已作廢的方向 {dropped or '無'}）")
        return True

    def _restart_from_start(self, frame, key):
        """v15 (user rule): a lap stage that used all 24 drags without a
        confirmed boundary never turns. Redo the start-point initialisation
        (farthest zoom, then left and down boundaries) and restart this lap.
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
            cp.update(seek="left", still=0, unknown=0, last_start=None, last_stage=None, edges={},
                      position=[0, 0], home_position=None, zoom_required=True)
            cp.pop("first_boundary_rebound", None)
        self.zoom_pending = True
        self.recent_view = None
        self.planned_target = self.planned_swipe_view = None
        self._record_screen(f"{key} 已達 24 次拖曳仍未確認邊界，依規則不轉向；重新初始化起點並重新開始第 {lap} 圈"
                            f"（本循環第 {done + 1}/{START_REINITS_PER_CYCLE} 次，證據 {proof}）")
        return True

    @staticmethod
    def _edge(cp, direction):
        axis = 0 if direction in ("left", "right") else 1
        cp.setdefault("edges", {})[direction] = cp["position"][axis]

    @staticmethod
    def _advance(run, cp, direction, evidence, basis="two_valid_still_drags"):
        cp.update(still=0, last_start=None)
        cp.pop("first_boundary_rebound", None)
        Engine._edge(cp, direction)
        if cp["seek"]:
            cp["seek"] = "down" if cp["seek"] == "left" else None
            return
        lap = run["completed_laps"] + 1
        result = {"lap": lap, "direction": direction, "help_checked": True, "candy_checked": True,
                  "boundary_basis": basis, "evidence": [cp["first_boundary_evidence"], evidence]}
        run["direction_stages"].append(result)
        if direction == "left":
            stages = [s["direction"] for s in run["direction_stages"] if s["lap"] == lap]
            if stages != list(DIRECTIONS):
                raise EngineBlocked("巡場方向證據與圈數不一致")
            run["lap_evidence"].append({"lap": lap, "evidence": evidence})
            run["completed_laps"] = lap

    def _complete(self, frame, view):
        self._guard_scene(self._state()[1], view)
        evidence = self.io.evidence(frame, "camp-completed")
        with self._update() as (run, cp, _, session):
            if (run["completed_laps"] != 3 or len(run["lap_evidence"]) != 3
                    or cp.get("social_phase")=="VERIFY_INTERRUPTED"
                    or run["social_due"] and (not run["social_result"] or cp["social_phase"] != "FINISHED")):
                raise EngineBlocked("未達到三圈巡視與好友研究完成條件")
            for lap in (1, 2, 3):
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
        return f"COMPLETED 第 {run['trigger_count']} 循環已完成三圈，下個循環立即開始"

    def _return_home(self, first, frame, view, run, cp):
        if first.home and view.home:
            return self._complete(frame, view)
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
        if goal is not None and near(goal, position, 90):
            with self._update() as (_, current, __, ___):
                current["home_position"] = None
            goal = None
        edges = cp.get("edges", {})
        if goal is None and len(edges) < 4 and not cp.get("home_interior_closed"):
            # Last lap ends down then left. These stage records suggest an
            # inward search direction, even when the coordinate origin was
            # lost. They do not establish the present location or camp return.
            last_stages = [s["direction"] for s in run["direction_stages"] if s["lap"] == 3]
            tried = sum(run["attempts"].get("home-interior:" + d, 0) for d in ("right", "up"))
            if last_stages[-2:] == ["down", "left"] and tried < 8:
                direction = ("right", "up")[tried % 2]
                return self._move(first, frame, view, run, cp, "home-interior:" + direction,
                                  direction, returning=True, interior=True)
        if goal is None and all(d in edges for d in DIRECTIONS):
            # Once near a search point without seeing both subjects, scan
            # adjacent interior views. Coordinates only guide legal gestures.
            offsets = ((.50,.50), (.50,.32), (.70,.50), (.50,.70), (.30,.50),
                       (.32,.32), (.68,.32), (.68,.68), (.32,.68))
            index = cp.get("home_search_index", 0)
            while index < len(offsets):
                fx, fy = offsets[index]
                goal = [edges["right"] + fx * (edges["left"] - edges["right"]),
                        edges["down"] + fy * (edges["up"] - edges["down"])]
                if not near(goal, position, 90):
                    break
                index += 1
            if index != cp.get("home_search_index", 0):
                with self._update() as (_, current, __, ___):
                    current["home_search_index"] = index
            if index == len(offsets):
                self._halt(frame, "CAMP_RETURN_UNCONFIRMED：營地中央及周邊仍未同時定位卡比獸與幫手",
                           self._limit_recovery("home:search"))
        distance = None
        if goal is None:
            # After a pause the old coordinates are invalid. Reacquire each
            # missing axis limit using the usual two verified gestures.
            direction = next(d for d in ("right", "up", "left", "down") if d not in edges)
        else:
            dx, dy = [a - b for a, b in zip(goal, position)]
            if abs(dx) > abs(dy):
                direction, distance = ("left" if dx > 0 else "right"), abs(dx)
            else:
                direction, distance = ("up" if dy > 0 else "down"), abs(dy)
        return self._move(first, frame, view, run, cp, "home:" + direction, direction,
                          returning=True, distance=distance)

    def _bag(self, event, frame):
        from sleep_sale import SALE_QTY
        kind = event.kind[-1]
        stamp = guard.now()
        proof = ("skill_bag_full_user_20261116" if kind == "B" else self.io.evidence(frame, "bag-full-a"))
        with self._update() as (_, cp, account, __):
            events = account.setdefault("bag_events", {})
            key = "active_bag_event_id" if kind == "B" else "cmd_ingredient_blocked"
            event_id = account.get(key)
            if event_id and event_id not in events:
                raise EngineBlocked("現有背包事件無法核對，請先檢查事件索引")
            if not event_id:
                event_id = kind + "-" + uuid.uuid4().hex[:10]
                events[event_id] = {"event_id": event_id, "kind": kind, "opened_at": stamp,
                    "prompt_evidence": proof, "resolution_status": "OPEN", "notification": {},
                    "original_target_evidence": cp.get("last_target"), "sale_budget_total":SALE_QTY,
                    "sale_budget_reserved":False,"sale_submission_status":"NOT_SUBMITTED"}
                if kind == "B":
                    events[event_id]["blocked_helper"] = (cp.get("last_target") or {}).get("label")
                account[key] = event_id
            item = events[event_id]
            item["last_seen_at"] = stamp
            original = item.get("original_target_evidence") or {}
            if (kind=="A" and not any(k in item for k in ("sale_submission_status","sale_quantity",
                    "sale_budget_reserved","sale_intent_at","sale_result_evidence"))):
                # The old ground-full policy recorded the event but never
                # issued a sale. Only a newly observed identical prompt gets here.
                item.update(sale_budget_total=SALE_QTY,sale_submission_status="NOT_SUBMITTED",sale_budget_reserved=False)
            source = ((kind=="B" and original.get("kind") in BODY and original.get("bubble")) or
                      (kind=="A" and original.get("kind")=="ingredient"))
            other_key = "cmd_ingredient_blocked" if kind=="B" else "active_bag_event_id"
            other = events.get(account.get(other_key), {})
            if (source and original.get("before") and original.get("point") and not item.get("sale_phase")
                    and not item.get("sale_skip_reason") and not other.get("sale_budget_reserved")
                    and item.get("sale_submission_status") == "NOT_SUBMITTED" and not item.get("sale_budget_reserved")):
                item["sale_phase"] = "DISMISS"
            notify = not item.get("notification")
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

    def _notice(self, frame, *, outside_camp=False):
        reader = getattr(self.events,"interruption",None)
        event = reader(frame) if reader else None
        if not event and outside_camp and hasattr(self.events,"reentry"):
            event = self.events.reentry(frame)
        if not event and outside_camp and hasattr(self.events,"generic_notice") and not self._menu_notice_in_social(frame):
            # v15: any centred game notice, acknowledged by its OK / 關閉 button.
            event = self.events.generic_notice(frame)
        return event

    def game_restarted(self, reason="遊戲程序已重新開啟"):
        """Called under the input locks before suspension, or on a verified in-game return prompt."""
        record = {"phase":"LOADING","reason":reason,"at":guard.now()}
        if self.cycle_id:
            self._preserve_social_frames()
            with self._update() as (_,cp,__,___):
                cp["game_reentry"] = record
        else:
            self.start_recovery["game_reentry"] = record
        self.recent_view = None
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
            source = guard.local_path(row["evidence"]).resolve()
            if not source.is_relative_to((guard.DATA/"runs").resolve()) or not source.is_file():
                continue
            try:
                data = source.read_bytes()
            except OSError:
                continue
            if guard.digest(data)!=source.stem:
                continue
            image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if image is not None and image.shape==(2712,1220,3):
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
        if self.zoom_pending:
            from sleep_zoom import set_far
            message = set_far(self,first,frame,view)
            self.zoom_pending = False
            return message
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
                    account["last_social_success_at"] = receipt["at"]
                    self.social_done = True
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

    def _recover_before_cycle(self, frame, view):
        # The device/account locks are held, but a new cycle is not charged
        # until two observations confirm that the camp is back.
        self.start_recovery = {key:value for key,value in self.start_recovery.items() if key=="game_reentry"}
        previous = frame
        started = time.monotonic()
        for index in range(90):
            self.io.wait(.45)
            current, observed = self._capture()
            try:
                message = self._interruptions(previous,current,view.camp and observed.camp)
            except FrameChanged:
                message = "退出操作送出前畫面已變動，重新觀察"
            if view.camp and observed.camp and not self._notice(current) and not self._notice(previous):
                return current,observed
            if message is None and not self.start_recovery.get("unknown"):
                proof = self.io.evidence(previous if not view.camp else current,"unknown-at-start")
                self._record_screen(f"啟動時遇到未知畫面，已保存 {proof}，重新觀察")
                self.start_recovery["unknown"] = proof
            previous,view = current,observed
            if time.monotonic()-started >= 60 or (index>=9 and not self.start_recovery.get("game_reentry")):
                break
        proof = self.start_recovery.get("unknown") or self.io.evidence(previous,"unresolved-start-screen")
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

    def _interruptions(self, first, frame, both_camp, cp=None):
        a,b = (self._notice(image,outside_camp=not both_camp) for image in (first,frame))
        if not a and not b and not both_camp:
            # v15: unrecognised non-camp page: keep it as a sample (the saver skips
            # identical frames for 10 minutes), send nothing.
            self._popup_archive(frame, "unknown", {"reason": "未辨識的非營地畫面"})
        if cp is None:
            cp = self.start_recovery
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
                        current["game_reentry"]["phase"] = "CAMP"
                        current.pop("screen_recovery",None)
                    # v16 (user 2026-11-28): every return to camp from the title /
                    # a game restart re-does the start point before patrolling:
                    # farthest zoom -> left, down boundaries -> this lap from "up".
                    self.restart_lap_from_start("從標題／重開回到營地")
                    if getattr(self, "notice_pending", None):
                        self._popup_archive(frame, "camp_after_notice", {"result": "CAMP_REGAINED",
                                                                         "notice": self.notice_pending})
                        self.notice_pending = None
                    return "已從遊戲標題或重新連線返回營地，重新核對最遠視角"
            if recovery and both_camp:
                if self.cycle_id:
                    with self._update() as (_, current, __, ___):
                        current.pop("screen_recovery",None)
                        current["wait_stage"] = {}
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
                and (a.kind == "RECOVER_BACK" or self._same_button(a,b)))
        if same and b.kind in ("RECOVER_TAP","RECOVER_BACK"):
            if (self.cycle_id and self.observation_baseline and self.observation_baseline[1].camp and
                    not self.step_expected_transition and not recovery and b.result not in AUTOMATIC_NOTICES):
                raise HumanIntervention("非預期開啟遊戲頁面：" + b.result)
            attempts = recovery.get("attempts",{})
            if b.result in TITLE_ERROR_PAGES and attempts.get(b.result,0) >= TITLE_ERROR_ATTEMPTS:
                # v17u (user rule 2026-12-01 11:23): 001100 and other title-return
                # error dialogs. After 2 OK/title retries, no input for a fixed
                # 120 s (another device may be logged in); then the retry budget
                # is cleared once (2 more retries) and the cycle repeats until
                # the camp is back, where the budget resets.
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
            last_page = recovery.get("page") == b.result
            if last_page and (recovery.get("rechecks",0) < 2 or attempts.get(b.result,0) >= 2):
                wait_reason = f"已送出{b.reason}的退出操作，等待頁面切換"
                if recovery.get("rechecks",0) < 2:
                    self._save_recovery(dict(recovery,rechecks=recovery.get("rechecks",0)+1))
            elif attempts.get(b.result,0) < 2 and sum(attempts.values()) < 6:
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
                    self.rank_up_exits.append(now)
                intent = {"page":b.result,"action":b.kind,"at":guard.now(),"rechecks":0,
                          "attempts":{**attempts,b.result:attempts.get(b.result,0)+1}}
                if b.result in GENERIC_NOTICES:
                    # v15: archive the notice BEFORE tapping its OK / 關閉.
                    self._popup_archive(frame, "notice", {"reason": b.reason, "result": b.result,
                                                          "tap": list(b.point), "tap_native": bool(b.native)})
                    self.notice_pending = b.result
                if b.result in REENTRY_PAGES:
                    self.game_restarted(b.reason)
                self._save_recovery(intent)
                via = ("標題畫面的開始提示" if b.result=="GAME_TITLE" else
                       "遊戲的重新連入按鈕" if b.result in REENTRY_PAGES else
                       "Android 返回鍵" if b.kind == "RECOVER_BACK" else "畫面上的安全退出按鈕")
                self._record_screen(f"{b.reason}，準備使用{via}")
                try:
                    self._exit_page(frame,b,lambda img: self._notice(img,outside_camp=b.result in REENTRY_PAGES
                                                                    or b.result in GENERIC_NOTICES))
                except FrameChanged:
                    # The input primitive guarantees that this exception is
                    # pre-submission. Only this case may release the intent.
                    self._save_recovery(recovery)
                    raise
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
                    or self._same_button(expected,checked)):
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
        a = self.events.popup(frame1, self.own_trigger)
        b = self.events.popup(frame2, self.own_trigger)
        _, cp, account = self._state()
        if self.own_trigger == "BODY" and cp.get("retry_event") and cp["retry_event"] == account.get("active_bag_event_id"):
            self._verify_skill(a, b, cp["retry_event"], frame2)
        if any(event and event.kind == "WAIT" for event in (a, b)):
            if self.own_trigger=="BODY":
                self.skill_return = True
            return self._bounded_wait(frame2, "popup", (b or a).reason)
        same_bag = a and b and a.kind == b.kind and b.kind in {"BAG_A", "BAG_B"}
        kind = self._bag(b, frame2) if same_bag else None
        if same_bag and not self._same_button(a, b):
            raise EngineBlocked(f"{b.reason}；已保存事件，無法確認安全關閉點")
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
        """Recognised drops around a helper (used only to widen the sweep and,
        after a main skill, to confirm that there is something to collect)."""
        return [tuple(t.point) for t in (*view.targets, *getattr(view, "observed_drops", ()))
                if t.kind in DROP and near(t.point, body, SWEEP_DROP_RADIUS)]

    def _sweep(self, frame, view, label, tapped):
        """Post-help horizontal sweep below the helper's CURRENT position.

        Not conditioned on any recognised drop (2026-11-26 instruction).
        Recognised drops only widen the path for a large pile (v13h).
        Residual drops are then found and tapped one by one by the normal
        recognition flow in the following steps."""
        from sleep_vision import SWEEP_PROFILES, SWEEP_TAP_INTERVAL, sweep_points
        body = tuple(tapped)
        moved = [p for l, p in getattr(view, "helpers", ()) if l == label and near(p, tapped, 250)]
        if label != "helper" and len(moved) == 1:
            body = tuple(moved[0])
        points = sweep_points(view, label, body, extra=self._sweep_drops(view, body))
        profile = SWEEP_PROFILES.get(label, SWEEP_PROFILES["_default"])
        # v17s (user rule 2026-11-30 17:43, 圖片1.png): rows below the virtual
        # screen continue in native pixels inside the info-bar boundary.
        native_points = []
        zone = (getattr(self.io, "profile", None) or {}).get("safe_zone_native") if isinstance(
            getattr(self.io, "profile", None), dict) else None
        if (SWEEP_NATIVE_ROWS and zone and callable(getattr(type(self.io), "native_drop_taps", None))
                and hasattr(self.io, "native_for")):
            from sleep_vision import sweep_points_native
            native_points = sweep_points_native(view, label, body, self._sweep_drops(view, body),
                                                self.io.native_for(frame), getattr(self.vision, "_native_tap_veto", None),
                                                zone)
        if not points and not native_points:
            return f"幫手身下沒有可安全點擊的位置（資訊欄邊界外或禁區），未水平連點（{label}）"
        sent = 0
        try:
            if points:
                sent = self.io.sweep(frame, points, SWEEP_TAP_INTERVAL)
            if native_points:
                fresh, _ = self._capture()          # native taps re-check a fresh frame
                veto_fn = getattr(self.vision, "_native_tap_veto", None)

                def verify(native, wanted=tuple(native_points)):
                    from sleep_vision import WORK
                    keep = []
                    for nx, ny in wanted:
                        top = max(0, ny - 60)
                        strip = native[top:ny + 60]
                        scale = WORK[0] / native.shape[1]
                        veto = veto_fn(cv2.resize(strip, (WORK[0], max(8, round(strip.shape[0] * scale))),
                                                  interpolation=cv2.INTER_AREA), panels=True)
                        wx, wy = round(nx * scale), round((ny - top) * scale)
                        if not veto[max(0, wy - 3):wy + 4, max(0, wx - 3):wx + 4].any():
                            keep.append((nx, ny))
                    return keep
                sent += self.io.native_drop_taps(fresh, native_points, verify)
        except FrameChanged as exc:
            if not getattr(exc, "input_not_sent", True):
                raise
            if not sent:
                return f"水平連點前畫面已變動，未送出（{exc}）；殘留掉落物由辨識補收"
        with self._update() as (_, cp, __, ___):
            cp.setdefault("sweeps", []).append({"at": guard.now(), "label": label, "body": list(body),
                                                "rows": list(profile["rows"]), "points": [list(p) for p in points],
                                                "native_points": [list(p) for p in native_points], "sent": sent})
            cp["sweeps"] = cp["sweeps"][-40:]
        self.recent_view = None
        from sleep_vision import NATIVE as VIRTUAL_SIZE, WORLD_BAND_SHIFT
        native_width = 1440
        native_frame = self.io.native_for(frame) if hasattr(self.io, "native_for") else None
        if native_frame is not None:
            native_width = native_frame.shape[1]
        back = VIRTUAL_SIZE[0] / native_width
        shown = list(points) + [(round(x * back), round(y * back) + WORLD_BAND_SHIFT) for x, y in native_points]
        rows = sorted({y - body[1] for _, y in shown})
        xs = [x for x, _ in shown]
        widened = len(rows) > len(profile["rows"]) or (max(xs) - min(xs)) > 2 * profile["half"] + 1
        below = f"，其中 {len(native_points)} 點在虛擬畫面下方的原生列" if native_points else ""
        return (f"在「{label}」身下水平連點 {sent} 點（身體點下方 {'/'.join(str(r) for r in rows)} px，"
                f"橫跨 {min(xs) - body[0]:+d}～{max(xs) - body[0]:+d} px"
                f"{'，依辨識到的掉落範圍加寬' if widened else ''}{below}）；接著辨識殘留掉落物逐一補收")

    def _pending_sweep(self, first, frame, view):
        pending = self.pending_sweep
        skill = pending.get("skill", True)
        if time.monotonic() - pending["at"] > PENDING_SWEEP_SECONDS:
            self.pending_sweep = None
            return (f"{'主技能' if skill else '幫忙'}後 {PENDING_SWEEP_SECONDS:.0f} 秒仍無法在穩定畫面重新定位幫手，"
                    "不用舊座標水平連點；不判定為沒有掉落物，交由巡場辨識與腳邊複查補收")
        label, point = pending["label"], tuple(pending["point"])
        found = [p for l, p in getattr(view, "helpers", ()) if l == label and near(p, point, 300)]
        if label != "helper" and len(found) == 1:
            body = tuple(found[0])
        elif self.vision.background_change(pending["view"], view).get("kind") == "STABLE":
            body = point
        else:
            self.pending_sweep = None
            return (f"{'主技能' if skill else '幫忙'}後鏡頭位置已改變且未能重新定位「{label}」，不用舊座標水平連點；"
                    "不判定為沒有掉落物，交由巡場辨識與腳邊複查補收")
        if not skill:
            self.pending_sweep = None
            return "畫面穩定後，" + self._sweep(frame, view, label, body)
        drops = self._sweep_drops(view, body) + self._sweep_drops(first, body)
        if drops:
            self.pending_sweep = None
            return "主技能結束、畫面穩定，幫手周圍有掉落物，" + self._sweep(frame, view, label, body)
        checks = pending.get("checks", 0) + 1
        if checks < SKILL_DROP_CHECKS:
            pending["checks"] = checks
            return f"主技能結束，正在確認幫手「{label}」周圍是否有掉落物（補充觀察 {checks}/{SKILL_DROP_CHECKS - 1}）"
        self.pending_sweep = None
        x0, y0, x1, y1 = ACTION_RECT
        visible = x0 + 60 <= body[0] <= x1 - 60 and y0 <= body[1] and body[1] + SWEEP_DROP_VIEW_DEPTH <= y1
        if visible and self._collect_stationary(first, view):
            return f"主技能結束、畫面穩定，連續 {SKILL_DROP_CHECKS} 次觀察可靠確認幫手周圍沒有需要回收的掉落物，未水平連點"
        return ("主技能結束但幫手周圍不在紅框內完整可見或畫面不穩定，無法可靠確認掉落物；"
                "不判定為沒有掉落物，交由巡場辨識與腳邊複查補收")

    def _pokemon_reload(self, frame1, first, frame, view):
        """Camp -> bottom-left 寶可夢 page (Now Loading) -> back -> camp.

        2026-11-26 user correction: the 選單 open/close does NOT make unclaimed
        drops reappear; reloading the camp through the 寶可夢 page does. An
        auxiliary recovery only, never part of a normal harvest. Taps only the
        calibrated 寶可夢 nav button and the page's bottom-left back button.
        Afterwards the farthest view is mandatory (``zoom_required`` survives
        restarts) before any patrol or harvest, and every old coordinate is
        invalidated; normal recognition then collects the reappeared drops."""
        _, cp, _ = self._state()
        reload_ = cp["pokemon_reload"]
        phase = reload_.get("phase", "OPEN")
        a = self.events.pokemon_reload(frame1, phase, camp_ready=first.camp)
        b = self.events.pokemon_reload(frame, phase, camp_ready=view.camp)
        if phase == "CAMP" and a.kind == b.kind == "DONE" and first.camp and view.camp:
            stamp = guard.now()
            proof = self.io.evidence(frame, "pokemon-reload-camp")
            with self._update() as (_, current, __, ___):
                current.pop("pokemon_reload", None)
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
            message = "已從「寶可夢」頁面重新載入營地，舊座標全部作廢；先以雙指縮至最遠並核對，再重新辨識掉落物"
            self._record_screen(message + f"，已保存 {proof}")
            return message
        if any(e.kind == "BLOCKED" for e in (a, b)):
            self._halt(frame, "UNKNOWN_SCREEN：寶可夢頁面重新載入途中" + (b if b.kind == "BLOCKED" else a).reason)
        if b.kind == "TAP" and self._same_button(a, b) and b.point:
            nxt = b.next_phase
            before = self.io.evidence(frame, "pokemon-reload-" + phase.lower()) if phase == "OPEN" else reload_.get("before")
            with self._update() as (_, current, __, ___):
                current["pokemon_reload"] = dict(reload_, phase=nxt, before=before)
                current["intent"] = {"kind": "pokemon_reload", "phase": phase, "point": list(b.point), "at": guard.now()}
            try:
                self.io.tap(frame, *b.point)
                self.own_transition_pending = True
            except Exception as exc:
                if not getattr(exc, "input_not_sent", False):
                    raise
                with self._update() as (_, current, __, ___):
                    current["pokemon_reload"] = reload_
                    current["intent"] = None
                raise
            self.io.wait(0.25)
            return "重新載入營地：" + ("點左下角「寶可夢」" if phase == "OPEN" else "從寶可夢頁面返回營地")
        if phase == "OPEN" and first.camp and view.camp and b.kind == "WAIT":
            # Button not confirmed: abandon this optional aid instead of blocking patrol.
            with self._update() as (_, current, __, ___):
                current.pop("pokemon_reload", None)
            return "未能確認左下角「寶可夢」按鈕，略過本次重新載入，繼續巡場"
        return self._bounded_wait(frame, "pokemon-reload-" + phase.lower(),
                                  "重新載入營地：" + (b.reason or "等待載入"))

    def _social(self, frame1, first, frame, view, run, cp):
        self.zoom_pending = self.auto_zoom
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
                cleanup = cp.pop("social_cleanup", False)
                cp.update(social_phase="FINISHED", wait_stage={})
                if cleanup:
                    run["social_due"] = False
            if cleanup:
                return "已從上次未關閉的社群研究返回營地，本次巡場重新計時"
            self.social_done = True
            # v16e (user spec): back in camp -> farthest zoom, then the normal
            # start-point search of the next lap / cycle, then patrol.
            if getattr(getattr(self.io, "adapter", None), "virtual", False):
                self.zoom_pending = True
                return "好友研究已確認，已回營地；先拉遠鏡頭再定位起點"
            return "好友研究已確認，已回營地"
        if b.kind == "WAIT" or a.kind != b.kind:
            if (a.kind=="CONFIRMED" or b.kind=="CONFIRMED") and self.social_watch:
                self._preserve_social_frames()
            return self._bounded_wait(frame, "social-" + phase, b.reason)
        if a.kind == b.kind == "CONFIRMED" and b.result and a.result == b.result:
            proof = self.io.evidence(frame, "social-result")
            stamp = guard.now()
            with self._update() as (run, cp, account, _):
                run["social_result"] = {"at": stamp, "result": b.result, "evidence": proof}
                if run.get("social_interruption"):
                    run["social_interruption"].update(verified_at=stamp,resolution=b.result)
                account["last_social_success_at"] = stamp
                if not cp.get("social_opened_at"):
                    # A visit inherited from the cycle-based scheduler has no
                    # reliable entry timestamp. Its observed result is a safe bound.
                    account["last_social_opened_at"] = stamp
                cp.update(social_phase=b.next_phase, latest_evidence=proof, wait_stage={})
            self.social_watch = None
            self.social_images = []
            return "好友研究結果已確認：" + b.result
        if b.kind == "TAP" and self._same_button(a, b):
            entry = (phase, b.next_phase) in (("MENU", "RESULT"), ("RESULT", "RESULT_RETRY"))
            if entry and phase=="RESULT" and any(r["visit"]==cp.get("social_opened_at") for r in cp.get("social_receipts",[])):
                with self._update() as (_,current,__,___):
                    current["social_phase"] = "VERIFY_INTERRUPTED"
                return "先前已觀察到本次的研究結果頁，保留原進度等待核實"
            with self._update() as (_, cp, account, ___):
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
                        checked = self.events.social(image, read_phase, camp_ready=False)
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
                with self._update() as (_, cp, account, ___):
                    if entry:
                        account["last_social_opened_at"], cp["social_opened_at"] = prior_open, prior_visit
                    cp.update(social_phase=phase, intent=None)
                raise
            if entry:
                self.social_watch = self._state()[1].get("social_opened_at")
                self.social_images = []
            self.io.wait(0.25)
            return b.reason
        self._halt(frame, "SOCIAL_UNCONFIRMED：" + b.reason)

    def step(self):
        self.deferred_view = None
        self.deferred_reason = ""
        try:
            result = self._step_once()
        except FrameChanged as exc:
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
        latest = getattr(self, "latest_observation", None)
        view = latest[1] if latest else None
        wheeled = False
        try:
            from sleep_zoom import _host_wheel
            wheeled = bool(view is not None and getattr(view, "camp", False) and
                           _host_wheel(self, zoom_in=False, view=view, fallback=True))
        except Exception as exc:          # the wheel is optional; never fatal here
            self._record_screen(f"Ctrl＋滾輪備援未執行（{type(exc).__name__}: {exc}）")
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
        how = "已用 Ctrl＋滾輪拉遠鏡頭，" if wheeled else "Ctrl＋滾輪暫不可用，"
        return (f"連續 {ALIGN_FAIL_RECOVER} 次背景無法對位：{how}捨棄舊參考畫面，"
                "重新確認最遠視角後接續巡場（不視為人工操作）")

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
            kind,center,body,site = next((o for o in options if o[3] and o[3]["id"]==record.get("last")), options[0])
            if site is None:
                site = {"id":uuid.uuid4().hex[:8],"kind":kind,"count":0,"source_point":list(center),
                        "source":self.io.evidence(frame,"edge-bubble"),
                        "world":[a-b for a,b in zip(center,cp["position"])]}
            points = [center,body] if body else [center]
            margins = [(left+96-x,"left") for x,y in points] + [(x-right+96,"right") for x,y in points]
            margins += [(top+96-y,"up") for x,y in points] + [(y-bottom+96,"down") for x,y in points]
            distance,direction = max(margins)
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
        h,w = frame.shape[:2] if isinstance(frame,np.ndarray) else (2712,1220)
        _, (x,y) = max(helpers, key=lambda hpos: math.dist(hpos[1], (w/2,h/2)))
        dx,dy = x-w/2, y-h/2
        direction = ("right" if dx>0 else "left") if abs(dx)>abs(dy) else ("down" if dy>0 else "up")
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
        if run["completed_laps"] >= 3:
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
        scale = image.shape[1] / 1220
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
        self.step_expected_transition = self._expected_transition(cp, account)
        observed_at, frame1, first = self._first_observation()
        self.io.wait(max(0, 0.30 - (time.monotonic() - observed_at)))
        frame, view = self._capture()
        if getattr(view, "scene_status", None) == "UNSUPPORTED_CAMP_SCENE":
            # v17u (2026-12-01 11:23 live): right after a game relaunch the
            # closest view (Snorlax filling the screen) matched no island and
            # this halted at once (full pause). With the camp HUD verified and
            # the farthest view still pending, zoom out with the strip pinch
            # first (bounded), then recognise the island again.
            tries = getattr(self, "unsupported_zoom_tries", 0)
            if ((self.zoom_pending or cp.get("zoom_required")) and getattr(view, "hud_verified", False)
                    and tries < UNSUPPORTED_ZOOM_TRIES):
                self.unsupported_zoom_tries = tries + 1
                from sleep_zoom import _strip_pinch
                reason, _, _ = _strip_pinch(self, frame, allow_unsupported=True)
                self.recent_view = None
                if reason is None:
                    return f"營地地形在最近鏡頭下無法辨識，先以雙指縮遠再辨識（{tries + 1}/{UNSUPPORTED_ZOOM_TRIES}）"
                self.io.wait(1.0)
                return f"營地地形在最近鏡頭下無法辨識，縮遠路徑暫不可用（{reason}），重新觀察（{tries + 1}/{UNSUPPORTED_ZOOM_TRIES}）"
            self._halt(frame, "UNSUPPORTED_CAMP_SCENE：目前營地地形尚未通過此辨識器校準")
        if getattr(view, "camp", False):
            self.unsupported_zoom_tries = 0
        if not (self.zoom_pending or cp.get("zoom_required")):
            # v16b: right after a game restart the camera sits at the closest zoom and
            # the scene classifier can misread the lighting (17:31: cyan_grass read as
            # canyon). Check the scene once the farthest view is confirmed.
            if cp.get("scene_key") is None and self._scene_key(view):
                # v17: also after an island change during a pause (laps kept).
                with self._update() as (_, current, __, ___):
                    current["scene_key"] = self._scene_key(view)
                    current["scene_verification"] = {"expected": current["scene_key"],
                                                     "observed": current["scene_key"], "result": "AFTER_FAR_ZOOM"}
                cp["scene_key"] = self._scene_key(view)
            if self._guard_scene(cp, view):
                return f"已辨識目前地圖為 {cp['scene_key']}，先拉到最遠並重新定位起點"
        if not self.step_expected_transition:
            if self.observation_baseline:
                _, previous = self.observation_baseline
                self._guard_geometry(previous, first)
                self._guard_manual_page(previous, frame1, first)
            self._guard_geometry(first, view)
            self._guard_manual_page(first, frame, view)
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
        notice = self._interruptions(frame1,frame,first.camp and view.camp,cp)
        if notice is not None:
            return notice
        if cp.get("stop_after_skill"):
            raise SkillFinished("已確認原受阻技能發動，依設定停止巡場")
        bag_events = account.get("bag_events", {})
        pending_sale = next((bag_events[eid] for eid in (account.get("active_bag_event_id"),
                      account.get("cmd_ingredient_blocked")) if bag_events.get(eid,{}).get("sale_phase")),None)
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
            if run["completed_laps"]==3 and first.home and view.home:
                self._halt(frame,"SOCIAL_UNCONFIRMED：本次社群已進入，缺少原結果頁證據，保留三圈進度等待核實")
        if cp.get("pokemon_reload"):
            return self._pokemon_reload(frame1, first, frame, view)
        if not view.camp and not first.camp:
            return self._popup(frame1, frame)
        if not view.camp or not first.camp:
            return self._bounded_wait(frame, "transition", "等待營地轉場穩定")
        if self.skill_return:
            if not self._collect_stationary(first,view):
                return self._bounded_wait(frame,"skill-camera","正在等待技能鏡頭停止移動，再重新定位")
            self._reset_skill_camera()
            return "技能鏡頭已穩定，將以新畫面重新定位"
        if self.pending_sweep:
            return self._pending_sweep(first, frame, view)
        if LAP_FAR_CHECK and not (self.zoom_pending or cp.get("zoom_required")) and not cp.get("seek"):
            note = self._lap_far_check(run, cp, frame, view)
            if note:
                return note
        if self.zoom_pending or cp.get("zoom_required"):
            from sleep_zoom import set_far
            message = set_far(self,first,frame,view)
            self.zoom_pending = False
            if cp.get("zoom_required"):
                with self._update() as (_, current, __, ___):
                    current.pop("zoom_required", None)
            return message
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
        _, cp, account = self._state()
        inside, outside = None, []
        local_rescan = set()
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
            saw_candidate = saw_candidate or rank < 3 or feet == "DROPS" or (feet != "CLEAR" and foot_work)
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
            frame, view = self._next_frame(0.35)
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
            if self.deferred_view is None:
                self._defer_collection(frame,view,"幫手走動或目標歸屬待確認，留待下次巡回")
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
        if run["completed_laps"] == 3:
            if first.home and view.home and not self.social_done:
                elapsed = self.patrol_elapsed + self.clock() - self.patrol_since
                if elapsed >= getattr(self, "social_after_seconds", SOCIAL_AFTER_SECONDS) and not run["social_due"]:
                    with self._update() as (current, checkpoint, _, __):
                        if current.get("social_result"):
                            current.setdefault("social_history", []).append(current["social_result"])
                        current.update(social_due=True, social_result=None)
                        checkpoint.update(social_phase="START", social_opened_at=None)
                    run, cp, _ = self._state()
                if run["social_due"] and cp["social_phase"] == "START":
                    return self._social(frame1, first, frame, view, run, cp)
            return self._return_home(first, frame, view, run, cp)
        key, direction = self._stage(run, cp)
        return self._move(first, frame, view, run, cp, key, direction)
