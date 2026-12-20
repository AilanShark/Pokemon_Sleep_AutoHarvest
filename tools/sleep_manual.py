"""Bounded, interruptible manual-control handoff for the existing CMD engine."""
from __future__ import annotations

import time

import cv2
import numpy as np

from sleep_loop import EngineBlocked, FrameChanged, HumanIntervention


MANUAL_WAIT_SECONDS = 120.0
MAX_WAIT_WINDOWS = 3
MAX_RECOVERY_STEPS = 12


def page_stable(before, after):
    """Require stable UI structure; brightness alone is not navigation evidence."""
    if before.shape != after.shape:
        return False
    edges = []
    for frame in (before, after):
        gray = cv2.cvtColor(cv2.resize(frame, (244, 542)), cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        edges.append(cv2.Canny(gray, 55, 125) > 0)
    a, b = edges
    # A little edge motion from text antialiasing is harmless. A page switch
    # or ongoing scrolling changes many independently located glyph edges.
    return bool(np.count_nonzero(a | b) >= 100 and
                np.count_nonzero(a ^ b) / max(1, np.count_nonzero(a | b)) < .16)


class ManualRecovery:
    def __init__(self, engine, *, clock=time.monotonic):
        self.engine = engine
        self.phone = engine.io
        self.clock = clock

    def _phase(self, phase, **details):
        if getattr(self.engine, "cycle_id", None) or not hasattr(self.engine, "start_recovery"):
            with self.engine._update() as (_, checkpoint, __, ___):
                checkpoint.setdefault("manual_recovery", {}).update(phase=phase, **details)
        else:
            self.engine.start_recovery.setdefault("manual_recovery", {}).update(phase=phase, **details)
        message = {"WAITING": "疑似人工操作，停止觸控並等待固定 120 秒",
                   "VERIFYING": "120 秒已到，重新確認目前畫面與控制權",
                   "RETURNING": "畫面已穩定，核對安全退出方式及預設鏡頭",
                   "RESUMED": "已恢復營地與鏡頭，接續原巡場進度",
                   "BLOCKED": "無法安全恢復，保留進度並停止觸控"}[phase]
        self.phone.record(message)
        print(message, flush=True)

    def _wait_window(self, reason, window):
        self.phone.manual_wait = True
        if window > 1:
            self._protect_window()
        started = self.clock()
        deadline = started + MANUAL_WAIT_SECONDS
        self._phase("WAITING", reason=reason, window=window,
                    wait_seconds=MANUAL_WAIT_SECONDS, remaining_seconds=MANUAL_WAIT_SECONDS)
        # Status queries do not capture unrelated apps and immediately honour
        # P/Q/STOP, disconnection, lock-screen and foreground changes.
        while True:
            self.phone.controls.poll()
            left = deadline - self.clock()
            if left <= 0:
                break
            self.phone.wait(min(5.0, left))
            self.phone.status(require_hold=False)
        if hasattr(self.engine, "on_manual_wait_finished"):
            self.engine.on_manual_wait_finished()
        if hasattr(self.phone, "end_manual"):
            self.phone.end_manual()
        self._phase("VERIFYING", remaining_seconds=0.0,
                    elapsed_seconds=self.clock() - started)

    def _pair(self):
        frame1, view1 = self.engine.observe_manual_recovery()
        self.phone.wait(.8)
        frame2, view2 = self.engine.observe_manual_recovery()
        if view1.camp and view2.camp:
            result = self.engine.vision.background_change(view1, view2)
            state = result["kind"]
        elif view1.camp != view2.camp:
            state = "PAGE_CHANGED"
        else:
            # Recognition/exit authorization is checked separately by the
            # engine. Stable pixels alone never authorize a tap or Back.
            state = "STABLE" if page_stable(frame1, frame2) else "UNKNOWN"
        return state, (frame1, view1, frame2, view2)

    def _protect_window(self):
        if hasattr(self.phone, "protect_manual"):
            dialog = getattr(self.engine, "error_001100_state", {}).get("active", False)
            self.phone.protect_manual(MANUAL_WAIT_SECONDS, dialog)

    def run(self, reason):
        self._protect_window()  # Persist before checkpointing or any interruptible wait.
        self.engine.enter_manual_wait(str(reason))
        self.phone.manual_wait = True
        try:
            for window in range(1, MAX_WAIT_WINDOWS + 1):
                self._wait_window(str(reason), window)
                state, pair = self._pair()
                if state == "UNKNOWN":
                    self.phone.wait(.8)
                    state, pair = self._pair()
                if state in ("TRANSLATED", "SCALE_CHANGED", "PAGE_CHANGED"):
                    reason = "等待結束後仍觀察到新的鏡頭或畫面操作"
                    continue
                if state != "STABLE":
                    # v17x (user rule 2026-12-01 15:03): an unrecognised pair is
                    # not a final stop; wait another fixed window and look again.
                    if window < MAX_WAIT_WINDOWS:
                        reason = "等待結束後畫面仍無法確認穩定，再等待一輪後重新確認"
                        continue
                    raise EngineBlocked("MANUAL_RECOVERY_UNKNOWN：兩次確認仍無法辨識穩定畫面")
                self._phase("RETURNING")
                for _ in range(MAX_RECOVERY_STEPS):
                    self.phone.controls.poll()
                    # This is the only state in which the bounded, recognized
                    # exit/zoom flow may use input; collection remains blocked
                    # by the engine's manual_recovery state.
                    self.phone.manual_wait = False
                    try:
                        outcome = self.engine.recover_manual_camp(*pair)
                    except HumanIntervention as exc:
                        reason = str(exc)
                        outcome = "REWAIT"
                    except FrameChanged:
                        outcome = "PROGRESS"
                    finally:
                        self.phone.manual_wait = True
                    if outcome == "REWAIT":
                        break
                    if outcome == "HANDOFF_REENTRY":
                        self.engine.handoff_manual_reentry()
                        self._phase("RESUMED")
                        self.phone.manual_wait = False
                        return
                    if outcome == "READY":
                        self.engine.complete_manual_recovery()
                        self._phase("RESUMED")
                        self.phone.manual_wait = False
                        return
                    if outcome == "UNKNOWN":
                        # A second fresh pair is the sole retry for an unknown
                        # screen. No input is allowed merely to identify it.
                        state, pair = self._pair()
                        if state != "STABLE":
                            raise EngineBlocked("MANUAL_RECOVERY_UNKNOWN：恢復頁面不穩定或未辨識")
                        self.phone.manual_wait = False
                        try:
                            outcome = self.engine.recover_manual_camp(*pair)
                        except HumanIntervention as exc:
                            reason = str(exc)
                            outcome = "REWAIT"
                        finally:
                            self.phone.manual_wait = True
                        if outcome == "REWAIT":
                            break
                        if outcome == "HANDOFF_REENTRY":
                            self.engine.handoff_manual_reentry()
                            self._phase("RESUMED")
                            self.phone.manual_wait = False
                            return
                        if outcome == "UNKNOWN":
                            raise EngineBlocked("MANUAL_RECOVERY_UNKNOWN：沒有已辨識的安全退出方式")
                        if outcome == "READY":
                            self.engine.complete_manual_recovery()
                            self._phase("RESUMED")
                            self.phone.manual_wait = False
                            return
                    # These frames follow one explicitly owned recovery action.
                    # Its expected transition cannot start another wait timer.
                    self.phone.wait(.5)
                    state, pair = self._pair()
                    # Exit/zoom can finish between these observations. Allow
                    # its bounded animation to settle before attributing a
                    # continuing new change to a person.
                    for settle in range(3):
                        if state == "STABLE":
                            break
                        self.phone.wait(.6)
                        state, pair = self._pair()
                    if state in ("TRANSLATED", "SCALE_CHANGED", "PAGE_CHANGED"):
                        reason = "恢復觀察期間出現新的鏡頭操作"
                        break
                    if state != "STABLE":
                        self.phone.wait(.8)
                        state, pair = self._pair()
                        if state != "STABLE":
                            raise EngineBlocked("MANUAL_RECOVERY_UNKNOWN：恢復過程未能確認穩定畫面")
                else:
                    raise EngineBlocked("MANUAL_RECOVERY_LIMIT：安全復原步驟已達上限")
            raise EngineBlocked("HUMAN_ACTIVE：三個完整等待視窗後仍有新的操作跡象")
        except BaseException:
            # Keep the physical input gate closed until explicit P/resume or
            # process restart rechecks identity, locks and the current screen.
            self.phone.manual_wait = True
            try:
                self._phase("BLOCKED")
            except Exception:
                # A failed checkpoint must not hide the original STOP,
                # disconnection or state-ownership failure.
                pass
            raise
