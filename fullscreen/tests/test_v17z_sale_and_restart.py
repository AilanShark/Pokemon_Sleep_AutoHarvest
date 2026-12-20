"""v17z (2026-12-03): full-bag sale of 11 (sorted by holdings, never 美味尾巴),
B continues the patrol, bounded block expiry, and the background wrapper that
restarts a supervisor terminated from outside (2026-12-03 01:29:29 exit 5 by
the antivirus)."""
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import patrol_guard as guard  # noqa: E402
import sleep_events as ev  # noqa: E402
import sleep_loop  # noqa: E402
import sleep_sale  # noqa: E402
import sleep_sale_flow as sf  # noqa: E402
from sleep_sale import InventoryItem, SaleScreen, pick_sorted  # noqa: E402

SAMPLES = ROOT / "patrol_data/datasets/popups_and_events/bag_sale_20261203"


def cell(key, count, x, y):
    return InventoryItem(key, count, (x, y))


class PickSortedTests(unittest.TestCase):
    def test_first_cell_is_sold(self):
        cells = (cell("pureoil", 66, 212, 1987), cell("greengrasscorn", 61, 530, 1984))
        self.assertEqual(pick_sorted(cells).key, "pureoil")

    def test_slowpoketail_first_is_skipped_for_the_next(self):
        cells = (cell("slowpoketail", 90, 212, 1987), cell("fancyegg", 70, 530, 1984), cell("pureoil", 60, 880, 1984))
        self.assertEqual(pick_sorted(cells).key, "fancyegg")

    def test_only_slowpoketail_gives_none(self):
        self.assertIsNone(pick_sorted((cell("slowpoketail", 90, 212, 1987),)))


@unittest.skipUnless(SAMPLES.is_dir(), "bag sale samples missing")
class RealScreenshotTests(unittest.TestCase):
    """The user's four MuMu screenshots (native 1440×3440)."""

    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        try:
            cls.reader = sleep_sale.SaleReader()
            cls.screens = {}
            for name in ("022839-880", "022941-429", "022959-175", "023008-501"):
                path = SAMPLES / f"MuMu-20261203-{name}.png"
                frame = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
                cls.screens[name] = cls.reader.screen(frame, camp_ready=True)
        except ev.OcrUnavailable as exc:  # pragma: no cover - machine without zh-TW OCR
            raise unittest.SkipTest(str(exc))

    def test_camp_menu_button(self):
        s = self.screens["022839-880"]
        self.assertEqual(s.kind, "CAMP")
        self.assertIn("menu", s.buttons)

    def test_main_menu_bag_and_close(self):
        s = self.screens["022941-429"]
        self.assertEqual(s.kind, "MENU")
        self.assertIn("bag", s.buttons)
        self.assertIn("close", s.buttons)

    def test_bag_sorted_by_holdings_first_cell_pure_oil(self):
        s = self.screens["022959-175"]
        self.assertEqual(s.kind, "INVENTORY")
        self.assertEqual(s.capacity, (734, 800))
        self.assertTrue(sleep_sale.SORT_HOLDINGS.fullmatch(s.sort_label))
        self.assertTrue(s.at_top)
        self.assertIsNot(s.descending, False)
        self.assertEqual(pick_sorted(s.cells).key, "pureoil")
        self.assertIn("back", s.buttons)
        keys = [c.key for c in s.cells]
        self.assertLess(keys.index("pureoil"), keys.index("slowpoketail"))

    def test_sale_sheet_eleven_with_final_button(self):
        s = self.screens["023008-501"]
        self.assertEqual(s.kind, "CONFIRM")
        self.assertEqual((s.selected_item, s.quantity, s.quantity_max, s.remaining), ("pureoil", 11, 66, 55))
        self.assertIn("commit", s.buttons)
        self.assertIn("plus", s.buttons)
        self.assertIn("cancel", s.buttons)
        self.assertGreater(s.buttons["commit"][0], s.buttons["cancel"][0])


class FakeIO:
    def __init__(self):
        self.adapter = SimpleNamespace(virtual=True)
        self.taps = []

    def native_for(self, frame):
        return frame

    def tap_native(self, frame, x, y, transaction=False):
        self.taps.append((x, y, transaction))

    def evidence(self, frame, label):
        return "proof-" + label

    def wait(self, seconds):
        pass


class FakeEngine:
    def __init__(self, event, other=None):
        key = "active_bag_event_id" if event["kind"] == "B" else "cmd_ingredient_blocked"
        self.account = {"bag_events": {event["event_id"]: event}, key: event["event_id"]}
        if other:
            okey = "cmd_ingredient_blocked" if event["kind"] == "B" else "active_bag_event_id"
            self.account["bag_events"][other["event_id"]] = other
            self.account[okey] = other["event_id"]
        self.cp, self.run = {}, {}
        self.io = FakeIO()
        self.own_trigger = ""
        self.waits = []

    @contextmanager
    def _update(self):
        yield self.run, self.cp, self.account, {}

    def _state(self):
        return self.run, self.cp, self.account

    def _bounded_wait(self, frame, key, reason):
        self.waits.append(reason)
        return reason


class FakeReader:
    def __init__(self, screen):
        self.current = screen

    def screen(self, frame, camp_ready=False):
        return self.current


def event(kind="A", phase="OPEN", **extra):
    base = {"event_id": kind + "-1", "kind": kind, "sale_phase": phase, "notification": {"status": "submitted"},
            "sale_budget_total": 11, "sale_budget_reserved": False, "sale_submission_status": "NOT_SUBMITTED",
            "opened_at": guard.now()}
    base.update(extra)
    if base.get("failed_drop"):
        base["collection_block_evidence"] = {"basis": "game_prompt", "evidence": "proof-blocked-ingredient"}
    return base


CAMP = SimpleNamespace(camp=True)
PAGE = SimpleNamespace(camp=False)
SORTED = dict(capacity=(800, 800), sort_label="按持有數", descending=True, at_top=True,
              buttons={"back": (209, 3326), "sort": (1006, 3328)})


class SaleFlowTests(unittest.TestCase):
    def flow(self, ev_, screen, other=None):
        engine = FakeEngine(ev_, other)
        return engine, sf.SaleFlow(engine, reader=FakeReader(screen))

    def test_camp_opens_menu(self):
        e, flow = self.flow(event(), SaleScreen("CAMP", {"menu": (710, 3313)}))
        flow.step(e.account["bag_events"]["A-1"], "f1", CAMP, "f2", CAMP)
        self.assertEqual(e.io.taps, [(710, 3313, False)])
        self.assertEqual(e.account["bag_events"]["A-1"]["sale_phase"], "MENU")

    def test_full_sorted_bag_skips_slowpoketail_and_selects_next(self):
        cells = (cell("slowpoketail", 90, 212, 1987), cell("fancyegg", 70, 530, 1984), cell("pureoil", 60, 880, 1984))
        e, flow = self.flow(event(phase="SORT"), SaleScreen("INVENTORY", cells=cells, **SORTED))
        message = flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        row = e.account["bag_events"]["A-1"]
        self.assertEqual(row["sale_item"], "fancyegg")
        self.assertEqual((row["before_used"], row["before_capacity"], row["before_count"]), (800, 800, 70))
        self.assertEqual(e.io.taps, [(530, 1984, False)])
        self.assertIn("美味尾巴", message)

    def test_unread_first_count_still_picks_first_cell(self):
        cells = (cell("pureoil", -1, 212, 1987), cell("softpotato", 57, 1209, 1970))
        e, flow = self.flow(event(phase="SORT"), SaleScreen("INVENTORY", cells=cells, **SORTED))
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        self.assertEqual(e.account["bag_events"]["A-1"]["sale_item"], "pureoil")
        self.assertEqual(e.account["bag_events"]["A-1"]["before_count"], -1)

    def test_bag_with_space_returns_without_sale(self):
        e, flow = self.flow(event(phase="SORT"), SaleScreen("INVENTORY", cells=(cell("pureoil", 66, 212, 1987),),
                                                            **dict(SORTED, capacity=(734, 800))))
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        row = e.account["bag_events"]["A-1"]
        self.assertEqual(row["sale_phase"], "RETURN")
        self.assertTrue(row["space_before_sale"])
        self.assertEqual(e.io.taps, [])

    def test_wrong_sort_taps_sort_pill_bounded(self):
        screen = SaleScreen("INVENTORY", cells=(cell("pureoil", 66, 212, 1987),), **dict(SORTED, sort_label="依種類"))
        e, flow = self.flow(event(phase="SORT"), screen)
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        self.assertEqual(e.io.taps, [(1006, 3328, False)])
        self.assertEqual(e.account["bag_events"]["A-1"]["sale_phase"], "SORT_PICK")
        e.account["bag_events"]["A-1"].update(sale_phase="SORT", sort_attempts=sf.SORT_ATTEMPTS)
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        self.assertEqual(e.account["bag_events"]["A-1"]["sale_phase"], "RETURN")

    def test_quantity_ten_presses_plus_once(self):
        ev_ = event(phase="ITEM", sale_item="pureoil", before_count=66)
        screen = SaleScreen("QUANTITY", {"plus": (855, 2280), "minus": (577, 2278), "cancel": (414, 2590)},
                            selected_item="pureoil", quantity=10, quantity_max=66, remaining=56)
        e, flow = self.flow(ev_, screen)
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        self.assertEqual(e.io.taps, [(855, 2280, False)])
        self.assertEqual(e.account["bag_events"]["A-1"]["expected_quantity"], 11)

    def test_held_below_eleven_cancels(self):
        ev_ = event(phase="ITEM", sale_item="pureoil", before_count=-1)
        screen = SaleScreen("QUANTITY", {"plus": (855, 2280), "cancel": (414, 2590)},
                            selected_item="pureoil", quantity=1, quantity_max=7, remaining=6)
        e, flow = self.flow(ev_, screen)
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        self.assertEqual(e.io.taps, [(414, 2590, False)])
        self.assertEqual(e.account["bag_events"]["A-1"]["sale_phase"], "RETURN")

    def test_confirm_reserves_then_commits_once(self):
        ev_ = event(phase="QUANTITY", sale_item="pureoil", before_count=66, before_used=800, before_capacity=800)
        screen = SaleScreen("CONFIRM", {"commit": (1016, 2592), "cancel": (414, 2590)},
                            selected_item="pureoil", quantity=11, quantity_max=66, remaining=55)
        e, flow = self.flow(ev_, screen)
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        row = e.account["bag_events"]["A-1"]
        self.assertEqual(e.io.taps, [(1016, 2592, True)])
        self.assertEqual((row["sale_phase"], row["sale_submission_status"], row["sale_budget_reserved"]),
                         ("VERIFY", "SUBMITTED", True))
        # v18: never a second submission, and no stop either: the open sale is audited.
        row.update(sale_phase="CONFIRM")
        flow.step(row, "f1", PAGE, "f2", PAGE)
        self.assertEqual(row["sale_phase"], "AUDIT")
        flow.step(row, "f1", PAGE, "f2", PAGE)           # audit on the sale sheet: 取消 only
        self.assertEqual([t for t in e.io.taps if t[2]], [(1016, 2592, True)])
        self.assertEqual(e.io.taps[-1], (414, 2590, False))

    def test_confirm_refuses_slowpoketail(self):
        ev_ = event(phase="QUANTITY", sale_item="slowpoketail", before_count=90)
        screen = SaleScreen("CONFIRM", {"commit": (1016, 2592)}, selected_item="slowpoketail",
                            quantity=11, quantity_max=90, remaining=79)
        e, flow = self.flow(ev_, screen)
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)   # v18: waits, never sells
        self.assertEqual(e.io.taps, [])
        self.assertEqual(e.account["bag_events"]["A-1"]["sale_submission_status"], "NOT_SUBMITTED")

    def test_verify_by_bag_usage_then_return(self):
        ev_ = event(phase="VERIFY", sale_item="pureoil", before_count=66, before_used=800, before_capacity=800,
                    sale_quantity=11, sale_budget_reserved=True, sale_submission_status="SUBMITTED")
        screen = SaleScreen("INVENTORY", cells=(cell("pureoil", 55, 212, 1987),), **dict(SORTED, capacity=(789, 800)))
        e, flow = self.flow(ev_, screen)
        flow.live_commit = "A-1"
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        row = e.account["bag_events"]["A-1"]
        self.assertEqual((row["sale_submission_status"], row["sale_phase"]), ("CONFIRMED", "RETURN"))

    def test_hourly_cap_skips_sale(self):
        # v24 (#5): 取消每小時 6 次上限，1 小時內已有 8 筆仍持續開啟選單出售。
        self.assertIsNone(sf.SALE_HOURLY_LIMIT)
        stamp = guard.now()
        others = {f"A-{i}": {"event_id": f"A-{i}", "kind": "A", "sale_intent_at": stamp} for i in range(2, 10)}
        e, flow = self.flow(event(), SaleScreen("CAMP", {"menu": (710, 3313)}))
        e.account["bag_events"].update(others)
        flow.step(e.account["bag_events"]["A-1"], "f1", CAMP, "f2", CAMP)
        self.assertEqual(e.io.taps, [(710, 3313, False)])
        self.assertEqual(e.account["bag_events"]["A-1"]["sale_phase"], "MENU")

    def test_b_finish_returns_to_patrol_and_clears_block(self):
        ev_ = event(kind="B", phase="RETURN", sale_submission_status="CONFIRMED", sale_budget_reserved=True,
                    available_space={"used": 789, "total": 800})
        ground = event(kind="A", phase=None, event_id="A-9")
        e, flow = self.flow(ev_, SaleScreen("CAMP", {"menu": (710, 3313)}), other=ground)
        message = flow.step(e.account["bag_events"]["B-1"], "f1", CAMP, "f2", CAMP)
        self.assertIsNone(e.account.get("active_bag_event_id"))
        self.assertIsNone(e.account.get("cmd_ingredient_blocked"))
        self.assertEqual(e.account["bag_events"]["B-1"]["resolution_status"], "RESOLVED")
        self.assertIn("繼續巡場", message)

    def test_old_b_skill_phase_no_longer_retries(self):
        e, flow = self.flow(event(kind="B", phase="SKILL"), SaleScreen("CAMP"))
        flow.step(e.account["bag_events"]["B-1"], "f1", CAMP, "f2", CAMP)
        self.assertEqual(e.account["bag_events"]["B-1"]["sale_phase"], "RETURN")

    def test_a_skip_keeps_block_with_timestamp(self):
        # v24 (#5): 取消 30 分鐘封鎖，跳過出售回營即清空 cmd_ingredient_blocked 並標記 SKIPPED。
        ev_ = event(phase="RETURN", sale_skip_reason="x")
        e, flow = self.flow(ev_, SaleScreen("CAMP"))
        flow.step(e.account["bag_events"]["A-1"], "f1", CAMP, "f2", CAMP)
        self.assertIsNone(e.account["cmd_ingredient_blocked"])
        self.assertEqual(e.account["bag_events"]["A-1"]["resolution_status"], "SKIPPED")
        self.assertNotIn("blocked_since", e.account["bag_events"]["A-1"])


class BlockExpiryTests(unittest.TestCase):
    def test_unsold_block_expires_after_window(self):
        old = (datetime.now(guard.TZ) - timedelta(seconds=sleep_loop.BAG_BLOCK_RETRY_SECONDS + 5)).isoformat()
        account = {"bag_events": {"A-1": {"event_id": "A-1", "kind": "A", "blocked_since": old}},
                   "cmd_ingredient_blocked": "A-1"}
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.cycle_id = "c"
        e.io = mock.Mock()

        @contextmanager
        def update():
            yield {}, {}, account, {}
        e._update = update
        self.assertTrue(e._expire_bag_blocks(account))
        self.assertIsNone(account["cmd_ingredient_blocked"])
        self.assertEqual(account["bag_events"]["A-1"]["resolution_status"], "EXPIRED")

    def test_active_sale_never_expires(self):
        old = (datetime.now(guard.TZ) - timedelta(hours=3)).isoformat()
        account = {"bag_events": {"A-1": {"event_id": "A-1", "kind": "A", "blocked_since": old, "sale_phase": "MENU"}},
                   "cmd_ingredient_blocked": "A-1"}
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.cycle_id = "c"
        self.assertFalse(e._expire_bag_blocks(account))


class ReframeStageCapTests(unittest.TestCase):
    """03:30 live: edge-balloon reframes undid patrol drags within one stage."""

    def engine(self, cp):
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.io = mock.Mock()
        e.io.evidence.return_value = "proof"
        e.deferred = []
        e._collect_stationary = lambda old, new: True
        e._project_track = lambda site, cp_, view: None
        e._defer_collection = lambda frame, view, reason: e.deferred.append(reason) or reason
        e._move = mock.Mock(return_value="moved")

        @contextmanager
        def update():
            yield {}, cp, {}, {}
        e._update = update
        return e

    def test_fourth_reframe_in_the_same_stage_is_deferred(self):
        cp = {"seek": None, "position": [0, 0]}
        run = {"completed_laps": 0, "direction_stages": [],
               "attempts": {}}
        e = self.engine(cp)
        left, top, right, bottom = sleep_loop.ACTION_RECT
        bubble = ("help", ((left + right) // 2, top + 20), None)
        view = SimpleNamespace(reframe_bubbles=(bubble,))
        self.assertEqual(e._stage(run, cp)[1], "up")
        for _ in range(sleep_loop.REFRAME_PANS_PER_STAGE):
            cp.pop("bubble_reframe", None)          # a drag in between resets "consecutive"
            self.assertEqual(e._reframe_bubble([view], view, "f", view, run, cp, sleep_loop.PRIORITY["help"]), "moved")
        cp.pop("bubble_reframe", None)
        result = e._reframe_bubble([view], view, "f", view, run, cp, sleep_loop.PRIORITY["help"])
        self.assertIn("本巡場方向", result)
        self.assertEqual(e._move.call_count, sleep_loop.REFRAME_PANS_PER_STAGE)
        run["direction_stages"].append({"lap": 1, "direction": "up"})
        self.assertEqual(e._stage(run, cp)[1], "down")  # next landscape stage: allowed again
        cp.pop("bubble_reframe", None)
        self.assertEqual(e._reframe_bubble([view], view, "f", view, run, cp, sleep_loop.PRIORITY["help"]), "moved")


class BagPromptTests(unittest.TestCase):
    def reader(self, header, inner):
        r = ev.EventReader.__new__(ev.EventReader)
        r.templates = {}
        lines = [ev.TextLine(header, 300, 900, 400, 60), ev.TextLine(inner, 200, 1300, 800, 60)]
        r.ocr = lambda frame: lines
        return r

    def popup(self, trigger, inner):
        import numpy as np
        frame = np.zeros((2712, 1220, 3), np.uint8)
        r = self.reader("食材包包已滿", inner)
        with mock.patch.object(ev._Screen, "dialog", return_value=(100, 980, 1120, 1800)), \
                mock.patch.object(ev._Screen, "find", return_value=None), \
                mock.patch.object(ev, "_safe_ok", return_value=(610, 1700)):
            return r.popup(frame, trigger)

    def test_sweep_full_bag_is_ground_case(self):
        self.assertEqual(self.popup("BODY", "無法再獲得食材").kind, "BAG_A")
        self.assertEqual(self.popup("PATROL", "").kind, "BAG_A")

    def test_skill_wording_stays_b(self):
        self.assertEqual(self.popup("BODY", "請整理食材，讓寶可夢可以用技能獲得食材。").kind, "BAG_B")


class BackgroundRestartTests(unittest.TestCase):
    """scripts/run_background.ps1 restarts an externally terminated supervisor."""

    def run_wrapper(self, codes):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "scripts").mkdir()
        (tmp / "tools").mkdir()
        (tmp / "patrol_data" / "state").mkdir(parents=True)
        shutil.copy(ROOT / "scripts" / "run_background.ps1", tmp / "scripts" / "run_background.ps1")
        (tmp / "codes.txt").write_text(" ".join(map(str, codes)), encoding="ascii")
        (tmp / "tools" / "sleep_supervisor.py").write_text(
            "import sys, pathlib\n"
            "p = pathlib.Path(__file__).resolve().parents[1] / 'codes.txt'\n"
            "codes = p.read_text().split()\n"
            "p.write_text(' '.join(codes[1:]))\n"
            "print('fake supervisor', ' '.join(sys.argv[1:]))\n"
            "if len(codes) == 1 and codes[0] == '0':\n"
            "    stop = p.parent / 'patrol_data' / 'control' / 'STOP'\n"
            "    stop.parent.mkdir(exist_ok=True)\n"
            "    stop.write_text('test stop command')\n"
            "sys.exit(int(codes[0]))\n", encoding="utf-8")
        env = dict(os.environ, PMS_RESTART_WAIT_SECONDS="1")
        env.pop("PSExecutionPolicyPreference", None)
        done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                               "-Command", "function Get-CimInstance {}\n& '" +
                               str(tmp / "scripts" / "run_background.ps1").replace("'", "''") + "'"],
                              capture_output=True, timeout=240, env=env)
        log = (tmp / "patrol_data" / "state" / "background_console.log").read_text(encoding="utf-8")
        return done.returncode, log

    def test_external_kill_restarts_with_resume_then_normal_exit(self):
        code, log = self.run_wrapper([5, 0])
        self.assertEqual(code, 0)
        self.assertIn("自動重啟", log)
        # v23: the background runner also passes --pokemon-reload-auto.
        self.assertIn("fake supervisor --pokemon-reload-auto --resume", log)

    def test_only_normal_exit_stops_the_service(self):
        code, log = self.run_wrapper([0])
        self.assertEqual(code, 0)
        self.assertNotIn("自動重啟", log)
        code, log = self.run_wrapper([2, 4, 0])
        self.assertEqual(code, 0)
        self.assertEqual(log.count("fake supervisor"), 3)

    def test_restart_continues_after_third_failure(self):
        code, log = self.run_wrapper([5, 5, 5, 5, 0])
        self.assertEqual(code, 0)
        self.assertIn("背景異常累計 4 次", log)
        self.assertEqual(log.count("fake supervisor"), 5)


if __name__ == "__main__":
    unittest.main()
