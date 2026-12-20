"""Bounded automatic resume after local/transient engine blocks."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import sleep_cmd  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class AutoResumeTest(unittest.TestCase):
    def test_only_local_codes_are_resumed(self):
        auto = sleep_cmd.AutoResume(Clock())
        self.assertTrue(auto.allow("STALE_FRAME：三次重新定位仍無法在輸入前確認畫面"))
        self.assertTrue(auto.allow("PROTECTED_REGION_UNCERTAIN：上方沒有可在兩張畫面驗證的安全拖曳路徑"))
        # v17x (user rule 2026-12-01 15:03): these are retried, not final stops.
        for reason in ("HUMAN_ACTIVE：三個完整等待視窗後仍有新的操作跡象",
                       "MANUAL_RECOVERY_UNKNOWN：恢復過程未能確認穩定畫面",
                       "UNSUPPORTED_CAMP_SCENE：目前營地地形尚未通過此辨識器校準",
                       # v18 已提交交易由 AUDIT 重新核對，不重新提交。
                       "SALE_UNCERTAIN"):
            self.assertTrue(sleep_cmd.AutoResume(Clock()).allow(reason), reason)
        for reason in ("LOCK_HELD：先前的工作階段仍持有輸入權",
                       "BOUNDARY_UNCONFIRMED：lap-1-up 已達 24 次拖曳",
                       "未完成循環與啟動計數不一致"):
            self.assertFalse(auto.allow(reason), reason)

    def test_rate_limit_is_per_rolling_hour(self):
        clock = Clock()
        auto = sleep_cmd.AutoResume(clock)
        for _ in range(sleep_cmd.AUTO_RESUME_LIMIT):
            self.assertTrue(auto.allow("UNKNOWN_SCREEN：x"))
            clock.t += 60
        self.assertFalse(auto.allow("UNKNOWN_SCREEN：x"))
        clock.t += sleep_cmd.AUTO_RESUME_WINDOW_SECONDS
        self.assertTrue(auto.allow("LOAD_STAGE_TIMEOUT：x"))

    def test_manual_wait_constants_untouched(self):
        import sleep_manual
        self.assertEqual(sleep_manual.MANUAL_WAIT_SECONDS, 120.0)
        self.assertEqual(sleep_manual.MAX_WAIT_WINDOWS, 3)


if __name__ == "__main__":
    unittest.main()
