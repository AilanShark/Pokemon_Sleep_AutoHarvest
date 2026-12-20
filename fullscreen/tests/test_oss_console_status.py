"""Offline tests for the open-source console status (scripts/console_status.ps1,
scripts/control_details.ps1). Runs Windows PowerShell 5.1 on fixture data in a
temporary folder; never starts the patrol, never touches a device."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which("powershell.exe")
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ps(script, cwd):
    # The script goes into a temporary .ps1 file (UTF-8 with BOM for Windows PowerShell 5.1),
    # so the command line itself carries no fixture text.
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", encoding="utf-8-sig", delete=False, dir=cwd) as handle:
        handle.write(script)
    try:
        out = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", handle.name],
                             capture_output=True, timeout=120, cwd=cwd, creationflags=FLAGS)
    finally:
        os.unlink(handle.name)
    return out.returncode, out.stdout.decode("utf-8", "replace"), out.stderr.decode("utf-8", "replace")


@unittest.skipUnless(POWERSHELL and os.name == "nt", "Windows PowerShell required")
class ConsoleStatus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="oss_console_"))
        shutil.copytree(ROOT / "scripts", cls.tmp / "scripts")
        (cls.tmp / "tools").mkdir()
        shutil.copy2(ROOT / "tools" / "sleep_cmd.py", cls.tmp / "tools" / "sleep_cmd.py")
        for sub in ("control", "state", "config"):
            (cls.tmp / "patrol_data" / sub).mkdir(parents=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def summary(self, running, heartbeat, setup=True, markers=(), reason=None):
        control = self.tmp / "patrol_data" / "control"
        for name in ("STOP", "PAUSE", "USER_P"):
            (control / name).unlink(missing_ok=True)
        for name in markers:
            (control / name).write_text("test", encoding="utf-8")
        hb = "$null" if heartbeat is None else (
            "[pscustomobject]@{state='%s'; pid=%d; reason=%s}" % (heartbeat[0], heartbeat[1],
                                                                 "'" + reason + "'" if reason else "$null"))
        procs = ",".join("[pscustomobject]@{CommandLine='python.exe -u %s\\tools\\%s'; ProcessId=%d}" % (self.tmp, n, p)
                         for n, p in running) or ""
        script = f"""
$OutputEncoding = [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$root = '{self.tmp}'
$data = Join-Path $root 'patrol_data'
$control = Join-Path $data 'control'
$protectedWaitPath = Join-Path $data 'state\\protected_wait.json'
. (Join-Path $root 'scripts\\console_status.ps1')
$r = Get-StatusSummary -Running @({procs}) -Heartbeat ({hb}) -Setup ${str(setup).lower()} -Others @()
[pscustomobject]@{{State=$r.State; Note=$r.Note; Color=$r.Color}} | ConvertTo-Json -Compress
"""
        rc, out, err = ps(script, self.tmp)
        self.assertEqual(rc, 0, err)
        return json.loads(out.strip().splitlines()[-1])

    def test_state_mapping(self):
        sup, child = ("sleep_supervisor.py --pokemon-reload-auto", 10), ("sleep_cmd.py --resume", 11)
        cases = [
            ([], None, True, (), None, "已停止"),
            ([], None, False, (), None, "已停止"),
            ([], ("safety_stop", 1), True, (), "UNKNOWN_SCREEN：x", "錯誤中"),
            ([], ("safety_stop", 1), True, (), "MUMU_PORT_NOT_READY：127.0.0.1:1", "裝置離線"),
            ([], ("stopped", 1), True, ("STOP",), None, "已停止"),
            ([sup], ("reset_requested", 1), True, (), None, "自動復原中"),
            ([sup], None, True, (), None, "啟動中"),
            ([sup, child], ("starting", 11), True, (), None, "啟動中"),
            ([sup, child], ("running", 99), True, (), None, "啟動中"),
            ([sup, child], ("running", 11), True, (), None, "運行中"),
            ([sup, child], ("running", 11), True, ("PAUSE",), None, "人工等待中"),
            ([sup, child], ("manual_wait", 11), True, (), None, "保護等待中"),
            ([sup, child], ("external_wait", 11), True, (), None, "保護等待中"),
            ([sup, child], ("user_paused", 11), True, (), None, "人工等待中"),
            ([sup, child], ("auto_wait", 11), True, (), "LOAD_STAGE_TIMEOUT", "自動復原中"),
            ([sup, child], ("auto_wait", 11), True, (), "DEVICE_DISCONNECTED", "裝置離線"),
            ([sup, child], ("abnormal_paused", 11), True, (), "x", "錯誤中"),
            ([sup, child], ("rule_stop", 11), True, (), "SKILL_CAP_70", "錯誤中"),
            ([sup, child], ("finite_end", 11), True, (), None, "已停止"),
        ]
        for running, hb, setup, markers, reason, expected in cases:
            with self.subTest(running=running, hb=hb, markers=markers, reason=reason):
                result = self.summary(running, hb, setup, markers, reason)
                self.assertEqual(result["State"], expected, result)
                self.assertTrue(result["Note"])
        self.assertIn("首次設定", self.summary([], None, setup=False)["Note"])

    def test_details_window_renders_fixture_state(self):
        state = self.tmp / "patrol_data" / "state"
        (state / "supervisor_heartbeat.json").write_text(json.dumps({
            "state": "running", "pid": 4242, "serial": "127.0.0.1:16384", "program": "test-program",
            "code": "abcdef123456", "steps": 12, "inputs": 34, "updated_at": "2026-12-19T10:00:00+08:00"}), encoding="utf-8")
        (state / "supervisor.json").write_text(json.dumps({"consecutive_resets": 0, "serial": "127.0.0.1:16384"}),
                                               encoding="utf-8")
        (state / "runtime.json").write_text(json.dumps({
            "runs": {"r1": {"trigger_count": 7, "completed_laps": 2, "parameters": {"laps": 4},
                            "direction_stages": [1, 2, 3, 4, 5], "status": "IN_PROGRESS"}},
            "accounts": {"main-account": {"social_schedule": {"last_success_slot": "2026-12-19T08:00:00+08:00",
                                                              "result": "REWARD_CONFIRMED"}}}}), encoding="utf-8")
        (self.tmp / "patrol_data" / "config" / "devices.json").write_text(json.dumps({
            "profiles": {"mumu-0-fs": {"model": "SM-TEST", "adb_serial": "127.0.0.1:16384"}}}), encoding="utf-8")
        script = (f"$OutputEncoding = [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
                  f"& '{self.tmp}\\scripts\\control_details.ps1' -Once")
        rc, out, err = ps(script, self.tmp)
        self.assertEqual(rc, 0, err)
        for text in ("目前狀態", "上次心跳版本：test-program", "程式指紋：abcdef123456", "累計 12 步 ／ 34 次輸入",
                     "第 7 循環", "已完成 2/4 圈", "社群研究：最近完成時段 2026-12-19T08:00", "固定排程",
                     "裝置設定：mumu-0-fs", "SM-TEST"):
            self.assertIn(text, out)
        self.assertNotIn("錯誤", err)

    def test_panel_and_details_parse(self):
        names = ("control_panel.ps1", "control_details.ps1", "console_status.ps1", "make_shortcuts.ps1",
                 "start_background.ps1", "run_background.ps1", "console_start.ps1", "control_background.ps1")
        for name in names:
            path = self.tmp / "scripts" / name
            script = (f"$t=$null; $e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$t, [ref]$e); "
                      f"if ($e.Count) {{ $e | ForEach-Object {{ $_.Message }}; exit 1 }}")
            rc, out, err = ps(script, self.tmp)
            self.assertEqual(rc, 0, f"{name}: {out} {err}")

    def test_no_personal_fallback_serial(self):
        text = (ROOT / "scripts" / "control_panel.ps1").read_text(encoding="utf-8-sig")
        text += (ROOT / "scripts" / "console_status.ps1").read_text(encoding="utf-8-sig")
        self.assertNotIn("127.0.0.1:16384", text)


if __name__ == "__main__":
    unittest.main()
