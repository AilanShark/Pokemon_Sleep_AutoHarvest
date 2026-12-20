"""Offline tests for the open-source first-run setup wizard (setup/setup_wizard.py).

No adb, no emulator, no network: every external command goes through a fake runner.
All files are written into a temporary folder.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "setup"))
import setup_wizard as wiz  # noqa: E402


class FakeRunner:
    def __init__(self, table, connect_turns_device=False):
        self.table = table
        self.calls = []
        self.connected = False
        self.connect_turns_device = connect_turns_device

    def __call__(self, cmd, timeout=20):
        cmd = [str(c) for c in cmd]
        self.calls.append(cmd)
        if cmd[1:2] == ["connect"]:
            self.connected = self.connect_turns_device
            return 0, f"connected to {cmd[2]}"
        if cmd[1:3] == ["devices", "-l"]:
            state = "device" if self.connected else self.table.get("state", "offline")
            rows = self.table.get("devices", [])
            text = "List of devices attached\n" + "\n".join(f"{s} {state if s == self.table.get('target') else st} model:x"
                                                           for s, st in rows)
            return 0, text
        if cmd[1:2] == ["version"]:
            return 0, "Android Debug Bridge version 1.0.41"
        if cmd[:1] and cmd[0].endswith("powershell.exe"):
            return 0, ""
        if "shell" in cmd:
            args = cmd[cmd.index("shell") + 1:]
            key = " ".join(args)
            for prefix, answer in self.table.get("shell", {}).items():
                if key.startswith(prefix):
                    return answer
            return 1, "unknown"
        if "patrol_guard.py" in " ".join(cmd):
            wiz.RUNTIME.parent.mkdir(parents=True, exist_ok=True)
            wiz.RUNTIME.write_text("{}", encoding="utf-8")
            return 0, '{"ok": true}'
        return 1, "unexpected " + " ".join(cmd)


SHELL_OK = {
    "getprop ro.product.model": (0, "SM-TEST\n"),
    "getprop ro.build.version.release": (0, "12\n"),
    "id -u": (0, "0\n"),
    "pm path jp.pokemon.pokemonsleep": (0, "package:/data/app/base.apk\n"),
    "dumpsys package jp.pokemon.pokemonsleep": (0, "    versionName=3.10.0\n"),
    "dumpsys display": (0, "DisplayDeviceInfo{... real 1440 x 3440 ...}\nDisplayDeviceInfo{... real 2304 x 1440 ...}\n"),
}


class TempProject(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="oss_setup_"))
        self.saved = {k: getattr(wiz, k) for k in ("ROOT", "CONFIG", "DEVICES_TEMPLATE", "DEVICES", "SETTINGS_TEMPLATE",
                                                    "SETTINGS", "MARKER", "RUNTIME", "GUARD")}
        config = self.tmp / "patrol_data" / "config"
        config.mkdir(parents=True)
        shutil.copy2(ROOT / "patrol_data" / "config" / "devices.template.json", config / "devices.template.json")
        shutil.copy2(ROOT / "patrol_data" / "config" / "user_settings.template.json", config / "user_settings.template.json")
        wiz.ROOT = self.tmp
        wiz.CONFIG = config
        wiz.DEVICES_TEMPLATE = config / "devices.template.json"
        wiz.DEVICES = config / "devices.json"
        wiz.SETTINGS_TEMPLATE = config / "user_settings.template.json"
        wiz.SETTINGS = config / "user_settings.json"
        wiz.MARKER = config / "setup_complete.json"
        wiz.RUNTIME = self.tmp / "patrol_data" / "state" / "runtime.json"
        wiz.GUARD = self.tmp / "tools" / "patrol_guard.py"
        self.out = []
        self.saved_say = wiz.say
        wiz.say = lambda text="": self.out.append(str(text))

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(wiz, k, v)
        wiz.say = self.saved_say
        shutil.rmtree(self.tmp, ignore_errors=True)


class PureFunctions(unittest.TestCase):
    def test_tcp_serial(self):
        self.assertTrue(wiz.is_tcp_serial("127.0.0.1:16384"))
        self.assertFalse(wiz.is_tcp_serial("emulator-5554"))
        self.assertFalse(wiz.is_tcp_serial("127.0.0.1:"))
        self.assertFalse(wiz.is_tcp_serial("127.0.0.1:70000"))

    def test_zh_hant_ocr(self):
        self.assertTrue(wiz.has_zh_hant_ocr(["en-US", "zh-Hant-TW"]))
        self.assertTrue(wiz.has_zh_hant_ocr(["zh-TW"]))
        self.assertFalse(wiz.has_zh_hant_ocr(["en-US", "zh-Hans-CN"]))
        self.assertFalse(wiz.has_zh_hant_ocr([]))

    def test_template_has_placeholders_only(self):
        template = json.loads((ROOT / "patrol_data" / "config" / "devices.template.json").read_text(encoding="utf-8"))
        self.assertEqual(template["device_aliases"], {"mumu": "mumu-0-fs"})
        self.assertEqual(list(template["profiles"]), ["mumu-0-fs"])
        profile = template["profiles"]["mumu-0-fs"]
        self.assertEqual(profile["android_id"], "")
        self.assertEqual(profile["adb_backup_serials"], [])
        self.assertNotIn("127.0.0.1:16384", json.dumps(profile["adb_backup_serials"]))
        self.assertEqual(profile["screen_geometry"]["width"], 3840)
        self.assertEqual(profile["zoom_method"], "ROOT_SENDEVENT_TWO_POINTER")

    def test_build_devices(self):
        template = json.loads((ROOT / "patrol_data" / "config" / "devices.template.json").read_text(encoding="utf-8"))
        data = wiz.build_devices(template, adb_path=r"C:\adb\adb.exe", serial="127.0.0.1:16416",
                                 backups=["127.0.0.1:5557"], model="SM-TEST", vm="MuMuPlayerGlobal-12.0-1",
                                 vms_root=r"D:\MuMu\vms")
        profile = data["profiles"]["mumu-0-fs"]
        self.assertEqual(profile["adb_serial"], "127.0.0.1:16416")
        self.assertEqual(profile["adb_backup_serials"], ["127.0.0.1:5557"])
        self.assertEqual(profile["model"], "SM-TEST")
        self.assertEqual(profile["mumu_vm"], "MuMuPlayerGlobal-12.0-1")
        self.assertEqual(profile["mumu_vms_root"], r"D:\MuMu\vms")
        self.assertNotIn("_note", data)
        self.assertEqual(template["profiles"]["mumu-0-fs"]["adb_backup_serials"], [], "template must stay unchanged")
        no_vm = wiz.build_devices(template, adb_path="adb.exe", serial="127.0.0.1:1", backups=[], model="X",
                                  vm=None, vms_root=None)
        self.assertNotIn("mumu_vm", no_vm["profiles"]["mumu-0-fs"])
        self.assertNotIn("mumu_vms_root", no_vm["profiles"]["mumu-0-fs"])

    def test_own_controllers_needs_folder_boundary(self):
        saved = wiz.ROOT
        try:
            wiz.ROOT = Path(r"D:\PMSleep\fullscreen")
            lines = [r"python.exe -u D:\PMSleep\fullscreen\tools\sleep_supervisor.py",
                     r"python.exe -u D:\PMSleep\fullscreen2\tools\sleep_cmd.py",
                     r"python.exe -u D:\PMSleep\tools\sleep_cmd.py"]
            self.assertEqual(wiz.own_controllers(lines), lines[:1])
            self.assertEqual(wiz.own_controllers(None), [])
        finally:
            wiz.ROOT = saved


class DeviceInfo(unittest.TestCase):
    def test_reads_facts_without_input(self):
        runner = FakeRunner({"shell": SHELL_OK})
        info = wiz.device_info("adb.exe", "127.0.0.1:16384", runner)
        self.assertEqual(info["model"], "SM-TEST")
        self.assertTrue(info["root"])
        self.assertTrue(info["game_installed"])
        self.assertEqual(info["game_version"], "3.10.0")
        self.assertIn((2304, 1440), info["display_sizes"])
        self.assertTrue(info["landscape_16_10"])
        for call in runner.calls:
            joined = " ".join(call)
            self.assertNotIn("input", call, joined)
            self.assertNotIn(" am ", f" {joined} ")
            self.assertNotIn("monkey", joined)
            self.assertNotIn("wm ", joined)
            self.assertNotIn("settings put", joined)


class Wizard(TempProject):
    def run_wizard(self, answers, table):
        answers = list(answers)
        runner = FakeRunner(table, connect_turns_device=True)
        saved = (wiz.find_adb, wiz.find_mumu_vms, wiz.environment_report)
        wiz.find_adb = lambda existing="": Path("adb.exe")
        wiz.find_mumu_vms = lambda roots=None: [{"vm": "MuMuPlayerGlobal-12.0-1", "vms_root": r"D:\MuMu\vms",
                                                  "ports": ["16416", "5557"]}]
        wiz.environment_report = lambda reader=input, interactive=True: []
        try:
            return wiz.wizard(reader=lambda prompt: answers.pop(0) if answers else "", runner=runner), runner
        finally:
            wiz.find_adb, wiz.find_mumu_vms, wiz.environment_report = saved

    def test_full_flow_writes_settings_and_runtime(self):
        table = {"devices": [("emulator-5554", "device"), ("127.0.0.1:16416", "offline")],
                 "target": "127.0.0.1:16416", "shell": SHELL_OK}
        # 1st pick emulator-5554 (refused: not host:port), then 2 = 127.0.0.1:16416, connect yes,
        # reload default (Enter), confirm yes.
        code, runner = self.run_wizard(["1", "2", "y", "", "y"], table)
        self.assertEqual(code, 0)
        devices = json.loads(wiz.DEVICES.read_text(encoding="utf-8"))
        profile = devices["profiles"]["mumu-0-fs"]
        self.assertEqual(profile["adb_serial"], "127.0.0.1:16416")
        self.assertEqual(profile["adb_backup_serials"], ["127.0.0.1:5557"])
        self.assertEqual(profile["mumu_vm"], "MuMuPlayerGlobal-12.0-1")
        self.assertEqual(profile["model"], "SM-TEST")
        settings = json.loads(wiz.SETTINGS.read_text(encoding="utf-8"))
        self.assertTrue(settings["pokemon_reload_auto"])
        marker = json.loads(wiz.MARKER.read_text(encoding="utf-8"))
        self.assertEqual(marker["serial"], "127.0.0.1:16416")
        self.assertTrue(wiz.RUNTIME.is_file())
        self.assertIn(["adb.exe", "connect", "127.0.0.1:16416"], runner.calls)
        self.assertTrue(any("不是「主機:連接埠」形式" in line for line in self.out))
        # No call ever targets the refused serial.
        self.assertFalse(any("emulator-5554" in call for call in runner.calls))

    def test_cancel_writes_nothing(self):
        table = {"devices": [("127.0.0.1:16416", "device")], "target": "127.0.0.1:16416", "state": "device",
                 "shell": SHELL_OK}
        with self.assertRaises(wiz.SetupError):
            self.run_wizard(["0"], table)
        self.assertFalse(wiz.DEVICES.exists())
        self.assertFalse(wiz.MARKER.exists())

    def test_decline_confirmation_writes_nothing(self):
        table = {"devices": [("127.0.0.1:16416", "device")], "target": "127.0.0.1:16416", "state": "device",
                 "shell": SHELL_OK}
        with self.assertRaises(wiz.SetupError):
            self.run_wizard(["1", "n", "n"], table)
        self.assertFalse(wiz.DEVICES.exists())
        self.assertFalse(wiz.SETTINGS.exists())

    def test_reload_switch_off(self):
        table = {"devices": [("127.0.0.1:16416", "device")], "target": "127.0.0.1:16416", "state": "device",
                 "shell": SHELL_OK}
        code, _ = self.run_wizard(["1", "n", "y"], table)
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(wiz.SETTINGS.read_text(encoding="utf-8"))["pokemon_reload_auto"])

    def test_existing_runtime_is_kept(self):
        wiz.RUNTIME.parent.mkdir(parents=True)
        wiz.RUNTIME.write_text('{"keep": 1}', encoding="utf-8")
        ok, _ = wiz.init_runtime(runner=lambda *a, **k: (1, "must not run"))
        self.assertTrue(ok)
        self.assertEqual(json.loads(wiz.RUNTIME.read_text(encoding="utf-8")), {"keep": 1})

    def test_refuses_while_own_program_runs(self):
        saved = wiz.running_controllers
        wiz.running_controllers = lambda runner=None: [f"python.exe -u {wiz.ROOT}\\tools\\sleep_cmd.py --resume"]
        try:
            with self.assertRaises(wiz.SetupError):
                self.run_wizard([], {"devices": [], "shell": SHELL_OK})
        finally:
            wiz.running_controllers = saved
        self.assertFalse(wiz.DEVICES.exists())


if __name__ == "__main__":
    unittest.main()
