"""Pokémon Sleep AutoHarvest（全螢幕版）首次設定精靈 / first-run setup wizard.

只用 Python 標準函式庫，套件尚未安裝時也能執行。精靈只做唯讀檢查並寫入本資料夾的
patrol_data\\config；不啟動遊戲、不點擊畫面、不修改模擬器或 Android 設定。
唯一可能對裝置送出的指令是在你同意後執行 `adb connect <你選的 MuMu 連接埠>`。

用法（請用專案根目錄的 setup.ps1 啟動）：
    setup.ps1            互動設定（檢查環境 → 選擇裝置 → 寫入設定）
    setup.ps1 --check    只檢查環境與目前設定，不寫入任何檔案
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "patrol_data" / "config"
DEVICES_TEMPLATE = CONFIG / "devices.template.json"
DEVICES = CONFIG / "devices.json"
SETTINGS_TEMPLATE = CONFIG / "user_settings.template.json"
SETTINGS = CONFIG / "user_settings.json"
MARKER = CONFIG / "setup_complete.json"
REQUIREMENTS = ROOT / "requirements.txt"
PROFILE_ID = "mumu-0-fs"          # 程式內部固定的設定檔名稱；內容由本精靈填入你的裝置
PACKAGE = "jp.pokemon.pokemonsleep"
PYTHON_VERSION = (3, 12)
PACKAGES = (("cv2", "opencv-python"), ("numpy", "numpy"), ("PIL", "Pillow"))
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TZ = timezone(timedelta(hours=8))
SERIAL_RE = re.compile(r"^[A-Za-z0-9._:\-]{1,64}$")


class SetupError(RuntimeError):
    pass


# --------------------------------------------------------------------------- I/O helpers
def say(text=""):
    print(text, flush=True)


def ask(prompt, default=None, *, reader=input):
    suffix = f"（預設 {default}）" if default not in (None, "") else ""
    try:
        answer = reader(f"{prompt}{suffix}：").strip()
    except EOFError:
        answer = ""
    return answer or (default if default is not None else "")


def yes(prompt, default=False, *, reader=input):
    mark = "Y/n" if default else "y/N"
    answer = ask(f"{prompt} [{mark}]", "", reader=reader).lower()
    if not answer:
        return default
    return answer in ("y", "yes", "是", "好")


def run(cmd, timeout=20):
    """Run a command, never raising for a non-zero exit code. Returns (rc, text)."""
    try:
        out = subprocess.run([str(c) for c in cmd], capture_output=True, timeout=timeout, creationflags=FLAGS)
    except FileNotFoundError:
        return 127, "找不到執行檔"
    except subprocess.TimeoutExpired:
        return 124, "逾時"
    text = (out.stdout + out.stderr).decode("utf-8", "replace").strip()
    return out.returncode, text


# --------------------------------------------------------------------------- environment checks
def check_python():
    ok = tuple(sys.version_info[:2]) == PYTHON_VERSION
    return ok, f"Python {sys.version.split()[0]}（需要 {PYTHON_VERSION[0]}.{PYTHON_VERSION[1]}）"


def missing_packages():
    return [pip for module, pip in PACKAGES if importlib.util.find_spec(module) is None]


def install_packages():
    return run([sys.executable, "-m", "pip", "install", "-r", REQUIREMENTS], timeout=1800)


OCR_PROBE = ("Add-Type -AssemblyName System.Runtime.WindowsRuntime;"
             "$null=[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime];"
             "[Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }")


def ocr_languages(runner=run):
    rc, text = runner(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", OCR_PROBE], timeout=60)
    if rc != 0:
        return None
    return [line.strip() for line in text.splitlines() if line.strip()]


def has_zh_hant_ocr(tags):
    return bool(tags) and any(t.lower().startswith("zh-hant") or t.lower() in ("zh-tw",) for t in tags)


# --------------------------------------------------------------------------- adb / MuMu discovery
def adb_candidates(existing=""):
    out = []
    if existing:
        out.append(Path(existing))
    out.append(ROOT / "platform-tools" / "adb.exe")
    which = shutil.which("adb")
    if which:
        out.append(Path(which))
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        out.append(Path(local) / "Android" / "Sdk" / "platform-tools" / "adb.exe")
    out.append(Path(r"C:\platform-tools\adb.exe"))
    for base in program_files():
        out += sorted(Path(base, "Netease").glob("*/nx_main/adb.exe"))
        out += sorted(Path(base, "Netease").glob("*/shell/adb.exe"))
    seen, unique = set(), []
    for p in out:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def program_files():
    roots = []
    for var in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        value = os.environ.get(var)
        if value and value not in roots:
            roots.append(value)
    for drive in ("C:", "D:", "E:"):
        guess = drive + r"\Program Files"
        if guess not in roots:
            roots.append(guess)
    return roots


def find_adb(existing=""):
    return next((p for p in adb_candidates(existing) if p.is_file()), None)


def adb_devices(adb, runner=run):
    rc, text = runner([adb, "devices", "-l"], timeout=20)
    if rc != 0:
        raise SetupError(f"adb devices 失敗：{text}")
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and not line.startswith("*"):
            rows.append({"serial": parts[0], "state": parts[1], "detail": " ".join(parts[2:])})
    return rows


def _host_ports(node, found):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "host_port":
                found.append(str(value))
            _host_ports(value, found)
    elif isinstance(node, list):
        for value in node:
            _host_ports(value, found)
    return found


def find_mumu_vms(roots=None):
    """[{vm, vms_root, ports}] from MuMu vm_config.json files (read-only)."""
    if roots is None:
        roots = sorted({str(p.parent.parent.parent) for base in program_files()
                        for p in Path(base, "Netease").glob("*/vms/*/configs/vm_config.json")})
    found = []
    for root in roots:
        for cfg in sorted(Path(root).glob("*/configs/vm_config.json")):
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ports = [p for p in _host_ports(data, []) if p.isdigit()]
            found.append({"vm": cfg.parent.parent.name, "vms_root": str(Path(root)), "ports": ports})
    return found


def shell(adb, serial, *args, runner=run, timeout=20):
    return runner([adb, "-s", serial, "shell", *args], timeout=timeout)


def device_info(adb, serial, runner=run):
    """Read-only facts about the selected device. Never sends input."""
    info = {"serial": serial}
    rc, info["model"] = shell(adb, serial, "getprop", "ro.product.model", runner=runner)
    if rc != 0:
        raise SetupError(f"無法讀取裝置型號：{info['model']}")
    info["model"] = info["model"].strip()
    _, info["android"] = shell(adb, serial, "getprop", "ro.build.version.release", runner=runner)
    _, uid = shell(adb, serial, "id", "-u", runner=runner)
    info["root"] = uid.strip() == "0"
    rc, path = shell(adb, serial, "pm", "path", PACKAGE, runner=runner)
    info["game_installed"] = rc == 0 and "package:" in path
    _, dump = shell(adb, serial, "dumpsys", "package", PACKAGE, runner=runner, timeout=30)
    match = re.search(r"versionName=(\S+)", dump or "")
    info["game_version"] = match.group(1) if match else ""
    _, displays = shell(adb, serial, "dumpsys", "display", runner=runner, timeout=30)
    sizes = []
    for w, h in re.findall(r"real (\d+) x (\d+)", displays or ""):
        pair = (int(w), int(h))
        if pair not in sizes:
            sizes.append(pair)
    info["display_sizes"] = sizes
    info["landscape_16_10"] = any(w > h and w * 10 == h * 16 for w, h in sizes)
    return info


# --------------------------------------------------------------------------- running-program guard
def running_controllers(runner=run):
    """Command lines of sleep_cmd.py / sleep_supervisor.py processes on this PC."""
    script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='py.exe' OR Name='pythonw.exe'\" | "
              "Where-Object { $_.CommandLine -match 'sleep_(cmd|supervisor)\\.py' } | ForEach-Object { $_.CommandLine }")
    rc, text = runner(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], timeout=60)
    if rc != 0:
        return None
    return [line for line in text.splitlines() if line.strip()]


def own_controllers(lines):
    root = str(ROOT).lower().rstrip("\\") + "\\"
    return [line for line in lines or () if root in line.lower()]


def is_tcp_serial(serial):
    """host:port form, as sleep_adb_init requires (it connects that address itself)."""
    host, sep, port = str(serial).rpartition(":")
    return bool(sep and host and port.isdigit() and 0 < int(port) < 65536)


# --------------------------------------------------------------------------- configuration files
def build_devices(template, *, adb_path, serial, backups, model, vm, vms_root, android_id=""):
    data = json.loads(json.dumps(template))
    profile = data["profiles"][PROFILE_ID]
    profile.update(adb_path=str(adb_path), adb_serial=serial, adb_backup_serials=list(backups),
                   model=model, android_id=android_id or "")
    if vm:
        profile["mumu_vm"] = vm
        profile["device_type"] = "emulator_mumu"
    else:
        profile.pop("mumu_vm", None)
    if vms_root:
        profile["mumu_vms_root"] = vms_root
    else:
        profile.pop("mumu_vms_root", None)
    data["device_aliases"] = {"mumu": PROFILE_ID}
    data.pop("_note", None)
    return data


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


RUNTIME = ROOT / "patrol_data" / "state" / "runtime.json"
GUARD = ROOT / "tools" / "patrol_guard.py"


def init_runtime(runner=run):
    """Create patrol_data\\state\\runtime.json once (same as `patrol_guard.py init`).

    The patrol program refuses to start without it ("Runtime absent; use init").
    An existing file is never replaced. Returns (ok, message)."""
    if RUNTIME.is_file():
        return True, "狀態檔已存在，保留原檔"
    rc, text = runner([sys.executable, "-B", GUARD, "init", "--session", "cmd",
                       "--authorization", "本機自動巡場"], timeout=60)
    if rc == 0 and RUNTIME.is_file():
        return True, "已建立狀態檔 patrol_data\\state\\runtime.json"
    return False, "無法建立狀態檔：" + (text.strip().splitlines()[-1] if text.strip() else f"代碼 {rc}")


def current_summary():
    if not DEVICES.is_file():
        return "尚未設定裝置（patrol_data\\config\\devices.json 不存在）"
    try:
        profile = load_json(DEVICES)["profiles"][PROFILE_ID]
    except (OSError, ValueError, KeyError) as exc:
        return f"devices.json 無法讀取：{exc}"
    settings = load_json(SETTINGS) if SETTINGS.is_file() else {}
    return (f"裝置 {profile.get('adb_serial')}（{profile.get('model')}，MuMu {profile.get('mumu_vm') or '-'}），"
            f"adb {profile.get('adb_path') or '自動尋找'}，"
            f"自動經寶可夢頁重載營地：{'開啟' if settings.get('pokemon_reload_auto', True) else '關閉'}")


# --------------------------------------------------------------------------- wizard
def environment_report(reader=input, *, interactive=True):
    problems = []
    ok, text = check_python()
    say(("✓ " if ok else "✗ ") + text)
    if not ok:
        problems.append("請安裝 Python 3.12（勾選 py launcher），再用 setup.ps1 重新執行本精靈。")
    missing = missing_packages()
    if missing:
        say("✗ 缺少套件：" + "、".join(missing))
        if interactive and yes("要現在執行 pip install -r requirements.txt 安裝嗎？", True, reader=reader):
            rc, out = install_packages()
            say(out[-1500:])
            missing = missing_packages()
        if missing:
            problems.append("缺少 Python 套件：" + "、".join(missing))
        else:
            say("✓ Python 套件已安裝")
    else:
        say("✓ Python 套件 opencv-python、numpy、Pillow 已安裝")
    tags = ocr_languages()
    if tags is None:
        say("✗ 無法查詢 Windows OCR（需要 Windows 10／11 的 Windows PowerShell 5.1）")
        problems.append("Windows OCR 無法查詢")
    elif has_zh_hant_ocr(tags):
        say("✓ Windows OCR 已有繁體中文（" + ", ".join(t for t in tags if t.lower().startswith("zh")) + "）")
    else:
        say("✗ Windows OCR 缺少繁體中文：請到 設定 → 時間與語言 → 語言與地區，新增「中文（台灣）」並安裝「光學字元辨識」選用功能。")
        problems.append("Windows OCR 缺少繁體中文（zh-Hant-TW）")
    return problems


def choose_device(adb, reader=input, runner=run):
    rows = adb_devices(adb, runner)
    vms = find_mumu_vms()
    choices = []
    for row in rows:
        choices.append({"serial": row["serial"], "state": row["state"], "vm": None, "vms_root": None})
    for vm in vms:
        for port in vm["ports"]:
            serial = f"127.0.0.1:{port}"
            match = next((c for c in choices if c["serial"] == serial), None)
            if match:
                match.update(vm=vm["vm"], vms_root=vm["vms_root"])
            else:
                choices.append({"serial": serial, "state": "未連線", "vm": vm["vm"], "vms_root": vm["vms_root"]})
    if not choices:
        raise SetupError("沒有偵測到 ADB 裝置，也找不到 MuMu 的 vm_config.json。請先開啟模擬器並啟用 ADB。")
    say("")
    say("找到以下裝置（程式只會操作你在這裡選定的一台）：")
    for i, c in enumerate(choices, 1):
        vm = f"  MuMu：{c['vm']}" if c["vm"] else ""
        say(f"  {i}. {c['serial']}  狀態：{c['state']}{vm}")
    while True:
        pick = ask("請輸入要操作的裝置編號（輸入 0 取消）", "", reader=reader)
        if pick == "0":
            raise SetupError("已取消，未寫入任何設定。")
        if pick.isdigit() and 1 <= int(pick) <= len(choices):
            chosen = choices[int(pick) - 1]
            if not is_tcp_serial(chosen["serial"]):
                say(f"{chosen['serial']} 不是「主機:連接埠」形式。全螢幕版以 TCP 連接 MuMu（例如 127.0.0.1:16384），"
                    "請改選清單中 127.0.0.1:連接埠 的項目。")
                continue
            break
        say("請輸入清單中的編號。")
    if chosen["state"] != "device":
        if chosen["vm"] and yes(f"{chosen['serial']} 尚未連線，要執行 adb connect {chosen['serial']} 嗎？", True, reader=reader):
            rc, text = runner([adb, "connect", chosen["serial"]], timeout=30)
            say(text)
            rows = adb_devices(adb, runner)
            chosen["state"] = next((r["state"] for r in rows if r["serial"] == chosen["serial"]), "未連線")
        if chosen["state"] != "device":
            raise SetupError(f"{chosen['serial']} 目前不可用（{chosen['state']}）。請確認模擬器已開機、ADB 已啟用後重新執行。")
    return chosen, vms


def wizard(reader=input, runner=run):
    say("=" * 60)
    say(" Pokémon Sleep AutoHarvest（全螢幕版）首次設定精靈")
    say("=" * 60)
    say("本精靈只做唯讀檢查並寫入本資料夾的設定檔，不會啟動遊戲或點擊畫面。")
    say("目前設定：" + current_summary())
    say("")
    lines = running_controllers(runner)
    if own_controllers(lines):
        raise SetupError("本資料夾的自動化程式正在執行。請先在控制台選 4 正常停止，再重新設定。")
    if lines:
        say("⚠ 這台電腦上有其他資料夾的自動化程式正在執行。同一台模擬器同時只能由一套程式控制，請不要選它正在使用的裝置。")
    problems = environment_report(reader)
    say("")
    existing = ""
    if DEVICES.is_file():
        try:
            existing = load_json(DEVICES)["profiles"][PROFILE_ID].get("adb_path", "")
        except (OSError, ValueError, KeyError):
            existing = ""
    adb = find_adb(existing)
    if adb is None:
        typed = ask("找不到 adb.exe。請輸入 adb.exe 的完整路徑（例如 MuMu 安裝目錄的 nx_main\\adb.exe）", "", reader=reader)
        adb = Path(typed.strip('"')) if typed else None
        if not adb or not adb.is_file():
            raise SetupError("找不到 adb.exe，未寫入設定。可把 Android platform-tools 解壓到本資料夾的 platform-tools\\。")
    rc, version = runner([adb, "version"])
    say(f"✓ ADB：{adb}（{version.splitlines()[0] if version else '版本未知'}）")
    chosen, vms = choose_device(adb, reader, runner)
    info = device_info(adb, chosen["serial"], runner)
    say("")
    say("裝置檢查結果：")
    say(f"  型號 {info['model']}，Android {info['android'] or '?'}")
    say(("  ✓ " if info["root"] else "  ✗ ") + ("ADB 以 root 執行" if info["root"] else "ADB 不是 root：請在 MuMu 設定開啟 Root 權限（雙指縮放與通知需要）"))
    say(("  ✓ " if info["game_installed"] else "  ✗ ") + (f"已安裝 Pokémon Sleep {info['game_version']}".strip()
                                                       if info["game_installed"] else "找不到 Pokémon Sleep（jp.pokemon.pokemonsleep）"))
    sizes = "、".join(f"{w}×{h}" for w, h in info["display_sizes"]) or "未讀到"
    say(("  ✓ " if info["landscape_16_10"] else "  ⚠ ") + f"顯示器尺寸：{sizes}" +
        ("" if info["landscape_16_10"] else "（遊戲開啟時需在 16:10 橫向顯示器；程式啟動時會再實際核對）"))
    if not info["game_installed"]:
        problems.append("裝置上沒有安裝 Pokémon Sleep")
    if not info["root"]:
        problems.append("ADB 不是 root")
    backups = []
    if chosen["vm"]:
        vm = next(v for v in vms if v["vm"] == chosen["vm"])
        backups = [f"127.0.0.1:{p}" for p in vm["ports"] if f"127.0.0.1:{p}" != chosen["serial"]]
    else:
        problems.append("找不到這個連接埠所屬的 MuMu vm_config.json；全螢幕版只在 MuMu 模擬器驗證過，啟動時可能無法通過裝置檢查")
    say("")
    reload_auto = yes("背景執行時，若上一循環留下未確認的掉落物，是否允許每 30 分鐘最多一次經「寶可夢」頁面重新載入營地？（預設與原版相同：是）",
                      True, reader=reader)
    say("")
    say("即將寫入：")
    say(f"  裝置 {chosen['serial']}（{info['model']}）" + (f"，MuMu {chosen['vm']}" if chosen["vm"] else ""))
    if backups:
        say(f"  同一台 MuMu 的備援連接埠：{'、'.join(backups)}")
    say(f"  adb：{adb}")
    if problems:
        say("  尚待處理：" + "；".join(problems))
    if not yes("確認寫入設定？", True, reader=reader):
        raise SetupError("已取消，未寫入任何設定。")
    template = load_json(DEVICES_TEMPLATE)
    devices = build_devices(template, adb_path=adb, serial=chosen["serial"], backups=backups, model=info["model"],
                            vm=chosen["vm"], vms_root=chosen["vms_root"])
    settings = load_json(SETTINGS_TEMPLATE)
    settings["pokemon_reload_auto"] = bool(reload_auto)
    atomic_write(DEVICES, devices)
    atomic_write(SETTINGS, settings)
    if missing_packages():
        problems.append("缺少 Python 套件，尚未建立狀態檔（安裝後重新執行 setup.ps1）")
    else:
        ok, text = init_runtime(runner)
        say(("✓ " if ok else "✗ ") + text)
        if not ok:
            problems.append(text)
    atomic_write(MARKER, {"schema": 1, "completed_at": datetime.now(TZ).isoformat(timespec="seconds"),
                          "serial": chosen["serial"], "model": info["model"], "mumu_vm": chosen["vm"],
                          "open_problems": problems})
    say("")
    say("✓ 設定完成：" + current_summary())
    if problems:
        say("⚠ 尚有待處理項目，處理後再啟動：" + "；".join(problems))
    say("下一步：雙擊「開啟控制台」（或執行 控制台.ps1），先開啟遊戲並停在營地，再選 1 啟動。")
    return 0


def check_only():
    say("目前設定：" + current_summary())
    problems = environment_report(interactive=False)
    if not MARKER.is_file():
        problems.append("尚未完成首次設定")
    if not RUNTIME.is_file():
        problems.append("尚未建立狀態檔 patrol_data\\state\\runtime.json（執行 setup.ps1 會自動建立）")
    say("")
    say("檢查結果：" + ("全部通過" if not problems else "；".join(problems)))
    return 0 if not problems else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pokémon Sleep AutoHarvest 全螢幕版首次設定精靈")
    parser.add_argument("--check", action="store_true", help="只檢查環境與目前設定，不寫入檔案")
    args = parser.parse_args(argv)
    try:
        return check_only() if args.check else wizard()
    except SetupError as exc:
        say("")
        say(f"未完成：{exc}")
        return 2
    except KeyboardInterrupt:
        say("")
        say("已中止，未寫入任何設定。")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
