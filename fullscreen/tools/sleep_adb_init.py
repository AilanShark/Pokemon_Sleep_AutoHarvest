"""Bounded ADB start-up for the one MuMu instance named in the device profile.

Root cause it fixes (2026-11-26 10:15): after a PC restart the ADB server only
auto-discovers MuMu through its 5555 port as `emulator-5554`; the
`127.0.0.1:16384` transport the profile names exists only after an explicit
`adb connect`, so the program stopped with DEVICE_UNAVAILABLE.

Only the profile's own host:port is ever connected. Before it is used, the
port must belong to the configured VM (its vm_config.json host_port) and the
Android side must report the profile's model and recorded android_id. Never
kills the ADB server, never touches another device, never changes settings.
Phone (USB) profiles do not use this module.
"""
from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import time

STARTUP_WAIT_SECONDS = 180.0   # PC just restarted / MuMu still booting
RECONNECT_WAIT_SECONDS = 20.0  # one attempt inside a runtime reconnect
POLL_SECONDS = 3.0
MUMU_ROOT = Path(r"C:\Program Files\Netease\MuMuPlayer\vms")
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class DeviceNotReady(RuntimeError):
    """Final, classified failure (text starts with DEVICE_UNAVAILABLE / DEVICE_MISMATCH)."""


def _run(adb, *args, timeout=15):
    out = subprocess.run([str(adb), *args], capture_output=True, timeout=timeout, creationflags=FLAGS)
    return out.returncode, (out.stdout + out.stderr).decode("utf-8", "replace").strip()


def port_listening(host, port, timeout=1.0):
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def configured_port(profile, root=MUMU_ROOT):
    """host_port of the profile's MuMu VM (identity evidence for the port)."""
    vm = profile.get("mumu_vm")
    if not vm:
        return None
    try:
        data = json.loads((Path(profile.get("mumu_vms_root") or root) / vm / "configs" / "vm_config.json")
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    found = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "host_port":
                    found.append(str(value))
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(data)
    return found


def allowed_serials(profile):
    """v14 (2026-11-28): the profile's main serial, then its listed backups.

    Only these host:port addresses of the one configured MuMu VM are ever used;
    any serial listed as forbidden (e.g. another MuMu instance) is dropped."""
    forbidden = set(profile.get("adb_forbidden_serials") or ())
    out = []
    for serial in [profile["adb_serial"], *(profile.get("adb_backup_serials") or ())]:
        if serial and serial not in forbidden and serial not in out:
            out.append(serial)
    return out


def _port_owner_ok(profile, port, owner):
    """Backup ports are not in vm_config.json: require that the process
    listening on it was started for the profile's VM (`--vm <name>`)."""
    if owner is None:
        return True   # tests / owner lookup unavailable: model + android_id still checked
    command = owner(int(port))
    vm = profile.get("mumu_vm")
    if command is None:
        return None
    return bool(vm) and f"--vm {vm}" in command


def listening_owner(port):
    """Command line of the process listening on 127.0.0.1:<port>, or None (read-only)."""
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, timeout=10,
                             creationflags=FLAGS).stdout.decode("utf-8", "replace")
        pid = None
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[3].upper() == "LISTENING":
                pid = parts[4]
                break
        if not pid:
            return None
        ps = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
                            capture_output=True, timeout=15, creationflags=FLAGS)
        return ps.stdout.decode("utf-8", "replace").strip() or None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


ACTIVE_SERIAL = None


def ensure(adb, profile, *, wait=STARTUP_WAIT_SECONDS, log=print, clock=time.monotonic, sleep=time.sleep,
           listening=port_listening, run=_run, root=MUMU_ROOT, owner=None):
    """Make one of the profile's MuMu transports usable; return a short status text.

    v14: tries the main serial first and, if it is not ready, the profile's
    backup serials of the same VM (2026-11-28: 16512 main, 5563 backup). Each
    candidate must pass the same identity checks (model + android_id); the
    main port must also be the VM's vm_config host_port and a backup port must
    be owned by that VM's process. The chosen serial is in ACTIVE_SERIAL.
    Raises DeviceNotReady with the last classified reason when `wait` runs out.
    """
    global ACTIVE_SERIAL
    serials = allowed_serials(profile)
    main = profile["adb_serial"]
    ports = configured_port(profile, root)
    main_port = main.rsplit(":", 1)[1]
    if ports is not None and main_port not in ports:
        raise DeviceNotReady(f"DEVICE_MISMATCH：{profile.get('mumu_vm')} 的設定埠為 {ports}，不是 {main_port}；"
                             "不連線、不切換裝置")
    until = clock() + wait
    attempts = 0
    reasons = {}
    while True:
        attempts += 1
        code, text = run(adb, "start-server", timeout=30)
        if code:
            reasons["adb"] = f"ADB_SERVER_FAILED：adb start-server 失敗（{text[-200:]}）"
        else:
            for serial in serials:
                try:
                    ready, why = _try_serial(adb, profile, serial, serial == main, run, listening, log, attempts,
                                             owner)
                except subprocess.TimeoutExpired as exc:
                    # 2026-11-28 07:56: right after the host left Modern Standby the
                    # guest load average was ~50 and `settings get` hung for minutes.
                    # A slow guest is "not ready yet", not a reason to stop.
                    ready, why = False, f"ANDROID_BUSY：{serial} 回應逾時（{' '.join(map(str, exc.cmd[-4:]))}）"
                if ready:
                    if serial != main:
                        log(f"主連線 {main} 未就緒（{reasons.get(main, '未知')}），改用同一模擬器的備援連線 {serial}")
                    ACTIVE_SERIAL = serial
                    return f"{serial} 已就緒（第 {attempts} 次檢查）"
                reasons[serial] = why
        if clock() >= until:
            last = "；".join(f"{k} {v}" for k, v in reasons.items()) or "尚未檢查"
            raise DeviceNotReady(f"DEVICE_UNAVAILABLE：{wait:.0f} 秒內 {'、'.join(serials)} 皆未就緒，已達連線重試上限 "
                                 f"{attempts} 次；最後狀態 {last}")
        log(f"等待 MuMu 就緒：{reasons.get(main) or reasons.get('adb')}")
        sleep(POLL_SECONDS)


def _try_serial(adb, profile, serial, is_main, run, listening, log, attempts, owner):
    host, port = serial.rsplit(":", 1)
    if not listening(host, port):
        return False, f"MUMU_PORT_NOT_READY：{serial} 尚未監聽（MuMu「{profile.get('mumu_vm')}」未開啟或仍在啟動）"
    if not is_main:
        verdict = _port_owner_ok(profile, port, owner)
        if verdict is False:
            raise DeviceNotReady(f"DEVICE_MISMATCH：備援埠 {serial} 不屬於 {profile.get('mumu_vm')}；不連線、不切換")
        if verdict is None:
            return False, f"PORT_OWNER_UNKNOWN：無法確認 {serial} 的監聽程序"
    state, listing = _state(run, adb, serial)
    if state in ("absent", "offline"):
        if state == "offline":
            run(adb, "disconnect", serial)
        c_code, c_text = run(adb, "connect", serial, timeout=20)
        log(f"ADB 連線 {serial}：{c_text[-160:]}（第 {attempts} 次）")
        state, listing = _state(run, adb, serial)
    if state == "unauthorized":
        raise DeviceNotReady(f"DEVICE_UNAVAILABLE：{serial} 為 unauthorized，需在模擬器允許 ADB 偵錯")
    if state != "device":
        return False, f"ADB_NOT_CONNECTED：{serial} 狀態 {state}（{listing[-200:]}）"
    b_code, booted = run(adb, "-s", serial, "shell", "getprop", "sys.boot_completed")
    if b_code or booted.strip() != "1":
        return False, f"ANDROID_BOOTING：{serial} 已連線但 Android 尚未完成開機（sys.boot_completed={booted[-40:]!r}）"
    _identity(run, adb, serial, profile)
    return True, ""


def _state(run, adb, serial):
    code, text = run(adb, "devices")
    if code:
        return None, text
    for line in text.splitlines()[1:]:
        parts = line.split()
        if parts and parts[0] == serial:
            return (parts[1] if len(parts) > 1 else "unknown"), text
    return "absent", text


def _identity(run, adb, serial, profile):
    _, model = run(adb, "-s", serial, "shell", "getprop", "ro.product.model")
    if profile.get("model") and model.strip() != profile["model"]:
        raise DeviceNotReady(f"DEVICE_MISMATCH：{serial} 型號 {model.strip()!r} 與設定檔 {profile['model']} 不符")
    if profile.get("android_id"):
        _, aid = run(adb, "-s", serial, "shell", "settings", "get", "secure", "android_id")
        if aid.strip() != profile["android_id"]:
            raise DeviceNotReady(f"DEVICE_MISMATCH：{serial} 的 android_id {aid.strip()!r} 與設定檔記錄不符，"
                                 "可能不是指定的 MuMu 執行個體；不操作")
