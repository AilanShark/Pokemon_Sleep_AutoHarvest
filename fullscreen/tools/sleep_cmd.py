"""Interactive Windows CMD controller for a Pokémon Sleep phone or emulator over ADB."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime
from functools import lru_cache
import gzip
import zlib
import io
import json
import msvcrt
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
import uuid

import cv2
import numpy as np

import patrol_guard as guard
import sleep_geometry as geo
import sleep_sweep_pixels as sweep_pixels
import sleep_display
from sleep_display import DisplayAdapter
import sleep_adb_init
import sleep_reference as reference
from sleep_loop import FrameChanged, HumanIntervention, SkillCapReached, SkillFinished

# v13: device profiles selectable with --device (default: the MuMu emulator).
# FullScreen (2026-12-03): MuMu instance 0 on its 3840x2400 landscape game display.
DEVICE_PROFILES = {"mumu": "mumu-0-fs", "phone": "poco-f6-usb"}
ADAPTER = None  # set by verify_binding(); identity mapping for the phone


def device_profile(alias):
    """Profile id for --device ALIAS. 2026-12-01: patrol_data/config/devices.json may map
    an alias to another profile ("device_aliases": {"mumu": "mumu-0"}) so a user can
    point the default at their own MuMu instance without editing code."""
    try:
        aliases = guard.read_json(guard.DATA / "config" / "devices.json").get("device_aliases") or {}
    except (OSError, ValueError, guard.GuardError):
        aliases = {}
    return aliases.get(alias) or DEVICE_PROFILES[alias]


class Paused(Exception):
    input_not_sent = True


class Stopped(Exception):
    input_not_sent = True


class RequestedRunFinished(Stopped):
    """Terminal result for an explicitly requested finite run."""


def interactive():
    """v14: a real console. start_background sets PMS_BACKGROUND=1 (stdin is NUL,
    which Windows still reports as a tty), so hotkeys are off and a final safety
    stop ends the program instead of waiting for a P key nobody can press."""
    return sys.stdin.isatty() and not os.environ.get("PMS_BACKGROUND")


@contextmanager
def console_hotkeys():
    # Reading Ctrl+C as a key lets Python finish its checkpoint without CMD
    # independently interrupting the batch file and asking "Terminate batch job?".
    if not interactive():
        yield
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
    original = wintypes.DWORD()
    if not kernel.GetConsoleMode(handle, ctypes.byref(original)):
        yield
        return
    mode = original.value & ~0x0001  # ENABLE_PROCESSED_INPUT
    changed = bool(kernel.SetConsoleMode(handle, mode))
    try:
        yield
    finally:
        current = wintypes.DWORD()
        if changed and kernel.GetConsoleMode(handle, ctypes.byref(current)) and current.value == mode:
            kernel.SetConsoleMode(handle, original.value)


# --- v12 (2026-11-26): host keep-awake, supervisor heartbeat, Reset hand-off ---
# Exit code that asks the watchdog (tools/sleep_supervisor.py) for a Reset:
# an abnormal full pause that is eligible for an automatic program restart.
EXIT_RESET_REQUESTED = 3
SUPERVISOR_ENV = "PMS_SUPERVISOR_JOB"
HEARTBEAT_PATH = guard.DATA / "state" / "supervisor_heartbeat.json"
HEARTBEAT_INTERVAL_SECONDS = 5.0
# Codes whose full pause may be cleared by restarting only this program (Reset).
# Human activity (incl. the fixed 120 s manual wait and its result), user P/Q,
# locks, account, sale/bag, other apps, lock screen, missing/ambiguous devices,
# scene/rule/version changes are deliberately absent: they keep waiting for P.
RESET_ELIGIBLE_CODES = ("STALE_FRAME", "PROTECTED_REGION_UNCERTAIN", "LOAD_STAGE_TIMEOUT", "UNKNOWN_SCREEN",
                        "BOUNDARY_UNCONFIRMED", "CAMP_RETURN_UNCONFIRMED", "CAPTURE_INVALID",
                        "PHONE_STATUS_FAILED", "COORDINATE_INVALID", "ZOOM_UNCONFIRMED", "UNEXPECTED_ERROR",
                        "STEP_TIMEOUT", "ACTION_UNVERIFIED", "RANK_UP_UNRESOLVED", "ADB_FAILED",
                        "APP_RESTART_UNCONFIRMED",
                        # v17x (user rule 2026-12-01 15:03): an unrecognised screen after
                        # the fixed manual wait is retried, never a final stop.
                        "MANUAL_RECOVERY_UNKNOWN", "MANUAL_RECOVERY_LIMIT", "HUMAN_ACTIVE",
                        "UNSUPPORTED_CAMP_SCENE",
                        # v17y (user 2026-12-02): a vanished / changed emulator display is
                        # re-discovered and retried, never a final stop.
                        "DISPLAY_UNAVAILABLE", "DISPLAY_AMBIGUOUS",
                        # v18 (user 2026-12-03 10:40): an open sale is re-checked, never a final stop.
                        "SALE_UNCERTAIN",
                        # v23 (AGENTS F.5): a lost landscape setting is re-initialised
                        # and verified again (bounded), never a final stop.
                        "LANDSCAPE_UNVERIFIED")
RESET_DENY_PATTERN = re.compile(r"offline|unauthorized|not found|no devices|DEVICE_|SecurityException|INJECT_EVENTS", re.I)


def supervised():
    return bool(os.environ.get(SUPERVISOR_ENV))


def reset_eligible(reason):
    """True when a stop that would wait for P may instead be handed to the
    supervisor's Reset (restart of this automation program only)."""
    reason = str(reason)
    return reason.startswith(RESET_ELIGIBLE_CODES) and not RESET_DENY_PATTERN.search(reason)


def host_keep_awake():
    """Ask Windows not to enter idle sleep while this process runs.

    2026-11-25 home PC: S3 idle sleep at 20:25, 21:56 and 23:50 froze two
    steps for ~1 hour each and ended run cmd-231932 with PHONE_STATUS_FAILED.
    ES_SYSTEM_REQUIRED|ES_CONTINUOUS is a per-thread power request that the OS
    drops automatically when this process exits; no power setting is changed
    and the display may still turn off. Manual sleep (lid/Start menu) still works.

    v14 (2026-11-28 new laptop, Modern Standby): the PC entered Modern Standby
    when the display timed out (00:29:23 and 00:40:05) and the run froze for
    9 and 18 minutes although ES_SYSTEM_REQUIRED was held. Under Modern
    Standby only a display request keeps desktop programs running, so
    ES_DISPLAY_REQUIRED was held too. v15 (user, 2026-11-28): the operator
    manages display and sleep settings personally and turns the display off
    while the PC stays awake, so the display request was removed again; no
    power setting is ever changed by this program.
    """
    try:
        flags = 0x80000000 | 0x00000001  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED (v15: no display request)
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except (AttributeError, OSError):
        return False


class Heartbeat:
    """Small status file for the watchdog. Written only by the patrol process."""

    def __init__(self, path=HEARTBEAT_PATH, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.enabled = supervised()
        self.state = "starting"
        self.reason = ""
        self.steps = 0
        self.inputs = 0
        self.started = clock()
        self.last_step_at = None
        self.written = 0.0
        self.manual = lambda: False
        self.segment = None
        self.health_epoch = 0
        self.patrol_progress = None
        self.path_blocked = False
        self.previous_state = None

    def set(self, state, reason="", force=True):
        changed = state != self.state or reason != self.reason
        self.state, self.reason = state, reason
        self.tick(force=force or changed)

    def step(self, inputs):
        self.steps += 1
        self.inputs = inputs
        self.last_step_at = self.clock()
        if self.state not in ("running",):
            self.state, self.reason = "running", ""
        self.tick(force=True)

    def tick(self, force=False):
        if not self.enabled:
            return
        now = self.clock()
        if not force and now - self.written < HEARTBEAT_INTERVAL_SECONDS:
            return
        state = self.state
        try:
            if state in ("running", "auto_wait", "external_wait") and self.manual():
                state = "manual_wait"
        except Exception:
            pass
        if self.previous_state == "running" and state != "running":
            self.health_epoch += 1
        self.previous_state = state
        data = {"pid": os.getpid(), "job": os.environ.get(SUPERVISOR_ENV), "state": state, "reason": self.reason[:400],
                "health_epoch": self.health_epoch, "patrol_progress": self.patrol_progress,
                "path_blocked": self.path_blocked, "rules_sha256": os.environ.get("PMS_RULES_SHA256"),
                "updated": now, "updated_at": guard.now(), "started": self.started, "steps": self.steps,
                "inputs": self.inputs, "last_step_at": self.last_step_at, "segment": self.segment,
                "serial": SELECTED_SERIAL,
                "program": PROGRAM_VERSION, "code": CODE_FINGERPRINT, "reference": LOADED_REFERENCE}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, self.path)
            self.written = now
        except OSError:
            pass


HEARTBEAT = Heartbeat()


ACTIVE_CONTROLS = None


LOADED_REFERENCE = None


def verify_snapshot():
    """Never start discovery, acquire control or send input on an unverified job."""
    global LOADED_REFERENCE
    if not supervised():
        return
    if ACTIVE_CONTROLS is not None:
        ACTIVE_CONTROLS.parent.check()
    folder = Path(__file__).resolve().parent
    expected = os.environ.get("PMS_CODE_FINGERPRINT")
    marker = guard.read_json(folder.parent / "snapshot.json")
    if (not expected or folder.name != "tools" or folder.parent.parent != guard.DATA / "code_snapshots"
            or marker.get("job") != os.environ[SUPERVISOR_ENV]
            or marker.get("fingerprint") != expected
            or marker.get("source") != str(guard.ROOT / "tools")
            or expected != CODE_FINGERPRINT or guard.code_fingerprint(folder) != expected):
        raise guard.GuardError("SNAPSHOT_MISMATCH：工作、來源或執行快照指紋不符，拒絕控制")
    if guard.rules()["sha256"] != os.environ.get("PMS_RULES_SHA256"):
        raise guard.GuardError("RULES_CHANGED：與監督工作原始規則不符")
    # The in-memory pack is immutable to subsequent source file changes.
    # Reopening a supervisor job verifies every data file before relaunch.
    try:
        if reference.HOME != folder.parent / reference.RELATIVE:
            raise ValueError("辨識資料來源不在本次快照")
        observed = reference.identity()
        if marker.get("reference") != observed:
            raise ValueError("辨識資料版本或指紋不符")
        LOADED_REFERENCE = observed
    except (ValueError, OSError, KeyError) as exc:
        raise guard.GuardError(f"SNAPSHOT_MISMATCH：{exc}") from exc


class SupervisorLease:
    """Pin the original Windows parent object; a recycled PID cannot renew it."""

    def __init__(self):
        pid = os.getppid()
        if pid <= 0 or str(pid) != os.environ.get("PMS_SUPERVISOR_PID"):
            raise guard.GuardError("SUPERVISOR_LOST：監督程序身分不符")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel = kernel
        self.handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
        if not self.handle:
            raise guard.GuardError("SUPERVISOR_LOST：無法核實監督程序")

    def check(self):
        if not self.handle or self.kernel.WaitForSingleObject(self.handle, 0) != 258:  # WAIT_TIMEOUT
            raise guard.GuardError("SUPERVISOR_LOST：監督程序已結束或無法核實，拒絕操作")

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def protection_span(item):
    """v35e-03 (F.70): the only valid durable no-touch windows.

    manual_wait: exactly the fixed 120 s. auto_wait: 120 s (manual-related
    auto resume) or the fixed 30 s program-error wait. Anything else is
    invalid and must be repaired, never shortened."""
    if (not isinstance(item, dict) or item.get("kind") not in ("manual_wait", "auto_wait")
            or not isinstance(item.get("started"), (int, float))
            or not isinstance(item.get("until"), (int, float))):
        return None
    span = item["until"] - item["started"]
    allowed = (120.0,) if item["kind"] == "manual_wait" else (120.0, 30.0)
    return next((value for value in allowed if value - .001 <= span <= value + .001), None)


class Controls:
    def __init__(self):
        self.stopped = False
        self.control_dir = guard.DATA / "control"
        marker = self.control_dir / "USER_P"
        self.paused = bool(supervised() and marker.exists()
                           and marker.read_text(encoding="utf-8") == os.environ[SUPERVISOR_ENV])
        self.wait_path = guard.DATA / "state" / "protected_wait.json"
        self.dialog_001100 = False
        self.parent = SupervisorLease() if supervised() else None

    def toggle_pause(self):
        self.paused = not self.paused
        if not supervised():
            return
        path = self.control_dir / "USER_P"
        job = os.environ[SUPERVISOR_ENV]
        if self.paused:
            HEARTBEAT.set("user_paused", "P")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(job, encoding="utf-8")
            except OSError as exc:
                # Keep the local latch closed if disk is unavailable.
                print(f"無法保存人工暫停，保持暫停：{exc}", flush=True)
        elif path.exists() and path.read_text(encoding="utf-8") == job:
            path.unlink()

    def protect(self, kind, seconds, dialog=False):
        """The monotonic epoch is shared between processes on Windows."""
        if not supervised():
            return
        if self.wait_path.exists():
            self.restore_protection()
        start = time.monotonic()
        HEARTBEAT.set(kind, HEARTBEAT.reason or "固定禁觸等待")
        try:
            guard.atomic_json(self.wait_path, dict(job=os.environ[SUPERVISOR_ENV], kind=kind,
                              started=start, until=start + seconds, dialog_001100=bool(dialog), at=guard.now()))
        except OSError:
            # No durable deadline: keep this controller still for the entire
            # window, including after P. Never let a write failure shorten it.
            while True:
                try:
                    self._wait_until(start + seconds)
                    break
                except Paused:
                    self.await_resume()
                    HEARTBEAT.set(kind, "等待紀錄寫入失敗，維持禁觸")
            raise

    def finish_protection(self):
        if supervised():
            self.wait_path.unlink(missing_ok=True)

    def restore_protection(self):
        """Always before device discovery, game relaunch, or a new input owner."""
        if not supervised() or not self.wait_path.exists():
            return
        item = guard.read_json(self.wait_path)
        span = protection_span(item)
        if span is None:
            raise guard.GuardError("WAIT_STATE_INVALID：禁觸等待紀錄不完整，拒絕控制")
        if time.monotonic() < item["started"]:  # monotonic epoch changed after a reboot
            item["started"] = time.monotonic()
            item["until"] = item["started"] + span
            guard.atomic_json(self.wait_path, item)
        HEARTBEAT.set(item["kind"], f"接續未滿 {span:.0f} 秒的禁觸保護")
        self._wait_until(item["until"])
        self.dialog_001100 = bool(item.get("dialog_001100"))
        self.finish_protection()
        HEARTBEAT.set("starting", "等待已滿，重新核實裝置與畫面")

    def poll(self):
        if self.parent is not None:
            self.parent.check()
        if interactive():
            while msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ("\x00", "\xe0"):
                    msvcrt.getwch()
                elif key.lower() == "p":
                    self.toggle_pause()
                elif key.lower() in ("q", "\x03"):
                    self.stopped = True
                    try:
                        guard.atomic_json(self.control_dir / "USER_Q",
                                          {"event": uuid.uuid4().hex, "at": guard.now(), "pid": os.getpid()})
                    except OSError as exc:
                        print(f"無法保存 Q 事件，仍執行停止 {exc}", flush=True)
        if self.stopped or (self.control_dir / "STOP").exists():
            reason = "USER_Q" if self.stopped else "STOP_FILE"
            HEARTBEAT.set("stopped", reason)
            raise Stopped(reason)
        if self.paused or (self.control_dir / "PAUSE").exists():
            if HEARTBEAT.state != "user_paused":
                HEARTBEAT.set("user_paused", "P" if self.paused else "PAUSE")
            raise Paused

    def wait(self, seconds):
        # v35e-03 (F.70): the fixed 120 s manual wait and the fixed 30 s
        # program-error wait are both durable no-touch windows. A 30 s window
        # is only ever an auto_wait; manual_wait stays exactly 120 s.
        fixed = seconds in (AUTO_RESUME_WAIT_SECONDS, PROGRAM_ERROR_WAIT_SECONDS) and supervised()
        if fixed:
            self.protect("auto_wait" if HEARTBEAT.state == "auto_wait" or seconds != AUTO_RESUME_WAIT_SECONDS
                         else "manual_wait", seconds)
        self._wait_until(time.monotonic() + seconds)
        if fixed:
            self.finish_protection()
            HEARTBEAT.set("starting", "等待已滿，重新核實裝置與畫面")

    def _wait_until(self, until):
        while True:
            self.poll()
            HEARTBEAT.tick()
            left = until - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(0.08, left))

    def await_resume(self, state="user_paused", reason=""):
        print("已暫停。P 繼續，Q 結束。若使用 PAUSE 檔，請先移除該檔。", flush=True)
        HEARTBEAT.set(state, reason)
        while True:
            try:
                self.poll()
                HEARTBEAT.set("starting")
                return
            except Paused:
                HEARTBEAT.tick()
                time.sleep(0.08)


# Shown at startup and written to summary.txt so logs map to code revisions.
PROGRAM_VERSION = "2026-12-19-fullscreen-v35e06"
# v31 (F.38): horizontal sweep rows stay inside the unchanged 5 s input freshness
# rule. A post-tap frame starts a row only while it is younger than the reuse
# limit; a row that reaches the refresh age samples and re-checks the display
# again (at most twice per row) before any further tap.
SWEEP_REUSE_SECONDS = 3.0
SWEEP_REFRESH_SECONDS = 3.5
SWEEP_REFRESH_LIMIT = 2
# v13e: hash of the program files this process actually loaded (its own folder,
# which is a frozen snapshot when started by the supervisor).
CODE_FINGERPRINT = guard.code_fingerprint(Path(__file__).resolve().parent)

# Serial requested with --serial; otherwise the single connected ADB device is used.
REQUESTED_SERIAL = None
# Once a device is chosen it stays fixed for this CMD process, so a reconnect
# never silently switches to a different phone or emulator mid-run.
SELECTED_SERIAL = None


def _choose_adb(profile):
    adb_candidates = [guard.ROOT / "platform-tools" / "adb.exe"]
    if profile.get("adb_path"):
        adb_candidates.append(Path(profile["adb_path"]))
    which_adb = shutil.which("adb")
    if which_adb:
        adb_candidates.append(Path(which_adb))
    # Common install locations on a new host (Android SDK, MuMu bundled adb).
    local = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    if local:
        adb_candidates.append(Path(local) / "Android" / "Sdk" / "platform-tools" / "adb.exe")
    adb_candidates += [Path(r"C:\platform-tools\adb.exe"),
                       Path(program_files) / "Netease" / "MuMuPlayer" / "nx_main" / "adb.exe"]
    chosen_adb = next((p for p in adb_candidates if p.is_file()), None)
    if chosen_adb:
        return chosen_adb
    if "unittest" in sys.modules or "pytest" in sys.modules:
        # Preserve the configured path if tests mock subprocess.run without an on-disk adb.exe.
        return Path(profile.get("adb_path", "adb"))
    raise guard.GuardError("ADB_NOT_FOUND：找不到 adb.exe。請將 Android platform-tools 解壓到本專案的 "
                           "platform-tools\\ 資料夾，或把 adb 加入 PATH。")


def _select_serial():
    global SELECTED_SERIAL
    result = subprocess.run([str(guard.ADB), "devices", "-l"], capture_output=True,
                            timeout=10, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    rows = [line.split() for line in result.stdout.decode(errors="replace").splitlines()[1:] if line.split()]
    ready = [row[0] for row in rows if row[1:2] == ["device"]]
    wanted = SELECTED_SERIAL or REQUESTED_SERIAL
    if wanted:
        if wanted not in ready:
            state = next((row[1] for row in rows if row[0] == wanted), "未連線")
            raise guard.GuardError(f"DEVICE_UNAVAILABLE：找不到可用的裝置 {wanted}（{state}），請檢查 USB 偵錯與連線。")
        serial = wanted
    elif len(ready) == 1:
        serial = ready[0]
    elif not ready:
        pending = [f"{row[0]}（{row[1]}）" for row in rows]
        hint = "；目前狀態：" + "、".join(pending) + "，請在手機上允許 USB 偵錯" if pending else ""
        raise guard.GuardError("DEVICE_UNAVAILABLE：沒有偵測到可用的 ADB 裝置" + hint + "。")
    else:
        raise guard.GuardError("DEVICE_AMBIGUOUS：偵測到多台裝置（" + "、".join(ready)
                               + "），請以 start.ps1 --serial 序號 指定其中一台。")
    SELECTED_SERIAL = guard.SERIAL = serial
    return serial


def verify_binding(*, require_foreground=True):
    """Check that a usable ADB device runs Pokémon Sleep in the foreground.

    Device/account binding (fixed serial, model, service ID evidence image and
    install time) was removed on 2026-11-24: any phone, emulator or account may
    be used. Screen geometry and game version remain calibration checks.
    """
    global ADAPTER
    config = guard.DATA / "config"
    profile = guard.read_json(config / "devices.json")["profiles"][guard.PROFILE]
    rule = guard.rules()
    guard.ADB = _choose_adb(profile)
    global SELECTED_SERIAL, REQUESTED_SERIAL
    allowed = None
    if profile.get("device_type") == "emulator_mumu" and ":" in str(profile.get("adb_serial", "")):
        # v13f: after a PC restart adb only sees MuMu as emulator-5554; connect the
        # profile's own host:port (bounded wait, identity-checked) before selecting.
        # v14: the main port first, then the same VM's backup port (16512 -> 5563).
        allowed = sleep_adb_init.allowed_serials(profile)
        if REQUESTED_SERIAL and REQUESTED_SERIAL not in allowed:
            raise guard.GuardError(f"DEVICE_MISMATCH：指定的序號 {REQUESTED_SERIAL} 不屬於 MuMu 設定檔 "
                                   f"{guard.PROFILE}（只允許 {'、'.join(allowed)}），不切換裝置。")
        wait = (sleep_adb_init.STARTUP_WAIT_SECONDS if SELECTED_SERIAL is None
                else sleep_adb_init.RECONNECT_WAIT_SECONDS)
        try:
            if ACTIVE_CONTROLS is not None:
                ACTIVE_CONTROLS.poll()
            print(sleep_adb_init.ensure(guard.ADB, profile, wait=wait, log=lambda m: print(m, flush=True),
                                        sleep=ACTIVE_CONTROLS.wait if ACTIVE_CONTROLS is not None else time.sleep,
                                        owner=sleep_adb_init.listening_owner), flush=True)
            if ACTIVE_CONTROLS is not None:
                ACTIVE_CONTROLS.poll()
        except sleep_adb_init.DeviceNotReady as exc:
            raise guard.GuardError(str(exc)) from exc
        active = sleep_adb_init.ACTIVE_SERIAL
        if active in allowed and active != SELECTED_SERIAL:
            if SELECTED_SERIAL is not None:
                print(f"ADB 連線由 {SELECTED_SERIAL} 切換為同一模擬器的 {active}", flush=True)
            SELECTED_SERIAL = REQUESTED_SERIAL = active
    serial = _select_serial()
    if allowed is not None and serial not in allowed:
        # The emulator profile is bound to the one instance the user named.
        raise guard.GuardError(f"DEVICE_MISMATCH：MuMu 設定檔只允許 {'、'.join(allowed)}，目前選到 {serial}，不切換裝置。")
    # TCP/emulator connections do not report a USB link; only USB serials are checked.
    if ":" not in serial and not serial.startswith("emulator-"):
        usb = guard.adb("shell", "dumpsys", "usb")
        if not re.search(r"(?m)^\s*connected=true\s*$", usb):
            raise guard.GuardError("DEVICE_DISCONNECTED：手機未回報 USB 已連接。")
    if profile.get("device_type") == "emulator_mumu":
        model = guard.adb("shell", "getprop", "ro.product.model").strip()
        if profile.get("model") and model != profile["model"]:
            raise guard.GuardError(f"DEVICE_MISMATCH：模擬器型號 {model} 與設定檔 {profile['model']} 不符。")
    # v17y (2026-12-02): reuse the same adapter object for the same profile and
    # re-discover it in place. The Phone keeps a reference to it, so a new game
    # display (after a game or emulator framework restart) is used for capture
    # and input at once; an old display id is never kept.
    adapter = ADAPTER if ADAPTER is not None and _same_profile(ADAPTER.profile, profile) else DisplayAdapter(profile)
    before = adapter.android_display
    adapter.profile = profile
    adapter.discover()
    ADAPTER = adapter
    if adapter.multi_display and before is not None and adapter.android_display != before:
        print(f"遊戲所在的模擬器顯示器由 {before} 重新匹配為 {adapter.android_display}"
              f"（{'遊戲' if adapter.game_bound else '模擬器桌面，遊戲未執行'}）", flush=True)
    verify_snapshot()
    if ACTIVE_CONTROLS is not None:
        ACTIVE_CONTROLS.poll()
    # A launcher/crash probe only identifies the adapter. Do not configure
    # any display until the caller performs a full foreground verification.
    status = None
    if require_foreground:
        fullscreen_init(adapter)
        status = guard.phone_status(require_hold=False)
    package = guard.adb("shell", "dumpsys", "package", guard.PACKAGE)
    version = re.search(r"(?m)^\s*versionName=(\S+)", package)
    if not version:
        raise guard.GuardError("遊戲版本與已核對的畫面配置不符，請重新確認校準。")
    if version[1] != profile["game_version"]["name"]:
        # v16g (user 2026-11-29 11:50, option B): accept a new game version and
        # record it, instead of stopping. Calibration is re-checked live as usual.
        note_new_game_version(profile["game_version"]["name"], version[1])
        profile["game_version"] = dict(profile["game_version"], name=version[1], accepted_from=profile["game_version"]["name"])
    return profile, status, rule


FULLSCREEN_STATE = guard.DATA / "state" / "fullscreen_display.json"
FULLSCREEN_RECHECK_SECONDS = 60.0
_FULLSCREEN_LAST = {"key": None, "at": 0.0, "compat_done": False}


def _write_fullscreen_state(update):
    try:
        data = json.loads(FULLSCREEN_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.update(update)
    history = data.setdefault("history", [])
    history.append({k: v for k, v in update.items() if k != "history"})
    data["history"] = history[-30:]
    data["updated_at"] = guard.now()
    data["program"] = PROGRAM_VERSION
    try:
        FULLSCREEN_STATE.parent.mkdir(parents=True, exist_ok=True)
        temp = FULLSCREEN_STATE.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(temp, FULLSCREEN_STATE)
    except OSError:
        pass


def fullscreen_init(adapter, *, force=False):
    """FullScreen F.3 steps 2-3 (2026-12-03 user rule): make the game's own
    display landscape (read first; apply the four `wm` commands only when it is
    not at the baseline; never Display 0), verify it, and check the `am compat`
    overrides once per process (enable when missing). Re-run when the game
    display or its binding changes, after a relaunch (force) and at most once
    a minute otherwise. No input is sent here."""
    if not getattr(adapter, "landscape", False):
        return None
    key = (adapter.android_display, adapter.game_bound)
    now = time.monotonic()
    if (not force and key == _FULLSCREEN_LAST["key"]
            and now - _FULLSCREEN_LAST["at"] < FULLSCREEN_RECHECK_SECONDS):
        return None
    if not adapter.game_bound:
        _FULLSCREEN_LAST.update(key=key, at=now)
        return None
    def log(message):
        print(message, flush=True)
    record = {"at": guard.now(), "display": adapter.android_display, "serial": guard.SERIAL,
              "touch_device": adapter.touch_device, "touch_rotation": adapter.touch_rotation}
    try:
        stopped = sleep_display.stop_rotationcontrol_if_running(log=log)
        if stopped is not None:
            record["rotationcontrol_stopped"] = stopped
    except guard.GuardError as exc:
        record["rotationcontrol_error"] = str(exc)[:200]
    landscape = adapter.ensure_landscape(log=log)     # raises LANDSCAPE_UNVERIFIED
    record["landscape"] = {"applied": landscape.get("applied"), "problems_before": landscape.get("problems_before"),
                           "problems_after": landscape.get("problems_after"),
                           "state": landscape.get("after") or landscape.get("before")}
    if landscape.get("applied"):
        log(f"已將遊戲顯示器 {adapter.android_display} 初始化為橫向 {adapter.actual} 並完成驗證")
    if not _FULLSCREEN_LAST["compat_done"] or force:
        compat = sleep_display.ensure_compat(log=log)
        record["compat"] = compat
        _FULLSCREEN_LAST["compat_done"] = all(v is True for v in compat["after"].values())
        if not _FULLSCREEN_LAST["compat_done"]:
            log(f"注意：am compat 覆寫仍未全部啟用 {compat['after']}")
    _FULLSCREEN_LAST.update(key=key, at=now)
    _write_fullscreen_state({"last_init": record})
    return record


def _same_profile(a, b):
    """Same device profile (devices.json is re-read at every verification)."""
    if a is b:
        return True
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    return a == b or (a.get("profile_id") is not None and a.get("profile_id") == b.get("profile_id"))


# v17y: display problems are re-discovered (bounded) at start instead of a stop.
STARTUP_DISPLAY_DELAYS = (3, 5, 5, 10, 10, 15, 15, 20, 20, 30, 30, 30)


def display_problem(error):
    # v23: a landscape setting not yet verified (game display just created) is
    # re-checked with the same bounded startup delays.
    return bool(re.search(r"DISPLAY_(?:UNAVAILABLE|AMBIGUOUS)|找不到遊戲顯示器|LANDSCAPE_UNVERIFIED", str(error)))


def startup_verify(sleep=time.sleep):
    """verify_binding() with a bounded wait (about 3 min) while the emulator's
    displays are not ready (Android framework restarting, game display being
    created). Other errors, including the launcher in front, pass through."""
    for delay in (*STARTUP_DISPLAY_DELAYS, None):
        try:
            return verify_binding()
        except guard.GuardError as exc:
            if delay is None or not display_problem(exc):
                raise
            print(f"模擬器顯示器尚未就緒（{str(exc)[:120]}），{delay} 秒後重新探索顯示器", flush=True)
            sleep(delay)


def note_new_game_version(old, new):
    """Record an automatically accepted game version once (patrol_data/state/game_version.json)."""
    path = guard.DATA / "state" / "game_version.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if data.get("current") == new:
        return
    data.setdefault("history", []).append({"at": guard.now(), "from": old, "to": new, "program": PROGRAM_VERSION})
    data.update(current=new, calibrated=old)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    print(f"遊戲版本已由 {old} 變為 {new}，依使用者設定自動接受並記錄於 {path}", flush=True)


STATIC_GROUND_MIN_PIXELS = 3000   # work px of floor seen in both frames
STATIC_GROUND_MAX_MEAN = 4.0      # 2026-11-26 closest-zoom MuMu frames: 0.2–1.1
STATIC_GROUND_MAX_CHANGED = 0.02  # share of floor px changing > 24 (measured <= 0.006)


def fixed_landmarks(a, b):
    """Independent, distributed zero-motion evidence for a landscape pinch."""
    if a.shape != b.shape or a.shape[1] <= a.shape[0]:
        return False
    x, y = [cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(960,600),
                       interpolation=cv2.INTER_AREA) for im in (a,b)]
    mask = np.zeros_like(x)
    mask[112:450,20:940] = 255  # exclude fixed screen controls
    p = cv2.goodFeaturesToTrack(x,600,.01,12,mask=mask)
    if p is None or len(p) < 30:
        return False
    q, ok, err = cv2.calcOpticalFlowPyrLK(x,y,p,None)
    if q is None:
        return False
    good = (ok.ravel()>0) & (err.ravel()<6)
    fixed = good & (np.linalg.norm((q-p).reshape(-1,2),axis=1) < .60)
    pts = p[fixed,0]
    return bool(len(pts) >= max(30, .50*good.sum()) and
                np.ptp(pts[:,0]) >= 400 and np.ptp(pts[:,1]) >= 130 and
                len(set(map(tuple,(pts//[160,100]).astype(int)))) >= 7)


def pinch_disagreement(frames):
    return all(fixed_landmarks(frames[i],frames[j]) for i,j in ((0,1),(0,2),(1,2)))


def static_ground(frame_a, frame_b, view_a, view_b):
    """True when the floor visible in both frames did not change (no camera move)."""
    masks = [getattr(v, "ground_mask", None) for v in (view_a, view_b)]
    if any(m is None for m in masks) or masks[0].shape != masks[1].shape or frame_a.shape != frame_b.shape:
        return False
    mask = cv2.bitwise_and(masks[0], masks[1]) > 0
    if int(mask.sum()) < STATIC_GROUND_MIN_PIXELS:
        return False
    size = (mask.shape[1], mask.shape[0])
    a = cv2.resize(frame_a, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(frame_b, size, interpolation=cv2.INTER_AREA)
    diff = np.max(cv2.absdiff(a, b), axis=2)[mask]
    return float(diff.mean()) <= STATIC_GROUND_MAX_MEAN and float((diff > 24).mean()) <= STATIC_GROUND_MAX_CHANGED


def _sweep_origin(phone, frame):
    """Pin the native input of the row comparison, even if later captures evict it."""
    if not isinstance(phone, Phone) or getattr(phone.adapter, "landscape", False) is not True:
        return None
    if not isinstance(frame, np.ndarray) or frame.shape != (*geo.VIRTUAL[::-1], 3):
        return None
    return (phone.last_capture_at, phone.input_serial, phone.native_for(frame), phone.frames[-1][1])


def _save_row_native(phone,native,encoded):
    if not isinstance(native, np.ndarray) or native.shape != (*geo.NATIVE_SCREEN[::-1],3) or native.dtype != np.uint8:
        raise ValueError("missing_native")
    if encoded is None:
        ok, png = cv2.imencode(".png", native, [cv2.IMWRITE_PNG_COMPRESSION,1])
        if not ok:
            raise ValueError("png_encode")
        encoded = png.tobytes()
    if not (encoded.startswith(b"\x89PNG\r\n\x1a\n") and len(encoded) >= 24
            and struct.unpack(">II", encoded[16:24]) == geo.NATIVE_SCREEN):
        raise ValueError("native_geometry")
    path = Path(phone._put_capture(encoded))
    if (path.stem != guard.digest(encoded) or path.read_bytes() != encoded):
        raise ValueError("native_readback")
    return path


def _row_refused(phone, origin, frame, current, phase, row_index, sent, reason):
    """Evidence only, after veto. Never capture, inspect a new screen or retry a tap."""
    if origin is None or current is None or current is frame:
        return
    at, serial, original, raw = origin
    note = dict(phase=phase, row=row_index+1, serial_before=serial, serial_after=phone.input_serial,
                sent=sent, checked_at=guard.now(), base_mono=at, checked_mono=phone.last_capture_at,
                reason=str(reason)[:200], images=[], complete=False)
    timing = getattr(phone,"sweep_timing",None)
    if isinstance(timing,list) and sum(x["sent"] for x in timing)==sent:
        note["row_seconds"] = [x.copy() for x in timing]
    phone.sweep_refusal = note
    try:
        fresh = phone.native_for(current)
        fresh_raw = next((data for pic, data in phone.frames if pic is current), None)
        if current.shape != frame.shape:
            raise ValueError("comparison_size")
        # Same metric as validate_fresh. Do not use it to override the rejection.
        note["fraction"] = float(_canvas_change(frame, current))
        for native, encoded in ((original, raw), (fresh, fresh_raw)):
            path = _save_row_native(phone,native,encoded)
            note["images"].append(path.name)
        note["complete"] = True
    except (OSError, ValueError, cv2.error) as exc:
        # Keep the original veto and the record of any already-sent points.
        note["evidence_error"] = type(exc).__name__ + (" " + str(exc) if isinstance(exc, ValueError) else "")
    try:
        phone.record("ROW_CHECK_REFUSED " + json.dumps(note, ensure_ascii=False, separators=(",",":")))
    except OSError:
        note["log_write_failed"] = True


def _canvas_change(before, after):
    a = cv2.resize(before, (176, 110), interpolation=cv2.INTER_AREA)
    b = cv2.resize(after, (176, 110), interpolation=cv2.INTER_AREA)
    # Android heads-up notifications are confined to the masked strip.
    return np.mean(np.max(cv2.absdiff(a, b), axis=2)[12:] > 32)


def _write_rechecks(phone):
    # Save only after the last tap (including exceptional exits); I/O must
    # neither consume the five-second tap budget nor renew the capture clock.
    pairs,phone._checked_row_pairs = phone._checked_row_pairs,[]
    for proof,origin,latest in pairs:
        proof.update(images=[],complete=False,end_serial=phone.input_serial)
        try:
            for shot in (origin,latest):
                proof["images"].append(_save_row_native(phone,*shot).name)
            proof["complete"] = True
        except (OSError,ValueError,cv2.error,guard.GuardError) as exc:
            proof["evidence_error"]=type(exc).__name__
        try:
            tag = "ROW_RETRY_PREFLIGHT " if proof.get("retry_observation") else "ROW_RECHECK "
            phone.record(tag + json.dumps(proof,ensure_ascii=False,separators=(",",":")))
        except OSError:
            proof["log_write_failed"]=True


def _sweep_binding(phone):
    adapter = phone.adapter
    size = getattr(adapter, "actual", None)
    if sweep_pixels.valid(size):
        return size, getattr(adapter, "android_display", None), getattr(adapter, "sf_display", None)
    # Legacy virtual-only transports do not use device_command scaling.
    if (isinstance(adapter, DisplayAdapter) or isinstance(size, (list, tuple))
            or getattr(phone, "helper_observations", False) is True):
        raise FrameChanged("SAFE_ZONE：水平連點缺少已核實的 16:10 視口")
    return None


def _sweep_command_pixel(phone, binding, point):
    if _sweep_binding(phone) != binding:
        raise FrameChanged("STALE_FRAME：水平連點顯示器或視口已變更")
    if binding is None:
        return None
    native = phone.adapter.to_native(point)
    profile = getattr(phone, "profile", None)
    zone = profile.get("safe_zone_native") if isinstance(profile, dict) else None
    pixel = sweep_pixels.projected(native, binding[0], zone=zone)
    if pixel is None or tuple(native) != geo.to_native(point):
        raise FrameChanged("SAFE_ZONE：裝置取整後的水平連點未通過 HUD 留白或邊界核對")
    return pixel


def _check_sweep_pixels(phone, binding, points):
    if binding is None:
        return
    admitted = {_sweep_command_pixel(phone, binding, p) for p in points}
    if len(admitted) != len(points):
        raise FrameChanged("SAFE_ZONE：不同連點映射至相同裝置像素")


def _replacement_row(phone, proposal, note, reference, current, requested, stats, origin):
    """Accept a typed DEC-48 plan only before any delivery, never on a refresh."""
    from sleep_skill_identity import FirstSkillRows
    if (not isinstance(proposal,FirstSkillRows) or not note or not origin
            or origin[2] is None or proposal.frame is not current or current is reference
            or not phone.sweep_require_owner or getattr(phone,"sweep_refreshing",False)
            or stats.get("row")!=1 or stats.get("sent")!=0 or stats.get("refreshed")!=0
            or not phone.sweep_timing or len(phone.sweep_timing)!=1 or phone.sweep_timing[0] is not stats
            or phone.sweep_sent or phone.sweep_first_at is not None or phone._checked_row_pairs
            or phone.manual_wait or not phone.owns_input or not phone.adapter.landscape
            or not origin[0]<phone.last_capture_at or origin[1]!=phone.input_serial
            or proposal.serial!=phone.input_serial or proposal.prior!=tuple(requested)
            or not callable(proposal.commit) or not time.monotonic()<proposal.deadline
            or vars(phone).get("skill_sweep_deadline")!=proposal.deadline
            or len(phone.frames)<2 or phone.frames[-2][0] is not reference
            or phone.frames[-1][0] is not current or not note.get("first_skill_shift")):
        raise FrameChanged("主技能重算限尚未送點的首列")
    delta=note["first_skill_shift"]
    plan=proposal.plan
    ys=list(dict.fromkeys(y for _,y in plan))
    native=[phone.adapter.to_native(p) for p in plan]
    if (delta.get("dx")!=0 or delta.get("dy") not in (-1,1)
            or note.get("plan")!=[list(p) for p in plan] or len(ys)!=2
            or len(set(map(tuple,native)))!=len(plan)
            or any(sum(p[1]==y for p in plan)<2 for y in ys)
            or any(not (0<=x<geo.VIRTUAL[0] and 0<=y<geo.VIRTUAL[1])for x,y in plan)
            or any(not geo.in_safe_zone_native(p) or geo.in_hud_native(p,margin=12)for p in native)):
        raise FrameChanged("主技能重算雙列不完整或不安全")
    phone.check_safe_zone(list(plan))
    _check_sweep_pixels(phone, _sweep_binding(phone), plan)
    return [p for p in plan if p[1]==ys[0]]


def _verify_sweep_row(phone, reference, current, requested, stats, origin=None):
    """Check a new capture once. Only a complete independent row plan may recover a canvas veto."""
    if current is reference and getattr(phone,"sweep_invalidated",False) is True:
        raise FrameChanged("STALE_FRAME：不得以同張畫面當成重辨的新幀")
    if current is not reference:
        # A lower delta on a later refresh does not clear a previous veto.
        # A fresh owner and full plan must stay valid until the very last tap.
        renew = getattr(phone,"sweep_invalidated",False) is True
        try:
            validate_fresh(reference, current, [])
        except FrameChanged:
            if (not isinstance(current,np.ndarray) or reference.shape!=current.shape
                    or not float(_canvas_change(reference,current)) > .09
                    or getattr(phone.adapter,"landscape",False) is not True):
                raise
            phone.sweep_canvas_veto = True
            phone.sweep_invalidated = renew = True
            if not callable(getattr(phone,"recheck_sweep",None)):
                raise  # Preserve the original STALE_FRAME and its evidence.
        if renew:
            retry = getattr(phone,"recheck_sweep",None)
            if (not callable(retry) or not isinstance(current,np.ndarray)
                    or reference.shape!=current.shape or getattr(phone.adapter,"landscape",False) is not True):
                raise FrameChanged("STALE_FRAME：連點重辨缺少當前目標及路徑核對")
            fraction = float(_canvas_change(reference,current))
            stamp, serial = phone.last_capture_at, phone.input_serial
            fresh, note = retry(current, requested, tuple(phone.sweep_sent))
            replacement=None
            if not isinstance(fresh,list) and isinstance(note,dict) and note.get("first_skill_shift"):
                replacement=fresh
                fresh=_replacement_row(phone,replacement,note,reference,current,requested,stats,origin)
            if (not fresh or (replacement is None and fresh != requested)
                    or not note or phone.last_capture_at!=stamp
                    or phone.input_serial!=serial or time.monotonic()-stamp > 5.
                    or not phone.frames or phone.frames[-1][0] is not current):
                raise FrameChanged("連點重辨不可使用或逾時")
            phone.check_safe_zone(fresh)
            proof=dict(note,change=fraction,serial=serial,captured=stamp,verified=time.monotonic(),
                       row=stats.get("row"),refresh=stats.get("refreshed",0),checked_at=guard.now())
            if origin is not None:
                latest = phone.native_for(current),phone.frames[-1][1]
                if origin[2] is None or latest[0] is None:
                    raise FrameChanged("連點重辨缺少原生畫面")
                phone._checked_row_pairs.append((proof,origin[2:],latest))
            if replacement is not None:
                if (time.monotonic()-stamp>5. or not time.monotonic()<replacement.deadline
                        or phone.input_serial!=serial or phone.sweep_sent):
                    raise FrameChanged("首列重算已逾時或輸入變更")
                replacement.commit()
                stats["replanned"]=[list(p) for p in replacement.plan]
            stats.setdefault("fresh_plans",[]).append(proof)
            return fresh
    safe = phone.before_sweep(current,requested) if requested else []
    info = getattr(phone,"sweep_retry_info",None)
    if (safe and isinstance(info,dict) and origin is not None and current is not reference
            and getattr(phone.adapter,"landscape",False) is True):
        # Retain the very frame used at the point of decision, not a
        # screenshot requested later. File I/O waits until all input ends.
        last = phone.frames[-1] if phone.frames else None
        raw = last[1] if last is not None and last[0] is current else None
        proof = dict(info,retry_observation=True,serial=phone.input_serial,
                     captured=phone.last_capture_at,verified=time.monotonic(),
                     row=stats.get("row"),refresh=stats.get("refreshed",0),
                     safe_native=[list(geo.to_native(p)) for p in safe],checked_at=guard.now())
        phone._checked_row_pairs.append((proof,origin[2:],(phone.native_for(current),raw)))
    return safe


def validate_fresh(before, after, points):
    if before.shape != after.shape:
        raise guard.GuardError("COORDINATE_INVALID：畫面尺寸已改變。")
    # Fixed game HUD plus the actual target or entire planned gesture corridor.
    h, w = before.shape[:2]
    a = cv2.resize(before, (176, 110), interpolation=cv2.INTER_AREA)
    b = cv2.resize(after, (176, 110), interpolation=cv2.INTER_AREA)
    # FullScreen: the top rows (native y < ~260) are where Android heads-up
    # notifications slide in over the game HUD. They are not game-coordinate
    # changes; the target/corridor itself is still sampled below.
    if np.mean(np.max(cv2.absdiff(a, b), axis=2)[12:] > 32) > 0.09:
        raise FrameChanged("STALE_FRAME：畫面移動或出現彈窗，重新定位。")
    if not points:
        return
    start, end = points[0], points[-1]
    radius = max(10, w // 65)
    samples = max(1, int(np.hypot(end[0]-start[0], end[1]-start[1]) / radius) + 1)
    for x, y in np.linspace(start, end, samples).astype(int):
        region = np.s_[max(0,y-radius):min(h,y+radius+1), max(0,x-radius):min(w,x+radius+1)]
        change = np.max(cv2.absdiff(before[region], after[region]), axis=2)
        if np.mean(change > 36) > 0.22:
            raise FrameChanged("STALE_FRAME：輸入位置的目標或背景已移動。")


def device_command(adapter,kind,*args):
    size=getattr(adapter,"actual",None)
    if not isinstance(size,tuple) or kind=="keyevent":
        return (kind,*args)
    if kind=="tap":
        return (kind,*geo.device_point(args,size))
    if kind=="swipe":
        a,b=geo.device_point(args[:2],size),geo.device_point(args[2:4],size)
        if a!=b:
            return (kind,*a,*b,args[4])
    raise FrameChanged("未知輸入或拖曳換算後沒有行程")


def send_frame_input(captured_at, *command, timeout=5, skill_deadline=None):
    """Dispatch a prepared command only while its verified capture is fresh."""
    sent_at = time.monotonic()
    if skill_deadline is not None and (type(skill_deadline) not in (int,float)
            or not math.isfinite(skill_deadline) or not sent_at < skill_deadline):
        raise FrameChanged("STALE_FRAME：主技能原定位時限已到")
    if sent_at - captured_at > 5:
        raise FrameChanged("STALE_FRAME：輸入送出前畫面已過期")
    guard.adb("shell", *command, timeout=timeout)
    return sent_at


def step_timing(phone, engine):
    """Cumulative (capture, recognition, state-file, history) seconds for the
    per-step breakdown in summary.txt; 0.0 for anything unavailable."""
    values = []
    for read in (lambda: phone.metrics["capture_seconds"], lambda: engine.vision_seconds,
                 lambda: engine.state_seconds, lambda: engine.history_seconds):
        try:
            value = read()
            values.append(float(value) if isinstance(value, (int, float)) else 0.0)
        except Exception:
            values.append(0.0)
    return tuple(values)


def decode_screencap(packet, width, height):
    """Decode this phone's Android RGBA_8888 header and lossless pixel payload."""
    size = width * height * 4
    with gzip.GzipFile(fileobj=io.BytesIO(packet)) as fp:
        data = fp.read(size + 17)
    if (len(data) != size + 16 or struct.unpack_from("<III", data) != (width, height, 1)):
        raise ValueError("unsupported Android raw screencap format")
    rgba = np.frombuffer(data, np.uint8, offset=16).reshape(height, width, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


@lru_cache(maxsize=1)
def harvest_names():
    from sleep_events import HELPER_DISPLAY_NAMES
    names = dict(HELPER_DISPLAY_NAMES)
    for catalog in ("Berries", "Ingredients"):
        with (guard.ROOT / "data" / (catalog + ".csv")).open(encoding="utf-8-sig", newline="") as fp:
            names.update((Path(row["image"]).stem, row["name_zh"]) for row in csv.DictReader(fp))
    return names


def display_step(message):
    headings = {"up": "向上", "right": "向右", "down": "向下", "left": "向左"}
    def stage(match):
        phase, lap, direction = match.groups()
        if phase.startswith("lap"):
            return f"第 {lap} 圈{headings[direction]}"
        if phase.startswith("home-interior"):
            return "返回營地中央・內側搜尋" + headings[direction]
        return ("尋找起始邊界" if phase.startswith("seek") else "返回營地中央") + headings[direction]
    message = re.sub(r"(?:patrol:)?(lap-(\d+)-|seek-|home(?:-interior)?:)(up|right|down|left)", stage, message)
    target = re.match(r"^(berry|ingredient|help|candy) ([^ \r\n]+) 已送出單次點擊；結果 (\w+)(.*)$", message)
    if target:
        kind, label, status, rest = target.groups()
        name = harvest_names().get(label, label)
        if kind in ("help", "candy"):
            bubble = "幫忙" if kind == "help" else "糖果"
            message = f"看到{bubble}氣泡，已點「{name}」的身體一次，{status}{rest}"
        else:
            item = "樹果" if kind == "berry" else "食材"
            message = f"已點取{item}「{name}」一次，{status}{rest}"
    for code, label in (("NO_MOVEMENT_CONFIRMED", "已確認背景無位移"), ("MOVED", "背景已移動"),
                        ("HELP_WITH_DROPS", "已觸發幫忙並看到掉落物"), ("BUBBLE_CLEARED", "氣泡已消失"),
                        ("DEPARTED", "物件已離開原位"), ("PRESENT", "目標仍在")):
        message = message.replace(code, label)
    # Keep stop codes such as UNKNOWN_SCREEN intact (v11 printed 結果待確認_SCREEN).
    return re.sub(r"(?<![A-Z_])UNKNOWN(?![A-Z_])", "結果待確認", message)


POPUP_DEDUP_SECONDS = 600.0     # user rule 2026-11-28: same screen saved at most once per 10 min
# v17f: native rows where a drop outside the virtual screen may be tapped
# (below the research capsule / camera button, above the bottom buttons).
NATIVE_DROP_ROWS = (8, geo.BOTTOM_BAR_TOP - 8)   # FullScreen landscape native rows
UNKNOWN_SAMPLES_PER_HOUR = 60
FREEZE_SECONDS = 180.0         # user-approved 2026-11-28: 3 minutes unchanged = frozen
FREEZE_MIN_CAPTURES = 3
FREEZE_MAX_GAP = 400.0          # a longer gap (P pause, long wait) restarts the watch
FREEZE_PIXEL_TOLERANCE = 6      # max grey difference at 1/10 scale (encoder noise only)


class Phone:
    def __init__(self, controls, profile, rule):
        self.controls = controls
        self.wait = controls.wait
        self.profile = profile
        self.rule_hash = rule["sha256"]
        # v17y: share the one adapter that verify_binding() re-discovers in place,
        # so captures and inputs follow the game's current display.
        self.adapter = (ADAPTER if ADAPTER is not None and _same_profile(ADAPTER.profile, profile)
                        else DisplayAdapter(profile))
        self.frames = deque(maxlen=4)   # FullScreen: 4666x2916 canvases (~40 MB each)
        self.helper_observations = self.adapter.landscape is True
        if self.helper_observations:
            reference.identity()
        self.raw_capture = True
        self.last_capture_at = 0.0
        self.last_capture_duration = 0.0
        self.owns_input = False
        self.manual_wait = False
        # v12g: automatic camp reload via the 寶可夢 page (sleep_loop._pokemon_reload).
        # Off by default until its return path is verified on the phone; see --pokemon-reload-auto.
        self.pokemon_reload_enabled = False
        self.input_serial = 0
        self.last_input_at = None
        self.skill_sweep_deadline = None
        self.metrics = {"captures": 0, "capture_seconds": 0.0, "inputs": 0,
                        "steps": 0, "step_seconds": 0.0}
        self.battery_at = 0.0
        self.last_native = None
        self.natives = deque(maxlen=4)   # same length as frames: ids stay alive (no id reuse)
        if self.adapter.virtual:
            import sleep_events
            sleep_events.NATIVE_LOOKUP = self.native_for   # v14: title prompt outside the virtual screen
        self.segment = "cmd-"+ datetime.now(guard.TZ).strftime("%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self.directory = guard.DATA / "runs" / datetime.now(guard.TZ).date().isoformat() / self.segment

    @contextmanager
    def exclusive(self):
        verify_snapshot()
        with guard.input_locks():
            if any(path.exists() for path in guard.owner_paths()):
                raise guard.GuardError("LOCK_HELD：另一個工作階段持有手機或帳號。")
            self.controls.poll()
            verify_snapshot()
            self.owns_input = True
            try:
                yield
            finally:
                self.owns_input = False
                self.frames.clear()

    def protect_manual(self, seconds, dialog):
        self.controls.protect("manual_wait", seconds, dialog)

    def end_manual(self):
        self.controls.finish_protection()

    def battery_status(self):
        """Preserve the exact failed dumpsys response; never infer battery health."""
        def query(*args, timeout=5):
            try:
                result = subprocess.run([str(guard.ADB), "-s", guard.SERIAL, "shell", *args],
                                        capture_output=True, timeout=timeout,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                code, out, err = result.returncode, result.stdout, result.stderr
                error = None
            except (OSError, subprocess.TimeoutExpired) as exc:
                code, out, err = None, getattr(exc, "stdout", None), getattr(exc, "stderr", None)
                error = str(exc)
            return {"args": args, "rc": code, "error": error, "stdout": (out or b"").decode("utf-8", "replace"),
                    "stderr": (err or b"").decode("utf-8", "replace")}

        reply = query("dumpsys", "battery", timeout=15)
        data = reply["stdout"]
        invalid = reply["rc"] != 0 or re.search(
            r"SecurityException|INJECT_EVENTS|device offline|unauthorized|error:", data + reply["stderr"], re.I)
        if not invalid and re.search(r"(?m)^\s*level: (\d+)", data):
            return data
        details = dict(at=guard.now(), serial=guard.SERIAL, program=PROGRAM_VERSION, code=CODE_FINGERPRINT,
                       battery=reply, services=[])
        proof = self.directory / f"battery-failed-{uuid.uuid4().hex}.json"
        guard.atomic_json(proof, details)
        for command in (("service", "check", "battery"), ("service", "check", "activity"),
                        ("getprop", "init.svc.zygote"), ("getprop", "sys.boot_completed")):
            self.controls.poll()
            details["services"].append(query(*command))
        guard.atomic_json(proof, details)
        why = reply["error"] or reply["stderr"] or data
        raise guard.GuardError(f"PHONE_STATUS_FAILED：電量讀取失敗，rc={reply['rc']}，{why[:220]}，診斷 {proof}")

    def status(self, *, require_hold=True):
        self.controls.poll()
        started = time.perf_counter_ns()
        try:
            result = guard.phone_status(require_hold=require_hold)
        except guard.GuardError as exc:
            # Failure timing only. No extra device query or inference of Binder ownership.
            ended = time.perf_counter_ns()
            kind = re.match(r"[A-Z_]+(?=[:：]|$)", str(exc))
            info = dict(pid=os.getpid(), display=guard.DISPLAY_ID, require_hold=require_hold,
                        start_counter_ns=started, end_counter_ns=ended,
                        captures=self.metrics.get("captures"), serial=self.input_serial,
                        failure=kind.group(0) if kind else "UNKNOWN_STATUS")
            try:
                self.record("STATUS_CHECK_REFUSED " + json.dumps(info,separators=(",",":")))
            except OSError:
                pass
            raise
        if self.profile["android_user_or_profile"] + " " not in result["focus_line"]:
            raise guard.GuardError("ACCOUNT_MISMATCH：前景使用者已變更。")
        if time.monotonic() >= self.battery_at:
            data = self.battery_status()
            level = re.search(r"(?m)^\s*level: (\d+)", data)
            if not level:
                raise guard.GuardError("電量讀取失敗。")
            if not re.search(r"(?m)^\s*(AC|USB|Wireless) powered: true\s*$", data):
                if int(level[1]) <= 15:
                    raise guard.GuardError("LOW_BATTERY：未接電且電量不足。")
                if int(level[1]) < 30:
                    print("目前未供電，電量低於 30%。", flush=True)
            self.battery_at = time.monotonic() + 10
        return result

    def capture(self):
        started = time.monotonic()
        import sleep_geometry as ref
        geo = self.profile["screen_geometry"]
        corrupt = 0
        blank = 0
        # Unity can show valid all-black frames for several seconds between
        # the notice, title, and camp. Never return such a frame to a caller.
        loading_waits = (0.3, 0.6, 1.2, 2, 3, 5, 8, 8)
        while True:
            self.status(require_hold=False)
            attempt_started = time.monotonic()
            size=getattr(self.adapter,"actual",None)
            if isinstance(size,tuple):
                geo=dict(width=size[0],height=size[1])
            try:
                raw = None
                display = " ".join(self.adapter.screencap_args())
                if self.raw_capture:
                    packet = guard.adb("exec-out", f"screencap {display} | gzip -1".replace("  ", " "),
                                       binary=True, timeout=8)
                    self._check_orientation(packet)
                    frame = decode_screencap(packet, geo["width"], geo["height"])
                else:
                    raw = guard.adb("exec-out", "screencap", *self.adapter.screencap_args(), "-p", binary=True, timeout=8)
                    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                        raise ValueError("缺少 PNG 影像")
                    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or frame.shape[:2] != (geo["height"], geo["width"]):
                    raise ValueError("影像無法解碼或尺寸不符")
                if self.adapter.virtual:
                    # v13: MuMu frame -> the calibrated 1220×2712 virtual screen.
                    # Evidence saves what recognition saw (virtual), not the PNG.
                    if self.adapter.landscape and frame.shape[1::-1]!=ref.NATIVE_SCREEN:
                        original=frame
                        frame=ref.reference_frame(original)
                        raw=None
                        if not hasattr(self,"originals"):
                            self.originals=deque(maxlen=4)
                        self.originals.append((frame,original))
                    native = frame
                    frame, raw = self.adapter.to_virtual(frame), raw if self.adapter.landscape else None
                    self.last_native = (id(frame), native)   # v14: day-change archive keeps the real screen
                    self.natives.append(self.last_native)
            except (EOFError, ValueError, gzip.BadGzipFile, zlib.error, cv2.error, subprocess.TimeoutExpired) as exc:
                corrupt += 1
                if corrupt >= 3:
                    raise guard.GuardError(f"CAPTURE_INVALID：重新讀取三次仍無有效影像。{exc}") from exc
                self.raw_capture = False
                self.controls.wait(0.2 * corrupt)
                continue
            self.status(require_hold=False)
            if int(frame[::16, ::16].max()) <= 2:
                if blank == len(loading_waits):
                    proof = self.evidence(frame, "unresolved-black-screen")
                    self.record(f"遊戲前景持續黑畫面，已保存 {proof}")
                    raise guard.GuardError("CAPTURE_INVALID：多次等待遊戲載入後仍為黑畫面")
                self.controls.wait(loading_waits[blank])
                blank += 1
                continue
            break
        self.freeze_check(frame)
        self.frames.append((frame, raw))
        self.last_capture_at = time.monotonic()
        self.last_capture_duration = max(0.0, self.last_capture_at - attempt_started)
        self.metrics["captures"] += 1
        self.metrics["capture_seconds"] += self.last_capture_at - started
        self.controls.poll()
        return frame

    def _check_orientation(self, packet):
        """FullScreen F.5: a portrait frame (2400x3840 header) means the game
        display lost its landscape setting. No input was sent on it; re-run the
        landscape initialisation (bounded: 2 per 10 minutes), else stop with
        LANDSCAPE_UNVERIFIED (auto-resume / Reset path)."""
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(packet)) as fp:
                head = fp.read(12)
            width, height, _ = struct.unpack_from("<III", head)
        except Exception:
            return
        actual=getattr(self.adapter,"actual",None)
        actual=actual if isinstance(actual,tuple) else tuple(self.adapter.native)
        if (width,height)==actual:
            return
        if (width,height)!=actual[::-1] and width*5!=height*8:
            return
        now = time.monotonic()
        recent = [t for t in getattr(self, "_reinit_at", []) if now - t < 600]
        if len(recent) >= 2:
            raise guard.GuardError("LANDSCAPE_UNVERIFIED：遊戲畫面又變回直向，10 分鐘內已重新初始化 2 次")
        self._reinit_at = recent + [now]
        self.record(f"截圖尺寸改變 {width}×{height}（遊戲顯示器失去橫向設定），未送出任何觸控，重新執行橫向初始化")
        fullscreen_init(self.adapter, force=True)

    def freeze_check(self, frame, now=None):
        """v14: identical game frames for FREEZE_SECONDS (>= FREEZE_MIN_CAPTURES
        captures, none further apart than FREEZE_MAX_GAP) mean the game hung.
        The camp, title and loading pages always animate. Raises GAME_FROZEN,
        which ConnectionRecovery turns into a bounded force-stop + relaunch."""
        now = time.monotonic() if now is None else now
        # v24h (運行流暢性 O1): 大尺寸畫面以 ::8 切片後再縮至 122×271 灰階檢測卡死（39.5ms→3.3ms）。
        src = frame[::8, ::8] if frame.shape[0] >= 800 and frame.shape[1] >= 800 else frame
        small = cv2.cvtColor(cv2.resize(src, (122, 271), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        watch = getattr(self, "freeze", None)
        same = (watch is not None and now - watch["last"] <= FREEZE_MAX_GAP and
                int(cv2.absdiff(small, watch["sig"]).max()) <= FREEZE_PIXEL_TOLERANCE)
        if not same:
            self.freeze = {"sig": small, "since": now, "last": now, "count": 1}
            return
        watch.update(last=now, count=watch["count"] + 1)
        if now - watch["since"] >= FREEZE_SECONDS and watch["count"] >= FREEZE_MIN_CAPTURES:
            self.freeze = None
            raise guard.GuardError(f"GAME_FROZEN：遊戲畫面 {now - watch['since']:.0f} 秒內 {watch['count']} 張截圖完全相同，"
                                   "判定為卡死")

    def native_for(self, frame):
        """v14: the native emulator screen captured together with this virtual frame."""
        for key, native in reversed(getattr(self, "natives", ())):
            if key == id(frame):
                return native
        return None

    def archive_popup(self, frame, kind, info):
        """v15 (2026-11-28): keep intercepted game notices and unknown pages.

        Saves the native emulator screen (and the virtual frame recognition
        used) to patrol_data/datasets/popups_and_events/intercepted_<date>/,
        appends events.jsonl there and updates patrol_data/state/popups.json.
        A frame identical to one saved in the last POPUP_DEDUP_SECONDS is not
        saved again (user rule: same screen at most once per 10 minutes);
        unknown pages are also limited to UNKNOWN_SAMPLES_PER_HOUR."""
        now = time.monotonic()
        image_for_sig = self.native_for(frame)
        source = image_for_sig if image_for_sig is not None else frame
        # v23: keep the screen's own aspect. A dimmed landscape camp behind a
        # dialog still animates (leaves, fireflies): compare the bulk of the
        # image, not its single largest pixel change (4 copies in 30 s at 02:11).
        size = (96, 60) if source.shape[1] > source.shape[0] else (60, 143)
        sig = cv2.resize(source, size, interpolation=cv2.INTER_AREA)

        def same(a, b):
            if a.shape != b.shape:
                return False
            diff = cv2.absdiff(a, b)
            return float(diff.mean()) <= 3.0 and float(np.percentile(diff, 98)) <= 24

        recent = [(t0, s) for t0, s in getattr(self, "_popup_saved", []) if now - t0 < POPUP_DEDUP_SECONDS]
        self._popup_saved = recent
        if kind != "camp_after_notice" and any(same(sig, s) for _, s in recent):
            return None
        if kind == "unknown":
            hour = [t0 for t0 in getattr(self, "_unknown_saved", []) if now - t0 < 3600]
            if len(hour) >= UNKNOWN_SAMPLES_PER_HOUR:
                return None
            self._unknown_saved = hour + [now]
        self._popup_saved.append((now, sig))
        stamp = datetime.now(guard.TZ)
        folder = guard.DATA / "datasets" / "popups_and_events" / f"intercepted_{stamp:%Y%m%d}"
        folder.mkdir(parents=True, exist_ok=True)
        native = self.native_for(frame)
        base = f"{stamp:%H%M%S}_{kind}"
        paths = {}
        for label, image in (("native", native), ("virtual", frame)):
            if image is None:
                continue
            ok, encoded = cv2.imencode(".png", image)
            if ok:
                path = folder / f"{base}_{label}_{image.shape[1]}x{image.shape[0]}.png"
                path.write_bytes(encoded.tobytes())
                paths[label] = str(path)
        record = {"at": guard.now(), "kind": kind, "serial": guard.SERIAL, "program": PROGRAM_VERSION,
                  "files": paths, **info}
        with (folder / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        state_path = guard.DATA / "state" / "popups.json"
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        state.setdefault("events", []).append(record)
        state["events"] = state["events"][-80:]
        counts = state.setdefault("counts", {})
        counts[kind] = counts.get(kind, 0) + 1
        state.update(updated_at=guard.now(), archive_dir=str(folder), log=str(self.directory / "summary.txt"),
                     program=PROGRAM_VERSION)
        temp = state_path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, state_path)
        self.record(f"彈窗歸檔（{kind}）：{paths}；{info}")
        return paths

    def evidence(self, frame, label):
        raw = next((raw for image, raw in self.frames if image is frame), None)
        native = self.native_for(frame) if raw is None and getattr(self.adapter, "landscape", False) else None
        # Overlap lossless encoding only. Never write, operate, or refresh
        # control timestamps on an encoder thread.
        pair = None
        if label == "vertical-before-native":
            staged = vars(self).pop("_swipe_evidence",None)
            if staged is not None and native is None and raw is None and staged.ref is frame:
                from sleep_evidence_png import source
                original = source(getattr(self,"originals",()),frame)
                pair = staged.result(frame,original)
        if native is not None and getattr(self,"originals",None):
            from sleep_evidence_png import pair as encode_pair, source
            original = source(self.originals,native)
            if original is not None:
                pair = encode_pair(native,original)
        if pair is not None:
            result = self._put_capture(pair[0])
            if pair[1] is not None:
                captured = self._put_capture(pair[1])
                self.record(f"16:10 原圖 {captured} → 參考圖 {result}")
            return result
        if raw is None and native is not None:
            # FullScreen: keep the real 3840x2400 screen (sleep_vision.read_image
            # rebuilds the recognition canvas when the file is read back).
            ok, encoded = cv2.imencode(".png", native, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise guard.GuardError("CAPTURE_INVALID：無法保存原生影像。")
            raw = encoded.tobytes()
        if raw is None:
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise guard.GuardError("CAPTURE_INVALID：無法保存原生影像。")
            raw = encoded.tobytes()
        result=self._put_capture(raw)
        for normalized,original in getattr(self,"originals",()):
            if normalized is native or normalized is frame:
                ok,png=cv2.imencode(".png",original,[cv2.IMWRITE_PNG_COMPRESSION,1])
                if not ok:
                    raise guard.GuardError("CAPTURE_INVALID：原始影像保存失敗")
                source=self._put_capture(png.tobytes())
                self.record(f"16:10 原圖 {source} → 參考圖 {result}")
                break
        return result

    def pin_diagnostic(self, frame):
        """Hold only the image arrays, never restore the input freshness ring."""
        import sleep_geometry as ref
        if not any(item is frame for item,_ in self.frames):
            return None
        native=self.native_for(frame)
        if native is None or native.shape[1::-1]!=ref.NATIVE_SCREEN:
            return None
        original=next((img for normalized,img in getattr(self,"originals",()) if normalized is native),None)
        if original is None and self.adapter.actual!=ref.NATIVE_SCREEN:
            return None

        def write():
            from sleep_evidence_png import pair
            a,b=pair(native,original)
            result=self._put_capture(a)
            source=self._put_capture(b) if b is not None else result
            if source!=result:
                self.record(f"16:10 原圖 {source} → 參考圖 {result}")
            return result,source
        return write

    def _put_capture(self, raw):
        sha = guard.digest(raw)
        directory = self.directory / "screenshots"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (sha + ".png")
        if not path.exists():
            if shutil.disk_usage(directory).free < len(raw) + 32*1024*1024:
                raise guard.GuardError("STATE_WRITE_FAILED：儲存空間不足。")
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as fp:
                fp.write(raw)
                fp.flush()
                os.fsync(fp.fileno())
            temp.replace(path)
        return str(path)

    def record(self, message):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "summary.txt").open("a", encoding="utf-8") as handle:
            handle.write(f"{guard.now()}  {message}\n")

    def _input(self, frame, points, duration=None, *, transaction=False, inventory=False, recovery=None):
        from sleep_vision import in_action, tappable
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止觸控")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：沒有排他的手機控制權。")
        captured_at = self.last_capture_at
        age = time.monotonic() - captured_at
        if not self.frames or self.frames[-1][0] is not frame:
            known = any(image is frame for image, _ in self.frames)
            raise FrameChanged(f"STALE_FRAME：輸入依據已過期。（之後已有 {len(self.frames)} 張緩存，"
                               f"依據{'仍在' if known else '不在'}緩存中）")
        verify_snapshot()
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED：規則已變更。")
        h, w = frame.shape[:2]
        if any(not (0 <= x < w and 0 <= y < h) for x,y in points):
            raise guard.GuardError("COORDINATE_INVALID")
        if getattr(self,"camp_harvest",False) and any(not tappable(p,8) for p in points):
            raise FrameChanged("採集點超出紅框，重新取景")
        station=False
        if duration is not None:
            controller=getattr(getattr(self,"before_swipe",None),"__self__",None)
            if (not inventory and getattr(self.adapter,"landscape",False)
                    and getattr(controller,"_station_dispatch",None) is not None):
                from sleep_station_route import permitted
                token=controller._station_dispatch
                if (controller.io is not self or token!=(id(frame),tuple(points),duration)
                        or not permitted(points)):
                    raise guard.GuardError("COORDINATE_INVALID：定點巡場核對失敗")
                station=True
            if not 100 <= duration <= 1500 or (not inventory and not station and any(not in_action(p) for p in points)):
                raise guard.GuardError("COORDINATE_INVALID：拖曳路徑超出營地。")
            if inventory and getattr(self.adapter, "landscape", False):
                # v23 (2026-12-04 03:32 live): the landscape main menu / bag list
                # is the centred page column (native x 1243-2597), not the left
                # third of a portrait screen; the menu scroll was refused here.
                x0 = geo.to_virtual((geo.PAGE_COLUMN_NATIVE[0], 0))[0]
                x1 = geo.to_virtual((geo.PAGE_COLUMN_NATIVE[1], 0))[0]
                if points[0][0] != points[1][0] or any(not (x0 <= x <= x1 and h*.15 < y < h*.90) for x, y in points):
                    raise guard.GuardError("COORDINATE_INVALID：食材清單捲動範圍不符。")
            elif inventory and (points[0][0] != points[1][0] or
                                any(not (8 <= x < w//3 and h*.15 < y < h*.90) for x,y in points)):
                raise guard.GuardError("COORDINATE_INVALID：食材清單捲動範圍不符。")
        # Engine has just scanned two native frames and planned this exact
        # target/corridor on both. Re-sample again if OCR or evidence I/O
        # has aged that last observation.
        native_tap = None
        if recovery:
            verify, android_back = recovery
            current = self.capture()
            captured_at = self.last_capture_at
            try:
                confirmed = verify(current)
            except FrameChanged as exc:
                elapsed = time.monotonic()-self.last_capture_at
                proof = self.evidence(current, "exit-changed")
                self.record(f"退出複查拒絕：{exc}，截圖 {self.last_capture_duration:.3f}s，核對 {elapsed:.3f}s，{proof}")
                raise
            if android_back:
                from sleep_events import NOTICES
                page = NOTICES.get(getattr(confirmed,"result",None))
                if getattr(confirmed,"kind",None) != "RECOVER_BACK" or not page or not page.back_landmark:
                    raise FrameChanged("尚未在已辨識頁面確認需要 Android 返回鍵")
            else:
                if getattr(confirmed,"kind",None) not in ("RECOVER_TAP","TAP","BAG_A","BAG_B") or not confirmed.point:
                    raise FrameChanged("未確認目前頁面的安全按鈕")
                x,y = confirmed.point
                if getattr(confirmed, "native", False):
                    # v15: a notice button found on the native emulator screen.
                    nw, nh = self.adapter.native
                    if not (0 <= x < nw and 0 <= y < nh):
                        raise FrameChanged("提示視窗按鈕已超出模擬器畫面")
                    native_tap = (int(x), int(y))
                elif not (0 <= x < w and 0 <= y < h):
                    raise FrameChanged("退出按鈕已超出遊戲畫面")
                points = [(x,y)]
            self.status(require_hold=False)
            elapsed = time.monotonic()-self.last_capture_at
            if elapsed > 5:
                proof = self.evidence(current, "exit-timeout")
                self.record(f"退出核對失效 {confirmed.result}，截圖 {self.last_capture_duration:.3f}s，"
                            f"核對含前景 {elapsed:.3f}s，{proof}")
                raise FrameChanged("退出按鈕核對逾時，重新辨識")
        elif station or transaction or age > 0.80:
            preflight_started_at = time.monotonic()
            current = self.capture()
            preflight_captured_at = captured_at = self.last_capture_at
            fresh_point = None
            checked_path = False
            if duration is None and not transaction and getattr(self,"before_harvest",None):
                fresh_point = self.before_harvest(frame,current)
            preflight_verified_at = time.monotonic()
            if duration is not None and not inventory and getattr(self,"before_swipe",None):
                checked_path = self.before_swipe(frame,current,points)
                if isinstance(checked_path, tuple):
                    # A same-direction corridor variant, already proven clear
                    # on both the planned and this fresh frame by the engine.
                    if (station and (not permitted(checked_path) or tuple(checked_path)!=tuple(points))
                            or not station and any(not in_action(p) for p in checked_path)):
                        raise guard.GuardError("COORDINATE_INVALID：替代拖曳路徑超出營地。")
                    points = [tuple(p) for p in checked_path]
                    checked_path = True
            if station and checked_path is not True:
                raise FrameChanged("定點巡場送出前未通過路徑核對")
            if fresh_point is not None:
                if not tappable(fresh_point,8):
                    raise FrameChanged("重新辨識的採集點已超出紅框")
                points = [fresh_point]
            elif not checked_path:
                if age > 8 and not transaction:
                    raise FrameChanged("STALE_FRAME：動作規劃已過期，重新核對")
                validate_fresh(frame,current,points)
            if transaction:
                # The item, quantity, and confirmation button all belong to the
                # same dialog. A last-moment change anywhere in it voids the sale.
                a, b = [cv2.resize(img, (488, 1085), interpolation=cv2.INTER_AREA) for img in (frame,current)]
                if np.any(cv2.blur(np.max(cv2.absdiff(a, b), axis=2), (5,5))[110:1000] > 22):
                    raise FrameChanged("出售確認畫面已改變，未送出出售")
            if time.monotonic()-self.last_capture_at > 5:
                raise FrameChanged("STALE_FRAME：最後畫面核對逾時")
            self.status()
            if duration is None and not transaction and getattr(self, "before_harvest", None):
                self.last_tap_timing = {
                    "preflight_capture_s": round(max(0.0, preflight_captured_at - preflight_started_at), 3),
                    "preflight_verify_s": round(max(0.0, preflight_verified_at - preflight_captured_at), 3),
                    "captured_at": preflight_captured_at,
                    "verified_at": preflight_verified_at,
                }
        else:
            if duration is None and not transaction and getattr(self, "before_harvest", None):
                now_ts = time.monotonic()
                self.last_tap_timing = {
                    "preflight_capture_s": 0.0,
                    "preflight_verify_s": 0.0,
                    "captured_at": self.last_capture_at,
                    "verified_at": now_ts,
                }
            self.status()
        self.controls.poll()
        verify_snapshot()
        if not recovery and not inventory and not transaction and duration is not None:
            # v14: patrol drags stay inside the native red-line zone. v17i (user
            # rule 2026-11-30 15:19): balloon, helper-body and drop taps are
            # exempt; vision already excludes facilities, Snorlax and the HUD.
            self.check_safe_zone(points[:2])
        if not recovery and not inventory and not transaction and native_tap is None:
            # FullScreen (P0): no camp tap or drag point on a landscape HUD panel.
            for p in points[:2]:
                np_ = self.adapter.to_native(p)
                if geo.in_hud_native(np_, margin=8):
                    raise FrameChanged(f"HUD_GUARD：操作點 {p}（原生 {np_}）在介面列上，未送出")
        # v13: virtual (calibrated) coordinates -> this device's native screen
        # and its game display. Identity for the phone.
        display = self.adapter.input_args()
        if recovery and recovery[1]:
            command = ("keyevent", "4")
        elif duration is None:
            point = native_tap if native_tap is not None else self.adapter.to_native(points[0])
            command = ("tap", *point)
        else:
            start, end = self.adapter.to_native_path(points[:2])
            if not inventory and not transaction and not recovery and (start[0] != end[0] or start[1] == end[1]):
                raise guard.GuardError("COORDINATE_INVALID：禁止非垂直地圖拖曳")
            command = ("swipe", *start, *end, duration)
        send_frame_input(captured_at, "input", *display, *device_command(self.adapter,*command))
        self.metrics["inputs"] += 1
        self.input_serial += 1
        self.last_input_at = time.monotonic()
        if duration is None and not transaction and not recovery and isinstance(getattr(self, "last_tap_timing", None), dict):
            timing = self.last_tap_timing
            timing["tap_sent_at"] = self.last_input_at
            timing["verify_to_tap_s"] = round(max(0.0, self.last_input_at - timing.get("verified_at", self.last_input_at)), 3)
            timing["capture_to_tap_s"] = round(max(0.0, self.last_input_at - timing.get("captured_at", self.last_input_at)), 3)
        self.frames.clear()
        if recovery:
            self.record(f"退出複查已送出 {confirmed.result}，目標 {confirmed.point}，"
                        f"截圖 {self.last_capture_duration:.3f}s，核對含前景 {elapsed:.3f}s")

    def check_safe_zone(self, points):
        """v14 (2026-11-28, 圖片2.png); v17s (2026-11-30 17:43, 圖片1.png「資訊欄
        以內」, native y 648-2769): general camp input (sweeps, patrol drags,
        the wheel cursor) must land inside the native info-bar zone shrunk by 8 px. Special operations (title, dialogs, menus, the 寶可夢
        page, the 04:00 day-change OK) are not checked here."""
        zone = self.profile.get("safe_zone_native")
        if not zone:
            return
        for p in points:
            nx, ny = self.adapter.to_native(p)
            if not (zone["x0"] <= nx <= zone["x1"] and zone["y0"] <= ny <= zone["y1"]):
                raise FrameChanged(f"SAFE_ZONE：一般操作點 {p}（原生 {nx},{ny}）超出紅線安全區，未送出")

    def tap(self, frame, x, y):
        self._input(frame, [(x, y)])

    def sweep(self, frame, points, interval):
        self._checked_row_pairs = []
        self.sweep_canvas_veto = False
        self.sweep_invalidated = getattr(self,"sweep_require_owner",False) is True
        try:
            return Phone._sweep_rows(self,frame,points,interval)
        finally:
            _write_rechecks(self)

    def _sweep_rows(self, frame, points, interval):
        """Post-help horizontal sweep (v12f): one fresh-frame check for the
        whole row, then one separate `input tap` per point (never a batched
        shell script), re-checking P/Q/STOP, manual wait, locks and rules
        before every tap. Returns the number of taps actually sent."""
        self.sweep_sent = []
        self.sweep_device = []
        self.sweep_first_at = None
        # v23b (2026-12-04 07:05:34 live): a later row that can no longer be
        # verified after earlier taps were sent (a main skill's animation began)
        # is reported here, so the engine can redo the whole sweep once stable.
        self.sweep_interrupted = None
        self.sweep_refusal = None
        # Diagnostic wall times, separate from the unchanged input freshness clock.
        self.sweep_timing = []
        if not points:
            return 0
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止觸控")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：沒有排他的手機控制權。")
        if not self.frames or self.frames[-1][0] is not frame:
            raise FrameChanged("STALE_FRAME：水平連點依據已過期。")
        if any(not (0 <= x < geo.VIRTUAL[0] and 0 <= y < geo.VIRTUAL[1]) for x, y in points):
            raise guard.GuardError("COORDINATE_INVALID：水平連點超出畫面。")
        self.check_safe_zone(points)
        rows = list(dict.fromkeys(y for _, y in points))
        points = [p for p in points if geo.in_safe_zone_native(self.adapter.to_native(p))
                  and not geo.in_hud_native(self.adapter.to_native(p), margin=12)]
        binding = _sweep_binding(self)
        _check_sweep_pixels(self, binding, points)
        origin = _sweep_origin(self, frame)
        sent = 0
        for row_index, row in enumerate(rows):
            current = None
            planned = [p for p in points if p[1] == row]
            started = time.perf_counter()
            stats = dict(row=row_index+1, sent=0, refreshed=0, verify_s=0., tap_s=0., wait_s=0.)
            self.sweep_timing.append(stats)
            try:
                # The initial row consumes the exact fresh, classified post-tap
                # image once. Later rows always sample the display again.
                # v31: reuse it only while it still leaves time for taps.
                if (getattr(self,"sweep_ready_frame",None) is frame and
                        time.monotonic() - self.last_capture_at < SWEEP_REUSE_SECONDS):
                    current = frame
                else:
                    current = self.capture()
                row_captured_at = self.last_capture_at
                stats["prior_to_check_s"] = time.perf_counter()-started
                self.sweep_ready_frame = None
                if _sweep_binding(self) != binding:
                    raise FrameChanged("STALE_FRAME：連點列前的顯示器或視口已變更")
                safe = _verify_sweep_row(self, frame, current, planned, stats, origin)
                _check_sweep_pixels(self, binding, safe)
                if "replanned" in stats:
                    # Install both rows together. The second row and any refresh
                    # must verify against the NEW model and NEW decision frame.
                    points=[tuple(p) for p in stats["replanned"]]
                    rows[:]=list(dict.fromkeys(y for _,y in points))
                    if (sent or row_index!=0 or len(rows)!=2
                            or safe!=[p for p in points if p[1]==rows[0]]):
                        raise FrameChanged("首列雙列替換不一致")
                    frame=current
                    origin=_sweep_origin(self,frame)
                if len(safe) < 2:
                    if sent:
                        self.sweep_interrupted = "下一列不足兩個安全點"
                        _row_refused(self, origin, frame, current, "safety", row_index, sent, self.sweep_interrupted)
                        break
                    self.frames.clear()
                    return 0
            except FrameChanged as exc:
                _row_refused(self, origin, frame, current, "pre-row", row_index, sent, exc)
                if not sent:
                    raise
                # The prior row already ran; never replay old coordinates here.
                self.sweep_interrupted = str(exc) or "連點途中畫面已變動"
                break
            self.status()
            stats["check_s"] = time.perf_counter()-started-stats["prior_to_check_s"]
            allowed, refreshes, row_sent = {p:p for p in safe}, 0, []
            for index, (x, y) in enumerate(safe):
                self.controls.poll()
                if self.manual_wait or not self.owns_input or any(p.exists() for p in guard.owner_paths()):
                    if sent:
                        self.sweep_interrupted = "人工保護或控制權失效，連點中斷"
                    self.frames.clear()
                    return sent
                # A known non-camp current frame cannot supply any remaining point.
                if (time.monotonic() - row_captured_at > SWEEP_REFRESH_SECONDS
                        and refreshes < SWEEP_REFRESH_LIMIT):
                    # v31 (2026-12-11/12 live: rows cut at 5/16, 8/18 points by the
                    # 5 s freshness rule). Sample the display again before the
                    # verified frame expires, redo the same camp/safety check for
                    # the points not yet sent, and send only those still safe.
                    refreshes += 1
                    stats.update(refreshed=refreshes, before_refresh_s=time.perf_counter()-started)
                    current = None
                    try:
                        current = self.capture()
                        row_captured_at = self.last_capture_at
                        self.sweep_refreshing = True
                        try:
                            if _sweep_binding(self) != binding:
                                raise FrameChanged("STALE_FRAME：連點刷新時顯示器或視口已變更")
                            remainder = _verify_sweep_row(self, frame, current, safe[index:], stats, origin)
                            _check_sweep_pixels(self, binding, remainder)
                            allowed = {p:p for p in remainder}
                        finally:
                            self.sweep_refreshing = False
                    except FrameChanged as exc:
                        _row_refused(self, origin, frame, current, "refresh", row_index, sent, exc)
                        self.frames.clear()
                        if not sent:
                            raise
                        self.sweep_interrupted = str(exc) or "連點途中畫面已變動"
                        return sent
                point = allowed.get((x,y))
                if point is None:
                    continue
                x,y = point
                check_time = time.perf_counter()
                verify_snapshot()
                if guard.rules()["sha256"] != self.rule_hash:
                    raise guard.GuardError("RULES_CHANGED：規則已變更。")
                tap_time = time.perf_counter()
                stats["verify_s"] += tap_time-check_time
                try:
                    # The deadline is installed on this specific input owner by
                    # Engine._sweep. Never resolve it through a dynamic adapter.
                    deadline=vars(self).get("skill_sweep_deadline")
                    extra={} if deadline is None else {"skill_deadline":deadline}
                    route = self.adapter.input_args()
                    command = device_command(self.adapter,"tap",*self.adapter.to_native((x, y)))
                    expected = _sweep_command_pixel(self, binding, (x, y))
                    if expected is not None and command != ("tap", *expected):
                        raise FrameChanged("SAFE_ZONE：連點命令與核實的裝置像素不符")
                    sent_at = send_frame_input(row_captured_at,"input",*route,*command,**extra)
                except FrameChanged as exc:
                    self.frames.clear()
                    if not sent:
                        raise
                    self.sweep_interrupted = str(exc)
                    return sent
                if not sent:
                    self.sweep_first_at = time.monotonic()
                self.sweep_sent.append((x,y))
                self.sweep_device.append((command[1],command[2],sent_at))
                row_sent.append((x, y))
                sent += 1
                self.metrics["inputs"] += 1
                self.input_serial += 1
                self.last_input_at = time.monotonic()
                wait_time = time.perf_counter()
                stats["tap_s"] += wait_time-tap_time
                stats["sent"] += 1
                self.controls.wait(interval)
                stats["wait_s"] += time.perf_counter()-wait_time
            stats["to_last_wait_s"] = time.perf_counter()-started
            after = getattr(self, "after_sweep_row", None)
            if row_sent and after and after(row_sent):
                if row_index + 1 < len(rows):
                    self.sweep_interrupted = "列後核對要求停止，尚有未送列"
                break
        self.frames.clear()
        return sent

    def exit_page(self, frame, verify, *, android_back=False):
        self._input(frame, [], recovery=(verify,android_back))

    def confirm_sale(self, frame, x, y):
        self._input(frame, [(x, y)], transaction=True)

    def tap_native(self, frame, x, y, *, transaction=False):
        """v17z (2026-12-03): bag / sale flow taps at native emulator pixels.

        On MuMu the menu, the ingredient bag and the sale sheet put buttons in
        native rows the virtual screen does not carry (the sheet's 出售 button
        at native y ~2590). The point comes from the native capture taken with
        ``frame``; a fresh capture must still match it around the button (the
        whole central sheet for the final sale button) before one `input tap`.
        Phone profile: the ordinary virtual tap / transaction tap."""
        if not getattr(self.adapter, "virtual", False):
            return self._input(frame, [(int(x), int(y))], transaction=transaction)
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止觸控")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：沒有排他的手機控制權。")
        if not self.frames or self.frames[-1][0] is not frame:
            raise FrameChanged("STALE_FRAME：包包操作依據已過期。")
        verify_snapshot()
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED：規則已變更。")
        before = self.native_for(frame)
        nw, nh = self.adapter.native
        x, y = int(x), int(y)
        if before is None or not (0 <= x < nw and 0 <= y < nh):
            raise FrameChanged("包包操作缺少原生畫面或座標超出模擬器畫面")
        current = self.capture()
        captured_at = self.last_capture_at
        after = self.native_for(current)
        if after is None or after.shape != before.shape:
            raise FrameChanged("包包操作的原生畫面已改變")
        if transaction:
            a, b = [cv2.resize(img, (360, 860), interpolation=cv2.INTER_AREA) for img in (before, after)]
            if np.any(cv2.blur(np.max(cv2.absdiff(a, b), axis=2), (5, 5))[120:740] > 22):
                raise FrameChanged("出售確認畫面已改變，未送出出售")
        else:
            r = max(24, nw // 24)
            region = np.s_[max(0, y - r):min(nh, y + r + 1), max(0, x - r):min(nw, x + r + 1)]
            if np.mean(np.max(cv2.absdiff(before[region], after[region]), axis=2) > 36) > 0.22:
                raise FrameChanged("STALE_FRAME：包包按鈕位置已改變。")
        if time.monotonic() - self.last_capture_at > 5:
            raise FrameChanged("STALE_FRAME：包包操作核對逾時")
        self.status()
        self.controls.poll()
        verify_snapshot()
        if time.monotonic() - self.last_capture_at > 5:
            raise FrameChanged("STALE_FRAME：包包操作送出前核對逾時")
        sent_at = send_frame_input(captured_at, "input", *self.adapter.input_args(), *device_command(self.adapter,"tap",x,y))
        age = sent_at - captured_at
        self.metrics["inputs"] += 1
        self.input_serial += 1
        self.last_input_at = time.monotonic()
        self.frames.clear()
        return dict(preflight_at=captured_at, capture_age=age, sent_at=sent_at,
                    ack_at=self.last_input_at, display=getattr(self.adapter, "android_display", None),
                    transaction=transaction)

    def swipe(self, frame, x1, y1, x2, y2, duration_ms):
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止拖曳")
        if x1 != x2 or y1 == y2:
            raise guard.GuardError("COORDINATE_INVALID：禁止非垂直地圖拖曳")
        self._input(frame, [(x1,y1), (x2,y2)], duration_ms)
        # _input has invalidated every actionable frame. The most recent
        # native capture is the actual preflight, possibly newer than frame.
        last = getattr(self, "last_native", None)
        if last is not None and isinstance(last[1], np.ndarray):
            if (last[1].dtype==np.uint8 and last[1].shape==(*geo.NATIVE_SCREEN[::-1],3)
                    and getattr(getattr(self, "adapter", None), "landscape", False) is True):
                from sleep_evidence_png import Prepared, source
                self._swipe_evidence = Prepared(last[1],source(getattr(self,"originals",()),last[1]))
            return self.last_capture_at, last[1]

    def scroll_ingredients(self, frame, start, end):
        self._input(frame, [start, end], 480, inventory=True)

    def pinch(self, frame, start, end, vision, before_view=None):
        from dataclasses import replace
        from sleep_loop import clear_path
        from sleep_vision import VECTORS, in_action
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止縮放")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：縮放時未持有手機控制權")
        verify_snapshot()
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED")
        if len(start)!=2 or len(end)!=2 or not all(in_action(p) for p in (*start,*end)):
            raise FrameChanged("雙指縮放範圍超出紅框")
        # v24c/v24h: 先重用或辨識舊幀 before，再擷取新幀 current；若新幀背景嚴格靜止，
        # 以 inspect_stationary_reuse 重用靜態地形／設施（仍完整重算幫手／掉落物／拖曳走廊）
        # 並略過冗餘 SIFT，使縮放前核對遠離 5 秒鮮度紅線；有任何位移／縮放即回退完整 inspect 與 SIFT。
        before = before_view if before_view is not None else vision.inspect(frame)
        current = self.capture()
        corridor = sorted((*start,*end), key=lambda p: (p[0],p[1]))
        endpoints = (corridor[0],corridor[-1])
        reuse_fn = getattr(vision, "inspect_stationary_reuse", None)
        view = reuse_fn(current, before) if callable(reuse_fn) and getattr(before, "camp", False) else vision.inspect(current)
        if not before.camp or not view.camp:
            raise FrameChanged("縮放前尚未確認營地及動態禁區")
        if getattr(view, "_stationary_ref_id", None) == id(before):
            change = {"kind": "STABLE", "shift": (0, 0), "scale": 1.0}
        else:
            change = vision.background_change(before, view)
        if change["kind"] in ("TRANSLATED", "SCALE_CHANGED"):
            if getattr(self.adapter, "landscape", False):
                self.record(f"縮放前幾何 {change} 前幀 {self.evidence(frame,'pinch-before')} 現幀 {self.evidence(current,'pinch-current')}")
                if change["kind"] == "TRANSLATED" and fixed_landmarks(frame,current):
                    check = self.capture()
                    observed = vision.inspect(check)
                    self.record(f"縮放前無輸入複查 {self.evidence(check,'pinch-check')}")
                    if (observed.camp and pinch_disagreement((frame,current,check)) and
                            all(vision.background_change(v,observed)["kind"] != "SCALE_CHANGED"
                                for v in (before,view))):
                        raise FrameChanged("STALE_FRAME：三幀分散地標均未位移，取消本次縮放並重新取景")
            raise HumanIntervention("縮放前出現非預期鏡頭變化：" + change["kind"])
        if change["kind"] != "STABLE":
            # v13f: at the closest zoom (game just reopened) Snorlax fills the
            # screen and feature geometry is UNKNOWN; accept only when the floor
            # visible in both frames is pixel-identical (camera did not move).
            if not static_ground(frame, current, before, view):
                raise FrameChanged("縮放前背景幾何尚未確認，重新觀察")
            self.record("縮放前背景特徵不足（最近鏡頭），以兩幀共同地面像素不變確認鏡頭靜止")
        def safe_path(first_points, last_points, line):
            return all(clear_path(vision,observed,path) for observed in (before,view)
                       for path in (line,*zip(first_points,last_points)))

        if not safe_path(start,end,endpoints):
            # An animated helper may occupy the planned corridor without any
            # camera motion. Replan once on floor verified in BOTH snapshots.
            # Preserve finger order and every endpoint's fraction of the full
            # span, including the reverse gesture used to verify zoom response.
            masks = [getattr(observed,"ground_mask",None) for observed in (before,view)]
            if any(mask is None for mask in masks) or masks[0].shape != masks[1].shape:
                raise FrameChanged("雙指路徑已有新物件，重新定位")
            axis = np.subtract(start[1],start[0]).astype(float)
            length = np.linalg.norm(axis)
            if length < 1:
                raise FrameChanged("雙指路徑無法確認縮放方向")
            axis /= length
            points = np.asarray((*start,*end),dtype=float)
            distances = (points-points[0]) @ axis
            if np.max(np.linalg.norm(points-points[0]-distances[:,None]*axis,axis=1)) > 1:
                raise FrameChanged("雙指路徑無法保持原縮放比例")
            span = np.ptp(distances)
            fractions = (distances-distances.min()) / span
            # drag() names the CAMERA direction, opposite to finger travel.
            direction = max(VECTORS,key=lambda key: np.dot(axis,VECTORS[key]))
            corridor_view = replace(view,ground_mask=cv2.bitwise_and(*masks))
            line = vision.drag(corridor_view,direction)
            if not line or np.linalg.norm(np.subtract(line[1],line[0])) < 155:
                raise FrameChanged("雙指路徑已有新物件，無共同安全走廊")
            a,b = map(np.asarray,line)
            if np.dot(b-a,axis)/np.linalg.norm(b-a) < .999:
                raise FrameChanged("雙指新走廊無法保持原手指方向")
            replanned = [tuple(np.rint(a+fraction*(b-a)).astype(int)) for fraction in fractions]
            new_start,new_end = replanned[:2],replanned[2:]
            if not safe_path(new_start,new_end,line):
                raise FrameChanged("雙指路徑已有新物件，新走廊未通過前後畫面核對")
            start,end = new_start,new_end
        if time.monotonic()-self.last_capture_at > 5:
            raise FrameChanged("STALE_FRAME：縮放路徑核對逾時，重新觀察")
        frames = self.adapter.pinch_frames(start, end)
        if frames:
            self._send_pinch_frames(frames, start, end)
            return
        # FullScreen F.6: monkey would reset ROTATION_90 / USER_ROTATION_LOCKED.
        raise guard.GuardError("ZOOM_UNCONFIRMED：找不到遊戲顯示器的觸控裝置；依規則不使用 monkey 雙指")

    def native_pinch(self, frame, start, end, *, recheck=None, require_fresh=False):
        """v17 (2026-11-30, user rule): two-finger zoom at native emulator
        pixels on the strip above Snorlax (hidden from the virtual screen; the
        user allows this zoom outside the red line). Only for zooming: the
        caller verified the camp HUD and a static strip on two frames."""
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止縮放")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：縮放時未持有手機控制權")
        verify_snapshot()
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED")
        if not self.frames or self.frames[-1][0] is not frame:
            raise FrameChanged("STALE_FRAME：上方草地縮放依據已過期")
        frames = self.adapter.pinch_frames(start, end, native=True)
        if not frames:
            raise FrameChanged("此裝置沒有可用的雙指觸控事件")
        self._send_pinch_frames(frames, start, end, label="上方草地（原生座標）", recheck=recheck,
                                require_fresh=require_fresh)

    def native_drop_taps(self, frame, points, verify):
        """v17f (user rule 2026-11-30 14:18, overrides the red line for drops):
        tap template-confirmed drops at native pixels outside the virtual
        screen. One fresh capture re-confirms them (verify(native) -> the
        points still present); then one `input tap` each, re-checking P/Q/STOP,
        manual wait, locks and rules before every tap. Returns taps sent."""
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止觸控")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：沒有排他的手機控制權。")
        if not self.frames or self.frames[-1][0] is not frame:
            raise FrameChanged("STALE_FRAME：畫面外掉落物依據已過期。")
        verify_snapshot()
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED：規則已變更。")
        nw, nh = self.adapter.native
        points = [p for p in points if 0 <= p[0] < nw and NATIVE_DROP_ROWS[0] <= p[1] <= NATIVE_DROP_ROWS[1]
                  and not geo.in_hud_native(p, margin=8)]
        if not points:
            return 0
        current = self.capture()
        captured_at = self.last_capture_at
        confirmed = verify(self.native_for(current)) or []
        # FullScreen has no hidden band. A nearby approved dithered point
        # cannot authorize a different point rejected by the fresh veto.
        points = [p for p in points if p in confirmed]
        if not points:
            self.frames.clear()
            raise FrameChanged("畫面外掉落物已不在原位，未送出")
        self.status()
        sent = 0
        for x, y in points:
            self.controls.poll()
            if self.manual_wait or any(p.exists() for p in guard.owner_paths()):
                break
            verify_snapshot()
            if guard.rules()["sha256"] != self.rule_hash:
                raise guard.GuardError("RULES_CHANGED：規則已變更。")
            try:
                send_frame_input(captured_at, "input", *self.adapter.input_args(), *device_command(self.adapter,"tap",int(x),int(y)))
            except FrameChanged:
                self.frames.clear()
                if not sent:
                    raise
                return sent
            sent += 1
            self.metrics["inputs"] += 1
            self.input_serial += 1
            self.last_input_at = time.monotonic()
            self.controls.wait(0.18)
        self.frames.clear()
        return sent

    def host_wheel_zoom(self, direction=-1, notches=6, point=None):
        """v17 (2026-11-30, user rule): Ctrl + mouse wheel on the MuMu window.
        Raises sleep_hostzoom.HostZoomUnavailable when it may not be used now
        (minimised, other virtual desktop, user active, not this VM)."""
        import sleep_hostzoom
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止縮放")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：縮放時未持有手機控制權")
        verify_snapshot()
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED")
        if not self.adapter.virtual:
            raise sleep_hostzoom.HostZoomUnavailable("實體手機沒有模擬器視窗")
        if self.profile.get("host_wheel") is False:
            # v17y (2026-12-02 12:46–12:56 live, MuMu instance 0): its landscape
            # window shows the portrait game display, the wheel left the zoom
            # unchanged twice and the rescue wheel pulled the camera closer
            # (ZOOM_UNCONFIRMED). The profile turns the wheel off; pinches are used.
            raise sleep_hostzoom.HostZoomUnavailable("此裝置設定檔停用 Ctrl＋滾輪（host_wheel=false）")
        port = str(guard.SERIAL).rsplit(":", 1)[-1]
        if not port.isdigit():
            raise sleep_hostzoom.HostZoomUnavailable("無法確認 ADB 埠")
        if point is None:
            raise sleep_hostzoom.HostZoomUnavailable("沒有可放游標的空地")
        try:
            self.check_safe_zone([point])
        except FrameChanged as outside:
            raise sleep_hostzoom.HostZoomUnavailable(str(outside)) from outside
        nx, ny = self.adapter.to_native(point)
        fraction = (nx / self.adapter.native[0], ny / self.adapter.native[1])
        self.controls.poll()
        try:
            text = sleep_hostzoom.wheel_zoom(self.profile, int(port), notches=notches, direction=direction,
                                             point_fraction=fraction)
        finally:
            self.frames.clear()
        self.record(text)
        self.metrics["inputs"] += 1
        self.input_serial += 1
        self.last_input_at = time.monotonic()
        return text

    def _send_pinch_frames(self, frames, start, end, label="", *, recheck=None, require_fresh=False):
        if require_fresh and not callable(recheck):
            raise FrameChanged("STALE_FRAME：動態視角須有送出前新圖複驗")
        display = (self.adapter.android_display, self.adapter.touch_device)
        if True:
            # v13 MuMu: monkey events do not reach the game's own display;
            # root sendevent on the touchscreen bound to that display does
            # (2026-11-26 measured: zoom-in then zoom-out both took effect).
            self.status()
            self.controls.poll()
            if recheck is None and time.monotonic()-self.last_capture_at > 5:
                raise FrameChanged("STALE_FRAME：縮放送出前畫面已過期")
            import tempfile
            remote = "/data/local/tmp/pms-pinch-" + uuid.uuid4().hex + ".bin"
            scratch = guard.DATA / "cache" / "pinch"
            if scratch.resolve() != scratch.absolute():
                raise guard.GuardError("ZOOM_UNCONFIRMED：雙指暫存路徑遭重新導向")
            scratch.mkdir(parents=True, exist_ok=True)
            fd, local = tempfile.mkstemp(dir=scratch, suffix=".bin")
            try:
                with os.fdopen(fd, "wb") as fp:
                    fp.write(b"".join(frames))
                result = subprocess.run([str(guard.ADB), "-s", guard.SERIAL, "push", local, remote], capture_output=True,
                                        timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode != 0:
                    raise guard.GuardError("ZOOM_UNCONFIRMED：雙指手勢資料無法傳到模擬器")
                self.controls.poll()
                verify_snapshot()
                if recheck is not None and (require_fresh or time.monotonic() - self.last_capture_at > 5):
                    # Uploading is not actuation. A field trial or its one
                    # reversal always needs a fresh post-upload verification.
                    current = self.capture()
                    if not recheck(current):
                        raise FrameChanged("STALE_FRAME：新畫面的營地、預設鏡頭或雙指路徑已改變，未縮放")
                    self.status()
                    self.controls.poll()
                    verify_snapshot()
                if self.manual_wait or not self.owns_input or any(p.exists() for p in guard.owner_paths()):
                    raise guard.GuardError("LOCK_HELD：縮放送出前控制權或禁觸狀態已改變")
                if display != (self.adapter.android_display, self.adapter.touch_device):
                    raise FrameChanged("STALE_FRAME：縮放送出前顯示器或觸控裝置已改變")
                if time.monotonic() - self.last_capture_at > 5:
                    raise FrameChanged("STALE_FRAME：傳輸後縮放依據已過期")
                try:
                    send_frame_input(self.last_capture_at, self.adapter.pinch_command(remote, frames), timeout=15)
                except FrameChanged:
                    raise  # The command expired before dispatch; no pointer was pressed.
                except BaseException:
                    # Never leave a pointer down after a failed/aborted gesture.
                    try:
                        guard.adb("shell", self.adapter.pinch_release(), timeout=5)
                    except Exception:
                        pass
                    raise
                self.record(f"雙指傳輸{label}（觸控事件 {self.adapter.touch_device}，顯示器 {self.adapter.android_display}）"
                            f"{[tuple(map(int, p)) for p in start]}->{[tuple(map(int, p)) for p in end]}")
                self.metrics["inputs"] += 1
                self.input_serial += 1
                self.last_input_at = time.monotonic()
            finally:
                self.frames.clear()
                try:
                    os.remove(local)
                except OSError:
                    pass
                try:
                    guard.adb("shell", "rm", "-f", remote, timeout=5)
                except Exception:
                    pass

    def _monkey_pinch(self, start, end):
        # FullScreen F.6 (2026-12-03): the Android monkey tool injects a
        # MonkeyRotationEvent and resets the landscape rotation lock, so the
        # FullScreen program has no monkey code path at all.
        raise guard.GuardError("MONKEY_FORBIDDEN：FullScreen 版禁止使用 monkey")

    # v24e (2026-12-05): MuMu adbd 以 uid=0(root) 執行時，直接呼叫 cmd notification post
    # 會讓 Android 15 NotificationManagerService.fixNotification() 拋出 NameNotFoundException: root
    # 並靜默丟棄通知。此處僅對單一通知指令降權為 uid=2000(com.android.shell)，完全不動模擬器本體 Root 設定。
    NOTIFY_DROP_PRIV_CANDIDATES = (
        ("/data/adb/ksu/bin/busybox", "setuidgid", "2000"),
        ("/data/adb/ksu/bin/busybox", "setpriv", "--reuid=2000", "--regid=2000"),
        ("busybox", "setuidgid", "2000"),
        ("/system/xbin/busybox", "setuidgid", "2000"),
    )

    @staticmethod
    def _find_notification_key(listed, tag):
        """從 cmd notification list 回傳的鍵值清單中精確比對本程式的 com.android.shell 通知鍵。"""
        for raw in (listed or "").splitlines():
            line = raw.strip()
            if not line or "com.android.shell" not in line:
                continue
            if "|" in line:
                if tag in line.split("|"):
                    return line
            elif tag in line:
                return line
        return None

    @staticmethod
    def _parse_notification_stamp(detail):
        """從單一自有通知鍵的 cmd notification get 輸出擷取更新時間戳（不讀取其他 App 通知）。"""
        if not detail:
            return None
        upd = re.search(r"\bmUpdateTimeMs=(\d+)", detail)
        cre = re.search(r"\bmCreationTimeMs=(\d+)", detail)
        whn = re.search(r"\bwhen=(\d+)", detail)
        vals = tuple(int(m.group(1)) if m else None for m in (upd, cre, whn))
        return vals if any(v is not None for v in vals) else None

    def _notification_stamp(self, key):
        if not key:
            return None
        try:
            detail = guard.adb("shell", "cmd", "notification", "get", shlex.quote(key), timeout=15)
        except (OSError, subprocess.SubprocessError, guard.GuardError):
            return None
        return self._parse_notification_stamp(detail)

    def _notification_shell_prefix(self, force_probe=False):
        """偵測目前 adb shell UID；若為 uid=0(root)，僅對單一通知指令降權至 uid=2000(shell)。"""
        uid = guard.adb("shell", "id", "-u", timeout=10).strip()
        if uid != "0":
            self._notify_drop_prefix = ()
            return ()
        cached = getattr(self, "_notify_drop_prefix", None)
        if not force_probe and cached:
            return cached
        for candidate in self.NOTIFY_DROP_PRIV_CANDIDATES:
            try:
                dropped = guard.adb("shell", *candidate, "id", "-u", timeout=10).strip()
            except (OSError, subprocess.SubprocessError, guard.GuardError):
                continue
            if dropped == "2000":
                self._notify_drop_prefix = candidate
                return candidate
        self._notify_drop_prefix = None
        raise guard.GuardError("NOTIFY_ROOT_UID：adbd 以 uid=0(root) 執行且找不到可降權至 uid=2000(shell) 的工具")

    def _post_notification(self, tag, message, *, attempts=3, retry_wait=1.0):
        """送出 Android 本機通知並核對 com.android.shell 登錄與時間戳更新，防止 root 靜默丟棄與舊通知假陽性。"""
        reason = ""
        controls = getattr(self, "controls", None)
        for attempt in range(attempts):
            if attempt:
                if controls is not None:
                    controls.wait(retry_wait)
                else:
                    time.sleep(retry_wait)
            try:
                prefix = self._notification_shell_prefix(force_probe=bool(attempt))
                try:
                    before_list = guard.adb("shell", "cmd", "notification", "list", timeout=20)
                except (OSError, subprocess.SubprocessError, guard.GuardError):
                    before_list = ""
                before_key = self._find_notification_key(before_list, tag)
                before_stamp = self._notification_stamp(before_key) if before_key else None
                post_out = guard.adb(
                    "shell", *prefix, "cmd", "notification", "post",
                    "-t", shlex.quote("Pokémon Sleep"), tag, shlex.quote(message),
                    timeout=20,
                )
                if re.search(r"couldn't find notification|NameNotFoundException|Exception|Error:", post_out or "", re.I):
                    reason = f"通知送出回傳異常：{str(post_out)[:160]}"
                    self._notify_drop_prefix = None
                    continue
                # list 只回傳通知鍵值，絕不讀取其他 App 的通知內容。
                confirmed = False
                for poll_idx in range(4):
                    if poll_idx:
                        if controls is not None:
                            controls.wait(0.25)
                        else:
                            time.sleep(0.25)
                    listed = guard.adb("shell", "cmd", "notification", "list", timeout=20)
                    after_key = self._find_notification_key(listed, tag)
                    if not after_key:
                        reason = "通知清單未列出 " + tag
                        continue
                    if before_stamp is None:
                        confirmed = True
                        break
                    after_stamp = self._notification_stamp(after_key)
                    if after_stamp is not None and after_stamp != before_stamp:
                        confirmed = True
                        break
                    reason = f"通知清單僅殘留舊 {tag}（時間戳未更新，疑似遭系統靜默丟棄）"
                if confirmed:
                    return True, ""
                self._notify_drop_prefix = None
            except (OSError, subprocess.SubprocessError, guard.GuardError) as exc:
                reason = f"{type(exc).__name__}: {str(exc)[:160]}"
                self._notify_drop_prefix = None
        return False, reason

    def notify_text(self, tag, message):
        """於模擬器送出單則系統本機通知（供 FullScreen 異常與涵蓋回報共用）。"""
        ok, reason = self._post_notification(tag, message, attempts=2, retry_wait=0.5)
        if ok:
            return "submitted"
        if hasattr(self, "record"):
            self.record(f"手機通知送出失敗（{tag}）：{reason}")
        return "failed"

    def notify(self, kind):
        messages = {"A": "地面食材收取受阻。將核對庫存，符合條件時出售 11 個非美味尾巴食材後繼續巡場。",
                    "B": "食材滿包阻擋主技能。將出售持有數最多的非美味尾巴食材 11 個，回營拉遠後繼續巡場。"}
        tag = "PMSleep_" + kind
        message = messages[kind]
        if getattr(self, "controls", None) is not None:
            self.controls.poll()
        ok, reason = self._post_notification(tag, message, attempts=3, retry_wait=1.0)
        if ok:
            return "submitted"
        self.record(f"手機通知送出失敗（3 次）：{reason}")
        return "failed"


# Local or transient engine blocks that a fresh, fully re-verified start can
# clear without a person: the target or corridor kept changing, no safe drag
# corridor this moment, a load/transition stage or a screen that was not yet
# recognisable. Human activity, locks, account/sale and device blocks are
# deliberately absent and still wait for P as before. Since v11 (2026-11-25)
# an engine block may also carry its own `recovery` hint (boundary/camp-return
# stops, see sleep_loop.EngineBlocked), and a capture that stayed unreadable
# (no input was ever sent on it) is re-checked the same way.
AUTO_RESUME_CODES = ("STALE_FRAME", "PROTECTED_REGION_UNCERTAIN", "LOAD_STAGE_TIMEOUT", "UNKNOWN_SCREEN",
                     "RANK_UP_UNRESOLVED", "ZOOM_UNCONFIRMED",
                     # v17x: 120 s no-touch wait, full re-check, same cycle (9 h goal).
                     "MANUAL_RECOVERY_UNKNOWN", "MANUAL_RECOVERY_LIMIT", "HUMAN_ACTIVE", "UNSUPPORTED_CAMP_SCENE",
                     # v18: an open sale is checked on the live bag (sleep_sale_flow AUDIT),
                     # never resent; should anything still report it, re-check after 120 s.
                     "SALE_UNCERTAIN")
GUARD_AUTO_RESUME_CODES = ("CAPTURE_INVALID", "APP_RESTART_UNCONFIRMED",  # v16c: 13:22 stop
                           # v17y: display vanished/changed (2026-12-02 01:55)
                           "DISPLAY_UNAVAILABLE", "DISPLAY_AMBIGUOUS", "PHONE_STATUS_FAILED: DISPLAY_",
                           # v23 (AGENTS F.5): no input was sent on the wrong frame;
                           # wait 120 s, re-discover the display and re-initialise.
                           "LANDSCAPE_UNVERIFIED")
AUTO_RESUME_WAIT_SECONDS = 120.0   # manual or suspected-manual stops only (unchanged)
# v35e-03 (F.70, user decision 2026-12-18): every program-error recovery waits
# a fixed 30 s without touch, never escalating with the count. The counts and
# rolling windows below are unchanged. Manual-related stops keep 120 s.
PROGRAM_ERROR_WAIT_SECONDS = 30.0
MANUAL_RESUME_CODES = ("MANUAL_RECOVERY_UNKNOWN", "MANUAL_RECOVERY_LIMIT", "HUMAN_ACTIVE")
AUTO_RESUME_LIMIT = 3            # per rolling AUTO_RESUME_WINDOW_SECONDS
AUTO_RESUME_WINDOW_SECONDS = 3600.0
# Camp-geometry blocks that one more same-cycle resume cannot clear (all 24
# drags of a stage used, or the resume budget above is spent) are cleared the
# way a CMD restart clears them (user rule 2026-11-24): archive the unfinished
# cycle as ABORTED (never completed; history, sale budgets and A/B events
# kept) and start a fresh 0/4 cycle after the same fixed no-touch wait.
CYCLE_RESET_CODES = ("BOUNDARY_UNCONFIRMED", "CAMP_RETURN_UNCONFIRMED", "PROTECTED_REGION_UNCERTAIN", "STALE_FRAME")
CYCLE_RESET_LIMIT = 2            # per rolling CYCLE_RESET_WINDOW_SECONDS
CYCLE_RESET_WINDOW_SECONDS = 3 * 3600.0
# Evidence screenshots grow ~0.9 GB per hour (2026-11-25: 874 MB in 61 min);
# a 9-hour unattended run needs roughly 8 GB. Warn at launch below this.
DISK_WARN_GB = 10.0


class AutoResume:
    def __init__(self, clock=time.monotonic, limit=AUTO_RESUME_LIMIT, window=AUTO_RESUME_WINDOW_SECONDS,
                 codes=AUTO_RESUME_CODES):
        self.clock = clock
        self.limit, self.window, self.codes = limit, window, codes
        self.used = deque()

    def allow(self, reason):
        if not reason.startswith(self.codes):
            return False
        return self.spend()

    def spend(self):
        now = self.clock()
        while self.used and now - self.used[0] >= self.window:
            self.used.popleft()
        if len(self.used) >= self.limit:
            return False
        self.used.append(now)
        return True


def recovery_wait(reason):
    """v35e-03 (F.70): fixed 120 s for a manual-related stop, else 30 s."""
    return AUTO_RESUME_WAIT_SECONDS if str(reason).startswith(MANUAL_RESUME_CODES) else PROGRAM_ERROR_WAIT_SECONDS


def recovery_plan(exc, auto_resume, cycle_reset):
    """Choose the bounded no-person recovery for a stop, or None (wait for P).

    "resume": fixed 120 s without touch, full re-verification, same cycle.
    "reset_cycle": same wait, then archive the unfinished cycle and start a
    fresh one. Never used for human activity, locks, account, sale, device,
    scene or rule changes, which carry no hint and match no code."""
    from sleep_loop import EngineBlocked
    reason = str(exc)
    if isinstance(exc, EngineBlocked):
        hint = getattr(exc, "recovery", None)
        if hint is None and reason.startswith(AUTO_RESUME_CODES):
            hint = "resume"
    elif isinstance(exc, guard.GuardError) and reason.startswith(GUARD_AUTO_RESUME_CODES):
        hint = "resume"
    else:
        hint = None
    if hint == "resume" and auto_resume.spend():
        return "resume"
    if (hint in ("resume", "reset_cycle") and isinstance(exc, EngineBlocked)
            and reason.startswith(CYCLE_RESET_CODES) and cycle_reset.spend()):
        return "reset_cycle"
    return None


def full_pause_record(engine, exc, rule, auto_resume, cycle_reset, eligible=None):
    """One summary line explaining a stop that now waits for P (AGENTS 20.3)."""
    from sleep_loop import EngineBlocked
    reason = str(exc) or type(exc).__name__
    code = re.split(r"[：:]", reason, maxsplit=1)[0]
    hint = getattr(exc, "recovery", None)
    if eligible is None:
        eligible = (isinstance(exc, EngineBlocked) and (hint or reason.startswith(AUTO_RESUME_CODES))
                    or reason.startswith(GUARD_AUTO_RESUME_CODES))
    why = ("自動續作（60 分鐘 {}/{}）與循環重置（{:.0f} 小時 {}/{}）額度已用完".format(
               len(auto_resume.used), AUTO_RESUME_LIMIT, CYCLE_RESET_WINDOW_SECONDS/3600,
               len(cycle_reset.used), CYCLE_RESET_LIMIT)
           if eligible else "此類停止（人工操作、鎖、帳號、出售、裝置、場景或規則變更等）不屬自動復原範圍")
    state = "UNKNOWN"
    try:
        snapshot = engine.read()
        session = next((s for s in snapshot["sessions"].values()
                        if s.get("target_profile") == engine.profile and s.get("target_account") == engine.account), {})
        run = snapshot["runs"].get(session.get("pending_cycle_run") or "", {})
        if run:
            cp = run.get("cmd_checkpoint", {})
            stage = cp.get("last_stage") or "UNKNOWN"
            state = (f"第 {run.get('trigger_count')} 循環 {run.get('completed_laps')}/{guard.LAPS} 圈，最後階段 {stage}"
                     f"（已用 {run.get('attempts', {}).get(stage, 0)} 次拖曳），最後畫面 {cp.get('latest_evidence') or 'UNKNOWN'}"
                     f"，本循環無位移重新觀察 {cp.get('motion_recovery', {})}")
    except (guard.GuardError, OSError, KeyError, TypeError, ValueError):
        pass
    action = "監督退避後重新核對，禁止未核實操作" if supervised() else "需按 P 恢復"
    return (f"完全暫停紀錄：{action}。類型 {code}；觸發條件 {reason}；程式 {PROGRAM_VERSION}；"
            f"規則 v{rule.get('spec_version')} {str(rule.get('sha256'))[:12]}；巡場狀態 {state}；"
            f"未能自動復原：{why}")


def run(args):
    global ACTIVE_CONTROLS
    verify_snapshot()
    controls = Controls()
    ACTIVE_CONTROLS = controls
    try:
        while True:
            try:
                controls.poll()
                controls.restore_protection()
                return _run(args, controls)
            except Paused:
                # P during device discovery or an interrupted startup wait.
                controls.await_resume()
                verify_snapshot()
    finally:
        ACTIVE_CONTROLS = None
        if controls.parent is not None:
            controls.parent.close()


def _manual_recovered(engine, phone):
    """Publish a confirmed recovery without fabricating a completed step.

    Called only after ManualRecovery.run has returned. Never alter its gate,
    protection file, counters, user pause or stop. Reentry is not a ready camp.
    """
    if (HEARTBEAT.state != "manual_wait" or phone.manual_wait
            or phone.controls.wait_path.exists()):
        return
    phone.controls.poll()
    if HEARTBEAT.state != "manual_wait" or phone.manual_wait:
        return
    if engine.zoom_pending or engine.own_transition_pending:
        HEARTBEAT.set("starting", "人工等待已滿，接續重入核對")
    else:
        HEARTBEAT.set("running")


def _run(args, controls):
    from sleep_vision import Vision
    from sleep_loop import Engine, EngineBlocked, HumanIntervention
    from sleep_manual import MANUAL_WAIT_SECONDS, ManualRecovery
    from sleep_reconnect import ConnectionRecovery

    global REQUESTED_SERIAL
    # v13: --device selects the profile (default MuMu). The emulator profile is
    # bound to its configured ADB address; nothing switches devices later.
    REQUESTED_SERIAL = getattr(args, "serial", None)
    if getattr(args, "device", None):
        guard.PROFILE = device_profile(args.device)
        selected = guard.read_json(guard.DATA / "config" / "devices.json")["profiles"][guard.PROFILE]
        if selected.get("device_type") == "emulator_mumu":
            REQUESTED_SERIAL = REQUESTED_SERIAL or selected.get("adb_serial")
    awake = host_keep_awake()
    HEARTBEAT.set("starting")
    print("正在核對 ADB 裝置及遊戲前景…", flush=True)
    startup_relaunched = False

    startup_sleep = controls.wait

    try:
        profile, device_status, rule = startup_verify(sleep=startup_sleep)
        phone = Phone(controls, profile, rule)
    except guard.GuardError as exc:
        # v14: started while the emulator desktop is in front (game closed or
        # crashed before start): open the game through the same bounded
        # launcher relaunch used during a run, then verify again.
        # v17y: on a multi-display emulator the game not running now binds to
        # the launcher's display, so this path also covers MuMu instance 0
        # (it used to stop with DISPLAY_AMBIGUOUS).
        if "OTHER_APP_FOREGROUND" not in str(exc) or getattr(args, "diagnose", False):
            raise
        profile, _, rule = verify_binding(require_foreground=False)
        phone = Phone(controls, profile, rule)
        with phone.exclusive():
            starter = ConnectionRecovery(phone, verify_binding)
            relaunched = starter._relaunch_from_launcher()
            if relaunched is None and "(focus=none)" in str(exc):
                # v17y: the game was opened earlier (e.g. by a run that just ended)
                # but has no window focus yet: wait, then the bounded relaunch.
                relaunched = starter._await_unresponsive_game()
        if relaunched is None:
            raise
        startup_relaunched = relaunched == "GAME_RESTARTED"
        note = ("啟動時遊戲不在前景，已自動開啟 Pokémon Sleep" if startup_relaunched
                else "啟動時遊戲尚未取得視窗焦點，等待後已取得")
        print(note, flush=True)
        phone.record(note)
        profile, device_status, rule = startup_verify(sleep=startup_sleep)
    HEARTBEAT.segment = str(phone.directory)
    HEARTBEAT.manual = lambda: phone.manual_wait
    if not awake:
        phone.record("注意：無法要求 Windows 在巡場期間不進入閒置睡眠（SetThreadExecutionState 失敗）")
    if supervised():
        phone.record(f"由 Reset 監督程序啟動：工作 {os.environ.get(SUPERVISOR_ENV)}，"
                     f"本次為第 {os.environ.get('PMS_SUPERVISOR_LAUNCH', '1')} 次啟動，"
                     f"前一執行段 {os.environ.get('PMS_PREVIOUS_SEGMENT') or '無'}；程式版本 {PROGRAM_VERSION}，"
                     f"程式碼指紋 {CODE_FINGERPRINT}（{Path(__file__).resolve().parent}）")
    vision = Vision(guard.ROOT)
    if hasattr(vision, "bind_scene_profile"):
        vision.bind_scene_profile(profile)
    adapter = getattr(phone, "adapter", None)
    shown = (f"{guard.SERIAL}（{profile.get('marketing_name', guard.PROFILE)}，顯示器 {adapter.android_display}，"
             f"原生 {adapter.actual[0]}×{adapter.actual[1]} 橫向 → 辨識畫面 {geo.VIRTUAL[0]}×{geo.VIRTUAL[1]}）"
             if isinstance(adapter, DisplayAdapter) and adapter.virtual else guard.SERIAL)
    print(f"裝置 {shown}，遊戲 {profile['game_version']['name']}，"
          f"前景 {device_status['foreground']}。規則 v{rule['spec_version']}。程式版本 {PROGRAM_VERSION}"
          f"（程式碼指紋 {CODE_FINGERPRINT}）。", flush=True)
    if args.diagnose:
        frame = phone.capture()
        view = vision.inspect(frame)
        scene_key = getattr(view, "scene_key", None) or "UNKNOWN"
        scene_status = getattr(view, "scene_status", "UNKNOWN")
        illum = bool(getattr(view, "illumination", ()))
        print(f"螢幕 {frame.shape[1]}×{frame.shape[0]}，營地 {view.camp}，場景 {scene_key}（{scene_status}，光照校正 {illum}），"
              f"可安全操作的目標 {len(view.targets)} 個。診斷完成。", flush=True)
        if scene_status == "UNSUPPORTED_CAMP_SCENE":
            from sleep_vision import WORK, TOP, BOTTOM
            small = cv2.resize(frame, WORK, interpolation=cv2.INTER_AREA)
            hsv_roi = cv2.cvtColor(small[TOP:BOTTOM], cv2.COLOR_BGR2HSV)
            stats = [f"{ch}={int(np.median(hsv_roi[:,:,i]))}({int(np.percentile(hsv_roi[:,:,i],5))}-{int(np.percentile(hsv_roi[:,:,i],95))})"
                     for i, ch in enumerate(("H", "S", "V"))]
            print("UNSUPPORTED_CAMP_SCENE：已辨識營地介面，但目前地形及禁區尚未校準；不送出觸控。中央 HSV：" + " ".join(stats), flush=True)
        HEARTBEAT.set("finite_end", "DIAGNOSE_COMPLETED" if view.camp else "DIAGNOSE_UNCONFIRMED")
        return 0 if view.camp else 2

    phone.pokemon_reload_enabled = bool(getattr(args, "pokemon_reload_auto", False))
    if isinstance(profile, dict) and profile.get("device_type") == "emulator_mumu":
        with guard.state_edit() as state:
            # A new device profile needs its own runtime entry (zoom evidence, recovery).
            state["devices"].setdefault(guard.PROFILE, {"created_at": guard.now(), "device_type": profile.get("device_type")})
    # MuMu: always verify the farthest view at start (pinch via sendevent);
    # the phone keeps the user's manual farthest view unless --auto-zoom.
    # Only at start (and after a camp reload, via zoom_required); helper skills
    # return the camera to the same zoom, so no re-zoom after every skill.
    initial_zoom = isinstance(profile, dict) and profile.get("device_type") == "emulator_mumu"
    engine = Engine(vision, phone, profile=guard.PROFILE, auto_zoom=getattr(args, "auto_zoom", False))
    if startup_relaunched:
        # v17y: same re-entry handling as an in-run relaunch (title -> camp ->
        # farthest zoom -> bottom-left start point).
        engine.game_restarted("啟動時從模擬器桌面自動開啟遊戲")
    if getattr(args, "social_now", False):
        phone.record("--social-now 已併入固定排程，僅補執行最近到期且尚未完成的臺灣時段")
    try:
        free_gb = shutil.disk_usage(guard.DATA).free / 2**30
    except OSError:
        free_gb = None
    if free_gb is not None and free_gb < DISK_WARN_GB:
        print(f"注意：patrol_data 所在磁碟只剩 {free_gb:.1f} GiB。請依當前磁碟實測證據及日誌增長，"
              f"空間不足時會以 STATE_WRITE_FAILED 停止（不會自動刪除舊紀錄）。", flush=True)
    connection = ConnectionRecovery(phone, verify_binding)
    auto_resume = AutoResume()
    cycle_reset = AutoResume(limit=CYCLE_RESET_LIMIT, window=CYCLE_RESET_WINDOW_SECONDS, codes=CYCLE_RESET_CODES)
    auto_wait = False
    auto_wait_seconds = PROGRAM_ERROR_WAIT_SECONDS
    abnormal_reason = ""
    completed = 0
    reset_done = bool(getattr(args, "resume", False))
    reset_reason = "CMD_RESTART_RESET"
    renew_stage = None
    print(("核實畫面後接續未完成循環。" if reset_done else "從新循環開始，保留歷史紀錄與交易帳本。")
          + "P 暫停／繼續，Q 或 Ctrl+C 停止。", flush=True)
    while True:
        active = False
        blocked_cycle = None
        try:
            controls.restore_protection()
            if controls.dialog_001100 is True:
                engine._reset_001100_round(keep_existing_dialog=True)
                controls.dialog_001100 = False
            with phone.exclusive():
                # Recheck binding/foreground after releasing ownership for a pause.
                try:
                    verify_binding()
                except (guard.GuardError, subprocess.SubprocessError) as exc:
                    # v17y: the game closed / its display changed while waiting
                    # (auto-resume, Reset hand-over): re-discover and relaunch from
                    # the desktop instead of a stop, then verify once more.
                    HEARTBEAT.set("external_wait", str(exc)[:200])
                    restored = connection.recover(exc)
                    if restored is None:
                        raise
                    if restored == "GAME_RESTARTED":
                        engine.game_restarted()
                    elif restored in ("SYSTEM_OVERLAY_CLOSED", "OTHER_APP_CLOSED"):
                        phone.wait(MANUAL_WAIT_SECONDS)   # unchanged fixed manual wait
                    verify_binding()
                phone.status(require_hold=False)
                controls.poll()
                phone.manual_wait = False
                connection.arm()
                try:
                    while True:
                        controls.poll()
                        try:
                            if not active:
                                if not reset_done:
                                    cleared = engine.reset_pending_cycle(reset_reason)
                                    reset_done = True
                                    if cleared and reset_reason != "CMD_RESTART_RESET":
                                        msg = (f"已自動封存未完成循環（{cleared}，不計為完成），從全新循環開始"
                                               f"（保留歷史紀錄、帳號出售額度與 A／B 事件）。")
                                        phone.record(msg)
                                        print(msg, flush=True)
                                    elif cleared:
                                        msg = f"已重置前次未完成循環（{cleared}），從全新循環開始（保留歷史紀錄與帳號出售額度）。"
                                        phone.record(msg)
                                        print(msg, flush=True)
                                    reset_reason = "CMD_RESTART_RESET"
                                if initial_zoom:
                                    engine.zoom_pending = True   # v16b: scene is checked after the far zoom
                                started = engine.start()
                                active = True
                                if renew_stage:
                                    previous, why = renew_stage
                                    renew_stage = None
                                    if previous and previous == engine.cycle_id:
                                        engine.renew_blocked_stage(why)
                                if initial_zoom:
                                    initial_zoom = False
                                    engine.zoom_pending = True
                                    # Engine.start discards stale coordinates. Retain the
                                    # v26b/c calibrated origin, legal stages and retry counters.
                                    # A missing origin still takes the normal guarded re-seek.
                                if getattr(args, "pokemon_reload_now", False):
                                    args.pokemon_reload_now = False
                                    with engine._update() as (_, cp, __, ___):
                                        cp["pokemon_reload"] = {"phase": "OPEN", "at": guard.now(),
                                                                "reason": "使用者以 --pokemon-reload-now 指定"}
                                phone.record(f"{started}，規則 {rule['spec_version']} / {rule['sha256']}，程式版本 {PROGRAM_VERSION}，"
                                             f"程式碼指紋 {CODE_FINGERPRINT}")
                                print(started, flush=True)
                            step_started = time.monotonic()
                            timing_base = step_timing(phone, engine)
                            message = engine.step()
                            phone.metrics["steps"] += 1
                            phone.metrics["step_seconds"] += time.monotonic() - step_started
                            marker = getattr(engine, "patrol_progress", None)
                            if marker is not None:
                                HEARTBEAT.patrol_progress = marker
                            blocked = getattr(engine, "path_blocked", False)
                            if blocked and not HEARTBEAT.path_blocked:
                                HEARTBEAT.health_epoch += 1
                            HEARTBEAT.path_blocked = blocked
                            HEARTBEAT.step(phone.metrics["inputs"])
                        except HumanIntervention as exc:
                            ManualRecovery(engine).run(exc)
                            _manual_recovered(engine, phone)
                            continue
                        except (guard.GuardError, subprocess.SubprocessError) as exc:
                            HEARTBEAT.set("external_wait", str(exc)[:200])
                            restored = connection.recover(exc)
                            if restored is None:
                                raise
                            if restored in ("GAME_FOCUS_RESTORED", "DISPLAY_REMATCHED"):
                                continue
                            if restored in ("SYSTEM_OVERLAY_CLOSED", "OTHER_APP_CLOSED"):
                                # Only a status-bar touch opens the shade, and an alarm
                                # or other app was dismissed by someone: treat it as
                                # possible manual use and apply the unchanged fixed
                                # 120-second manual wait and camp re-verification.
                                why = ("Android 通知面板曾覆蓋遊戲（狀態列被觸碰，疑似人工操作）"
                                       if restored == "SYSTEM_OVERLAY_CLOSED" else
                                       "其他 App／系統提醒曾佔據前景，已被關閉（疑似人工操作）")
                                if active:
                                    ManualRecovery(engine).run(HumanIntervention(why))
                                    _manual_recovered(engine, phone)
                                else:
                                    phone.wait(MANUAL_WAIT_SECONDS)
                                continue
                            if restored == "GAME_RESTARTED":
                                engine.game_restarted()
                            if active:
                                engine.suspend(restored)
                            active = False
                            break
                        line = display_step(message)
                        print(f"[{datetime.now(guard.TZ):%H:%M:%S}] {line}", flush=True)
                        spent = tuple(now - before for now, before in zip(step_timing(phone, engine), timing_base))
                        phone.record(f"{line}；本步 {time.monotonic()-step_started:.2f} 秒"
                                     f"（截圖 {spent[0]:.2f}／辨識 {spent[1]:.2f}／狀態檔 {spent[2]:.2f}）；"
                                     f"累計截圖 {phone.metrics['captures']}／輸入 {phone.metrics['inputs']}；"
                                     f"歷史圖 {spent[3]:.2f} 秒（讀圖與配準）")
                        if (getattr(args, "verify_menu_return", False) or getattr(args, "verify_pokemon_return", False)) and not engine.zoom_pending and "預設鏡頭已核對" in message:
                            args.verify_menu_return = False
                            from sleep_return_probe import exercise
                            try:
                                passed = exercise(engine, pokemon=getattr(args, "verify_pokemon_return", False))
                            except (FrameChanged, EngineBlocked) as exc:
                                phone.record(f"回營專測未通過 {exc}")
                                passed = False
                            if not passed:
                                print("回營專測未通過，停止測試", flush=True)
                                raise RequestedRunFinished("VERIFY_FAILED")
                            phone.record("回營專測通過，結束獨立測試")
                            print("回營專測通過，結束獨立測試", flush=True)
                            raise RequestedRunFinished("VERIFY_COMPLETED")
                        if message.startswith("COMPLETED"):
                            phone.record(message)
                            completed += 1
                            if args.cycles and completed >= args.cycles:
                                raise RequestedRunFinished("CYCLES_COMPLETED")
                    continue
                except BaseException as exc:
                    if active or isinstance(exc, SkillCapReached):
                        reason = (str(exc) if isinstance(exc, SkillCapReached) else
                                  "SKILL_RECOVERED_STOP" if isinstance(exc, SkillFinished) else
                                  str(exc) if isinstance(exc, RequestedRunFinished) else
                                  "USER_STOP" if isinstance(exc, (Stopped, KeyboardInterrupt)) else
                                  "PAUSED" if isinstance(exc, Paused) else str(exc) or type(exc).__name__)
                        blocked_cycle = engine.cycle_id
                        engine.suspend(reason)
                        phone.record(reason)
                        phone.record(f"本執行段量測 {phone.metrics}")
                    raise
        except SkillCapReached as exc:
            HEARTBEAT.set("rule_stop", "SKILL_CAP_70")
            print(str(exc), flush=True)
            return 0
        except SkillFinished as exc:
            HEARTBEAT.set("rule_stop", "SKILL_RECOVERED_STOP")
            print(str(exc), flush=True)
            return 0
        except Paused:
            pass
        except (guard.GuardError, EngineBlocked, OSError, subprocess.SubprocessError) as exc:
            print(f"巡場已停在目前進度。{exc}", flush=True)
            phone.record(f"停止原因：{exc}；本執行段量測 {phone.metrics}")
            plan = recovery_plan(exc, auto_resume, cycle_reset)
            if plan in ("resume", "reset_cycle"):
                HEARTBEAT.set("auto_wait", str(exc)[:200])
                auto_wait_seconds = recovery_wait(exc)
            if plan == "resume":
                auto_wait = True
                message = (f"此為局部／暫時性阻礙，停止觸控 {auto_wait_seconds:.0f} 秒後重新核對手機並接續原進度"
                           f"（60 分鐘內第 {len(auto_resume.used)}/{AUTO_RESUME_LIMIT} 次；P 暫停、Q 結束）")
                print(message, flush=True)
                phone.record(message)
            elif plan == "reset_cycle" and supervised():
                # Never archive legal laps to clear a blocked stage. Reopen the
                # bounded stage only after the wait, rebind, lock and fresh start.
                auto_wait = True
                renew_stage = (blocked_cycle, str(exc))
                message = (f"巡場定位受阻；禁觸 {auto_wait_seconds:.0f} 秒後重新核實並續作原循環，"
                           f"僅重整受阻階段的有界嘗試（第 {len(cycle_reset.used)}/{CYCLE_RESET_LIMIT} 次）")
                print(message, flush=True)
                phone.record(message)
            elif plan == "reset_cycle":
                auto_wait = True
                reset_done = False
                reset_reason = "AUTO_RESET_AFTER_BLOCK：" + str(exc)[:120]
                message = (f"同一循環續作無法解除此巡場定位阻礙；停止觸控 {auto_wait_seconds:.0f} 秒後重新核對手機，"
                           f"封存未完成循環（不計完成）並從全新循環開始"
                           f"（{CYCLE_RESET_WINDOW_SECONDS/3600:.0f} 小時內第 {len(cycle_reset.used)}/{CYCLE_RESET_LIMIT} 次；P 暫停、Q 結束）")
                print(message, flush=True)
                phone.record(message)
            else:
                phone.record(full_pause_record(engine, exc, rule, auto_resume, cycle_reset))
                if supervised() and reset_eligible(exc):
                    phone.record("此完全暫停屬異常（非使用者暫停、非人工操作等待），交由 Reset 監督程序重新啟動自動化程式")
                    HEARTBEAT.set("reset_requested", str(exc)[:300])
                    return EXIT_RESET_REQUESTED
                if supervised() or args.cycles or not interactive():
                    HEARTBEAT.set("safety_stop", str(exc)[:300])
                    return 2
                controls.paused = True
                abnormal_reason = str(exc)[:300]
        except Exception as exc:
            if isinstance(exc, Stopped):
                raise
            # An unforeseen program fault (e.g. an OpenCV error on one odd
            # frame) must not close an unattended CMD. The engine has already
            # suspended (no further input, checkpoint kept); apply the same
            # fixed no-touch wait and full re-verification, bounded.
            import traceback
            detail = f"UNEXPECTED_ERROR：{type(exc).__name__}: {exc}"
            print(f"巡場已停在目前進度。{detail}", flush=True)
            trace = traceback.format_exc(limit=8).strip().replace("\n", " | ")[-2000:]
            phone.record(f"停止原因：{detail}；本執行段量測 {phone.metrics}；{trace}")
            if auto_resume.spend():
                auto_wait = True
                auto_wait_seconds = PROGRAM_ERROR_WAIT_SECONDS
                HEARTBEAT.set("auto_wait", detail[:200])
                message = (f"程式發生未預期錯誤，已停止觸控；{auto_wait_seconds:.0f} 秒後重新核對手機並接續原進度"
                           f"（60 分鐘內第 {len(auto_resume.used)}/{AUTO_RESUME_LIMIT} 次；P 暫停、Q 結束）")
                print(message, flush=True)
                phone.record(message)
            else:
                phone.record(full_pause_record(engine, RuntimeError(detail), rule, auto_resume, cycle_reset,
                                               eligible=True))
                if supervised():
                    phone.record("未預期錯誤的自動續作額度已用完，交由 Reset 監督程序重新啟動自動化程式")
                    HEARTBEAT.set("reset_requested", detail[:300])
                    return EXIT_RESET_REQUESTED
                if args.cycles or not interactive():
                    return 2
                controls.paused = True
                abnormal_reason = detail[:300]
        try:
            if auto_wait:
                auto_wait = False
                try:
                    controls.wait(auto_wait_seconds)
                    if vars(engine).get("_skill_zoom_waiting") is not None:
                        from sleep_skill_zoom import protection_finished
                        protection_finished(engine)
                except Paused:
                    if vars(engine).get("_skill_zoom_waiting") is not None:
                        engine._skill_zoom_waiting=None
                    renew_stage = None
                    if not reset_done:
                        # The user took over with P: P/resume keeps the same
                        # cycle as it always has; the automatic reset is dropped.
                        reset_done, reset_reason = True, "CMD_RESTART_RESET"
                        print("已按 P：取消自動封存，恢復後接續原循環。", flush=True)
                    controls.await_resume()
            else:
                if abnormal_reason:
                    controls.await_resume("abnormal_paused", abnormal_reason)
                else:
                    controls.await_resume()
            abnormal_reason = ""
        except (Stopped, KeyboardInterrupt):
            # A paused console no longer owns the input locks. Another session
            # may already have taken over, in which case leave its state alone.
            try:
                with guard.input_locks():
                    engine.stop_session()
            except guard.GuardError as exc:
                if "LOCK_HELD" not in str(exc):
                    raise
            raise
        print("正在核對手機並接續原進度…", flush=True)


def main():
    p = argparse.ArgumentParser(description="Pokémon Sleep 本機 USB 連續收穫")
    p.add_argument("--diagnose", action="store_true", help="唯讀檢查已開啟的營地")
    p.add_argument("--device", choices=sorted(DEVICE_PROFILES), default="mumu",
                   help="操作目標：mumu＝MuMu 模擬器（預設；設定檔由 devices.json 的 device_aliases.mumu 指定，"
                        "未指定時為 mumu-4）；phone＝USB 實體手機（POCO F6）")
    p.add_argument("--serial", metavar="SERIAL", help="連接多台裝置時指定 ADB 序號（預設使用唯一連線的裝置）")
    p.add_argument("--cycles", type=int, metavar="N", help="完成指定數量的循環即停止")
    p.add_argument("--resume", action="store_true", help="沿用上次未完成循環（預設每次重啟 CMD 會重置未完成循環）")
    p.add_argument("--auto-zoom", action="store_true", help="相容參數，僅核對預設鏡頭")
    p.add_argument("--pokemon-reload-now", action="store_true",
                   help="啟動後先經左下角「寶可夢」頁面重新載入營地一次（回營後先核對預設鏡頭）")
    p.add_argument("--social-now", action="store_true",
                   help="相容舊參數，僅依臺灣固定時段補執行，不提前或重複領取")
    p.add_argument("--pokemon-reload-auto", action="store_true",
                   help="新循環開始且上一循環留有未確認掉落物時，自動經「寶可夢」頁面重新載入營地（每 30 分鐘最多一次；實機驗證前預設關閉）")
    p.add_argument("--verify-pokemon-return", action="store_true", help="核對寶可夢頁面返回後的預設鏡頭")
    p.add_argument("--verify-menu-return", action="store_true", help="核對選單返回後的預設鏡頭")
    args = p.parse_args()
    if args.cycles is not None and args.cycles < 1:
        p.error("--cycles 必須是正整數")
    if not supervised() and not (args.diagnose or args.cycles or args.verify_menu_return or args.verify_pokemon_return):
        # Continuous direct launches share exactly the same service and mutex.
        # The child receives PMS_SUPERVISOR_JOB and cannot recurse.
        from sleep_supervisor import main as supervise
        return supervise()
    try:
        with console_hotkeys():
            return run(args)
    except RequestedRunFinished as exc:
        HEARTBEAT.set("finite_end", str(exc))
        return 2 if str(exc) == "VERIFY_FAILED" else 0
    except (Stopped, KeyboardInterrupt) as exc:
        source = "CTRL_C" if isinstance(exc, KeyboardInterrupt) and interactive() else str(exc)
        if source not in {"CTRL_C", "USER_Q", "STOP_FILE"}:
            HEARTBEAT.set("reset_requested", "UNEXPECTED_STOP：未收到可核實的停止命令")
            return EXIT_RESET_REQUESTED
        HEARTBEAT.set("stopped", source)
        print(f"已停止（{source}）。", flush=True)
        return 0
    except (guard.GuardError, OSError, subprocess.SubprocessError, ImportError, ValueError, KeyError) as exc:
        print(f"無法啟動或繼續：{exc}", file=sys.stderr, flush=True)
        if supervised() and isinstance(exc, (guard.GuardError, subprocess.SubprocessError)) and (
                reset_eligible(exc) or isinstance(exc, subprocess.TimeoutExpired)):
            HEARTBEAT.set("reset_requested", "STARTUP：" + str(exc)[:280])
            return EXIT_RESET_REQUESTED
        HEARTBEAT.set("safety_stop", "STARTUP：" + str(exc)[:280])
        return 2


if __name__ == "__main__":
    sys.exit(main())
