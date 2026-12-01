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
from sleep_display import DisplayAdapter
import sleep_adb_init
from sleep_loop import FrameChanged, HumanIntervention, SkillCapReached, SkillFinished

# v13: device profiles selectable with --device (default: the MuMu emulator).
DEVICE_PROFILES = {"mumu": "mumu-4", "phone": "poco-f6-usb"}  # v14 (2026-11-28): MuMu 實例 4
ADAPTER = None  # set by verify_binding(); identity mapping for the phone


class Paused(Exception):
    input_not_sent = True


class Stopped(Exception):
    input_not_sent = True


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
                        "UNSUPPORTED_CAMP_SCENE")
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
        data = {"pid": os.getpid(), "job": os.environ.get(SUPERVISOR_ENV), "state": state, "reason": self.reason[:400],
                "updated": now, "updated_at": guard.now(), "started": self.started, "steps": self.steps,
                "inputs": self.inputs, "last_step_at": self.last_step_at, "segment": self.segment,
                "serial": SELECTED_SERIAL,
                "program": PROGRAM_VERSION, "code": CODE_FINGERPRINT}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, self.path)
            self.written = now
        except OSError:
            pass


HEARTBEAT = Heartbeat()


class Controls:
    def __init__(self):
        self.paused = False
        self.stopped = False
        self.control_dir = guard.DATA / "control"

    def poll(self):
        if interactive():
            while msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ("\x00", "\xe0"):
                    msvcrt.getwch()
                elif key.lower() == "p":
                    self.paused = not self.paused
                elif key.lower() in ("q", "\x03"):
                    self.stopped = True
        if self.stopped or (self.control_dir / "STOP").exists():
            raise Stopped
        if self.paused or (self.control_dir / "PAUSE").exists():
            raise Paused

    def wait(self, seconds):
        until = time.monotonic() + seconds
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
PROGRAM_VERSION = "2026-12-01-claude-v17x"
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
                               + "），請以 start.cmd --serial 序號 指定其中一台。")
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
            print(sleep_adb_init.ensure(guard.ADB, profile, wait=wait, log=lambda m: print(m, flush=True),
                                        owner=sleep_adb_init.listening_owner), flush=True)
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
    adapter = DisplayAdapter(profile)
    adapter.discover()
    ADAPTER = adapter
    status = guard.phone_status(require_hold=False) if require_foreground else None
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


def validate_fresh(before, after, points):
    if before.shape != after.shape:
        raise guard.GuardError("COORDINATE_INVALID：畫面尺寸已改變。")
    # Fixed game HUD plus the actual target or entire planned gesture corridor.
    h, w = before.shape[:2]
    a = cv2.resize(before, (96, 176), interpolation=cv2.INTER_AREA)
    b = cv2.resize(after, (96, 176), interpolation=cv2.INTER_AREA)
    # Rows 0-21 (native y < ~340) are where Android heads-up notifications
    # slide in over the game HUD. They are not game-coordinate changes; the
    # target/corridor itself is still sampled below at full resolution.
    if np.mean(np.max(cv2.absdiff(a, b), axis=2)[22:] > 32) > 0.09:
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


def step_timing(phone, engine):
    """v17q: cumulative (capture, recognition, state-file) seconds for the
    per-step breakdown in summary.txt; 0.0 for anything unavailable."""
    values = []
    for read in (lambda: phone.metrics["capture_seconds"], lambda: engine.vision_seconds,
                 lambda: engine.state_seconds):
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
    target = re.match(r"^(berry|ingredient|help|candy) (\w+) 已送出單次點擊；結果 (\w+)(.*)$", message)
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
NATIVE_DROP_ROWS = (600, 2850)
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
        self.adapter = ADAPTER if ADAPTER is not None and ADAPTER.profile is profile else DisplayAdapter(profile)
        self.frames = deque(maxlen=5)
        self.raw_capture = True
        self.last_capture_at = 0.0
        self.owns_input = False
        self.manual_wait = False
        # v12g: automatic camp reload via the 寶可夢 page (sleep_loop._pokemon_reload).
        # Off by default until its return path is verified on the phone; see --pokemon-reload-auto.
        self.pokemon_reload_enabled = False
        self.input_serial = 0
        self.last_input_at = None
        self.metrics = {"captures": 0, "capture_seconds": 0.0, "inputs": 0,
                        "steps": 0, "step_seconds": 0.0}
        self.battery_at = 0.0
        self.last_native = None
        self.natives = deque(maxlen=5)
        if self.adapter.virtual:
            import sleep_events
            sleep_events.NATIVE_LOOKUP = self.native_for   # v14: title prompt outside the virtual screen
        self.segment = "cmd-"+ datetime.now(guard.TZ).strftime("%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self.directory = guard.DATA / "runs" / datetime.now(guard.TZ).date().isoformat() / self.segment

    @contextmanager
    def exclusive(self):
        with guard.input_locks():
            if any(path.exists() for path in guard.owner_paths()):
                raise guard.GuardError("LOCK_HELD：另一個工作階段持有手機或帳號。")
            self.controls.poll()
            self.owns_input = True
            try:
                yield
            finally:
                self.owns_input = False
                self.frames.clear()

    def status(self, *, require_hold=True):
        self.controls.poll()
        result = guard.phone_status(require_hold=require_hold)
        if self.profile["android_user_or_profile"] + " " not in result["focus_line"]:
            raise guard.GuardError("ACCOUNT_MISMATCH：前景使用者已變更。")
        if time.monotonic() >= self.battery_at:
            data = guard.adb("shell", "dumpsys", "battery")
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
        geo = self.profile["screen_geometry"]
        corrupt = 0
        blank = 0
        # Unity can show valid all-black frames for several seconds between
        # the notice, title, and camp. Never return such a frame to a caller.
        loading_waits = (0.3, 0.6, 1.2, 2, 3, 5, 8, 8)
        while True:
            self.status(require_hold=False)
            try:
                raw = None
                display = " ".join(self.adapter.screencap_args())
                if self.raw_capture:
                    packet = guard.adb("exec-out", f"screencap {display} | gzip -1".replace("  ", " "),
                                       binary=True, timeout=8)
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
                    native = frame
                    frame, raw = self.adapter.to_virtual(frame), None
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
        self.metrics["captures"] += 1
        self.metrics["capture_seconds"] += self.last_capture_at - started
        self.controls.poll()
        return frame

    def freeze_check(self, frame, now=None):
        """v14: identical game frames for FREEZE_SECONDS (>= FREEZE_MIN_CAPTURES
        captures, none further apart than FREEZE_MAX_GAP) mean the game hung.
        The camp, title and loading pages always animate. Raises GAME_FROZEN,
        which ConnectionRecovery turns into a bounded force-stop + relaunch."""
        now = time.monotonic() if now is None else now
        small = cv2.cvtColor(cv2.resize(frame, (122, 271), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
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
        sig = cv2.resize(image_for_sig if image_for_sig is not None else frame, (60, 143),
                         interpolation=cv2.INTER_AREA)
        recent = [(t0, s) for t0, s in getattr(self, "_popup_saved", []) if now - t0 < POPUP_DEDUP_SECONDS]
        self._popup_saved = recent
        if kind != "camp_after_notice" and any(int(cv2.absdiff(sig, s).max()) <= 10 for _, s in recent):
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
        if raw is None:
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise guard.GuardError("CAPTURE_INVALID：無法保存原生影像。")
            raw = encoded.tobytes()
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
        age = time.monotonic()-self.last_capture_at
        if not self.frames or self.frames[-1][0] is not frame:
            raise FrameChanged("STALE_FRAME：輸入依據已過期。")
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED：規則已變更。")
        h, w = frame.shape[:2]
        if any(not (0 <= x < w and 0 <= y < h) for x,y in points):
            raise guard.GuardError("COORDINATE_INVALID")
        if getattr(self,"camp_harvest",False) and any(not tappable(p,8) for p in points):
            raise FrameChanged("採集點超出紅框，重新取景")
        if duration is not None:
            if not 100 <= duration <= 1500 or (not inventory and any(not in_action(p) for p in points)):
                raise guard.GuardError("COORDINATE_INVALID：拖曳路徑超出營地。")
            if inventory and (points[0][0] != points[1][0] or
                              any(not (8 <= x < w//3 and h*.15 < y < h*.90) for x,y in points)):
                raise guard.GuardError("COORDINATE_INVALID：食材清單捲動範圍不符。")
        # Engine has just scanned two native frames and planned this exact
        # target/corridor on both. Re-sample again if OCR or evidence I/O
        # has aged that last observation.
        native_tap = None
        if recovery:
            verify, android_back = recovery
            current = self.capture()
            confirmed = verify(current)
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
            if time.monotonic()-self.last_capture_at > 5:
                raise FrameChanged("退出按鈕核對逾時，重新辨識")
            self.status(require_hold=False)
        elif transaction or age > 0.80:
            current = self.capture()
            fresh_point = None
            checked_path = False
            if duration is None and not transaction and getattr(self,"before_harvest",None):
                fresh_point = self.before_harvest(frame,current)
            if duration is not None and not inventory and getattr(self,"before_swipe",None):
                checked_path = self.before_swipe(frame,current,points)
                if isinstance(checked_path, tuple):
                    # A same-direction corridor variant, already proven clear
                    # on both the planned and this fresh frame by the engine.
                    if any(not in_action(p) for p in checked_path):
                        raise guard.GuardError("COORDINATE_INVALID：替代拖曳路徑超出營地。")
                    points = [tuple(p) for p in checked_path]
                    checked_path = True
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
        else:
            self.status()
        self.controls.poll()
        if not recovery and not inventory and not transaction and duration is not None:
            # v14: patrol drags stay inside the native red-line zone. v17i (user
            # rule 2026-11-30 15:19): balloon, helper-body and drop taps are
            # exempt; vision already excludes facilities, Snorlax and the HUD.
            self.check_safe_zone(points[:2])
        # v13: virtual (calibrated) coordinates -> this device's native screen
        # and its game display. Identity for the phone.
        display = self.adapter.input_args()
        if recovery and recovery[1]:
            guard.adb("shell", "input", *display, "keyevent", "4", timeout=5)
        elif duration is None and native_tap is not None:
            guard.adb("shell", "input", *display, "tap", *native_tap, timeout=5)
        elif duration is None:
            guard.adb("shell", "input", *display, "tap", *self.adapter.to_native(points[0]), timeout=5)
        else:
            start, end = self.adapter.to_native_path(points[:2])
            guard.adb("shell", "input", *display, "swipe", *start, *end, duration, timeout=5)
        self.metrics["inputs"] += 1
        self.input_serial += 1
        self.last_input_at = time.monotonic()
        self.frames.clear()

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
        """Post-help horizontal sweep (v12f): one fresh-frame check for the
        whole row, then one separate `input tap` per point (never a batched
        shell script), re-checking P/Q/STOP, manual wait, locks and rules
        before every tap. Returns the number of taps actually sent."""
        from sleep_vision import in_action
        if not points:
            return 0
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止觸控")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：沒有排他的手機控制權。")
        if not self.frames or self.frames[-1][0] is not frame:
            raise FrameChanged("STALE_FRAME：水平連點依據已過期。")
        if any(not in_action(p, 8) for p in points):
            raise guard.GuardError("COORDINATE_INVALID：水平連點超出紅框。")
        self.check_safe_zone(points)
        current = self.capture()
        # The camera and the protected scene must still be where the row was
        # planned; a moving helper or falling fruit inside the row is expected.
        validate_fresh(frame, current, [])
        self.status()
        sent = 0
        for x, y in points:
            self.controls.poll()
            if self.manual_wait or any(p.exists() for p in guard.owner_paths()):
                break
            if guard.rules()["sha256"] != self.rule_hash:
                raise guard.GuardError("RULES_CHANGED：規則已變更。")
            guard.adb("shell", "input", *self.adapter.input_args(), "tap", *self.adapter.to_native((x, y)), timeout=5)
            sent += 1
            self.metrics["inputs"] += 1
            self.input_serial += 1
            self.last_input_at = time.monotonic()
            self.controls.wait(interval)
        self.frames.clear()
        return sent

    def exit_page(self, frame, verify, *, android_back=False):
        self._input(frame, [], recovery=(verify,android_back))

    def confirm_sale(self, frame, x, y):
        self._input(frame, [(x, y)], transaction=True)

    def swipe(self, frame, x1, y1, x2, y2, duration_ms):
        self._input(frame, [(x1,y1), (x2,y2)], duration_ms)

    def scroll_ingredients(self, frame, start, end):
        self._input(frame, [start, end], 480, inventory=True)

    def pinch(self, frame, start, end, vision):
        from dataclasses import replace
        from sleep_loop import clear_path
        from sleep_vision import VECTORS, in_action
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止縮放")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：縮放時未持有手機控制權")
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED")
        if len(start)!=2 or len(end)!=2 or not all(in_action(p) for p in (*start,*end)):
            raise FrameChanged("雙指縮放範圍超出紅框")
        current = self.capture()
        corridor = sorted((*start,*end), key=lambda p: (p[0],p[1]))
        endpoints = (corridor[0],corridor[-1])
        before, view = vision.inspect(frame), vision.inspect(current)
        if not before.camp or not view.camp:
            raise FrameChanged("縮放前尚未確認營地及動態禁區")
        change = vision.background_change(before, view)
        if change["kind"] in ("TRANSLATED", "SCALE_CHANGED"):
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
        self._monkey_pinch(start, end)

    def native_pinch(self, frame, start, end):
        """v17 (2026-11-30, user rule): two-finger zoom at native emulator
        pixels on the strip above Snorlax (hidden from the virtual screen; the
        user allows this zoom outside the red line). Only for zooming: the
        caller verified the camp HUD and a static strip on two frames."""
        if self.manual_wait:
            raise guard.GuardError("HUMAN_WAIT：人工操作等待及確認期間禁止縮放")
        if not self.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：縮放時未持有手機控制權")
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED")
        if not self.frames or self.frames[-1][0] is not frame:
            raise FrameChanged("STALE_FRAME：上方草地縮放依據已過期")
        frames = self.adapter.pinch_frames(start, end, native=True)
        if not frames:
            raise FrameChanged("此裝置沒有可用的雙指觸控事件")
        self._send_pinch_frames(frames, start, end, label="上方草地（原生座標）")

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
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED：規則已變更。")
        nw, nh = self.adapter.native
        points = [p for p in points if 0 <= p[0] < nw and NATIVE_DROP_ROWS[0] <= p[1] <= NATIVE_DROP_ROWS[1]]
        if not points:
            return 0
        current = self.capture()
        confirmed = verify(self.native_for(current)) or []
        points = [p for p in points if any(abs(p[0]-q[0]) <= 24 and abs(p[1]-q[1]) <= 24 for q in confirmed)]
        if not points:
            self.frames.clear()
            raise FrameChanged("畫面外掉落物已不在原位，未送出")
        self.status()
        sent = 0
        for x, y in points:
            self.controls.poll()
            if self.manual_wait or any(p.exists() for p in guard.owner_paths()):
                break
            if guard.rules()["sha256"] != self.rule_hash:
                raise guard.GuardError("RULES_CHANGED：規則已變更。")
            guard.adb("shell", "input", *self.adapter.input_args(), "tap", int(x), int(y), timeout=5)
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
        if guard.rules()["sha256"] != self.rule_hash:
            raise guard.GuardError("RULES_CHANGED")
        if not self.adapter.virtual:
            raise sleep_hostzoom.HostZoomUnavailable("實體手機沒有模擬器視窗")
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

    def _send_pinch_frames(self, frames, start, end, label=""):
        if True:
            # v13 MuMu: monkey events do not reach the game's own display;
            # root sendevent on the touchscreen bound to that display does
            # (2026-11-26 measured: zoom-in then zoom-out both took effect).
            self.status()
            self.controls.poll()
            if time.monotonic()-self.last_capture_at > 5:
                raise FrameChanged("STALE_FRAME：縮放送出前畫面已過期")
            import tempfile
            remote = "/data/local/tmp/pms-pinch-" + uuid.uuid4().hex + ".bin"
            fd, local = tempfile.mkstemp(suffix=".bin")
            try:
                with os.fdopen(fd, "wb") as fp:
                    fp.write(b"".join(frames))
                result = subprocess.run([str(guard.ADB), "-s", guard.SERIAL, "push", local, remote], capture_output=True,
                                        timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode != 0:
                    raise guard.GuardError("ZOOM_UNCONFIRMED：雙指手勢資料無法傳到模擬器")
                self.controls.poll()
                try:
                    guard.adb("shell", self.adapter.pinch_command(remote, frames), timeout=15)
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
        values = [int(n) for i in range(2) for point in (start[i],end[i]) for n in point]
        gesture = "PinchZoom(" + ",".join(map(str,values)) + ",16)"
        script = "type= user\ncount= 1\nspeed= 1.0\nstart data >>\n" + gesture
        # Android's built-in Monkey script player emits a genuine two-pointer
        # gesture, including both UP events. Run only this one script and delete it.
        path = "/data/local/tmp/pms-pinch-" + uuid.uuid4().hex + ".txt"
        try:
            guard.adb("shell", "printf '%s\\n' " + shlex.quote(script) + " > " + path)
            self.status()
            self.controls.poll()
            if time.monotonic()-self.last_capture_at > 5:
                raise FrameChanged("STALE_FRAME：縮放送出前畫面已過期")
            result = guard.adb("shell","monkey","-p",guard.PACKAGE,"-f",path,"-v","1",timeout=8)
            self.record("雙指傳輸 " + gesture + "；" + " | ".join(
                line.strip() for line in result.splitlines()
                if any(marker in line for marker in ("Sending", "Events injected:", "Monkey finished", "failed"))))
            if "Monkey finished" not in result or "Events injected:" not in result or "failed" in result.lower():
                raise guard.GuardError("ZOOM_UNCONFIRMED：系統未確認雙指手勢完成 " + result[-180:])
            self.metrics["inputs"] += 1
            self.input_serial += 1
            self.last_input_at = time.monotonic()
        finally:
            guard.adb("shell","rm","-f",path,timeout=4)
            self.frames.clear()

    def notify(self, kind):
        messages = {"A": "地面食材收取受阻。將核對庫存，符合條件時出售 11 個非美味尾巴食材後繼續巡場。",
                    "B": "食材滿包阻擋主技能。將核對庫存，符合條件時出售 11 個非美味尾巴食材，重試原技能後結束。"}
        tag = "PMSleep_" + kind
        message = messages[kind]
        self.controls.poll()
        try:
            guard.adb("shell", "cmd", "notification", "post", "-t", shlex.quote("Pokémon Sleep"),
                      tag, shlex.quote(message))
            # list returns keys only; never collect the contents of other notifications.
            listed = guard.adb("shell", "cmd", "notification", "list")
            return "submitted" if any(tag in line and "com.android.shell" in line
                                      for line in listed.splitlines()) else "failed"
        except (OSError, subprocess.SubprocessError, guard.GuardError):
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
                     "MANUAL_RECOVERY_UNKNOWN", "MANUAL_RECOVERY_LIMIT", "HUMAN_ACTIVE", "UNSUPPORTED_CAMP_SCENE")
GUARD_AUTO_RESUME_CODES = ("CAPTURE_INVALID", "APP_RESTART_UNCONFIRMED")  # v16c: 13:22 stop
AUTO_RESUME_WAIT_SECONDS = 120.0
AUTO_RESUME_LIMIT = 3            # per rolling AUTO_RESUME_WINDOW_SECONDS
AUTO_RESUME_WINDOW_SECONDS = 3600.0
# Camp-geometry blocks that one more same-cycle resume cannot clear (all 24
# drags of a stage used, or the resume budget above is spent) are cleared the
# way a CMD restart clears them (user rule 2026-11-24): archive the unfinished
# cycle as ABORTED (never completed; history, sale budgets and A/B events
# kept) and start a fresh 0/3 cycle after the same fixed no-touch wait.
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
            state = (f"第 {run.get('trigger_count')} 循環 {run.get('completed_laps')}/3 圈，最後階段 {stage}"
                     f"（已用 {run.get('attempts', {}).get(stage, 0)} 次拖曳），最後畫面 {cp.get('latest_evidence') or 'UNKNOWN'}"
                     f"，本循環無位移重新觀察 {cp.get('motion_recovery', {})}")
    except (guard.GuardError, OSError, KeyError, TypeError, ValueError):
        pass
    return (f"完全暫停紀錄：需按 P 恢復。類型 {code}；觸發條件 {reason}；程式 {PROGRAM_VERSION}；"
            f"規則 v{rule.get('spec_version')} {str(rule.get('sha256'))[:12]}；巡場狀態 {state}；"
            f"未能自動復原：{why}")


def run(args):
    from sleep_vision import Vision
    from sleep_loop import Engine, EngineBlocked, HumanIntervention
    from sleep_manual import MANUAL_WAIT_SECONDS, ManualRecovery
    from sleep_reconnect import ConnectionRecovery

    controls = Controls()
    global REQUESTED_SERIAL
    # v13: --device selects the profile (default MuMu). The emulator profile is
    # bound to its configured ADB address; nothing switches devices later.
    REQUESTED_SERIAL = getattr(args, "serial", None)
    if getattr(args, "device", None):
        guard.PROFILE = DEVICE_PROFILES[args.device]
        selected = guard.read_json(guard.DATA / "config" / "devices.json")["profiles"][guard.PROFILE]
        if selected.get("device_type") == "emulator_mumu":
            REQUESTED_SERIAL = REQUESTED_SERIAL or selected.get("adb_serial")
    awake = host_keep_awake()
    HEARTBEAT.set("starting")
    print("正在核對 ADB 裝置及遊戲前景…", flush=True)
    try:
        profile, device_status, rule = verify_binding()
        phone = Phone(controls, profile, rule)
    except guard.GuardError as exc:
        # v14: started while the emulator desktop is in front (game closed or
        # crashed before start): open the game through the same bounded
        # launcher relaunch used during a run, then verify again.
        if "OTHER_APP_FOREGROUND" not in str(exc) or getattr(args, "diagnose", False):
            raise
        profile, _, rule = verify_binding(require_foreground=False)
        phone = Phone(controls, profile, rule)
        with phone.exclusive():
            relaunched = ConnectionRecovery(phone, verify_binding)._relaunch_from_launcher()
        if relaunched is None:
            raise
        print("啟動時遊戲不在前景，已自動開啟遊戲", flush=True)
        phone.record("啟動時模擬器桌面在前景，已自動開啟 Pokémon Sleep")
        profile, device_status, rule = verify_binding()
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
    adapter = getattr(phone, "adapter", None)
    shown = (f"{guard.SERIAL}（{profile.get('marketing_name', guard.PROFILE)}，顯示器 {adapter.android_display}，"
             f"原生 {adapter.native[0]}×{adapter.native[1]} → 虛擬 1220×2712）"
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
    if getattr(args, "social_now", False):
        # v16e test aid: run the social research at the first completed
        # three-lap return of this launch instead of after 3 active hours.
        engine.social_after_seconds = 0
        phone.record("測試選項 --social-now：本次啟動第一次完成三圈回營地時就執行好友研究")
    try:
        free_gb = shutil.disk_usage(guard.DATA).free / 2**30
    except OSError:
        free_gb = None
    if free_gb is not None and free_gb < DISK_WARN_GB:
        print(f"注意：patrol_data 所在磁碟只剩 {free_gb:.1f} GB。長時間運行約每小時新增 0.9 GB 證據截圖，"
              f"空間不足時會以 STATE_WRITE_FAILED 停止（不會自動刪除舊紀錄）。", flush=True)
    connection = ConnectionRecovery(phone, verify_binding)
    auto_resume = AutoResume()
    cycle_reset = AutoResume(limit=CYCLE_RESET_LIMIT, window=CYCLE_RESET_WINDOW_SECONDS, codes=CYCLE_RESET_CODES)
    auto_wait = False
    abnormal_reason = ""
    completed = 0
    reset_done = bool(getattr(args, "resume", False))
    reset_reason = "CMD_RESTART_RESET"
    print("每次重啟 CMD 會從全新循環開始（保留歷史紀錄與帳號出售額度）。P 暫停／繼續，Q 或 Ctrl+C 停止。", flush=True)
    while True:
        active = False
        try:
            with phone.exclusive():
                # Recheck binding/foreground after releasing ownership for a pause.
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
                                if initial_zoom:
                                    initial_zoom = False
                                    engine.zoom_pending = True
                                    if getattr(args, "resume", False):
                                        # v16: a Reset / --resume start re-does the start point
                                        # (farthest zoom -> bottom-left -> this lap from "up").
                                        engine.restart_lap_from_start("Reset／重新啟動後接續")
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
                            HEARTBEAT.step(phone.metrics["inputs"])
                        except HumanIntervention as exc:
                            ManualRecovery(engine).run(exc)
                            continue
                        except (guard.GuardError, subprocess.SubprocessError) as exc:
                            restored = connection.recover(exc)
                            if restored is None:
                                raise
                            if restored == "GAME_FOCUS_RESTORED":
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
                                     f"累計截圖 {phone.metrics['captures']}／輸入 {phone.metrics['inputs']}")
                        if message.startswith("COMPLETED"):
                            phone.record(message)
                            completed += 1
                            if args.cycles and completed >= args.cycles:
                                raise Stopped
                    continue
                except BaseException as exc:
                    if active or isinstance(exc, SkillCapReached):
                        reason = (str(exc) if isinstance(exc, SkillCapReached) else
                                  "SKILL_RECOVERED_STOP" if isinstance(exc, SkillFinished) else
                                  "USER_STOP" if isinstance(exc, (Stopped, KeyboardInterrupt)) else
                                  "PAUSED" if isinstance(exc, Paused) else str(exc) or type(exc).__name__)
                        engine.suspend(reason)
                        phone.record(reason)
                        phone.record(f"本執行段量測 {phone.metrics}")
                    raise
        except (SkillCapReached, SkillFinished) as exc:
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
            if plan == "resume":
                auto_wait = True
                message = (f"此為局部／暫時性阻礙，停止觸控 {AUTO_RESUME_WAIT_SECONDS:.0f} 秒後重新核對手機並接續原進度"
                           f"（60 分鐘內第 {len(auto_resume.used)}/{AUTO_RESUME_LIMIT} 次；P 暫停、Q 結束）")
                print(message, flush=True)
                phone.record(message)
            elif plan == "reset_cycle":
                auto_wait = True
                reset_done = False
                reset_reason = "AUTO_RESET_AFTER_BLOCK：" + str(exc)[:120]
                message = (f"同一循環續作無法解除此巡場定位阻礙；停止觸控 {AUTO_RESUME_WAIT_SECONDS:.0f} 秒後重新核對手機，"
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
                if args.cycles or not interactive():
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
                HEARTBEAT.set("auto_wait", detail[:200])
                message = (f"程式發生未預期錯誤，已停止觸控；{AUTO_RESUME_WAIT_SECONDS:.0f} 秒後重新核對手機並接續原進度"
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
                    controls.wait(AUTO_RESUME_WAIT_SECONDS)
                except Paused:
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
            HEARTBEAT.set("stopped", "USER_STOP")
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
                   help="操作目標：mumu＝MuMu 模擬器實例 4（預設，127.0.0.1:16512，備援 127.0.0.1:5563）；phone＝USB 實體手機（POCO F6）")
    p.add_argument("--serial", metavar="SERIAL", help="連接多台裝置時指定 ADB 序號（預設使用唯一連線的裝置）")
    p.add_argument("--cycles", type=int, metavar="N", help="完成指定數量的循環即停止")
    p.add_argument("--resume", action="store_true", help="沿用上次未完成循環（預設每次重啟 CMD 會重置未完成循環）")
    p.add_argument("--auto-zoom", action="store_true", help="啟用自動雙指縮遠（預設維持使用者已手動拉好的最遠視角）")
    p.add_argument("--pokemon-reload-now", action="store_true",
                   help="啟動後先經左下角「寶可夢」頁面重新載入營地一次（返回營地後一律先縮至最遠再巡場）")
    p.add_argument("--social-now", action="store_true",
                   help="測試用：本次啟動後第一次完成三圈回營地時就執行好友研究（預設為累積 3 小時有效巡場後）")
    p.add_argument("--pokemon-reload-auto", action="store_true",
                   help="新循環開始且上一循環留有未確認掉落物時，自動經「寶可夢」頁面重新載入營地（每 30 分鐘最多一次；實機驗證前預設關閉）")
    args = p.parse_args()
    if args.cycles is not None and args.cycles < 1:
        p.error("--cycles 必須是正整數")
    try:
        with console_hotkeys():
            return run(args)
    except (Stopped, KeyboardInterrupt):
        HEARTBEAT.set("stopped", "USER_STOP")
        print("已停止。", flush=True)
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
