"""Single-step, agent-reviewed Pokémon Sleep input guard (Windows only).

This is not a game detector or scheduler. The caller must inspect each native
frame, classify the screen, identify the target, supply complete forbidden
rectangles, and verify the result. No command installs apps, changes time,
wakes/unlocks the phone, starts apps, sells items, or loops over game inputs.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import msvcrt
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from PIL import Image, ImageStat

def project_root(default):
    """v13e: a supervisor job runs its patrol child from a frozen code snapshot
    (patrol_data/code_snapshots/<job>/tools) so that editing tools/ while it
    runs never changes the code a running job (or its Reset relaunch) loads;
    PMS_PROJECT_ROOT then points back at the real project folder."""
    # A full checkout always owns its own data, even when launched by an
    # older shell or from an isolated candidate with an inherited override.
    if (default / "AGENTS.md").is_file():
        return default
    override = os.environ.get("PMS_PROJECT_ROOT")
    if default.parent.name == "code_snapshots" and default.parent.parent.name == "patrol_data":
        expected = default.parents[2]
        if not override or Path(override) != expected or not (expected / "AGENTS.md").is_file():
            raise RuntimeError("快照與工作根目錄不符，拒絕另建執行狀態")
        return expected
    if override and (Path(override) / "AGENTS.md").is_file():
        return Path(override).resolve()
    return default


ROOT = project_root(Path(__file__).resolve().parents[1])
DATA = ROOT / "patrol_data"
STATE = DATA / "state" / "runtime.json"
LOCKS = DATA / "locks"
ADB = Path(r"C:\path\to\platform-tools\adb.exe")  # placeholder; sleep_cmd._choose_adb() locates adb.exe
SERIAL = "YOUR_DEVICE_SERIAL"  # placeholder; sleep_cmd selects the connected device
PROFILE = "poco-f6-usb"
ACCOUNT = "main-account"
PACKAGE = "jp.pokemon.pokemonsleep"
HOST = socket.gethostname()
TZ = timezone(timedelta(hours=8), "Asia/Taipei")
VERSION = "0.2.0"
SPEC_VERSION = "0.3"
DIRECTIONS = ("up", "down")
LAPS = 4


class GuardError(RuntimeError):
    pass


def now():
    return datetime.now(TZ).isoformat(timespec="milliseconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


CODE_PATTERNS = ("*.py", "*.ps1")


def code_files(directory):
    directory = Path(directory)
    return sorted({p for pattern in CODE_PATTERNS for p in directory.glob(pattern) if p.is_file()},
                  key=lambda p: p.name)


def code_fingerprint(directory=None):
    """Short hash of the program files (tools/*.py, *.ps1) in `directory`.

    Shown at startup, in the heartbeat and in summary.txt so that one can check
    which code revision a running program actually loaded."""
    sha = hashlib.sha256()
    for path in code_files(directory or Path(__file__).resolve().parent):
        sha.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return sha.hexdigest()[:12]


def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", value):
        raise GuardError("Unsafe identifier")
    return value


def local_path(value, *, data=None):
    """Map a stored evidence path onto this copy of the project.

    runtime.json keeps absolute evidence paths. After the project folder was
    copied to another PC (2026-11-25, C:\\Users\\<user>\\...\\<old folder>\\... ->
    this folder), those paths no longer exist. Any path inside a
    `patrol_data` tree is re-rooted under this project's DATA; callers still
    apply their own `is_relative_to(DATA/...)`, existence and digest checks."""
    path = Path(value)
    lowered = [part.lower() for part in path.parts]
    if "patrol_data" not in lowered:
        return path
    index = len(lowered) - 1 - lowered[::-1].index("patrol_data")
    return (DATA if data is None else data).joinpath(*path.parts[index + 1:])


def run_image(value, *, data=None):
    """Read-only route for saved observations, never an output directory.

    An old absolute name contributes only its path under patrol_data. The
    archive is a separate physical folder inside this project. It may supply
    a missing dated screenshot, never a journal, script or alternate state.
    """
    if not isinstance(value, (str, Path)) or not value:
        return None
    data = DATA if data is None else data
    runs = data / "runs"
    archive = data.parent / "PMSleep_runs_archive"
    path = local_path(value, data=data)
    if path.parts and path.parts[0] == archive.name:
        path = archive.joinpath(*path.parts[1:])
    if path.is_relative_to(runs):
        rel = path.relative_to(runs)
    elif path.is_relative_to(archive):
        rel = path.relative_to(archive)
    else:
        return None
    if rel.suffix.lower() != ".png" or any(p == ".." or ":" in p for p in rel.parts):
        return None
    try:
        current = runs / rel
        if current.resolve() != current:
            return None
        if current.exists():
            return current if current.is_file() else None
        if (len(rel.parts) != 4 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", rel.parts[0])
                or not re.fullmatch(r"cmd-[\w-]+", rel.parts[1]) or rel.parts[2] != "screenshots"
                or not re.fullmatch(r"[a-f0-9]{64}\.png", rel.name)):
            return None
        saved = archive / rel
        return saved if saved.resolve() == saved and saved.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


def run_directory(run):
    """Only an existing local run may receive new guard records."""
    path = local_path(run["directory"])
    runs = DATA / "runs"
    if (not path.is_relative_to(runs) or len(path.relative_to(runs).parts) != 2
            or path.name != safe_id(run["run_id"]) or path.resolve() != path or not path.is_dir()):
        raise GuardError("未知或重新導向的工作目錄，拒絕寫入")
    return path


def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise GuardError(f"Expected JSON object: {path}")
    return value


def atomic_json(path, value):
    with _atomic_stream(path) as handle:
        if Path(path).name == "runtime.json":
            handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        else:
            json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


@contextlib.contextmanager
def _atomic_stream(path, *, binary=False):
    """One identical flush, fsync and Windows replacement for all state paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with (temp.open("xb") if binary else temp.open("x", encoding="utf-8", newline="\n")) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        # Windows readers can temporarily deny rename. Retry only the same
        # flushed file under the existing lock, never the transaction itself.
        delays = (.025, .05, .1, .2, .4, .8)
        for attempt in range(len(delays)+1):
            try:
                os.replace(temp, path)
                break
            except PermissionError as exc:
                if getattr(exc,"winerror",None) not in (5,32,33) or attempt == len(delays):
                    raise
                time.sleep(delays[attempt])
    finally:
        if temp.exists():
            temp.unlink()


@contextlib.contextmanager
def file_lock(path, wait=0):
    """OS lock lives only for this context; never delete a lock file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if path.stat().st_size == 0:
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + wait
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise GuardError(f"LOCK_HELD: {path.name}")
                time.sleep(0.05)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


@contextlib.contextmanager
def state_edit(create=False):
    with file_lock(LOCKS / "state.lock", wait=5):
        if STATE.exists():
            state = read_json(STATE)
            if state.get("schema_version") != 1:
                raise GuardError("Unsupported runtime schema; refusing replacement")
        elif create:
            state = {"schema_version": 1, "spec_version": SPEC_VERSION, "revision": 0,
                     "devices": {}, "accounts": {}, "sessions": {}, "runs": {}}
        else:
            raise GuardError("Runtime absent; use init")
        revision = state["revision"]
        yield state
        state["revision"] = revision + 1
        state["updated_at"] = now()
        atomic_json(STATE, state)


def state_read():
    with file_lock(LOCKS / "state.lock", wait=5):
        return read_json(STATE)


def rules():
    raw = (ROOT / "AGENTS.md").read_bytes()
    content = raw.decode("utf-8-sig")
    version = re.search(r"SPEC_VERSION\s*[:：]\s*([0-9.]+)", content)
    if (not version or version.group(1) != SPEC_VERSION or
            not content.rstrip().endswith("AGENTS_END: POKEMON_SLEEP_V0_3_2026_11_16")):
        raise GuardError("RULES_CHANGED: version/completeness check failed")
    return {"path": str(ROOT / "AGENTS.md"), "sha256": digest(raw),
            "spec_version": SPEC_VERSION, "bytes": len(raw), "lines": len(content.splitlines())}


def control_check():
    for flag in ("STOP", "PAUSE"):
        if (DATA / "control" / flag).exists():
            raise GuardError(f"{flag}: control file present")


def adb(*args, timeout=15, binary=False):
    result = subprocess.run([str(ADB), "-s", SERIAL, *map(str, args)],
                            capture_output=True, timeout=timeout, check=False,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    err = result.stderr.decode("utf-8", errors="replace")
    if result.returncode != 0:
        raise GuardError(f"ADB_FAILED rc={result.returncode}: {err.strip()}")
    if binary:
        return result.stdout
    out = result.stdout.decode("utf-8", errors="replace")
    if re.search(r"SecurityException|INJECT_EVENTS|device offline|unauthorized|error:", out + err, re.I):
        raise GuardError("ADB_FAILED: " + (out + err).strip())
    return out.strip()


def parse_status(power, window, foreground=PACKAGE, require_hold=True):
    awake = re.findall(r"\bmWakefulness=(\w+)", power)
    if not awake or awake[0] != "Awake":
        raise GuardError("SCREEN_OFF_OR_LOCKED: not confirmed Awake")
    focus = re.findall(r"mCurrentFocus=([^\r\n]+)", window)
    if not focus:
        focus = re.findall(r"topResumedActivity=([^\r\n]+)", window)
    if not focus or not re.search(r"\b" + re.escape(foreground) + r"/", focus[0]):
        # Name the focused window (package/class only) so a stop can be traced
        # to the notification shade, a system dialog or another app.
        seen = re.search(r"([\w.]+/[\w.$]+|NotificationShade|StatusBar|[\w]+Dialog[\w]*)", focus[0]) if focus else None
        raise GuardError("OTHER_APP_FOREGROUND: Pokémon Sleep focus unconfirmed"
                         + (f" (focus={seen[1]})" if seen else " (focus=none)"))
    locks = re.findall(r"(?:mShowingLockscreen|mKeyguardShowing|isKeyguardShowing|mDreamingLockscreen)=(true|false)", window)
    if not locks or "true" in locks:
        raise GuardError("SCREEN_OFF_OR_LOCKED: unlock state unconfirmed")
    hold_lines = re.findall(r"mHoldScreenWindow=([^\r\n]+)", window)
    game_hold = [line for line in hold_lines if re.search(r"\b" + re.escape(foreground) + r"/", line)]
    if require_hold and not game_hold:
        raise GuardError("KEEP_AWAKE_FAILED: no Pokémon Sleep mHoldScreenWindow")
    return {"foreground": foreground, "awake": True, "locked": False,
            "focus_line": focus[0], "checked_at": now(),
            "screen_keep": {"method": "native_game_KEEP_SCREEN_ON",
                            "status": "VERIFIED_AT_CHECK" if game_hold else "UNCONFIRMED", "source": "dumpsys window mHoldScreenWindow",
                            "hold_screen_window": game_hold[0] if game_hold else None, "system_setting_changed": False}}


# v13 (2026-11-26): Android display that hosts the game on a multi-display
# emulator (MuMu: the game runs on its own display). None = phone (one display).
DISPLAY_ID = None
# v17y (2026-12-02): True while the game is not running on a multi-display
# emulator and DISPLAY_ID is the launcher's display (relaunch adds no --display).
LAUNCHER_BOUND = False


def _extract_display_section(out, display_id):
    normalized = out.replace("\r\n", "\n")
    if len(re.findall(r"(?m)^\s*Display: mDisplayId=" + re.escape(str(display_id)) + r"\b", normalized)) > 1:
        raise GuardError(f"DISPLAY_UNAVAILABLE：遊戲顯示器 {display_id} 段落不唯一")
    for part in re.split(r"(?m)^\s*Display: mDisplayId=", normalized)[1:]:
        if re.match(str(display_id) + r"\b", part):
            return part
    raise GuardError(f"DISPLAY_UNAVAILABLE：找不到遊戲顯示器 {display_id}")


def window_dump(timeout=15):
    """`dumpsys window` for the game display only (focus, keyguard, hold-screen).

    On the phone this is the plain dump. On MuMu the launcher's display and the
    game's display each report their own mCurrentFocus; only the game's
    section may be interpreted."""
    if DISPLAY_ID is None:
        return adb("shell", "dumpsys", "window", timeout=timeout)
    out = adb("shell", "dumpsys", "window", "displays", timeout=timeout)
    return _extract_display_section(out, DISPLAY_ID)


_STATUS_SPLIT = "===PMS_STATUS_SPLIT==="


def _display_status(power, section, activities, foreground, require_hold):
    """Only the selected WMS section can grant a multi-display game check."""
    # Keep the old negative lock veto. Other displays and global activity
    # records must never fill a missing focus, unlock or keep-awake field.
    if len(re.findall(r"\bmCurrentFocus=", section)) != 1 or not re.search(r"\bmCurrentFocus=[^\r\n]+", section):
        raise GuardError("OTHER_APP_FOREGROUND: Pokémon Sleep display focus unconfirmed")
    if re.search(r"\b(?:mShowingLockscreen|mKeyguardShowing|isKeyguardShowing|mDreamingLockscreen)=true\b", activities):
        raise GuardError("SCREEN_OFF_OR_LOCKED: lock reported during display check")
    if not re.search(r"\b(?:mShowingLockscreen|mKeyguardShowing|isKeyguardShowing)=false\b", section):
        raise GuardError("SCREEN_OFF_OR_LOCKED: no display unlock evidence")
    if require_hold and len(re.findall(r"\bmHoldScreenWindow=", section)) != 1:
        raise GuardError("KEEP_AWAKE_FAILED: no unique display mHoldScreenWindow")
    return parse_status(power, section, foreground, require_hold)


def phone_status(foreground=PACKAGE, require_hold=True):
    # v24h (運行流暢性 O1): 多顯示器模擬器（DISPLAY_ID 非 None）將 power / window displays /
    # activity activities 三項唯讀查詢合併為單一 adb shell 批次呼叫，避免每張截圖前後重複建立
    # 8 個獨立 adb.exe 子處理程序（實測由均 504ms 降至 211ms），同時完整保留所有狀態與錯誤語意。
    if DISPLAY_ID is not None:
        cmd = (f"dumpsys power; echo {_STATUS_SPLIT}; "
               f"dumpsys window displays; echo {_STATUS_SPLIT}; "
               f"dumpsys activity activities")
        try:
            raw = adb("shell", cmd, timeout=15)
        except Exception as exc:
            text = str(exc)
            if re.search(r"device .* not found|device offline|no devices|ADB_FAILED", text, re.I):
                raise GuardError(f"DEVICE_UNAVAILABLE: {text}") from exc
            raise GuardError(f"PHONE_STATUS_FAILED: {text}") from exc
        parts = raw.split(_STATUS_SPLIT)
        if len(parts) == 3:
            power_out, win_raw, act_out = parts
            try:
                win_part = _extract_display_section(win_raw, DISPLAY_ID)
            except Exception as exc:
                raise GuardError(f"PHONE_STATUS_FAILED: {exc}") from exc
            return _display_status(power_out, win_part, act_out, foreground, require_hold)
    if adb("get-state") != "device":
        raise GuardError("DEVICE_UNAVAILABLE")
    # Independent read-only queries share the same serial-enforcing wrapper.
    # Await every result (including errors) before interpreting the snapshot.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(adb, "shell", "dumpsys", "power"), pool.submit(window_dump),
                   pool.submit(adb, "shell", "dumpsys", "activity", "activities")]
        values, errors = [], []
        for future in futures:
            try:
                values.append(future.result())
            except Exception as exc:
                values.append(None)
                errors.append(exc)
        if errors:
            raise GuardError("PHONE_STATUS_FAILED: " + "; ".join(str(error) for error in errors))
    if DISPLAY_ID is not None:
        return _display_status(values[0], values[1], values[2], foreground, require_hold)
    return parse_status(values[0], values[1] + "\n" + values[2], foreground, require_hold)


def validate_observation_wait(args, session):
    fast = getattr(args, "fast_observe", False)
    minimum = 0.5 if fast else 1.5
    if not minimum <= args.wait_seconds <= 15:
        raise GuardError(f"Observation wait must be {minimum}–15 seconds")
    if fast:
        if (args.command, args.mode, args.target_type) not in (
                ("tap", "camp", "body"), ("tap", "camp", "drop")):
            raise GuardError("Fast observation is limited to camp body/drop taps")
        preference = session.get("speed_preference")
        if not isinstance(preference, dict) or (
                preference.get("request") != "Faster bubble/body and berry/ingredient collection" or
                preference.get("policy") != "shorten observation waits after visual verification; single-step only"):
            raise GuardError("FAST_OBSERVE_NOT_AUTHORIZED: latest session speed preference missing")
        try:
            requested = datetime.fromisoformat(preference["requested_at"])
            if requested.tzinfo is None:
                raise ValueError("Timestamp requires timezone")
        except (KeyError, TypeError, ValueError):
            raise GuardError("FAST_OBSERVE_NOT_AUTHORIZED: invalid preference timestamp")
    return {"wait_seconds": args.wait_seconds, "fast_observe": fast,
            "purpose": "OBSERVE_ONLY", "animation_complete": "UNKNOWN"}


def png_info(raw):
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise GuardError("CAPTURE_INVALID: not PNG")
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        if image.format != "PNG" or not (image.height > image.width > 100):
            raise GuardError("CAPTURE_INVALID: geometry")
        rgb = image.convert("RGB")
        extrema = ImageStat.Stat(rgb).extrema
        if max(hi for lo, hi in extrema) <= 2:
            raise GuardError("CAPTURE_INVALID: black frame")
        return image.width, image.height


def owner_paths():
    return [LOCKS / f"account-{ACCOUNT}.owner.json", LOCKS / f"device-{PROFILE}.owner.json"]


@contextlib.contextmanager
def input_locks():
    # Fixed account -> device -> short state lock order, shared by all commands.
    with file_lock(LOCKS / f"account-{ACCOUNT}.input.lock"):
        with file_lock(LOCKS / f"device-{PROFILE}.input.lock"):
            yield


def get_run(args, allow_expired=False, allow_paused=False):
    state = state_read()
    session = state["sessions"].get(args.session)
    run = state.get("runs", {}).get(args.run)
    if not session or not run or run["session_id"] != args.session:
        raise GuardError("Unknown session/run")
    if run["owner_token"] != args.token or run["host_id"] != HOST:
        raise GuardError("Lock owner mismatch")
    if session.get("active_run") != args.run or run["status"] != "ACTIVE":
        raise GuardError("Run is not active")
    if not allow_paused and session["status"] != "ACTIVE":
        raise GuardError("Session not ACTIVE")
    for path in owner_paths():
        owner = read_json(path)
        if owner.get("owner_token") != args.token or owner.get("run_id") != args.run:
            raise GuardError("Persistent lock owner mismatch")
    elapsed = time.monotonic() - run["started_monotonic"]
    timeout = run.get("timeout_seconds")
    if not allow_expired and timeout is not None and (elapsed < 0 or elapsed >= timeout):
        raise GuardError("RUN_TIMEOUT")
    if rules()["sha256"] != run["rules"]["sha256"]:
        raise GuardError("RULES_CHANGED")
    return state, session, run


def event(run, **fields):
    value = {"timestamp": now(), "monotonic_ms": round(time.monotonic() * 1000),
             "session_id": run["session_id"], "run_id": run["run_id"],
             "cycle_id": run.get("cycle_id"), "segment_index": run.get("segment_index", 1),
             "profile_id": PROFILE, "account_key": ACCOUNT, "serial": SERIAL,
             "verification_status": "UNCONFIRMED", **fields}
    with (run_directory(run) / "events.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return value


def save_capture(args, label="frame"):
    control_check()
    state, session, run = get_run(args)
    phone_status()
    raw = adb("exec-out", "screencap", "-p", binary=True)
    width, height = png_info(raw)
    status = phone_status()  # Do not save a capture after losing game focus.
    control_check()
    path = run_directory(run) / "screenshots" / (safe_id(label) + "-" + uuid.uuid4().hex[:12] + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    meta = {"path": str(path), "sha256": digest(raw), "width": width, "height": height,
            "captured_at": now(), "captured_monotonic": time.monotonic(),
            "host_id": HOST, "serial": SERIAL, "run_id": args.run,
            "input_revision": run["input_revision"], "status": status}
    atomic_json(path.with_suffix(".json"), meta)
    with state_edit() as state:
        current = state["runs"][args.run]
        current["latest_capture"] = meta
        state["devices"][PROFILE]["last_geometry"] = {"width": width, "height": height}
    event(run, action="capture", after_image=str(path), input_status="NOT_SUBMITTED")
    return meta


def validate_before(run, before):
    path = Path(before).resolve()
    root = (run_directory(run) / "screenshots").resolve()
    if not path.is_relative_to(root):
        raise GuardError("Before image must be an original capture from this run")
    meta = read_json(path.with_suffix(".json"))
    if meta != run.get("latest_capture") or meta["input_revision"] != run["input_revision"]:
        raise GuardError("Stale/nonlatest before image")
    age = time.monotonic() - meta["captured_monotonic"]
    if not 0 <= age <= 90:
        raise GuardError("Before image older than 90 seconds")
    raw = path.read_bytes()
    if digest(raw) != meta["sha256"] or png_info(raw) != (meta["width"], meta["height"]):
        raise GuardError("Before image was altered")
    return meta


def segment_intersects_rect(p0, p1, rect):
    # Liang-Barsky/slab clipping, including boundary contact.
    low, high = 0.0, 1.0
    for start, end, rlow, rhigh in ((p0[0], p1[0], rect[0], rect[2]),
                                   (p0[1], p1[1], rect[1], rect[3])):
        delta = end - start
        if delta == 0:
            if not rlow <= start <= rhigh:
                return False
        else:
            a, b = sorted(((rlow - start) / delta, (rhigh - start) / delta))
            low, high = max(low, a), min(high, b)
            if low > high:
                return False
    return True


def validate_geometry(width, height, mode, points, forbidden, margin):
    if height <= width or margin < 0:
        raise GuardError("COORDINATE_INVALID")
    ymin, ymax = (math.ceil((height - width) / 2), math.ceil((height + width) / 2) - 1) if mode == "camp" else (0, height - 1)
    for x, y in points:
        if not (margin <= x <= width - 1 - margin and ymin + margin <= y <= ymax - margin):
            raise GuardError("COORDINATE_INVALID: outside allowed region/touch tolerance")
    if not isinstance(forbidden, list) or (mode == "camp" and not forbidden):
        raise GuardError("PROTECTED_REGION_UNCERTAIN: provide complete rectangles")
    for rect in forbidden:
        if not isinstance(rect, list) or len(rect) != 4 or any(type(n) not in (float, int) or not math.isfinite(n) for n in rect):
            raise GuardError("Invalid forbidden rectangle")
        l, t, r, b = rect
        if l > r or t > b:
            raise GuardError("Reversed forbidden rectangle")
        if segment_intersects_rect(points[0], points[-1], (l-margin, t-margin, r+margin, b+margin)):
            raise GuardError("COORDINATE_INVALID: intersects protected region")


def cycle_parameters():
    return {"interval_seconds": 5400, "laps": LAPS, "social_every_triggers": 3,
            "schedule_mode": "completion_relative", "run_timeout_seconds": None,
            "device_timezone_policy": "leave_untouched"}


def initialize(args):
    safe_id(args.session)
    rule_info = rules()
    with state_edit(create=True) as state:
        if args.session in state["sessions"]:
            raise GuardError("Session exists; refusing to reset state or counters")
        if any(s.get("status") in ("ACTIVE", "PAUSED") for s in state["sessions"].values()):
            raise GuardError("Another active/paused session exists")
        state["devices"].setdefault(PROFILE, {"adb_path": str(ADB), "adb_serial": SERIAL,
            "binding_status": "UNKNOWN", "last_verified_identity": "UNKNOWN",
            "last_geometry": "UNKNOWN", "screen_keep": "UNKNOWN", "pending_recovery": []})
        state["accounts"].setdefault(ACCOUNT, {"identity_status": "UNKNOWN", "last_social_success_at": "UNKNOWN",
            "first_skill_prompt_evidence": "UNKNOWN", "bag_events": {}, "active_bag_event_id": None})
        state.setdefault("runs", {})
        state["sessions"][args.session] = {"authorization": args.authorization,
            "identity_navigation_authorized": args.identity_navigation_authorized,
            "target_profile": PROFILE, "target_account": ACCOUNT,
            "parameters": cycle_parameters(),
            "interval": 5400, "start_at": now(), "end_at": None, "run_count_limit": None,
            "trigger_count": 0, "schedule": {"mode": "completion_relative", "next_trigger": None},
            "next_due_at": None, "pending_cycle_run": None, "status": "ACTIVE", "pause_reason": None,
            "screen_keep_owner": "UNKNOWN", "last_run": None, "active_run": None, "rules": rule_info}
    return {"session_id": args.session, "runtime": str(STATE), "rules": rule_info}


def run_start(args):
    rule_info = rules()
    run_id = safe_id(args.run_id or (datetime.now(TZ).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]))
    token = uuid.uuid4().hex
    directory = DATA / "runs" / datetime.now(TZ).date().isoformat() / run_id
    with input_locks():
        with state_edit() as state:
            session = state["sessions"][args.session]
            skip = None
            if args.purpose == "patrol" and session.get("pending_cycle_run"):
                skip = "PENDING_CYCLE_RESUME_REQUIRED"
            if args.purpose == "patrol" and session.get("next_due_at"):
                due = datetime.fromisoformat(session["next_due_at"])
                if due.tzinfo is None:
                    raise GuardError("Schedule timestamp requires timezone")
                if datetime.now(TZ) < due:
                    skip = "NOT_DUE"
            if session["status"] != "ACTIVE":
                skip = "SESSION_NOT_ACTIVE"
            if session.get("active_run") or any(p.exists() for p in owner_paths()):
                skip = "LOCK_HELD"
            for flag in ("STOP", "PAUSE"):
                if (DATA / "control" / flag).exists():
                    skip = flag
            if skip:
                session.setdefault("skipped_triggers", []).append({"at": now(), "reason": skip,
                    "trigger_count": session["trigger_count"]})
                result = {"status": "SKIPPED", "reason": skip, "trigger_count": session["trigger_count"]}
            else:
                if args.purpose == "patrol":
                    if session["parameters"].get("schedule_mode") != "completion_relative":
                        raise GuardError("MIGRATION_REQUIRED: use migrate-session before a new cycle")
                    phone_status()
                    control_check()
                    session["trigger_count"] += 1
                directory.mkdir(parents=True, exist_ok=False)
                run = {"run_id": run_id, "session_id": args.session, "directory": str(directory),
                       "cycle_id": run_id if args.purpose == "patrol" else None, "segment_index": 1,
                       "owner_token": token, "owner_kind": "AGENT_SESSION", "host_id": HOST,
                       "process_id": os.getpid(), "process_start_identity": f"{HOST}:{os.getpid()}:{time.monotonic_ns()}",
                       "acquired_at": now(), "heartbeat_at": now(), "started_at": now(),
                       "started_monotonic": time.monotonic(), "timeout_seconds": None,
                       "status": "ACTIVE", "purpose": args.purpose, "rules": rule_info,
                       "parameters": session["parameters"], "trigger_count": session["trigger_count"],
                       "social_due": args.purpose == "patrol" and session["trigger_count"] % 3 == 0,
                       "input_revision": 0, "latest_capture": None, "attempts": {}, "actions": {},
                       "completed_laps": 0, "direction_stages": [], "lap_evidence": [],
                       "social_result": None, "camp_return": None, "completed_at": None,
                       "progress": [], "helper_version": VERSION}
                created = []
                try:
                    for path in owner_paths():
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open("x", encoding="utf-8") as handle:
                            json.dump({k: run[k] for k in ("owner_token", "owner_kind", "host_id", "process_id", "process_start_identity", "session_id", "run_id", "acquired_at", "heartbeat_at")}, handle)
                            handle.flush()
                            os.fsync(handle.fileno())
                        created.append(path)
                    atomic_json(directory / "manifest.json", run)
                except Exception:
                    for path in created:
                        if read_json(path).get("owner_token") == token:
                            path.unlink()
                    raise
                state["runs"][run_id] = run
                session["active_run"] = run_id
                session["last_run"] = run_id
                if args.purpose == "patrol":
                    session["pending_cycle_run"] = run_id
                    session["next_due_at"] = None
                    session["schedule"]["next_trigger"] = None
                result = {"status": "ACTIVE", "session_id": args.session, "run_id": run_id,
                          "cycle_id": run["cycle_id"],
                          "token": token, "directory": str(directory), "social_due": run["social_due"],
                          "trigger_count": run["trigger_count"], "timeout_seconds": None}
    return result


def migrate_session(args):
    """Local-only adoption; preserve pause, counters, evidence and transaction state."""
    rule_info = rules()
    if not args.user_authorization.strip():
        raise GuardError("Explicit user authorization is required")
    with input_locks():
        with state_edit() as state:
            session = state["sessions"][args.session]
            if session.get("active_run") or any(path.exists() for path in owner_paths()):
                raise GuardError("LOCK_HELD: finish the owned segment before migration")
            pending = session.get("pending_cycle_run")
            if not pending and session.get("last_run"):
                previous = state["runs"][session["last_run"]]
                if previous["purpose"] == "patrol" and previous["status"] != "COMPLETED":
                    pending = previous["run_id"]
            change = {"at": now(), "authorization": args.user_authorization,
                      "previous_rules": session.get("rules"), "previous_parameters": session.get("parameters"),
                      "previous_schedule": session.get("schedule"),
                      "previous_timing_fields": {key: session[key] for key in
                          ("schedule_anchor", "requested_anchor_policy", "rrule", "scheduler_wakeup",
                           "next_due_at", "last_completed_at") if key in session}, "new_rules": rule_info}
            session.setdefault("migration_history", []).append(change)
            session["authorization"] = args.user_authorization
            session["parameters"] = cycle_parameters()
            session["interval"] = 5400
            session["rules"] = rule_info
            schedule = session.get("schedule")
            scheduler_metadata = {key: schedule[key] for key in
                                  ("automation_id", "task_id", "controller", "timezone", "status")
                                  if isinstance(schedule, dict) and key in schedule}
            session["schedule"] = {**scheduler_metadata, "mode": "completion_relative",
                                   "interval_seconds": 5400, "next_trigger": None,
                                   "scheduler_wakeup": None}
            for legacy in ("schedule_anchor", "requested_anchor_policy", "rrule", "scheduler_wakeup"):
                session.pop(legacy, None)
            session["next_due_at"] = None
            session["pending_cycle_run"] = pending
            verified_completions = [item["completed_at"] for item in state["runs"].values()
                                    if item["session_id"] == args.session and item["purpose"] == "patrol"
                                    and item["status"] == "COMPLETED" and item.get("completed_at")
                                    and item.get("completed_laps") in (3, LAPS)  # keep verified pre-v25 history
                                    and len(item.get("lap_evidence", [])) == item["completed_laps"]]
            session["last_completed_at"] = max(verified_completions) if verified_completions else None
            state["spec_version"] = SPEC_VERSION
            if pending:
                run = state["runs"][pending]
                if run["session_id"] != args.session or run["purpose"] != "patrol" or run["status"] == "COMPLETED":
                    raise GuardError("Invalid pending cycle")
                run.setdefault("original_rules", run["rules"])
                run.setdefault("original_timeout_seconds", run.get("timeout_seconds"))
                run.setdefault("rule_changes", []).append(change)
                run.update(rules=rule_info, parameters=cycle_parameters(), timeout_seconds=None,
                           cycle_id=run.get("cycle_id") or pending, helper_version=VERSION)
                run.setdefault("segment_index", 1)
                run.setdefault("direction_stages", [])
                run.setdefault("lap_evidence", [])
                run.setdefault("social_result", None)
                run.setdefault("camp_return", None)
                run.setdefault("completed_at", None)
                atomic_json(run_directory(run) / "manifest.json", run)
            result = {"session_id": args.session, "status": session["status"],
                      "pending_cycle_run": pending, "trigger_count": session["trigger_count"],
                      "next_due_at": None, "rules": rule_info}
    return result


def run_resume(args):
    """Resume the same logical cycle, never replenishing attempts or trigger count."""
    if not args.user_authorization.strip():
        raise GuardError("Explicit user authorization is required to resume")
    control_check()
    rule_info = rules()
    with input_locks():
        with state_edit() as state:
            session = state["sessions"][args.session]
            run = state["runs"].get(args.run)
            if not run or run["session_id"] != args.session or run["purpose"] != "patrol":
                raise GuardError("Unknown patrol cycle")
            if session.get("active_run") or any(path.exists() for path in owner_paths()):
                raise GuardError("LOCK_HELD")
            if session.get("pending_cycle_run") != args.run or run["status"] == "COMPLETED":
                raise GuardError("Run is not the pending incomplete cycle")
            if session["status"] not in ("ACTIVE", "PAUSED"):
                raise GuardError("Session cannot be resumed")
            if run["rules"]["sha256"] != rule_info["sha256"] or run.get("timeout_seconds") is not None:
                raise GuardError("MIGRATION_REQUIRED: read rules and use migrate-session")
            run.setdefault("resume_history", []).append({
                "at": now(), "authorization": args.user_authorization,
                "previous_status": run["status"], "previous_ended_at": run.get("ended_at"),
                "previous_stop_reason": run.get("stop_reason"), "previous_owner_token": run["owner_token"],
                "previous_started_monotonic": run["started_monotonic"]})
            token = uuid.uuid4().hex
            run.update(owner_token=token, host_id=HOST, process_id=os.getpid(),
                       process_start_identity=f"{HOST}:{os.getpid()}:{time.monotonic_ns()}",
                       acquired_at=now(), heartbeat_at=now(), segment_started_at=now(),
                       started_monotonic=time.monotonic(), status="ACTIVE", latest_capture=None,
                       camp_return=None, segment_index=run.get("segment_index", 1) + 1)
            run.pop("ended_at", None)
            run.pop("stop_reason", None)
            created = []
            try:
                for path in owner_paths():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("x", encoding="utf-8") as handle:
                        json.dump({k: run[k] for k in ("owner_token", "owner_kind", "host_id", "process_id", "process_start_identity", "session_id", "run_id", "acquired_at", "heartbeat_at")}, handle)
                        handle.flush()
                        os.fsync(handle.fileno())
                    created.append(path)
                atomic_json(run_directory(run) / "manifest.json", run)
            except Exception:
                for path in created:
                    if read_json(path).get("owner_token") == token:
                        path.unlink()
                raise
            session.update(status="ACTIVE", pause_reason=None, active_run=args.run, last_run=args.run,
                           next_due_at=None)
            session["schedule"]["next_trigger"] = None
            result = {"status": "ACTIVE", "session_id": args.session, "run_id": args.run,
                      "cycle_id": run["cycle_id"], "token": token, "trigger_count": run["trigger_count"],
                      "completed_laps": run["completed_laps"], "social_due": run["social_due"],
                      "timeout_seconds": None, "segment_index": run["segment_index"]}
        event(run, action="run_resume", input_status="NOT_SUBMITTED", reason=args.user_authorization)
    return result


def perform_input(args):
    with input_locks():
        control_check()
        state, session, run = get_run(args)
        if args.mode == "identity":
            if not session["identity_navigation_authorized"]:
                raise GuardError("Identity navigation not authorized")
        if args.mode == "camp" and args.screen_state != "CAMP_READY":
            raise GuardError("Camp input requires caller-confirmed CAMP_READY")
        allowed = {("camp", "tap"): {"body", "drop"},
                   ("camp", "swipe"): {"patrol"},
                   ("navigation", "tap"): {"navigation", "cancel"},
                   ("navigation", "swipe"): {"navigation"},
                   ("identity", "tap"): {"identity", "navigation", "cancel"},
                   ("identity", "swipe"): {"identity", "navigation"}}
        if args.target_type not in allowed[(args.mode, args.command)]:
            raise GuardError("Target type incompatible with input mode")
        if not args.reason.strip() or not args.target_id.strip():
            raise GuardError("Target/reason required")
        meta = validate_before(run, args.before)
        points = [(args.x, args.y)] if args.command == "tap" else [(args.x1, args.y1), (args.x2, args.y2)]
        forbidden = json.loads(args.forbidden)
        validate_geometry(meta["width"], meta["height"], args.mode, points, forbidden, args.margin)
        if args.command == "swipe" and args.mode == "camp" and (args.x1 != args.x2 or args.y1 == args.y2):
            raise GuardError("Camp map drags must be vertical")
        if args.command == "swipe" and not (100 <= args.duration_ms <= 1500):
            raise GuardError("Swipe duration out of range")
        observation = validate_observation_wait(args, session)
        key = f"{args.target_type}:{args.target_id}"
        attempt = run["attempts"].get(key, 0) + 1
        limit = 24 if args.command == "swipe" else 2
        if attempt > limit:
            raise GuardError("Target/stage attempt limit reached")
        phone_status()
        control_check()
        _, session, checked_run = get_run(args)
        observation = validate_observation_wait(args, session)
        validate_before(checked_run, args.before)
        action_id = uuid.uuid4().hex
        planned = {"action_id": action_id, "step_id": run["input_revision"] + 1,
                   "attempt_index": attempt, "action": args.command, "mode": args.mode,
                   "screen_state": args.screen_state, "target_type": args.target_type,
                   "target_id": args.target_id, "native_coordinates": points,
                   "forbidden_rectangles": forbidden, "touch_margin": args.margin,
                   "reason": args.reason, "authorization_basis": session["authorization"],
                   "observation": observation,
                   "before_image": meta["path"], "after_image": None,
                   "duration_ms": getattr(args, "duration_ms", 0), "input_status": "PLANNED"}
        event(run, **planned)
        with state_edit() as state:
            current = state["runs"][args.run]
            current["input_revision"] += 1
            current["latest_capture"] = None  # Consume before image even if interrupted.
            current["camp_return"] = None
            current["attempts"][key] = attempt
            current["actions"][action_id] = planned
        submitted = "UNKNOWN"
        try:
            control_check()
            _, current_session, _ = get_run(args)
            validate_observation_wait(args, current_session)
            if args.command == "tap":
                adb("shell", "input", "tap", args.x, args.y)
            else:
                adb("shell", "input", "swipe", args.x1, args.y1, args.x2, args.y2, args.duration_ms)
            submitted = "SUBMITTED"
            event(run, **{**planned, "input_status": submitted})
            deadline = time.monotonic() + args.wait_seconds
            while time.monotonic() < deadline:
                control_check()
                time.sleep(min(0.2, max(0, deadline-time.monotonic())))
            after = save_capture(args, "after-" + action_id[:8])
            event(run, action="post_input_capture", action_id=action_id,
                  after_image=after["path"], input_status=submitted)
            with state_edit() as state:
                state["runs"][args.run]["actions"][action_id].update(input_status=submitted, after_image=after["path"])
            return {"action_id": action_id, "input_status": submitted,
                    "verification_status": "UNCONFIRMED", "observation": observation, "after": after}
        except Exception as exc:
            event(run, action=args.command, action_id=action_id, input_status=submitted,
                  error=str(exc), observed_result="UNKNOWN; do not automatically retry")
            with state_edit() as state:
                state["runs"][args.run]["actions"][action_id].update(input_status=submitted, error=str(exc))
                state["sessions"][args.session].update(status="PAUSED", pause_reason=str(exc))
            raise


def bind_identity(args):
    with input_locks():
        state, session, run = get_run(args)
        meta = validate_before(run, args.evidence)
        expected = re.search(r"SERVICE_ID\s*=\s*(\S+)", (ROOT / "AGENTS.md").read_text(encoding="utf-8"))
        if not expected or args.service_id != expected.group(1):
            raise GuardError("ACCOUNT_MISMATCH")
        proof = {"status": "VERIFIED", "service_id": args.service_id,
                 "display_name": args.display_name, "evidence": meta,
                 "verified_at": now(), "verified_by": "caller_visual_review", "reason": args.reason}
        with state_edit() as state:
            state["accounts"][ACCOUNT].update(identity_status="VERIFIED", identity=proof)
            state["devices"][PROFILE].update(binding_status="VERIFIED", last_verified_identity=proof)
        event(run, action="bind_identity", input_status="NOT_SUBMITTED", verification_status="CONFIRMED",
              before_image=meta["path"], reason=args.reason)
        return {"identity_status": "VERIFIED", "account_key": ACCOUNT, "evidence": meta["path"]}


def record(args):
    with input_locks():
        state, session, run = get_run(args, allow_expired=True, allow_paused=True)
        evidence = Path(args.evidence).resolve()
        if not evidence.is_relative_to(run_directory(run)) or not evidence.is_file():
            raise GuardError("Evidence must exist within this run")
        value = {"kind": args.kind, "result": args.result, "reason": args.reason,
                 "evidence": str(evidence), "at": now(), "verified_by": "caller_visual_review"}
        if not args.reason.strip():
            raise GuardError("A concrete verification reason is required")
        if args.kind in ("direction", "lap", "social", "camp"):
            meta = validate_before(run, str(evidence))
            value["input_revision"] = run["input_revision"]
            value["evidence_sha256"] = meta["sha256"]
        with state_edit() as state:
            current = state["runs"][args.run]
            if args.kind == "direction":
                if args.result != "CONFIRMED" or current["completed_laps"] >= LAPS:
                    raise GuardError("Only confirmed unfinished direction stages may be recorded")
                lap = current["completed_laps"] + 1
                stages = [item for item in current["direction_stages"] if item["lap"] == lap]
                direction = getattr(args, "direction", None)
                if len(stages) >= len(DIRECTIONS) or direction != DIRECTIONS[len(stages)]:
                    raise GuardError("Direction stages must be up/down once per lap")
                if not getattr(args, "help_checked", False) or not getattr(args, "candy_checked", False):
                    raise GuardError("Both help and candy bubble inspection must be confirmed")
                boundary = getattr(args, "boundary_basis", None)
                if boundary not in ("two_valid_still_drags", "verified_direct_boundary"):
                    raise GuardError("Reliable boundary evidence basis required")
                value.update(lap=lap, direction=direction, help_checked=True, candy_checked=True,
                             boundary_basis=boundary)
                current["direction_stages"].append(value)
            if args.kind == "lap":
                if args.result != "CONFIRMED" or current["completed_laps"] >= LAPS:
                    raise GuardError("Only four positively verified laps may be recorded")
                lap = current["completed_laps"] + 1
                stages = [item for item in current["direction_stages"] if item["lap"] == lap]
                if [item["direction"] for item in stages] != list(DIRECTIONS):
                    raise GuardError("A lap requires both verified direction stages")
                value["lap"] = lap
                current["lap_evidence"].append(value)
                current["completed_laps"] += 1
            if args.kind == "social" and args.result == "CONFIRMED":
                state["accounts"][ACCOUNT]["last_social_success_at"] = value["at"]
                current["social_result"] = value
                current["camp_return"] = None
            if args.kind == "camp":
                if args.result != "CONFIRMED":
                    raise GuardError("Returned camp must be directly confirmed")
                current["camp_return"] = value
            if args.action_id:
                if args.action_id not in current["actions"]:
                    raise GuardError("Unknown action id")
                current["actions"][args.action_id].update(verification_status=args.result,
                                                        observed_result=args.reason)
            current["progress"].append(value)
        event(run, action="caller_verification", action_id=args.action_id, input_status="NOT_SUBMITTED",
              verification_status=args.result, observed_result=value)
        return value


def run_finish(args):
    with input_locks():
        state, session, run = get_run(args, allow_expired=True, allow_paused=True)
        if args.status == "COMPLETED" and run["purpose"] == "patrol":
            if run["completed_laps"] != LAPS or len(run.get("lap_evidence", [])) != LAPS:
                raise GuardError("Cannot mark COMPLETED without four verified laps")
            for lap in range(1, LAPS + 1):
                stages = [item for item in run.get("direction_stages", []) if item["lap"] == lap]
                if [item["direction"] for item in stages] != list(DIRECTIONS) or any(
                        not item.get("help_checked") or not item.get("candy_checked") for item in stages):
                    raise GuardError("Cannot mark COMPLETED without up/down help/candy checks in every lap")
            if run["social_due"] and not run.get("social_result"):
                raise GuardError("Cannot mark COMPLETED before the due social result")
            camp = run.get("camp_return")
            if not camp or camp["input_revision"] != run["input_revision"]:
                raise GuardError("Cannot mark COMPLETED without a current returned-camp confirmation")
            validate_before(run, camp["evidence"])
        finished = {**run, "status": args.status, "ended_at": now(), "stop_reason": args.reason}
        if run["purpose"] == "patrol":
            finished["completed_at"] = finished["ended_at"] if args.status == "COMPLETED" else None
        atomic_json(run_directory(run) / "manifest.json", finished)
        with state_edit() as state:
            state["runs"][args.run] = finished
            session = state["sessions"][args.session]
            session["active_run"] = None
            if run["purpose"] == "patrol":
                due = ((datetime.fromisoformat(finished["completed_at"]) + timedelta(seconds=5400))
                       .isoformat(timespec="milliseconds")) if args.status == "COMPLETED" else None
                session["next_due_at"] = due
                session["schedule"].update(mode="completion_relative", next_trigger=due)
                session["pending_cycle_run"] = None if args.status == "COMPLETED" else args.run
                if args.status == "COMPLETED":
                    session["last_completed_at"] = finished["completed_at"]
            if args.status == "PAUSED":
                session.update(status="PAUSED", pause_reason=args.reason)
        event(finished, action="run_finish", input_status="NOT_SUBMITTED", observed_result=args.status, reason=args.reason)
        for path in owner_paths():
            if read_json(path).get("owner_token") == args.token:
                path.unlink()
        return {"status": args.status, "completed_laps": run["completed_laps"], "directory": run["directory"],
                "next_due_at": session.get("next_due_at"), "completed_at": finished.get("completed_at")}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--session", required=True)
    init.add_argument("--authorization", required=True)
    init.add_argument("--identity-navigation-authorized", action="store_true")
    sub.add_parser("state")
    start = sub.add_parser("run-start")
    start.add_argument("--session", required=True)
    start.add_argument("--run-id")
    start.add_argument("--purpose", choices=("identity", "patrol"), default="patrol")
    for name in ("migrate-session", "run-resume"):
        c = sub.add_parser(name)
        c.add_argument("--session", required=True)
        c.add_argument("--user-authorization", required=True,
                       help="Exact applicable user instruction; this command does not obtain permission")
        if name == "run-resume":
            c.add_argument("--run", required=True)
    for name in ("capture", "tap", "swipe", "bind-identity", "record", "run-finish"):
        c = sub.add_parser(name)
        c.add_argument("--session", required=True)
        c.add_argument("--run", required=True)
        c.add_argument("--token", required=True)
        if name == "capture":
            c.add_argument("--label", default="frame")
        if name in ("tap", "swipe"):
            c.add_argument("--mode", choices=("camp", "navigation", "identity"), required=True)
            c.add_argument("--before", required=True)
            c.add_argument("--reason", required=True)
            c.add_argument("--screen-state", choices=("CAMP_READY", "KNOWN_INFO_POPUP", "OWN_MENU_FLOW", "SOCIAL_RESULT"), required=True)
            c.add_argument("--target-type", choices=("body", "drop", "navigation", "identity", "cancel", "patrol"), required=True)
            c.add_argument("--target-id", required=True)
            c.add_argument("--forbidden", required=True, help='JSON list of [left,top,right,bottom] in native pixels')
            c.add_argument("--margin", type=int, default=8)
            c.add_argument("--wait-seconds", type=float, default=2)
            c.add_argument("--fast-observe", action="store_true",
                           help="Allow 0.5s observation for authorized camp body/drop taps; not animation completion")
            for coord in (("x", "y") if name == "tap" else ("x1", "y1", "x2", "y2")):
                c.add_argument("--" + coord, type=int, required=True)
            if name == "swipe":
                c.add_argument("--duration-ms", type=int, default=700)
        if name == "bind-identity":
            c.add_argument("--evidence", required=True)
            c.add_argument("--service-id", required=True)
            c.add_argument("--display-name", required=True)
            c.add_argument("--reason", required=True)
        if name == "record":
            c.add_argument("--kind", choices=("action", "direction", "lap", "boundary", "social", "camp", "observation"), required=True)
            c.add_argument("--result", choices=("CONFIRMED", "UNCONFIRMED", "FAILED", "SKIPPED"), required=True)
            c.add_argument("--evidence", required=True)
            c.add_argument("--reason", required=True)
            c.add_argument("--action-id")
            c.add_argument("--direction", choices=DIRECTIONS)
            c.add_argument("--help-checked", action="store_true")
            c.add_argument("--candy-checked", action="store_true")
            c.add_argument("--boundary-basis", choices=("two_valid_still_drags", "verified_direct_boundary"))
        if name == "run-finish":
            c.add_argument("--status", choices=("COMPLETED", "PARTIAL", "SKIPPED", "ABORTED", "FAILED", "PAUSED", "UNCONFIRMED"), required=True)
            c.add_argument("--reason", required=True)
    return p


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    args = parser().parse_args()
    try:
        if args.command == "init":
            result = initialize(args)
        elif args.command == "state":
            result = state_read()
            # Full identity remains only in the required local evidence/state.
            def redact(value):
                if isinstance(value, dict):
                    return {key: (str(item)[:4] + "…" + str(item)[-4:] if key == "service_id" else redact(item)) for key, item in value.items()}
                if isinstance(value, list):
                    return [redact(item) for item in value]
                return value
            result = redact(result)
        elif args.command == "run-start":
            result = run_start(args)
        elif args.command == "migrate-session":
            result = migrate_session(args)
        elif args.command == "run-resume":
            result = run_resume(args)
        elif args.command == "capture":
            with input_locks():
                result = save_capture(args, args.label)
        elif args.command in ("tap", "swipe"):
            result = perform_input(args)
        elif args.command == "bind-identity":
            result = bind_identity(args)
        elif args.command == "record":
            result = record(args)
        else:
            result = run_finish(args)
        print(json.dumps({"ok": True, **result}, ensure_ascii=False, indent=2))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
