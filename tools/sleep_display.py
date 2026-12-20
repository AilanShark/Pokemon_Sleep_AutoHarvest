"""Device display adapter, FullScreen (16:10 landscape) version (2026-12-03).

Pokémon Sleep runs on its own MuMu Android logical display, rotated to
landscape 3840x2400 (ROTATION_90). All world recognisers were calibrated on
the portrait POCO F6 virtual screen; at the farthest camera a landscape world
object is 0.823x that size (Unity keeps the vertical field of view), so the
native frame is enlarged uniformly to the 4666x2916 recognition canvas
(sleep_geometry). Inputs are mapped back (virtual -> native) and sent to the
game's own display (`input -d N`). Two-finger zoom writes raw touch events to
the touchscreen node bound to that display; raw axes are the unrotated
portrait panel, so native (x, y) -> raw (2400 - y, x) (verified live).

The display hosting the game is discovered again at every verification (v17y)
and is never hard-coded (the historical 16 is only history). This module also
reads / applies the landscape initialisation of that display (F.5) and the
`am compat` overrides (F.6). It never touches Display 0 or MuMu settings.
"""
from __future__ import annotations

import re
import time

import cv2
import numpy as np

import patrol_guard as guard
import sleep_geometry as geo

VIRTUAL = geo.VIRTUAL
PACKAGE_ACTIVITY = "jp.pokemon.pokemonsleep/.commonutility.UnityPlayerActivity"
ROTATIONCONTROL_PACKAGE = "org.crape.rotationcontrol"
COMPAT_CHANGES = (310816437, 174042936)


def parse_activity_displays(text, package):
    """Per-display summary of `dumpsys activity activities`.

    {display_id: {"game": bool, "game_visible": bool, "home": bool}}. Only a
    task listed directly under its "Display #N" header (two-space indent)
    counts; the later "recent tasks" dumps repeat tasks with a deeper indent."""
    info = {}
    current = None
    for line in str(text).replace("\r\n", "\n").splitlines():
        header = re.match(r"\s*Display #(\d+)", line)
        if header:
            current = int(header[1])
            info.setdefault(current, {"game": False, "game_visible": False, "home": False})
            continue
        if current is None or not re.match(r"  \* Task\{", line):
            continue
        if re.search(r"A=\d+:" + re.escape(package) + r"\b", line):
            info[current]["game"] = True
            if "visible=true" in line:
                info[current]["game_visible"] = True
        if "type=home" in line:
            info[current]["home"] = True
    return info


def choose_display(info, default_display=None):
    """(display_id, game_bound) for the game, or the launcher when it is not running.

    One game task -> its display; several -> the visible one; none -> the
    profile's default display, else the display showing the emulator desktop."""
    games = sorted(d for d, v in info.items() if v["game"])
    if len(games) > 1:
        visible = [d for d in games if info[d]["game_visible"]]
        if len(visible) == 1:
            games = visible
    if len(games) == 1:
        return games[0], True
    if games:
        raise guard.GuardError(f"DISPLAY_AMBIGUOUS：Pokémon Sleep 同時出現在多個模擬器顯示器 {games}，無法唯一確認")
    if default_display is not None:
        return int(default_display), False
    homes = sorted(d for d, v in info.items() if v["home"])
    if homes:
        return (0 if 0 in homes else homes[0]), False
    raise guard.GuardError("DISPLAY_UNAVAILABLE：Pokémon Sleep 未執行，也找不到模擬器桌面所在的顯示器（可能正在重新啟動）")


# ---- landscape state of one logical display (F.5) --------------------------

def _display_block(dump, did):
    # Use the same exact, unique WMS section as the pre-input check.
    return guard._extract_display_section(dump, did)


def _reject_foreground(line):
    # Keep ConnectionRecovery's existing passive external-app handling.
    seen = re.search(r"([\w.]+/[\w.$]+|NotificationShade|StatusBar|[\w]+Dialog[\w]*)", line)
    raise guard.GuardError("OTHER_APP_FOREGROUND: Pokémon Sleep focus unconfirmed"
                           + (f" (focus={seen[1]})" if seen else " (focus=none)"))


def _verify_setup_window(block):
    # This is a veto on setup, not a substitute for guard.phone_status().
    focus = re.findall(r"\bmCurrentFocus=([^\n\r]*)", block)
    if len(focus) != 1:
        raise guard.GuardError("OTHER_APP_FOREGROUND: Pokémon Sleep display focus unconfirmed")
    if not re.search(r"(?:^|\s)" + re.escape(guard.PACKAGE) + r"/", focus[0]):
        _reject_foreground(focus[0])
    if (not re.search(r"\b(?:mShowingLockscreen|mKeyguardShowing|isKeyguardShowing)=false\b", block)
            or re.search(r"\b(?:mShowingLockscreen|mKeyguardShowing|isKeyguardShowing|mDreamingLockscreen)=true\b", block)):
        raise guard.GuardError("SCREEN_OFF_OR_LOCKED: display unlock unconfirmed")


def _bound_game_task(acts, did):
    """Select the game's own visible root task in this fresh activity dump."""
    text = str(acts).replace("\r\n", "\n")
    info = parse_activity_displays(text, guard.PACKAGE)
    selected, bound = choose_display(info)
    if not bound or selected != did:
        raise guard.GuardError(f"DISPLAY_UNAVAILABLE：遊戲不在原先的可見顯示器 {did}")
    headers = list(re.finditer(r"(?m)^[ \t]*Display #(\d+)\b", text))
    matches = [i for i, h in enumerate(headers) if int(h[1]) == did]
    if len(matches) != 1:
        raise guard.GuardError(f"DISPLAY_AMBIGUOUS：顯示器 {did} 的 Activity 段落不唯一")
    i = matches[0]
    part = text[headers[i].end():headers[i+1].start() if i+1 < len(headers) else None]
    tasks = re.split(r"(?m)(?=^  \* Task\{)", part)[1:]
    # Conflicting foreground evidence only vetoes setup. Never use an
    # Activity line from another task or display to establish WMS focus.
    for task in tasks:
        if not re.search(r"\bvisible=true\b", task.split("\n", 1)[0]):
            continue
        for resumed in re.findall(r"\btopResumedActivity=ActivityRecord\{([^\n}]*)", task):
            if not re.search(r"\s" + re.escape(guard.PACKAGE) + r"/", resumed):
                _reject_foreground(resumed)
    if not info[did]["game_visible"]:
        raise guard.GuardError("OTHER_APP_FOREGROUND: Pokémon Sleep task not visible")
    games = [task for task in tasks if re.search(
        r"\bA=\d+:" + re.escape(guard.PACKAGE) + r"(?=\s|})", task.split("\n", 1)[0])]
    if len(games) != 1:
        raise guard.GuardError(f"DISPLAY_AMBIGUOUS：顯示器 {did} 沒有唯一遊戲工作")
    task = games[0]
    if not re.search(r"\bvisible=true\b", task.split("\n", 1)[0]):
        raise guard.GuardError(f"DISPLAY_UNAVAILABLE：顯示器 {did} 遊戲不可見")
    resumed = re.findall(r"\btopResumedActivity=ActivityRecord\{([^\n}]*)", task)
    if (len(resumed) != 1 or not re.search(
            r"\s" + re.escape(guard.PACKAGE) + r"/", resumed[0])):
        raise guard.GuardError(f"DISPLAY_AMBIGUOUS：顯示器 {did} 遊戲前景不一致")
    return task


def _game_activity_config(acts):
    """Only the resumed game's own history entry can prove landscape."""
    text = str(acts).replace("\r\n", "\n")
    resumed = re.search(r"\btopResumedActivity=ActivityRecord\{(\S+)", text)
    records = re.split(r"(?m)(?=^[ \t]*(?:\* )?(?:Hist\s+#\d+:|Task\{)|^  ResumedActivity:)", text)
    candidates = []
    for entry in records:
        match = re.match(r"\s*(?:\* )?Hist\s+#\d+: ActivityRecord\{(\S+)[^\n}]*\s"
                         + re.escape(guard.PACKAGE) + r"/", entry)
        if match and (not resumed or resumed[1] == match[1]):
            candidates.append(entry)
    if len(candidates) != 1:
        return {}
    chunk = candidates[0][:20000]
    cur = re.search(r"CurrentConfiguration=\{(.*)", chunk)
    out = {}
    if cur:
        line = cur[1]
        out["land"] = bool(re.search(r"\bland\b", line))
        b = re.search(r"mBounds=Rect\((\d+), (\d+) - (\d+), (\d+)\)", line)
        a = re.search(r"mAppBounds=Rect\((\d+), (\d+) - (\d+), (\d+)\)", line)
        r = re.search(r"mDisplayRotation=(ROTATION_\d+)", line)
        out["bounds"] = tuple(int(v) for v in b.groups()) if b else None
        out["app_bounds"] = tuple(int(v) for v in a.groups()) if a else None
        out["display_rotation"] = r[1] if r else None
    req = re.search(r"requestedOrientation=(\S+)", chunk)
    ovr = re.search(r"overrideOrientation=(\S+)", chunk)
    out["requested_orientation"] = req[1] if req else None
    out["override_orientation"] = ovr[1] if ovr else None
    return out


def read_landscape_state(did, *, adb=None):
    """Read-only snapshot of display ``did`` and the game activity on it."""
    run = adb or guard.adb
    did = int(did)
    state = {"display": did}
    size = run("shell", "wm", "size", "-d", str(did), timeout=10)
    phys = re.search(r"Physical size:\s*(\d+x\d+)", size)
    over = re.search(r"Override size:\s*(\d+x\d+)", size)
    state["physical_size"] = phys[1] if phys else None
    state["override_size"] = over[1] if over else None
    state["user_rotation"] = run("shell", "wm", "user-rotation", "-d", str(did), timeout=10).strip()
    state["ignore_orientation"] = run("shell", "wm", "get-ignore-orientation-request", "-d", str(did), timeout=10).strip()
    state["fixed_to_user_rotation"] = run("shell", "wm", "fixed-to-user-rotation", "-d", str(did), timeout=10).strip()
    block = _display_block(run("shell", "dumpsys", "window", "displays", timeout=15), did)
    cur = re.search(r"\bcur=(\d+)x(\d+)", block)
    app = re.search(r"\bapp=(\d+)x(\d+)", block)
    rot = re.search(r"\bmRotation=(\d+)", block)
    state["cur"] = f"{cur[1]}x{cur[2]}" if cur else None
    state["app"] = f"{app[1]}x{app[2]}" if app else None
    state["rotation"] = int(rot[1]) if rot else None
    acts = run("shell", "dumpsys", "activity", "activities", timeout=15)
    selected, bound = choose_display(parse_activity_displays(acts, guard.PACKAGE))
    if not bound or selected != did:
        raise guard.GuardError(f"DISPLAY_UNAVAILABLE：遊戲不在原來的顯示器 {did}")
    _verify_setup_window(block)
    task = _bound_game_task(acts, did)
    state["activity"] = _game_activity_config(task)
    # A partial or e.g. freshly detached display is not a known mismatch.
    # Do not use the setup commands to probe what belongs to a stale id.
    if (not display_size(state) or not state["physical_size"]
            or not re.fullmatch(r"Physical size:\s*\d+x\d+(?:\s+Override size:\s*\d+x\d+)?", size.strip())
            or not re.fullmatch(r"(?:free(?: [0-3])?|lock [0-3])", state["user_rotation"])
            or not re.fullmatch(rf"ignoreOrientationRequest (?:true|false) for displayId={did}", state["ignore_orientation"])
            or state["fixed_to_user_rotation"] not in {"default", "enabled", "disabled"}
            or not cur or min(int(cur[1]), int(cur[2])) <= 0 or state["rotation"] not in range(4)):
        raise guard.GuardError(f"LANDSCAPE_UNVERIFIED：顯示器 {did} 原始方向或顯示狀態未核實，不送設定")
    activity = state["activity"]
    if not activity.get("bounds") or not activity.get("app_bounds"):
        raise guard.GuardError(f"LANDSCAPE_UNVERIFIED：顯示器 {did} 遊戲 Activity 設定不完整，不送設定")
    return state


def display_size(state):
    value=state.get("override_size") or state.get("physical_size") or ""
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*",value):
        return None
    size=tuple(map(int,value.split("x")))
    if geo.landscape_size(size):
        return size
    size=size[::-1]
    return size if geo.landscape_size(size) else None


def required_rotation(state):
    raw=state.get("override_size") or state["physical_size"]
    w,h=map(int,raw.split("x"))
    return 0 if w>h else 1


def landscape_problems(state, require_activity=True):
    """List of reasons the display is not at the F.1 baseline (empty = OK)."""
    problems = []
    size=display_size(state)
    if not size:
        return ["遊戲邏輯顯示器須為 16:10"]
    rotation=required_rotation(state)
    if state.get("user_rotation")!=f"lock {rotation}":
        problems.append(f"旋轉鎖定為「{state.get('user_rotation')}」（預期 lock {rotation}）")
    if "true" not in str(state.get("ignore_orientation")).lower():
        problems.append(f"Ignore Orientation Request 為「{state.get('ignore_orientation')}」（預期 true）")
    if "enabled" not in str(state.get("fixed_to_user_rotation")).lower():
        problems.append(f"Fixed to User Rotation 為「{state.get('fixed_to_user_rotation')}」（預期 enabled）")
    want = f"{size[0]}x{size[1]}"
    if state.get("cur") != want:
        problems.append(f"邏輯顯示器目前尺寸 {state.get('cur')}（預期 {want}）")
    if state.get("rotation") != rotation:
        problems.append(f"顯示器旋轉 {state.get('rotation')}（預期 {rotation}）")
    if require_activity:
        act = state.get("activity") or {}
        full = (0, 0, *size)
        if not act:
            problems.append("找不到遊戲 Activity 的設定")
        else:
            if not act.get("land"):
                problems.append("遊戲 CurrentConfiguration 不是橫向（land）")
            if act.get("bounds") != full or act.get("app_bounds") != full:
                problems.append(f"遊戲 mBounds／mAppBounds 為 {act.get('bounds')}／{act.get('app_bounds')}（預期 {full}）")
    return problems


def apply_landscape(did, *, adb=None, log=print, rotation=1):
    """F.5 commands on the game's own display (never Display 0)."""
    run = adb or guard.adb
    did = int(did)
    if did == 0:
        raise guard.GuardError("DISPLAY0_FORBIDDEN：遊戲在 Display 0，依規則不得修改 Display 0 的顯示設定")
    commands = (
                ("wm", "set-ignore-orientation-request", "-d", str(did), "true"),
                ("wm", "fixed-to-user-rotation", "-d", str(did), "enabled"),
                ("wm", "user-rotation", "-d", str(did), "lock", str(rotation)))
    done = []
    for cmd in commands:
        # The game may move while wm is reconfiguring a display. Re-check
        # the live owner immediately before every write, including the first.
        _bound_game_task(run("shell", "dumpsys", "activity", "activities", timeout=15), did)
        out = run("shell", *cmd, timeout=15)
        done.append({"cmd": " ".join(cmd), "out": str(out).strip()[:200]})
        log(f"橫向初始化：adb shell {' '.join(cmd)}")
    return done


def compat_state(*, adb=None):
    """{change_id: True/False/None} for the game's package override."""
    run = adb or guard.adb
    text = run("shell", "dumpsys", "platform_compat", timeout=20)
    out = {}
    for change in COMPAT_CHANGES:
        m = re.search(r"ChangeId\(" + str(change) + r";[^\n]*", text)
        if not m:
            out[change] = None
            continue
        po = re.search(r"packageOverrides=\{([^}]*)\}", m[0])
        val = None
        if po:
            entry = re.search(re.escape(guard.PACKAGE) + r"=(true|false)", po[1])
            val = (entry[1] == "true") if entry else False
        out[change] = val
    return out


def ensure_compat(*, adb=None, log=print):
    """F.6: enable the two compat overrides when they are not enabled.
    Returns a record of what was found and done (never repeated per patrol)."""
    run = adb or guard.adb
    before = compat_state(adb=run)
    actions = []
    for change, value in before.items():
        if value is not True:
            out = run("shell", "am", "compat", "enable", str(change), guard.PACKAGE, timeout=15)
            actions.append({"change": change, "out": str(out).strip()[:200]})
            log(f"相容性覆寫 {change} 未啟用（{value}），已執行 am compat enable")
    after = compat_state(adb=run) if actions else before
    return {"before": before, "after": after, "actions": actions}


def stop_rotationcontrol_if_running(*, adb=None, log=print):
    """F.6: the third-party rotation app is not relied upon; stop it if running."""
    run = adb or guard.adb
    try:
        pids = run("shell", f"pidof {ROTATIONCONTROL_PACKAGE} || true", timeout=8).split()
    except guard.GuardError:
        return None
    if not [p for p in pids if p.isdecimal()]:
        return False
    run("shell", "am", "force-stop", ROTATIONCONTROL_PACKAGE, timeout=10)
    log(f"{ROTATIONCONTROL_PACKAGE} 正在執行，已 force-stop（不解除安裝）")
    return True


class DisplayAdapter:
    def __init__(self, profile):
        self.profile = profile
        g = profile.get("screen_geometry") or {"width": geo.NATIVE_SCREEN[0], "height": geo.NATIVE_SCREEN[1]}
        self.native = (int(g["width"]), int(g["height"]))
        self.actual=self.native
        self.native=geo.NATIVE_SCREEN
        if not geo.landscape_size(self.actual):
            raise guard.GuardError(f"PROFILE_GEOMETRY：FullScreen 版只支援 16:10 橫向，"
                                   f"設定檔為 {self.actual}")
        self.virtual = True
        self.landscape = True
        self.hidden_rows = False        # every native row is inside the virtual canvas
        self.scale = geo.VIRTUAL_SCALE[0]
        self.scaled_h = geo.VIRTUAL[1]
        self.bands = [(0, geo.VIRTUAL[1], 0)]
        self.multi_display = bool(profile.get("multi_display", True))
        self.android_display = None
        self.sf_display = None
        self.touch_device = None
        self.touch_rotation = None
        self.raw_size = self.actual[::-1]
        self.game_bound = not self.multi_display
        self.previous_display = None

    # ---- discovery (read-only ADB) ---------------------------------------
    def discover(self):
        """Find the Android display hosting Pokémon Sleep, its SurfaceFlinger id
        and the touchscreen node bound to it (re-run at every verification)."""
        acts = guard.adb("shell", "dumpsys", "activity", "activities", timeout=15)
        did, game_bound = choose_display(parse_activity_displays(acts, guard.PACKAGE),
                                         self.profile.get("default_display"))
        dump = guard.adb("shell", "dumpsys", "display", timeout=15).replace("\r\n", "\n")
        sf = None
        for block in re.split(r"mBaseDisplayInfo=", dump):
            if re.search(r"\bdisplayId " + str(did) + r",", block):
                m = re.search(r'uniqueId "local:(\d+)"', block)
                if m:
                    sf = m[1]
                    break
        if not sf and game_bound:
            raise guard.GuardError(f"DISPLAY_UNAVAILABLE：找不到顯示器 {did} 的截圖編號")
        inp = guard.adb("shell", "dumpsys", "input", timeout=15).replace("\r\n", "\n")
        paths = {int(m[1]): m[2] for m in re.finditer(r"(?m)^\s+(\d+): [^\n]*\n(?:[^\n]*\n){0,3}?\s+Path: (/dev/input/event\d+)", inp)}
        touch, orientation = None, None
        for m in re.finditer(r"(?ms)^\s{2}Device \d+: [^\n]*Touchscreen\n\s+EventHub Devices: \[ (\d+) \](.*?)(?=^\s{2}Device \d+:|\Z)", inp):
            vp = re.search(r"Viewport INTERNAL: displayId=" + str(did) + r",[^\n]*?orientation=(\d+)", m[2])
            if vp:
                touch = paths.get(int(m[1]))
                orientation = int(vp[1])
                axes=[re.search(r"(?m)^\s*"+axis+r": min=0, max=(\d+)",m[2]) for axis in ("X","Y")]
                self.axes=tuple(int(x[1]) for x in axes) if all(axes) else None
                break
        if not touch and game_bound:
            raise guard.GuardError(f"DISPLAY_UNAVAILABLE：找不到顯示器 {did} 的觸控裝置")
        if self.android_display is not None and self.android_display != did:
            self.previous_display = self.android_display
        self.android_display, self.sf_display, self.touch_device = did, sf, touch
        self.touch_rotation = orientation
        self.game_bound = game_bound
        guard.DISPLAY_ID = did
        guard.LAUNCHER_BOUND = not game_bound

    # ---- capture ------------------------------------------------------------
    def screencap_args(self):
        return ["-d", self.sf_display] if self.sf_display else []

    def to_virtual(self, native):
        if native.shape[1] == geo.VIRTUAL[0] and native.shape[0] == geo.VIRTUAL[1]:
            return native
        return cv2.resize(native, geo.VIRTUAL, interpolation=cv2.INTER_LINEAR)

    # ---- input --------------------------------------------------------------
    def band_of(self, y):
        return self.bands[0] if 0 <= y < geo.VIRTUAL[1] else None

    def to_native(self, point):
        x, y = int(point[0]), int(point[1])
        if not (0 <= x < geo.VIRTUAL[0] and 0 <= y < geo.VIRTUAL[1]):
            raise guard.GuardError(f"COORDINATE_INVALID：虛擬座標 {point} 不在遊戲畫面範圍")
        return geo.to_native((x, y))

    def to_native_path(self, points):
        return [self.to_native(p) for p in points]

    def input_args(self):
        return ["-d", str(self.android_display)] if self.android_display is not None else []

    def raw(self, point):
        rotation = geo.ROTATION if self.touch_rotation is None else self.touch_rotation
        if not self.raw_size:
            raise guard.GuardError("COORDINATE_INVALID：觸控原始軸未核實")
        if rotation!=getattr(self,"rotation",1):
            raise guard.GuardError("COORDINATE_INVALID：觸控方向已變動")
        if rotation==0:
            return geo.device_point(point,self.raw_size)
        return geo.raw_touch(geo.device_point(point,self.raw_size[::-1]), rotation, self.raw_size)

    def pinch_frames(self, start, end, steps=14, native=False):
        """Binary input_event frames (struct timeval + type/code/value, 24 bytes
        each on this 64-bit guest) for one two-pointer gesture, written with
        `dd` in event-sized blocks (~0.9 s for the whole gesture)."""
        if not self.touch_device:
            return None
        import struct
        if native:
            for p in (*start, *end):
                if not (0 <= p[0] < self.native[0] and 0 <= p[1] < self.native[1]):
                    raise guard.GuardError(f"COORDINATE_INVALID：原生座標 {p} 不在遊戲畫面範圍")
            (a0, b0), (a1, b1) = (tuple(start[0]), tuple(end[0])), (tuple(start[1]), tuple(end[1]))
        else:
            (a0, b0), (a1, b1) = self.to_native_path([start[0], end[0]]), self.to_native_path([start[1], end[1]])
        for p in (a0, b0, a1, b1):
            if geo.in_hud_native(p):
                raise guard.GuardError(f"COORDINATE_INVALID：雙指手勢經過介面列 {p}")

        def ev(t, c, v):
            return struct.pack("<qqHHi", 0, 0, t, c, v)
        frames = []
        for k in range(steps + 1):
            f = k / steps
            p = self.raw([round(a0[i] + (b0[i] - a0[i]) * f) for i in (0, 1)])
            q = self.raw([round(a1[i] + (b1[i] - a1[i]) * f) for i in (0, 1)])
            frames.append(ev(3, 47, 0) + (ev(3, 57, 9101) if k == 0 else b"") + ev(3, 53, p[0]) + ev(3, 54, p[1])
                          + ev(3, 47, 1) + (ev(3, 57, 9102) if k == 0 else b"") + ev(3, 53, q[0]) + ev(3, 54, q[1])
                          + (ev(1, 325, 1) if k == 0 else b"") + ev(0, 0, 0))
        frames.append(ev(3, 47, 0) + ev(3, 57, -1) + ev(3, 47, 1) + ev(3, 57, -1) + ev(1, 325, 0) + ev(0, 0, 0))
        return frames

    def pinch_command(self, remote, frames):
        offset, parts = 0, []
        for chunk in frames:
            parts.append(f"dd if={remote} of={self.touch_device} bs=24 skip={offset // 24} count={len(chunk) // 24} "
                         f"2>/dev/null; sleep 0.016")
            offset += len(chunk)
        return "; ".join(parts)

    def pinch_release(self):
        dev = self.touch_device
        return "; ".join(f"sendevent {dev} {t} {c} {v}" for t, c, v in
                         ((3, 47, 0), (3, 57, -1), (3, 47, 1), (3, 57, -1), (1, 325, 0), (0, 0, 0)))

    # ---- landscape initialisation (F.3 step 2 / F.5) -------------------------
    def ensure_landscape(self, *, log=print, apply=True):
        """Read the game display; apply the F.5 commands only when it is not at
        the baseline (never Display 0); re-read and return a record. Raises
        LANDSCAPE_UNVERIFIED when the display still is not landscape."""
        if self.android_display is None or not self.game_bound:
            return {"skipped": "遊戲未執行（目前綁定模擬器桌面），開啟遊戲後再初始化"}
        did = self.android_display
        before = read_landscape_state(did)
        problems = landscape_problems(before)
        record = {"display": did, "before": before, "problems_before": problems, "applied": []}
        if problems and apply:
            # The activity part can lag one frame after a relaunch; only the
            # display settings themselves decide whether commands are needed.
            settings = landscape_problems(before, require_activity=False)
            if settings:
                rotation=required_rotation(before)
                if rotation==0 and (self.touch_rotation!=0 or before["rotation"]!=0
                        or before["cur"]!="%dx%d"%display_size(before)):
                    raise guard.GuardError("LANDSCAPE_UNVERIFIED：原生橫向軸與視窗不一致，拒絕設定")
                record["applied"] = apply_landscape(did, log=log, rotation=rotation)
                time.sleep(1.5)
            else:
                time.sleep(1.0)
            after = read_landscape_state(did)
            record["after"] = after
            problems = landscape_problems(after)
        record["problems_after"] = problems
        if problems:
            raise guard.GuardError("LANDSCAPE_UNVERIFIED：遊戲顯示器 {} 未達橫向基準（{}）".format(did, "；".join(problems)))
        verified=record.get("after",before)
        self.actual=display_size(verified)
        self.rotation=required_rotation(verified)
        if self.rotation==0 and self.touch_rotation!=0:
            raise guard.GuardError("LANDSCAPE_UNVERIFIED：原生橫向觸控方向未核實")
        self.raw_size=getattr(self,"axes",None) or ((self.actual[::-1] if self.rotation else self.actual) if
            (record.get("after",before).get("override_size") in (None,record.get("after",before)["physical_size"])) else None)
        if self.raw_size and not geo.landscape_size(self.raw_size[::-1] if self.rotation else self.raw_size):
            self.raw_size=None
        return record
