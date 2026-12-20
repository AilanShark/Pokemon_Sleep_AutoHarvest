"""Recover the current ADB game session on the same device. Timers use the host monotonic clock."""
import re
import subprocess
import sys
import time

import patrol_guard as guard


# Android draws the pulled-down notification shade / quick settings in its own
# system window. Opening it needs a touch on the status-bar strip (y < 124 on
# the POCO F6), which patrol input never uses (ACTION_RECT starts at y=590).
# A heads-up banner alone never took focus (11 banners, 2026-11-25). While the
# shade has input focus the game stays the focused app underneath.
SYSTEM_OVERLAY_FOCUS = re.compile(r"\b(NotificationShade|StatusBar\d*)\b")
SYSTEM_OVERLAY_WAIT_SECONDS = 120.0
SYSTEM_OVERLAY_POLL_SECONDS = 2.0


def overlay_over_game():
    """Name of a system shade focused over the still-focused, unlocked game, else None.

    Read-only `dumpsys window`. Another app, the launcher, a lock screen or a
    missing field all return None, so those keep the original stop."""
    window = guard.window_dump(timeout=8)
    focus = re.findall(r"mCurrentFocus=([^\r\n]+)", window)
    app = re.findall(r"mFocusedApp=([^\r\n]+)", window)
    locks = re.findall(r"(?:mShowingLockscreen|mKeyguardShowing|isKeyguardShowing|mDreamingLockscreen)=(true|false)", window)
    if not focus or not app or not locks or "true" in locks:
        return None
    overlay = SYSTEM_OVERLAY_FOCUS.search(focus[0])
    if not overlay or not re.search(r"\b" + re.escape(guard.PACKAGE) + r"/", app[0]):
        return None
    return overlay[1]


# Another app or a system alarm (e.g. com.miui.notes TodoAlarmAlertActivity at
# 2026-11-25 23:00) holding the foreground: wait passively (status queries only,
# no capture, no input, never pull focus back) for someone to close it.
OTHER_APP_WAIT_SECONDS = 1800.0
OTHER_APP_POLL_SECONDS = 5.0
# After a host suspend/resume or a USB re-enumeration the first adb commands can
# time out. 2026-11-25 23:50 (cmd-231932): all three status queries timed out
# right after Windows resumed from S3, which used to end the run as
# PHONE_STATUS_FAILED. Re-verify the same serial for up to about a minute.
RECONNECT_DELAYS = (1, 2, 4, 6, 10, 15, 20)


def transport_lost(error):
    if isinstance(error, subprocess.TimeoutExpired):
        return True
    text = str(error)
    if text.startswith("PHONE_STATUS_FAILED") and re.search(r"timed out after", text):
        return True
    return bool(re.search(r"DEVICE_(?:UNAVAILABLE|DISCONNECTED)|device(?: '[^']+')? (?:offline|not found)"
                          r"|no devices/emulators found|transport (?:closed|error)", text, re.I))


def display_lost(error):
    """v17y: the game's emulator display vanished, changed or is not known yet."""
    return bool(re.search(r"DISPLAY_(?:UNAVAILABLE|AMBIGUOUS)|找不到遊戲顯示器", str(error)))


def _display_args():
    """`am start --display N` only for a known, non-default game display.

    While the game is not running (LAUNCHER_BOUND) the launch goes to the
    default display like a tap on the desktop icon; MuMu then places the game
    on its own display, which the next discovery finds."""
    did = guard.DISPLAY_ID
    if did in (None, 0) or getattr(guard, "LAUNCHER_BOUND", False):
        return []
    return ["--display", str(did)]


# v17y (2026-12-02 01:55): the emulator's Android framework (system_server)
# crashed and restarted, closing the game and its display 2. Re-discover the
# displays for about 100 s (no input), relaunch from the desktop when it is in
# front, and never reuse the old display id.
DISPLAY_REMATCH_DELAYS = (2, 3, 5, 5, 10, 10, 15, 15, 20, 20)
# v17y: game is its display's focused app but no window has focus (still
# starting, or "Application Not Responding"): wait about a minute, then the
# bounded game-level force-stop + relaunch (same budget as GAME_FROZEN).
UNRESPONSIVE_DELAYS = (3, 5, 7, 10, 15, 20)


def graphics_service_missing():
    """True when the emulator's SurfaceFlinger service is not registered.

    2026-12-02 12:09: after the 01:55 system_server crash the SurfaceFlinger
    process kept running but `service check SurfaceFlinger` answered "not
    found"; every new app (the game) waited for it and hung at its splash
    screen (ANR) and every screencap timed out. Only restarting the emulator
    clears it, which this program may not do (three-layer rule)."""
    try:
        out = guard.adb("shell", "service", "check", "SurfaceFlinger", timeout=8)
    except (guard.GuardError, subprocess.SubprocessError, OSError):
        return False
    return "not found" in str(out).lower()


def emulator_graphics_error():
    return guard.GuardError("EMULATOR_GRAPHICS_UNAVAILABLE：模擬器的 SurfaceFlinger 服務已不存在（Android 系統服務重啟後"
                            "未恢復），新開的遊戲無法顯示、截圖失敗；需要重新啟動模擬器。依三層權限，程式不關閉或重啟模擬器")


def exit_record(report):
    """Most recent exit of the main game process, ignoring service processes."""
    for block in re.split(r"ApplicationExitInfo\s*#\d+\s*:", report)[1:]:
        process = re.search(r"\bprocess(?:Name)?=(\S+)", block)
        pid = re.search(r"\bpid=(\d+)", block)
        reason = re.search(r"\breason=(\d+)", block)
        if process and process[1] == guard.PACKAGE and pid and reason:
            return int(pid[1]), int(reason[1])
    return None


GAME_ACTIVITY = "jp.pokemon.pokemonsleep/.commonutility.UnityPlayerActivity"


def _start_target(user):
    """`am start` target for the game (FullScreen F.6, 2026-12-03 user rule).

    Always the explicit Activity `-n jp.pokemon.pokemonsleep/.commonutility.
    UnityPlayerActivity` (never `monkey`, which resets the landscape rotation
    lock). The launcher activity is resolved first only to confirm it is still
    that component; a different resolved component is used instead and logged."""
    try:
        resolved = guard.adb("shell","cmd","package","resolve-activity","--brief","--user",user,
                             "-a","android.intent.action.MAIN","-c","android.intent.category.LAUNCHER",
                             guard.PACKAGE,timeout=10)
    except (guard.GuardError, subprocess.SubprocessError):
        resolved = ""
    component = next((s.strip() for s in reversed(str(resolved).splitlines())
                      if re.fullmatch(re.escape(guard.PACKAGE) + r"/[\w.$]+", s.strip())), "")
    full = guard.PACKAGE + "/" + guard.PACKAGE + ".commonutility.UnityPlayerActivity"
    if component and component not in (GAME_ACTIVITY, full):
        print(f"注意：遊戲啟動元件已變為 {component}（規格為 {GAME_ACTIVITY}），改用解析到的元件", flush=True)
        return ["-n", component]
    return ["-n", GAME_ACTIVITY]


def _pids():
    # pidof normally exits with status 1 when no such process exists.
    raw = guard.adb("shell", f"pidof {guard.PACKAGE} || true", timeout=4)
    return {int(v) for v in raw.split() if v.isdecimal()}


# v14 (2026-11-28, user-approved): automatic game restart and return to camp.
# * GAME_FROZEN (the capture watch saw identical game frames for >= 180 s):
#   force-stop + relaunch, at most FORCE_RESTART_LIMIT per rolling hour.
# * The emulator launcher is in front (game exited, or sent to background):
#   relaunch the game. If its process is still alive someone may have pressed
#   Home, so the unchanged fixed 120-second manual wait runs first.
#   At most LAUNCH_LIMIT launches per rolling hour.
# Beyond the limits the original stop path (auto-resume / Reset / safe stop)
# applies; nothing retries forever.
FORCE_RESTART_LIMIT = 2
LAUNCH_LIMIT = 3
RESTART_WINDOW_SECONDS = 3600.0


class ConnectionRecovery:
    def __init__(self, phone, verify, clock=time.monotonic):
        self.phone, self.verify = phone, verify
        self.pid = self.baseline = None
        self.last_launch = float("-inf")
        self.clock = clock
        self.force_restarts = []
        self.launches = []
        # The input lock serializes reservations across startup, patrol and Reset.
        profile = getattr(phone, "profile", {})
        identifier = profile.get("profile_id") if isinstance(profile, dict) else None
        self.budget_path = (guard.DATA / "state" / ("game-restart-" + guard.safe_id(identifier) + ".json")
                            if identifier else None)

    def _reserve(self, kind, limit):
        """Persist before game-level actions. Never reset the rolling window on process restart."""
        phone = self.phone
        phone.controls.poll()
        if not phone.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：重開前未取得完整控制權")
        if self.budget_path is None:
            return True
        path = self.budget_path
        now = time.time()
        try:
            try:
                data = guard.read_json(path)
            except FileNotFoundError:
                data = {"launch": [], "force": []}
            if set(data) != {"launch", "force"}:
                raise ValueError("欄位不符")
            for key, seq in data.items():
                if not isinstance(seq, list) or any(type(t) not in (int, float) or not 0 < t <= now for t in seq):
                    raise ValueError("時間紀錄無效")
                data[key] = [t for t in seq if now-t < RESTART_WINDOW_SECONDS]
            if len(data[kind]) >= limit:
                phone.record(f"遊戲重開 {kind} 達限，冷卻 {RESTART_WINDOW_SECONDS-(now-min(data[kind])):.0f} 秒，保留監督")
                return False
            data[kind].append(now)
            guard.atomic_json(path, data)
        except (ValueError, OSError, TypeError) as exc:
            raise guard.GuardError(f"GAME_BUDGET_UNVERIFIED：遊戲重開紀錄未核實 {exc}") from exc
        phone.controls.poll()
        return True

    def arm(self):
        """Remember the living PID before a possible crash, under the input locks."""
        self.pid = self.baseline = None
        try:
            pids = _pids()
            if len(pids) == 1:
                self.baseline = exit_record(guard.adb("shell","dumpsys","activity","exit-info",guard.PACKAGE,timeout=5))
                self.pid = pids.pop()
        except (guard.GuardError, subprocess.TimeoutExpired):
            # Older Android builds may not expose exit info. Normal patrol still works.
            return

    def recover(self, error):
        phone = self.phone
        if not phone.owns_input:
            return None
        if (transport_lost(error) or "OTHER_APP_FOREGROUND" in str(error)) and phone.frames:
            path = phone.evidence(phone.frames[-1][0], "last-game-frame-before-interruption")
            phone.record(f"恢復前最後一張遊戲畫面 {path}")
        if transport_lost(error):
            phone.record("USB／ADB 連線中斷或逾時（可能是電腦睡眠後恢復），停止觸控，等待同一台裝置重新回應："
                         + str(error)[:200])
            for delay in RECONNECT_DELAYS:
                phone.wait(delay)
                try:
                    self.verify()
                except (guard.GuardError, subprocess.SubprocessError) as retry:
                    if transport_lost(retry):
                        continue
                    if display_lost(retry):
                        return self._rematch_display(retry)
                    if "OTHER_APP_FOREGROUND" in str(retry):
                        return self._restart_if_crashed() or self._relaunch_from_launcher()
                    raise
                phone.record("已重新核對同一台裝置及遊戲前景，接續原進度")
                return "USB_RECONNECTED"
            return None
        if "OTHER_APP_FOREGROUND" in str(error):
            # A known external store or account screen must use the passive
            # return route even when it closes before the first probe.
            self._external_app_rules(error)
            if re.search(r"focus=(?:com\.android\.vending|com\.google\.android\.gms)/", str(error)):
                return self._await_foreground_return(error)
            # A Unity activity transition can briefly report no focused window.
            phone.wait(0.45)
            try:
                self.verify()
            except guard.GuardError as retry:
                if "OTHER_APP_FOREGROUND" not in str(retry):
                    raise
            else:
                return "GAME_FOCUS_RESTORED"
            if "(focus=none)" in str(error):
                stuck = self._await_unresponsive_game()
                if stuck:
                    return stuck
            overlay = self._await_overlay()
            if overlay:
                return overlay
            try:
                restarted = self._restart_if_crashed()
            except guard.GuardError as exc:
                # v16e (2026-11-29 11:03): another app (a Google account prompt)
                # in front made the crash check's launcher query raise, which
                # skipped the passive wait below and stopped the run at once.
                if "OTHER_APP_FOREGROUND" not in str(exc):
                    raise
                restarted = None
            if restarted:
                return restarted
            relaunched = self._relaunch_from_launcher()
            if relaunched:
                return relaunched
            return self._await_foreground_return(error)
        if str(error).startswith("GAME_FROZEN"):
            return self._force_restart(str(error))
        if display_lost(error):
            # v16 (user 2026-11-28): the game window vanished: treat it as "back
            # at the emulator desktop" and relaunch instead of spending a Reset.
            # v17y: the old loop kept querying the vanished display 2 and never
            # relaunched; re-discover first (see _rematch_display).
            return self._rematch_display(error)
        return None

    # ---- v17y: game focused but no focused window (starting / not responding) --
    def _game_holds_display(self):
        """True when Pokémon Sleep is the focused app of its display while no
        window there has input focus (read-only `dumpsys window displays`)."""
        try:
            window = guard.window_dump(timeout=10)
        except (guard.GuardError, subprocess.SubprocessError):
            return False
        focus = re.findall(r"mCurrentFocus=([^\r\n]+)", window)
        app = re.findall(r"mFocusedApp=([^\r\n]+)", window)
        return bool(focus and app and focus[0].strip() == "null"
                    and re.search(r"\b" + re.escape(guard.PACKAGE) + r"/", app[0]))

    def _await_unresponsive_game(self):
        """Game launched but never got window focus: wait about a minute (no
        input), then the bounded force-stop + relaunch. An emulator whose
        SurfaceFlinger service vanished stops with a clear reason instead."""
        phone = self.phone
        if not self._game_holds_display():
            return None
        message = (f"Pokémon Sleep 是顯示器 {guard.DISPLAY_ID} 的焦點 App，但沒有視窗取得焦點（啟動中或沒有回應）；"
                   f"不送輸入，最多等待約 {sum(UNRESPONSIVE_DELAYS):.0f} 秒")
        phone.record(message)
        print(message, flush=True)
        for delay in UNRESPONSIVE_DELAYS:
            phone.wait(delay)
            try:
                self.verify()
            except guard.GuardError as retry:
                if "OTHER_APP_FOREGROUND" not in str(retry) and not display_lost(retry):
                    raise
                if "(focus=none)" in str(retry) and self._game_holds_display():
                    continue
                return None          # something else is in front now: original rules
            phone.record("遊戲已取得視窗焦點，接續原進度")
            return "GAME_FOCUS_RESTORED"
        if graphics_service_missing():
            phone.record("模擬器的 SurfaceFlinger 服務不存在，強制重開遊戲也無法恢復，停止並請使用者重新啟動模擬器")
            raise emulator_graphics_error()
        return self._force_restart("GAME_NOT_RESPONDING：遊戲取得焦點 App 但沒有視窗焦點超過 1 分鐘")

    # ---- v17y: dynamic display re-match ----------------------------------------
    def _launcher_focused(self):
        """True: the emulator desktop is focused; False: another app; None: unknown."""
        try:
            _, launcher = self._launcher()
            if not launcher:
                return None
            state = guard.phone_status(launcher, require_hold=False)
        except guard.GuardError as exc:
            return False if "OTHER_APP_FOREGROUND" in str(exc) else None
        except (subprocess.SubprocessError, OSError, KeyError, TypeError):
            return None
        return bool(isinstance(state, dict) and launcher in str(state.get("focus_line", "")))

    def _rematch_display(self, error):
        """Find the game's display again (no input, bounded) instead of stopping.

        Every attempt re-runs the full device/display verification, which binds
        to the game's current display or, while the game is not running, to the
        launcher's display. Game focused again -> DISPLAY_REMATCHED; desktop in
        front -> the bounded relaunch; another app in front -> the original
        other-app rules (passive wait, never pull focus)."""
        phone = self.phone
        if phone.frames:
            path = phone.evidence(phone.frames[-1][0], "last-game-frame-before-display-lost")
            phone.record(f"顯示器變動前最後一張遊戲畫面 {path}")
        message = (f"遊戲所在的模擬器顯示器消失或改變（{str(error)[:160]}）；停止觸控，"
                   f"最多約 {sum(DISPLAY_REMATCH_DELAYS):.0f} 秒內重新探索顯示器，不沿用舊的顯示器編號")
        phone.record(message)
        print(message, flush=True)
        for delay in DISPLAY_REMATCH_DELAYS:
            phone.wait(delay)
            try:
                self.verify()
            except (guard.GuardError, subprocess.SubprocessError) as retry:
                text = str(retry)
                if "OTHER_APP_FOREGROUND" in text:
                    relaunched = self._relaunch_from_launcher()
                    if relaunched:
                        return relaunched
                    if self._launcher_focused() is False:
                        return self.recover(retry)   # a real other app: original passive rules
                    continue                         # desktop still starting / launch budget used
                if display_lost(retry) or transport_lost(retry):
                    continue
                raise
            phone.record(f"已重新匹配遊戲顯示器 {guard.DISPLAY_ID}，遊戲仍在前景，接續原進度")
            return "DISPLAY_REMATCHED"
        phone.record("重新探索顯示器的時間已用完，交由自動續作／Reset 處理")
        return None

    # ---- v16g: user rules for specific foreground apps ------------------------
    def _external_app_rules(self, error):
        """External pages require human attention. Never forge a user pause."""
        phone = self.phone
        match = re.search(r"focus=([\w.]+)/", str(error))
        focus = match[1] if match else ""
        if focus == "com.android.vending":
            phone.record("Play 商店在前景，等待人工更新及返回遊戲，不觸控")
        if focus == "com.google.android.gms":
            phone.record("Google 帳號／安全提示在前景，等待人工處理及返回遊戲，不觸控")

    # ---- v14 helpers ---------------------------------------------------------
    def _budget(self, used, limit):
        now = self.clock()
        used[:] = [t for t in used if now - t < RESTART_WINDOW_SECONDS]
        return len(used) < limit

    def _launcher(self):
        user = self.phone.profile["android_user_or_profile"][1:]
        home = guard.adb("shell","cmd","package","resolve-activity","--brief","--user",user,
                         "-a","android.intent.action.MAIN","-c","android.intent.category.HOME")
        component = next((s for s in reversed(home.splitlines()) if re.fullmatch(r"[\w.]+/[\w.$]+", s)), "")
        return user, (component.split("/")[0] if component else None)

    def _launch(self, user, why):
        phone = self.phone
        if not phone.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：遊戲重開前失去控制權")
        phone.controls.poll()
        self.last_launch = self.clock()
        self.pid = None
        phone.record(why)
        print(why, flush=True)
        display = _display_args()
        reply = guard.adb("shell","am","start","-W",*display,"--user",user,"-a","android.intent.action.MAIN",
                          *_start_target(user),timeout=45)
        if "Error" in reply or "Exception" in reply:
            raise guard.GuardError("APP_RESTART_FAILED：" + reply[:160])
        # v16c (2026-11-28 13:22): 34 s was not enough; the game stayed behind
        # the launcher and the run stopped for four hours. Poll up to ~100 s and
        # send the same launch once more if the launcher is still in front.
        relaunched = False
        started = self.clock()
        for delay in (1, 2, 3, 4, 6, 8, 10, 12, 15, 15, 15):
            phone.wait(delay)
            try:
                self.verify()
                phone.record("遊戲已回到前景，接著依畫面處理標題／載入並返回營地")
                return "GAME_RESTARTED"
            except guard.GuardError as exc:
                if "OTHER_APP_FOREGROUND" not in str(exc) and not display_lost(exc):
                    raise
            if not relaunched and self.clock() - started >= 20:
                relaunched = True
                phone.controls.poll()
                if self.budget_path is not None and self._launcher_focused() is not True:
                    continue
                phone.record("開啟遊戲 20 秒後仍未到前景，再送一次開啟指令")
                guard.adb("shell","am","start","-W",*display,"--user",user,"-a","android.intent.action.MAIN",
                          *_start_target(user),timeout=45)
        if graphics_service_missing():
            phone.record("遊戲開啟後一直沒有取得前景：模擬器的 SurfaceFlinger 服務不存在")
            raise emulator_graphics_error()
        raise guard.GuardError("APP_RESTART_UNCONFIRMED：已重開遊戲，遊戲前景仍待確認")

    def _relaunch_from_launcher(self):
        """The emulator desktop (launcher) is focused: start Pokémon Sleep again."""
        phone = self.phone
        try:
            user, launcher = self._launcher()
            if not launcher:
                return None
            state = guard.phone_status(launcher, require_hold=False)
        except (guard.GuardError, subprocess.SubprocessError, OSError, KeyError, TypeError):
            return None
        if not isinstance(state, dict) or "focus_line" not in state:
            return None
        if not re.search(r"\bu" + re.escape(user) + r"\b", state["focus_line"]) or launcher not in state["focus_line"]:
            return None   # another app, not the launcher: keep the original passive wait
        if not self._budget(self.launches, LAUNCH_LIMIT):
            phone.record(f"模擬器桌面在前景，但 {RESTART_WINDOW_SECONDS/60:.0f} 分鐘內已自動開啟遊戲 {LAUNCH_LIMIT} 次，"
                         "不再重開，依原規則處理")
            return None
        if _pids():
            from sleep_manual import MANUAL_WAIT_SECONDS
            message = (f"模擬器桌面在前景而遊戲仍在背景執行（可能有人按了主畫面鍵）；依人工操作規則停止觸控 "
                       f"{MANUAL_WAIT_SECONDS:.0f} 秒後再確認")
            phone.record(message)
            print(message, flush=True)
            phone.wait(MANUAL_WAIT_SECONDS)
            try:
                state = guard.phone_status(launcher, require_hold=False)
            except guard.GuardError as exc:
                if "OTHER_APP_FOREGROUND" not in str(exc):
                    raise
                return None
            if launcher not in state["focus_line"]:
                try:
                    self.verify()
                    return "GAME_FOCUS_RESTORED"
                except guard.GuardError:
                    return None
        if not self._reserve("launch", LAUNCH_LIMIT):
            return None
        self.launches.append(self.clock())
        return self._launch(user, f"模擬器桌面在前景，自動開啟 Pokémon Sleep（{RESTART_WINDOW_SECONDS/60:.0f} 分鐘內第 "
                                  f"{len(self.launches)}/{LAUNCH_LIMIT} 次），之後從標題畫面返回營地")

    def _force_restart(self, reason):
        """Confirmed frozen game: force-stop and relaunch, bounded."""
        phone = self.phone
        if not self._budget(self.force_restarts, FORCE_RESTART_LIMIT):
            phone.record(f"遊戲畫面凍結，但 {RESTART_WINDOW_SECONDS/60:.0f} 分鐘內已強制重開 {FORCE_RESTART_LIMIT} 次，"
                         f"不再重開，依原規則安全停止：{reason[:160]}")
            return None
        if phone.frames:
            proof = phone.evidence(phone.frames[-1][0], "frozen-game-before-force-stop")
            phone.record(f"凍結畫面 {proof}")
        user, _ = self._launcher()
        if not self._reserve("force", FORCE_RESTART_LIMIT):
            return None
        self.force_restarts.append(self.clock())
        phone.record(f"確認遊戲卡死（{reason[:160]}），強制停止 Pokémon Sleep（{RESTART_WINDOW_SECONDS/60:.0f} 分鐘內第 "
                     f"{len(self.force_restarts)}/{FORCE_RESTART_LIMIT} 次）")
        guard.adb("shell", "am", "force-stop", guard.PACKAGE, timeout=10)
        phone.wait(2)
        return self._launch(user, "遊戲已強制停止，重新開啟 Pokémon Sleep，之後從標題畫面返回營地")

    def _await_foreground_return(self, error):
        """Another app/alarm is in front: never touch it, never pull focus.

        Poll the read-only status until Pokémon Sleep is the focused,
        unlocked foreground again (someone closed the other app), then the
        caller applies the unchanged fixed 120-second manual wait."""
        phone = self.phone
        if "OTHER_APP_FOREGROUND" not in str(error):
            return None
        message = (f"其他 App 或系統提醒佔據前景（{str(error)[-90:]}）；不觸控、不截圖、不切換 App，"
                   f"每 {OTHER_APP_POLL_SECONDS:.0f} 秒唯讀查詢，最多等待 {OTHER_APP_WAIT_SECONDS/60:.0f} 分鐘讓它被關閉")
        phone.record(message)
        print(message, flush=True)
        heartbeat = getattr(sys.modules.get("__main__"), "HEARTBEAT", None)
        if heartbeat is not None:
            heartbeat.set("external_wait", str(error)[:200])
        deadline = time.monotonic() + OTHER_APP_WAIT_SECONDS
        while time.monotonic() < deadline:
            phone.wait(OTHER_APP_POLL_SECONDS)
            try:
                self.verify()
            except guard.GuardError as retry:
                if "OTHER_APP_FOREGROUND" in str(retry):
                    continue
                # Lock screen, screen off, other device problems: original stop.
                phone.record(f"等待期間狀態改變，依原規則停止：{retry}")
                raise
            phone.record("Pokémon Sleep 已重新成為前景；依人工操作規則先停止觸控固定等待再核對營地")
            return "OTHER_APP_CLOSED"
        phone.record(f"其他 App 在 {OTHER_APP_WAIT_SECONDS/60:.0f} 分鐘內未關閉，依原規則停止")
        return None

    def _await_overlay(self):
        """Wait (status queries only, no input, no capture) for a system shade
        over the game to close. The caller then applies the existing manual
        120-second wait, because only a touch opens the shade."""
        phone = self.phone
        try:
            name = overlay_over_game()
        except (guard.GuardError, subprocess.SubprocessError):
            return None
        if not name:
            return None
        message = (f"Android 系統介面（{name}）覆蓋遊戲並取得焦點，Pokémon Sleep 仍是焦點 App；"
                   f"停止觸控，不操作通知，最多等待 {SYSTEM_OVERLAY_WAIT_SECONDS:.0f} 秒讓它關閉")
        phone.record(message)
        print(message, flush=True)
        deadline = time.monotonic() + SYSTEM_OVERLAY_WAIT_SECONDS
        while time.monotonic() < deadline:
            phone.wait(SYSTEM_OVERLAY_POLL_SECONDS)
            try:
                self.verify()
            except guard.GuardError as retry:
                if "OTHER_APP_FOREGROUND" not in str(retry):
                    raise
                try:
                    if overlay_over_game():
                        continue
                except (guard.GuardError, subprocess.SubprocessError):
                    pass
                phone.record("系統介面關閉後焦點不是 Pokémon Sleep，依原規則停止")
                return None
            phone.record("系統介面已關閉，Pokémon Sleep 重新取得焦點；依人工操作規則先停止觸控等待再核對營地")
            return "SYSTEM_OVERLAY_CLOSED"
        phone.record(f"系統介面 {SYSTEM_OVERLAY_WAIT_SECONDS:.0f} 秒內未關閉，依原規則停止")
        return None

    def _restart_if_crashed(self):
        phone = self.phone
        if self.pid is None or time.monotonic()-self.last_launch < 120:
            return None
        user = phone.profile["android_user_or_profile"][1:]
        home = guard.adb("shell","cmd","package","resolve-activity","--brief","--user",user,
                         "-a","android.intent.action.MAIN","-c","android.intent.category.HOME")
        component = next((s for s in reversed(home.splitlines()) if re.fullmatch(r"[\w.]+/[\w.$]+", s)), "")
        if not component:
            return None
        launcher = component.split("/")[0]
        self.verify(require_foreground=False)
        previous_record = None
        for attempt in range(2):
            state = guard.phone_status(launcher, require_hold=False)
            if not re.search(r"\bu"+re.escape(user)+r"\b", state["focus_line"]) or _pids():
                return None
            record = exit_record(guard.adb("shell","dumpsys","activity","exit-info",guard.PACKAGE,timeout=5))
            # ApplicationExitInfo: low memory, managed/native crash, or ANR.
            if (not record or record == self.baseline or record[0] != self.pid
                    or record[1] not in (3, 4, 5, 6) or (attempt and previous_record != record)):
                return None
            previous_record = record
            if attempt == 0:
                phone.wait(0.4)
        if not phone.owns_input or any(p.exists() for p in guard.owner_paths()):
            raise guard.GuardError("LOCK_HELD：遊戲重開前失去控制權")
        final = guard.phone_status(launcher, require_hold=False)
        if not re.search(r"\bu" + re.escape(user) + r"\b", final["focus_line"]) or _pids():
            return None
        phone.controls.poll()
        if not self._reserve("launch", LAUNCH_LIMIT):
            return None
        self.last_launch = time.monotonic()
        self.pid = None
        phone.record(f"確認遊戲主程序意外退出（Android 原因 {record[1]}），重新開啟 Pokémon Sleep 一次")
        display = _display_args()
        # v23: `am start -W` waits for the Unity activity to draw; 8 s could time
        # out on a cold start and end the program from inside this recovery.
        reply = guard.adb("shell","am","start","-W",*display,"--user",user,"-a","android.intent.action.MAIN",
                          *_start_target(user),timeout=45)
        if "Error" in reply or "Exception" in reply:
            raise guard.GuardError("APP_RESTART_FAILED：" + reply[:160])
        for delay in (0.5, 1, 2, 4, 6):
            phone.wait(delay)
            try:
                self.verify()
                return "GAME_RESTARTED"
            except guard.GuardError as exc:
                if "OTHER_APP_FOREGROUND" not in str(exc):
                    raise
                # Only wait at the launcher. Never pull focus from another app.
                guard.phone_status(launcher, require_hold=False)
        raise guard.GuardError("APP_RESTART_UNCONFIRMED：已重開一次，遊戲前景仍待確認")
