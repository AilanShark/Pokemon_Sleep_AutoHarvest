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


def exit_record(report):
    """Most recent exit of the main game process, ignoring service processes."""
    for block in re.split(r"ApplicationExitInfo\s*#\d+\s*:", report)[1:]:
        process = re.search(r"\bprocess(?:Name)?=(\S+)", block)
        pid = re.search(r"\bpid=(\d+)", block)
        reason = re.search(r"\breason=(\d+)", block)
        if process and process[1] == guard.PACKAGE and pid and reason:
            return int(pid[1]), int(reason[1])
    return None


def _start_target(user):
    """`am start` target for the game's launcher activity.

    MuMu 4 (2026-11-28): `am start -a MAIN -c LAUNCHER -p <package>` answered
    "unable to resolve Intent" although the activity exists, so the resolved
    component is started with -n. Falls back to the original -c/-p form."""
    try:
        resolved = guard.adb("shell","cmd","package","resolve-activity","--brief","--user",user,
                             "-a","android.intent.action.MAIN","-c","android.intent.category.LAUNCHER",
                             guard.PACKAGE,timeout=10)
    except (guard.GuardError, subprocess.SubprocessError):
        resolved = ""
    component = next((s.strip() for s in reversed(str(resolved).splitlines())
                      if re.fullmatch(re.escape(guard.PACKAGE) + r"/[\w.$]+", s.strip())), "")
    return ["-n", component] if component else ["-c","android.intent.category.LAUNCHER","-p",guard.PACKAGE]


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
                    if "OTHER_APP_FOREGROUND" in str(retry):
                        return self._restart_if_crashed()
                    raise
                phone.record("已重新核對同一台裝置及遊戲前景，接續原進度")
                return "USB_RECONNECTED"
            return None
        if "OTHER_APP_FOREGROUND" in str(error):
            # A Unity activity transition can briefly report no focused window.
            phone.wait(0.45)
            try:
                self.verify()
            except guard.GuardError as retry:
                if "OTHER_APP_FOREGROUND" not in str(retry):
                    raise
            else:
                return "GAME_FOCUS_RESTORED"
            self._external_app_rules(error)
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
        if "找不到遊戲顯示器" in str(error):
            # v16 (user 2026-11-28): the game window vanished (game closed /
            # crashed, 10:52): treat it as "back at the emulator desktop" and
            # relaunch right away instead of spending a Reset.
            for _ in range(3):
                phone.wait(1.0)
                relaunched = self._relaunch_from_launcher()
                if relaunched:
                    return relaunched
            return None
        return None

    # ---- v16g: user rules for specific foreground apps ------------------------
    def _external_app_rules(self, error):
        """Play Store in front (an in-game 更新 led outside the game): stop and
        leave it to the user. A Google account / security prompt in front:
        pause (PAUSE file, same as the user's own pause) until the user resumes."""
        phone = self.phone
        match = re.search(r"focus=([\w.]+)/", str(error))
        focus = match[1] if match else ""
        if focus == "com.android.vending":
            phone.record("Play 商店在前景（需要外部 App 更新），依使用者規則停止程式，等待人工操作")
            raise guard.GuardError("EXTERNAL_UPDATE_REQUIRED：Play 商店在前景，需要使用者人工更新後再啟動")
        if focus == "com.google.android.gms":
            control = guard.DATA / "control"
            control.mkdir(parents=True, exist_ok=True)
            (control / "PAUSE").write_text(f"auto_pause_google_prompt {guard.now()}", encoding="utf-8")
            message = ("Google 帳號／安全提示在前景，依使用者規則自動暫停（建立 PAUSE 檔）；"
                       "請處理後在控制台按 3 繼續")
            phone.record(message)
            print(message, flush=True)
            phone.controls.poll()          # raises Paused: the unchanged user-pause path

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
        display = ["--display", str(guard.DISPLAY_ID)] if guard.DISPLAY_ID not in (None, 0) else []
        reply = guard.adb("shell","am","start",*display,"--user",user,"-a","android.intent.action.MAIN",
                          *_start_target(user),timeout=10)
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
                if "OTHER_APP_FOREGROUND" not in str(exc) and "找不到遊戲顯示器" not in str(exc):
                    raise
            if not relaunched and self.clock() - started >= 20:
                relaunched = True
                phone.record("開啟遊戲 20 秒後仍未到前景，再送一次開啟指令")
                guard.adb("shell","am","start",*display,"--user",user,"-a","android.intent.action.MAIN",
                          *_start_target(user),timeout=10)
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
        self.last_launch = time.monotonic()
        self.pid = None
        phone.record(f"確認遊戲主程序意外退出（Android 原因 {record[1]}），重新開啟 Pokémon Sleep 一次")
        display = ["--display", str(guard.DISPLAY_ID)] if guard.DISPLAY_ID is not None else []
        reply = guard.adb("shell","am","start",*display,"--user",user,"-a","android.intent.action.MAIN",
                          *_start_target(user),timeout=8)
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
