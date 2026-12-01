"""v17 (2026-11-30): Ctrl + mouse wheel zoom on the MuMu window (user authorised).

User rule (2026-11-30): zooming the camp camera out may use Ctrl + wheel-down
on the emulator window, focusing that window when needed. It is used only
when ALL of these hold, otherwise the caller falls back to the native
two-finger pinch on the strip above Snorlax:

* the window belongs to the MuMu process of this profile's VM (verified by
  the process that listens on the bound ADB port and its `--vm` argument);
* the window is visible, not minimised, and on the current virtual desktop
  (the program never switches virtual desktops);
* nobody used the mouse or keyboard during the last IDLE_SECONDS.

The previous foreground window and the cursor position are restored, and the
Ctrl key is always released (finally). Losing focus during the gesture stops
it. The result is verified by the caller from real screenshots.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time

IDLE_SECONDS = 3.0
WHEEL_DELTA = 120
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

if sys.platform == "win32":
    from ctypes import wintypes as W
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ole32 = ctypes.WinDLL("ole32")
else:  # pragma: no cover - the program only runs on Windows
    user32 = kernel32 = ole32 = None

VK_CONTROL = 0x11
KEYEVENTF_KEYUP = 0x0002
MOUSEEVENTF_WHEEL = 0x0800


class HostZoomUnavailable(Exception):
    """Ctrl+wheel cannot be used now; the reason is the message."""


# Tick count right after this program's own last Ctrl+wheel injection. The
# system "last input" time includes our own synthetic input; it must not be
# mistaken for a person using the computer (2026-11-30 01:42 live).
_OWN_INPUT_TICK = None


def idle_seconds():
    class LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
    info = LASTINPUTINFO(ctypes.sizeof(LASTINPUTINFO), 0)
    if not user32.GetLastInputInfo(ctypes.byref(info)):
        return 0.0
    now = kernel32.GetTickCount()
    if _OWN_INPUT_TICK is not None and 0 <= (_OWN_INPUT_TICK - info.dwTime) % 2**32 < 2**31:
        # The latest input is not newer than our own injection: nobody touched
        # the mouse or keyboard since; count idle time from before it.
        return max(0.0, (now - _OWN_INPUT_TICK) / 1000.0) + IDLE_SECONDS
    return max(0.0, (now - info.dwTime) / 1000.0)


def owner_pid(port):
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, timeout=10,
                         creationflags=FLAGS).stdout.decode("utf-8", "replace")
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[3].upper() == "LISTENING":
            return int(parts[4])
    return None


def command_line(pid):
    ps = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                         f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
                        capture_output=True, timeout=15, creationflags=FLAGS)
    return ps.stdout.decode("utf-8", "replace").strip()


def window_of(pid):
    """Largest visible top-level window of the process."""
    found = []
    proc = ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)

    def collect(hwnd, _):
        owner = W.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            rect = W.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            found.append(((rect.right - rect.left) * (rect.bottom - rect.top), hwnd))
        return True
    user32.EnumWindows(proc(collect), 0)
    return max(found)[1] if found else None


def on_current_desktop(hwnd):
    """IVirtualDesktopManager::IsWindowOnCurrentVirtualDesktop (raw COM call)."""
    class GUID(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

    def guid(text):
        g = GUID()
        ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(g))
        return g
    ole32.CoInitialize(None)
    clsid, iid = guid("{aa509086-5ca9-4c25-8f95-589d3c07b48a}"), guid("{a5cd92ff-29be-454c-8d04-d82879fb3f1b}")
    obj = ctypes.c_void_p()
    if ole32.CoCreateInstance(ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(obj)) != 0 or not obj:
        return None
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    is_on = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, W.HWND, ctypes.POINTER(W.BOOL))(vtable[3])
    release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
    result = W.BOOL()
    try:
        if is_on(obj, hwnd, ctypes.byref(result)) != 0:
            return None
        return bool(result.value)
    finally:
        release(obj)


def find_mumu_window(profile, port):
    vm = profile.get("mumu_vm")
    pid = owner_pid(port)
    if not vm or not pid:
        raise HostZoomUnavailable("找不到模擬器程序")
    if f"--vm {vm}" not in command_line(pid):
        raise HostZoomUnavailable("ADB 埠的程序不是本設定檔的模擬器")
    hwnd = window_of(pid)
    if not hwnd:
        raise HostZoomUnavailable("模擬器視窗不存在或未顯示")
    if user32.IsIconic(hwnd):
        raise HostZoomUnavailable("模擬器視窗已最小化")
    if on_current_desktop(hwnd) is not True:
        raise HostZoomUnavailable("模擬器視窗不在目前的虛擬桌面")
    return hwnd


def render_rect(hwnd, aspect=1440 / 3440):
    """Screen rectangle (left, top, width, height) of the game picture: the
    MuMu render child window ('nemuwin') when visible, else the client area
    letterboxed to the emulator aspect ratio."""
    found = []
    proc = ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)

    def collect(child, _):
        name = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(child, name, 64)
        if name.value == "nemuwin" and user32.IsWindowVisible(child):
            found.append(child)
        return True
    user32.EnumChildWindows(hwnd, proc(collect), 0)
    rect = W.RECT()
    if found:
        user32.GetWindowRect(found[0], ctypes.byref(rect))
        return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    origin = W.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    width, height = rect.right, rect.bottom
    if width / max(1, height) > aspect:
        w = int(height * aspect)
        return origin.x + (width - w) // 2, origin.y, w, height
    h = int(width / aspect)
    return origin.x, origin.y + (height - h) // 2, width, h


def _focus(hwnd):
    foreground = user32.GetForegroundWindow()
    if foreground == hwnd:
        return True
    current = kernel32.GetCurrentThreadId()
    other = user32.GetWindowThreadProcessId(foreground, None)
    attached = bool(other and other != current and user32.AttachThreadInput(current, other, True))
    try:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(current, other, False)
    time.sleep(.15)
    return user32.GetForegroundWindow() == hwnd


def wheel_zoom(profile, port, *, notches=6, direction=-1, point_fraction=(0.5, 0.25)):
    """Send Ctrl + wheel (direction -1 = down = zoom out) to the MuMu window.

    point_fraction: cursor position inside the window client area (x, y);
    the default sits on the upper world area, away from Snorlax at the centre.
    Returns a short description; raises HostZoomUnavailable when not allowed.
    """
    if user32 is None:
        raise HostZoomUnavailable("非 Windows 環境")
    hwnd = find_mumu_window(profile, port)
    if idle_seconds() < IDLE_SECONDS:
        raise HostZoomUnavailable("使用者正在操作電腦")
    previous = user32.GetForegroundWindow()
    cursor = W.POINT()
    user32.GetCursorPos(ctypes.byref(cursor))
    left, top, width, height = render_rect(hwnd)
    if width < 100 or height < 200:
        raise HostZoomUnavailable("模擬器畫面區域太小或不可見")
    target = W.POINT(int(left + width * point_fraction[0]), int(top + height * point_fraction[1]))
    ctrl_down = False
    sent = 0
    try:
        if not _focus(hwnd):
            raise HostZoomUnavailable("無法讓模擬器視窗取得焦點")
        user32.SetCursorPos(target.x, target.y)
        time.sleep(.05)
        user32.keybd_event(VK_CONTROL, 0, 0, 0)
        ctrl_down = True
        time.sleep(.05)
        for _ in range(notches):
            if user32.GetForegroundWindow() != hwnd:
                raise HostZoomUnavailable("縮放途中模擬器視窗失去焦點，已停止")
            user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, ctypes.c_uint32(direction * WHEEL_DELTA & 0xFFFFFFFF).value, 0)
            sent += 1
            time.sleep(.08)
    finally:
        global _OWN_INPUT_TICK
        if ctrl_down:
            user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
        user32.SetCursorPos(cursor.x, cursor.y)
        if previous and previous != hwnd:
            _focus(previous)
        time.sleep(.05)
        _OWN_INPUT_TICK = kernel32.GetTickCount()
    return f"Ctrl＋滾輪{'往下' if direction < 0 else '往上'} {sent} 格（模擬器視窗，已還原原本的前景視窗與游標）"
