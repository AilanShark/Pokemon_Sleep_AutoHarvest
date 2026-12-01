"""Developer helper: replace the running patrol program with the latest code.

Usage (from the project folder):
    python tools\\dev_restart.py [--rules STAGED_AGENTS.md] [--fresh] [--tests] [--no-start]
                                  [其他參數原樣交給 start.cmd／sleep_supervisor.py]

Order (each step is bounded and stops on the first problem):
  1. Refuse while the user is in control: a STOP/PAUSE file the user created,
     a user P pause, or the fixed 120 s manual-operation wait / its result
     check (the wait is waited out, never interrupted).
  2. Check the new code (syntax of every tools/*.py; optional offline tests)
     and the staged AGENTS.md (version and end marker) before touching the
     running program.
  3. Stop the old program the normal way: a STOP file marked as ours. The
     patrol program exits with code 0 and the supervisor ends normally, so
     this is never treated as an abnormal stop and never triggers a Reset.
  4. Install the staged AGENTS.md (backup first) while nothing runs, so a
     rules edit never trips RULES_CHANGED in a running program.
  5. Remove only our STOP file and start the supervisor hidden in the
     background (no window on the user's desktop 1), resuming the same cycle
     unless --fresh.
  6. Confirm from the heartbeat that the new program loaded the current code
     fingerprint.

Never kills a process, never sends input to the device, never touches the
emulator, the phone, Windows settings or the game.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patrol_guard as guard  # noqa: E402
import sleep_supervisor as sup  # noqa: E402

CONTROL = guard.DATA / "control"
STOP = CONTROL / "STOP"
PAUSE = CONTROL / "PAUSE"
MARK = "dev_restart"
# The three legacy failures whose expectations the user has not confirmed yet;
# they are reported, never hidden, and are the only failures --tests tolerates.
KNOWN_FAILURES = {
    "test_sleep_vision_changes.TestBackgroundChanges.test_illumination_cannot_bootstrap_unknown_or_reconstruct_flat_scene",
    "test_sleep_vision_changes.TestBackgroundChanges.test_lapis_skill_camera_return_keeps_identity_and_current_drops",
    "test_sleep_zoom.ScaleTests.test_native_zoom_and_corridor_between_paws",
}
USER_BUSY = {"user_paused": "使用者已按 P 暫停", "manual_wait": "固定 120 秒人工操作等待／確認中",
             "abnormal_paused": "完全暫停等待使用者按 P"}


class Refused(RuntimeError):
    pass


def say(message):
    print(f"[開發重啟] {datetime.now(guard.TZ):%H:%M:%S}  {message}", flush=True)


def held(path):
    try:
        with guard.file_lock(path):
            return False
    except guard.GuardError:
        return True


def controller_running():
    return held(sup.LOCK_PATH) or bool(sup.other_patrol_processes())


def heartbeat():
    return sup.read_json(sup.HEARTBEAT_PATH) or {}


def our_stop(token):
    try:
        return STOP.read_text(encoding="utf-8").startswith(f"{MARK} {token}")
    except OSError:
        return False


def rules_ok(content):
    import re
    version = re.search(r"SPEC_VERSION\s*[:：]\s*([0-9.]+)", content)
    return bool(version and version.group(1) == guard.SPEC_VERSION
                and content.rstrip().endswith("AGENTS_END: POKEMON_SLEEP_V0_3_2026_11_16"))


def check_user_control():
    if PAUSE.exists():
        raise Refused("存在 PAUSE 檔（使用者暫停），不重啟")
    if STOP.exists() and not STOP.read_text(encoding="utf-8", errors="replace").startswith(MARK):
        raise Refused("存在使用者建立的 STOP 檔，不重啟（請使用者自行移除後再啟動）")


def wait_until_interruptible(timeout, clock=time.monotonic, sleep=time.sleep):
    """Wait out the 120 s manual wait; refuse while the user paused."""
    until = clock() + timeout
    while True:
        state = heartbeat().get("state")
        if state == "user_paused" or state == "abnormal_paused":
            raise Refused(f"{USER_BUSY[state]}，不重啟（不得代替使用者恢復）")
        if state != "manual_wait":
            return state
        if clock() >= until:
            raise Refused("人工操作等待未在時限內結束，不重啟；舊程式維持運行")
        sleep(2.0)


def run_tests():
    script = (
        "import json,sys,unittest\n"
        "sys.path.insert(0,'tools')\n"
        "s=unittest.TestLoader().discover('tests')\n"
        "r=unittest.TestResult()\n"
        "s.run(r)\n"
        "bad=[t.id() for t,_ in r.failures+r.errors]\n"
        "print('@@'+json.dumps({'run':r.testsRun,'bad':bad}))\n")
    out = subprocess.run([sys.executable, "-c", script], cwd=guard.ROOT, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=1800,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    line = next((l for l in out.stdout.splitlines() if l.startswith("@@")), None)
    if not line:
        raise Refused("離線測試沒有產生結果：" + (out.stderr or out.stdout)[-800:])
    data = json.loads(line[2:])
    unexpected = [t for t in data["bad"] if t not in KNOWN_FAILURES]
    say(f"離線測試 {data['run']} 項；既有失敗 {len(data['bad']) - len(unexpected)} 項；新失敗 {len(unexpected)} 項")
    if unexpected:
        raise Refused("離線測試有新的失敗，不重啟：" + "、".join(unexpected[:10]))


def stop_old(token, timeout, clock=time.monotonic, sleep=time.sleep):
    STOP.parent.mkdir(parents=True, exist_ok=True)
    STOP.write_text(f"{MARK} {token} {guard.now()}\n", encoding="utf-8")
    say("已建立開發重啟用 STOP；等待舊程式以正常停止結束（結束代碼 0，不觸發 Reset）")
    until = clock() + timeout
    while controller_running():
        if clock() >= until:
            if our_stop(token):
                STOP.unlink()
            raise Refused(f"舊程式未在 {timeout:.0f} 秒內停止，已撤回 STOP，舊程式維持運行；未啟動新版")
        sleep(1.0)
    say("舊的監督程序與巡場程序都已結束，沒有其他程序持有控制權")


def install_rules(staged):
    target = guard.ROOT / "AGENTS.md"
    backup = guard.DATA / "backups" / f"rules-{datetime.now(guard.TZ):%Y%m%d-%H%M%S}"
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(target, backup / "AGENTS.md")
    shutil.copyfile(staged, target)
    guard.rules()  # raises if the installed file is incomplete
    say(f"已安裝新版 AGENTS.md（舊版備份 {backup}）；sha256 {guard.rules()['sha256'][:16]}")


def launch(child_args, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("ab")
    flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    process = subprocess.Popen([sys.executable, "-u", str(sup.TOOLS / "sleep_supervisor.py"), *child_args],
                               cwd=guard.ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONUTF8="1"), creationflags=flags, close_fds=True)
    handle.close()
    return process


def confirm_loaded(old_job, expected, process, timeout, clock=time.monotonic, sleep=time.sleep):
    until = clock() + timeout
    while clock() < until:
        if process.poll() is not None:
            raise Refused(f"新版監督程序已結束（代碼 {process.returncode}），請看記錄檔")
        state = sup.read_json(sup.STATE_PATH) or {}
        hb = heartbeat()
        if state.get("job") and state["job"] != old_job and hb.get("job") == state["job"] and hb.get("code"):
            if hb["code"] != expected:
                raise Refused(f"新程式載入的指紋 {hb['code']} 與目前程式碼 {expected} 不符")
            return hb
        sleep(2.0)
    raise Refused(f"{timeout:.0f} 秒內沒有收到新程式的心跳（可能仍在核對裝置），請看記錄檔")


def main(argv=None):
    parser = argparse.ArgumentParser(description="停止舊版巡場程式並啟動最新版（開發用）")
    parser.add_argument("--rules", help="停止後才安裝的新版 AGENTS.md（先檢查版本與結尾標記）")
    parser.add_argument("--fresh", action="store_true", help="從新循環開始（預設以 --resume 接續同循環）")
    parser.add_argument("--tests", action="store_true", help="重啟前先跑全部離線測試")
    parser.add_argument("--no-start", action="store_true", help="只停止舊版（並安裝規則），不啟動新版")
    parser.add_argument("--stop-timeout", type=float, default=240.0)
    parser.add_argument("--manual-timeout", type=float, default=600.0)
    parser.add_argument("--confirm-timeout", type=float, default=240.0)
    args, child_args = parser.parse_known_args(argv)
    token = uuid.uuid4().hex[:12]
    try:
        check_user_control()
        staged = None
        if args.rules:
            staged = Path(args.rules).resolve()
            if not rules_ok(staged.read_bytes().decode("utf-8-sig")):
                raise Refused("新版 AGENTS.md 未通過版本／結尾標記檢查，未停止舊程式")
        sup.compile_check(sup.TOOLS)
        expected = guard.code_fingerprint(sup.TOOLS)
        say(f"新版程式碼通過語法檢查，指紋 {expected}")
        if args.tests:
            run_tests()
        old_job = (sup.read_json(sup.STATE_PATH) or {}).get("job")
        if controller_running():
            state = wait_until_interruptible(args.manual_timeout)
            say(f"舊程式運行中（{heartbeat().get('program')}／{heartbeat().get('code')}，狀態 {state}），準備正常停止")
            stop_old(token, args.stop_timeout)
        else:
            say("目前沒有巡場程序在執行")
        if staged:
            install_rules(staged)
        if our_stop(token):
            STOP.unlink()
        check_user_control()
        if args.no_start:
            say("依 --no-start 只停止，未啟動新版")
            return 0
        if not args.fresh and "--resume" not in child_args:
            child_args.append("--resume")
        log_path = guard.DATA / "runs" / datetime.now(guard.TZ).date().isoformat() / \
            f"dev-restart-{datetime.now(guard.TZ):%H%M%S}-{token[:6]}.log"
        process = launch(child_args, log_path)
        say(f"已在背景啟動新版（監督 PID {process.pid}，參數 {' '.join(child_args)}），輸出 {log_path}")
        hb = confirm_loaded(old_job, expected, process, args.confirm_timeout)
        say(f"確認新程式已載入最新程式碼：{hb.get('program')}，指紋 {hb['code']}，狀態 {hb.get('state')}")
        return 0
    except Refused as exc:
        if our_stop(token) and not controller_running():
            STOP.unlink()
        say(f"未重啟：{exc}")
        return 2
    except sup.SnapshotError as exc:
        say(f"未重啟：{exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
