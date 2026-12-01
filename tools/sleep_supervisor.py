"""Watchdog that Resets (restarts) only the Pokémon Sleep automation program.

Runs without any AI: start.cmd launches this file, which starts
tools/sleep_cmd.py as its only child and watches it. It never sends ADB
input itself, never restarts the game, the phone or the PC, never switches the
ADB device and never touches time zones.

Reset is used only when the patrol program
  * asks for it (exit code 3 = abnormal full pause after its own bounded
    recovery failed, see sleep_cmd.RESET_ELIGIBLE_CODES),
  * crashes (any exit code other than 0/2/3 without a user stop), or
  * hangs (heartbeat silent for HANG_SECONDS; every normal wait, including
    the fixed 120 s manual-operation wait, keeps the heartbeat alive).
User P (paused), user Q/Ctrl+C/STOP file (exit 0) and safety stops (exit 2:
other app, lock screen, device missing, human activity result, sale/bag...)
are never Reset.

At most MAX_CONSECUTIVE_RESETS consecutive Resets: the counter is kept in
patrol_data/state/supervisor.json (it survives child restarts) and is cleared
only after the restarted program has shown stable patrol work
(STABLE_SECONDS running, STABLE_STEPS steps, STABLE_INPUTS inputs).
"""
from __future__ import annotations

import argparse
import json
import msvcrt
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

EXIT_RESET_REQUESTED = 3
EXIT_SAFETY_STOP = 2
EXIT_RESET_LIMIT = 4
MAX_CONSECUTIVE_RESETS = 3
RESET_WAITS = (60.0, 120.0, 180.0)
HANG_SECONDS = 600.0
SUSPEND_GRACE_SECONDS = 180.0
STABLE_SECONDS = 300.0
STABLE_STEPS = 10
STABLE_INPUTS = 3
POLL_SECONDS = 2.0
STATE_PATH = guard.DATA / "state" / "supervisor.json"
HEARTBEAT_PATH = guard.DATA / "state" / "supervisor_heartbeat.json"
LOCK_PATH = guard.LOCKS / "supervisor.lock"
TOOLS = Path(__file__).resolve().parent
CHILD = TOOLS / "sleep_cmd.py"
SUPERVISOR_VERSION = "2026-11-26-claude-v13e"
# v13e: every supervisor job runs a frozen copy of tools/ so that editing the
# program while it runs (or before a Reset relaunch) never mixes old and new or
# half-written files. Only our own copies are pruned (newest SNAPSHOT_KEEP kept).
SNAPSHOT_ROOT = guard.DATA / "code_snapshots"
SNAPSHOT_KEEP = 8
SNAPSHOT_MARKER = "snapshot.json"


class SnapshotError(RuntimeError):
    pass


def compile_check(directory):
    """Syntax-check every program file before it is allowed to run."""
    for path in guard.code_files(directory):
        if path.suffix == ".py":
            try:
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
            except (SyntaxError, UnicodeDecodeError, ValueError) as exc:
                raise SnapshotError(f"{path.name} 無法編譯：{exc}") from exc


def prune_snapshots(root, keep, current):
    root = Path(root).resolve()
    snapshots = sorted((p for p in root.iterdir() if p.is_dir() and (p / SNAPSHOT_MARKER).is_file()),
                       key=lambda p: p.name)
    for old in snapshots[:-keep] if keep else snapshots:
        if old.resolve() == Path(current).resolve() or old.resolve().parent != root:
            continue
        shutil.rmtree(old, ignore_errors=True)


def make_snapshot(job, source=None, root=None, keep=None):
    """Copy the program files to a new snapshot folder; return (child path, fingerprint)."""
    source = Path(source or TOOLS)
    root = Path(root or SNAPSHOT_ROOT)
    before = guard.code_fingerprint(source)
    folder = root / f"{datetime.now(guard.TZ):%Y%m%d-%H%M%S}-{job[:8]}"
    target = folder / "tools"
    target.mkdir(parents=True, exist_ok=False)
    for path in guard.code_files(source):
        shutil.copy2(path, target / path.name)
    fingerprint = guard.code_fingerprint(target)
    if fingerprint != before or fingerprint != guard.code_fingerprint(source):
        shutil.rmtree(folder, ignore_errors=True)
        raise SnapshotError("程式檔案在建立快照期間被修改，未啟動；請在存檔完成後再啟動")
    try:
        compile_check(target)
    except SnapshotError:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    (folder / SNAPSHOT_MARKER).write_text(json.dumps({"job": job, "created_at": stamp(), "source": str(source),
                                                      "fingerprint": fingerprint}, ensure_ascii=False),
                                          encoding="utf-8")
    prune_snapshots(root, SNAPSHOT_KEEP if keep is None else keep, folder)
    return target / CHILD.name, fingerprint


def stamp():
    return datetime.now(guard.TZ).isoformat(timespec="milliseconds")


class Log:
    def __init__(self, job):
        day = datetime.now(guard.TZ).date().isoformat()
        self.directory = guard.DATA / "runs" / day / f"supervisor-{datetime.now(guard.TZ):%H%M%S}-{job[:8]}"
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, message, **event):
        line = f"{stamp()}  {message}"
        print("[監督] " + line, flush=True)
        with (self.directory / "supervisor.log").open("a", encoding="utf-8") as fp:
            fp.write(line + "\n")
        if event:
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"at": stamp(), "message": message, **event}, ensure_ascii=False) + "\n")


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, path)


def other_patrol_processes(exclude=()):
    """Non-empty when another patrol controller currently holds the input locks.

    v13c: probe the same OS file locks every controller holds while it owns
    the device (patrol_guard.input_locks) instead of launching a hidden
    PowerShell to enumerate processes — on 2026-11-26 the antivirus
    (Kaspersky avp, event 4662) terminated the supervisor; hidden PowerShell
    process enumeration is a typical trigger for behaviour detection."""
    try:
        with guard.input_locks():
            return []
    except guard.GuardError as exc:
        return [str(exc)]


def kill_tree(pid):
    """Terminate only the given child process tree (the patrol program)."""
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=30,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


class Supervisor:
    def __init__(self, child_args, *, popen=subprocess.Popen, clock=time.monotonic, wall=time.time,
                 sleep=time.sleep, processes=other_patrol_processes, killer=kill_tree, log=None, interactive=None,
                 snapshot=make_snapshot):
        self.child_args = list(child_args)
        self.popen, self.clock, self.wall, self.sleep = popen, clock, wall, sleep
        self.processes, self.killer, self.snapshot = processes, killer, snapshot
        self.job = uuid.uuid4().hex
        self.log = log or Log(self.job)
        # v14: start_background sets PMS_BACKGROUND=1 (stdin NUL still reports a tty).
        self.interactive = ((sys.stdin.isatty() and not os.environ.get("PMS_BACKGROUND"))
                            if interactive is None else interactive)
        self.child_path, self.fingerprint = CHILD, None
        self.state = {"job": self.job, "version": SUPERVISOR_VERSION, "started_at": stamp(),
                      "consecutive_resets": 0, "launches": 0, "resets": [], "serial": None,
                      "log": str(self.log.directory), "code": None, "snapshot": None}
        self.save()

    def save(self):
        write_json(STATE_PATH, self.state)

    def stop_requested(self):
        if (guard.DATA / "control" / "STOP").exists():
            return True
        if self.interactive:
            while msvcrt.kbhit():
                key = msvcrt.getwch()
                if key.lower() in ("q", "\x03"):
                    return True
        return False

    def heartbeat(self, pid):
        data = read_json(HEARTBEAT_PATH)
        return data if data and data.get("pid") == pid and data.get("job") == self.job else None

    def launch(self, resume):
        others = self.processes()
        if others:
            raise RuntimeError(f"偵測到其他巡場程序仍在執行（PID {others}），為避免多程序控制手機，不啟動新程序")
        args = list(self.child_args)
        if resume and "--resume" not in args:
            args.append("--resume")
        if self.state.get("serial") and "--serial" not in args:
            args += ["--serial", self.state["serial"]]
        self.state["launches"] += 1
        env = dict(os.environ, PMS_SUPERVISOR_JOB=self.job, PMS_SUPERVISOR_LAUNCH=str(self.state["launches"]),
                   PMS_PREVIOUS_SEGMENT=self.state.get("last_segment") or "", PYTHONUTF8="1",
                   PMS_PROJECT_ROOT=str(guard.ROOT), PMS_CODE_FINGERPRINT=self.fingerprint or "")
        try:
            HEARTBEAT_PATH.unlink()
        except OSError:
            pass
        child = self.popen([sys.executable, "-u", str(self.child_path), *args], env=env)
        self.log.write(f"啟動巡場程序 PID {child.pid}（第 {self.state['launches']} 次啟動，參數 {' '.join(args) or '無'}，"
                       f"程式碼指紋 {self.fingerprint or '未建立快照'}）",
                       kind="launch", pid=child.pid, args=args, launch=self.state["launches"], code=self.fingerprint)
        self.save()
        return child

    def watch(self, child):
        """Return (outcome, detail): exit/hang information for one child."""
        started = self.clock()
        last_loop = started
        grace_until = 0.0
        last_hb = None
        code_logged = False
        while True:
            code = child.poll()
            if code is not None:
                return ("exit", code, last_hb)
            now = self.clock()
            if now - last_loop > 30:
                # The host itself was suspended; give the child time to reconnect.
                grace_until = now + SUSPEND_GRACE_SECONDS
                self.log.write(f"偵測到監督迴圈停頓 {now-last_loop:.0f} 秒（電腦可能曾睡眠），給予巡場程序 "
                               f"{SUSPEND_GRACE_SECONDS:.0f} 秒恢復時間", kind="host_gap", seconds=now-last_loop)
            last_loop = now
            hb = self.heartbeat(child.pid)
            if hb:
                last_hb = hb
                if hb.get("code") and not code_logged:
                    code_logged = True
                    same = not self.fingerprint or hb["code"] == self.fingerprint
                    self.log.write(f"巡場程序已載入程式碼指紋 {hb['code']}（{hb.get('program')}）"
                                   + ("" if same else f"，與快照 {self.fingerprint} 不符"),
                                   kind="code_loaded", code=hb["code"], expected=self.fingerprint, match=same)
                if hb.get("serial") and not self.state.get("serial"):
                    self.state["serial"] = hb["serial"]
                    self.save()
                if hb.get("segment"):
                    self.state["last_segment"] = hb["segment"]
                if (self.state["consecutive_resets"] and hb.get("state") == "running"
                        and now - started >= STABLE_SECONDS and hb.get("steps", 0) >= STABLE_STEPS
                        and hb.get("inputs", 0) >= STABLE_INPUTS):
                    self.log.write(f"Reset 後已確認恢復穩定巡場（{now-started:.0f} 秒、{hb['steps']} 步、"
                                   f"{hb['inputs']} 次輸入），連續 Reset 計數由 {self.state['consecutive_resets']} 歸零",
                                   kind="recovered", steps=hb["steps"], inputs=hb["inputs"])
                    self.state["consecutive_resets"] = 0
                    self.state.setdefault("resets", [])
                    if self.state["resets"]:
                        self.state["resets"][-1]["result"] = "RECOVERED"
                    self.save()
            reference = (last_hb or {}).get("updated")
            silent = (self.wall() - reference) if reference else (now - started)
            if silent > HANG_SECONDS and now > grace_until and (last_hb or {}).get("state") not in ("user_paused",):
                self.log.write(f"巡場程序 {silent:.0f} 秒沒有心跳（最後狀態 {(last_hb or {}).get('state')}），判定失去回應",
                               kind="hang", silent=silent, heartbeat=last_hb)
                self.killer(child.pid)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                return ("hang", child.poll(), last_hb)
            self.sleep(POLL_SECONDS)

    def wait_before_reset(self, seconds):
        until = self.clock() + seconds
        while self.clock() < until:
            if self.stop_requested():
                return False
            self.sleep(min(1.0, max(0.0, until - self.clock())))
        return True

    def run(self):
        resume = "--resume" in self.child_args
        self.log.write(f"Reset 監督程序啟動（{SUPERVISOR_VERSION}），工作 {self.job}；連續 Reset 上限 "
                       f"{MAX_CONSECUTIVE_RESETS} 次", kind="start", version=SUPERVISOR_VERSION)
        if self.snapshot:
            try:
                self.child_path, self.fingerprint = self.snapshot(self.job)
            except (SnapshotError, OSError) as exc:
                self.log.write(f"未啟動：無法建立程式碼快照（{exc}）", kind="refused")
                return EXIT_SAFETY_STOP
            self.state.update(code=self.fingerprint, snapshot=str(Path(self.child_path).parent))
            self.save()
            self.log.write(f"本工作使用程式碼快照 {Path(self.child_path).parent}（指紋 {self.fingerprint}）；"
                           "之後修改 tools\\ 不影響本工作及其 Reset，需重新啟動才會載入新版",
                           kind="snapshot", code=self.fingerprint, path=str(self.child_path))
        while True:
            try:
                child = self.launch(resume)
            except RuntimeError as exc:
                self.log.write(f"未啟動：{exc}", kind="refused")
                return EXIT_SAFETY_STOP
            outcome, code, hb = self.watch(child)
            state = (hb or {}).get("state")
            if outcome == "exit" and code == 0:
                self.log.write("巡場程序正常結束（使用者停止或完成指定循環），監督程序結束", kind="end", code=0)
                return 0
            if outcome == "exit" and (state == "stopped" or (guard.DATA / "control" / "STOP").exists()):
                self.log.write(f"巡場程序因使用者停止而結束（代碼 {code}），不執行 Reset", kind="end", code=code)
                return 0
            if outcome == "exit" and code == EXIT_SAFETY_STOP:
                self.log.write(f"巡場程序因安全條件停止（{(hb or {}).get('reason') or '見執行段紀錄'}），"
                               "不屬 Reset 範圍，監督程序結束", kind="safety_stop", heartbeat=hb)
                return EXIT_SAFETY_STOP
            kind = ("RESET_REQUESTED" if outcome == "exit" and code == EXIT_RESET_REQUESTED else
                    "HANG" if outcome == "hang" else "CRASH")
            reason = (hb or {}).get("reason") or f"exit code {code}"
            if self.state["resets"] and self.state["resets"][-1].get("result") == "PENDING":
                self.state["resets"][-1]["result"] = "FAILED"
            self.state["consecutive_resets"] += 1
            count = self.state["consecutive_resets"]
            record = {"at": stamp(), "kind": kind, "reason": reason, "exit_code": code, "count": count,
                      "last_heartbeat": hb, "segment": self.state.get("last_segment"), "result": "PENDING"}
            self.state["resets"].append(record)
            self.save()
            if count > MAX_CONSECUTIVE_RESETS:
                record["result"] = "LIMIT_REACHED"
                self.save()
                self.log.write(f"連續 {MAX_CONSECUTIVE_RESETS} 次 Reset 均未恢復穩定巡場，停止本次自動化工作。"
                               f"最後異常 {kind}：{reason}；診斷資料 {self.log.directory}、{self.state.get('last_segment')}",
                               kind="limit", record=record)
                return EXIT_RESET_LIMIT
            wait = RESET_WAITS[min(count, len(RESET_WAITS)) - 1]
            self.log.write(f"異常 {kind}：{reason}；舊程序已結束（代碼 {code}）。{wait:.0f} 秒後執行第 {count}/"
                           f"{MAX_CONSECUTIVE_RESETS} 次 Reset（只重新啟動自動化程式）", kind="reset", record=record)
            if not self.wait_before_reset(wait):
                self.log.write("等待 Reset 期間收到使用者停止，監督程序結束", kind="end")
                return 0
            resume = True


def main():
    parser = argparse.ArgumentParser(description="Pokémon Sleep 巡場 Reset 監督程序（其餘參數原樣交給 sleep_cmd.py）")
    _, child_args = parser.parse_known_args()
    try:
        with guard.file_lock(LOCK_PATH):
            from sleep_cmd import host_keep_awake
            host_keep_awake()
            return Supervisor(child_args).run()
    except guard.GuardError:
        print("另一個 Reset 監督程序已在執行，不重複啟動。", file=sys.stderr, flush=True)
        return EXIT_SAFETY_STOP
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
