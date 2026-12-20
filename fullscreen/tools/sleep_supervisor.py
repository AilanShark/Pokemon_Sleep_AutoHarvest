"""Single-owner watchdog for Pokémon Sleep. Only explicit stops end a service.

A failed attempt releases its owned process, waits with bounded backoff and
rechecks the pinned snapshot and rules. The watchdog never sends ADB input.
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
EXIT_UNATTESTED = 7
VERIFY_RESULTS = {"VERIFY_COMPLETED": 0, "VERIFY_FAILED": 2}
FINITE_RESULTS = {
    "--cycles": {"CYCLES_COMPLETED": 0},
    "--diagnose": {"DIAGNOSE_COMPLETED": 0, "DIAGNOSE_UNCONFIRMED": 2},
    "--verify-menu-return": VERIFY_RESULTS,
    "--verify-pokemon-return": VERIFY_RESULTS,
}
USER_STOP_REASONS = {"USER_Q", "CTRL_C", "STOP_FILE"}
RULE_STOP_REASONS = {"SKILL_CAP_70", "SKILL_RECOVERED_STOP"}
RESET_WAITS = (60.0, 120.0, 180.0)   # safety re-checks and refused launches (unchanged)
# v35e-03 (F.70, user decision 2026-12-18): a program-error relaunch (child
# asked for Reset, crashed, hung or ended without a stop source) waits a fixed
# 30 s without escalating with the count. A manual-related request keeps the
# fixed 120 s. Time already spent in the child's no-touch window counts.
PROGRAM_ERROR_WAIT = 30.0
MANUAL_RESET_WAIT = 120.0
MANUAL_REASONS = ("MANUAL_RECOVERY_UNKNOWN", "MANUAL_RECOVERY_LIMIT", "HUMAN_ACTIVE")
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
SUPERVISOR_VERSION = "2026-12-19-fullscreen-v35e06"
# v13e: every supervisor job runs a frozen copy of tools/ so that editing the
# program while it runs (or before a Reset relaunch) never mixes old and new or
# half-written files. v27 retains prior jobs as evidence.
SNAPSHOT_ROOT = guard.DATA / "code_snapshots"
SNAPSHOT_MARKER = "snapshot.json"


class SnapshotError(RuntimeError):
    pass


def protection_span(saved):
    """Same rule as sleep_cmd.protection_span: manual_wait 120 s, auto_wait 120 or 30 s."""
    if (not isinstance(saved, dict) or saved.get("kind") not in ("manual_wait", "auto_wait")
            or not isinstance(saved.get("started"), (int, float))
            or not isinstance(saved.get("until"), (int, float))):
        return None
    span = saved["until"] - saved["started"]
    allowed = (120.0,) if saved["kind"] == "manual_wait" else (120.0, 30.0)
    return next((value for value in allowed if value - .001 <= span <= value + .001), None)


def manual_related(state, reason):
    return state == "manual_wait" or str(reason or "").startswith(MANUAL_REASONS)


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
        marker = {"job": job, "created_at": stamp(), "source": str(source), "fingerprint": fingerprint}
        if source == TOOLS or (target / "sleep_reference.py").exists():
            import sleep_reference as reference
            marker["reference"] = reference.freeze(source.parent, folder)
        (folder / SNAPSHOT_MARKER).write_text(json.dumps(marker, ensure_ascii=False), encoding="utf-8")
    except (SnapshotError, OSError, ValueError) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(exc, SnapshotError):
            raise
        raise SnapshotError("SNAPSHOT_MISMATCH：辨識資料快照建立失敗 " + str(exc)) from exc
    if keep is not None:  # Never prune historical evidence on a service launch.
        prune_snapshots(root, keep, folder)
    return target / CHILD.name, fingerprint


def stamp():
    return datetime.now(guard.TZ).isoformat(timespec="milliseconds")


class Log:
    def __init__(self, job):
        day = datetime.now(guard.TZ).date().isoformat()
        self.directory = guard.DATA / "runs" / day / f"supervisor-{datetime.now(guard.TZ):%H%M%S}-{job[:8]}"

    def write(self, message, **event):
        self.directory.mkdir(parents=True, exist_ok=True)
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


class HealthyRun:
    """Only fresh, consecutive running samples and their deltas count."""
    def __init__(self):
        self.first = self.last = None

    def observe(self, hb, now, wall):
        # Existing host-gap threshold. A repeated file is not another sample.
        if (not hb or hb.get("state") != "running" or hb.get("path_blocked")
                or not 0 <= wall - hb.get("updated", 0) <= 30):
            self.first = self.last = None
            return None
        sample = (now, hb["updated"], hb.get("steps", 0), hb.get("inputs", 0),
                  hb.get("health_epoch"), hb.get("segment"))
        old = self.last
        if (not old or now - old[0] > 30 or sample[1] - old[1] > 30
                or any(sample[i] < old[i] for i in (1, 2, 3)) or sample[4:] != old[4:]):
            self.first = sample
            self.origin = hb.get("patrol_progress")
        elif sample[1] == old[1]:
            return None
        self.last = sample
        seconds = min(now - self.first[0], sample[1] - self.first[1])
        steps, inputs = sample[2] - self.first[2], sample[3] - self.first[3]
        if "patrol_progress" in hb and (not hb["patrol_progress"] or hb["patrol_progress"] == self.origin):
            return None
        if seconds >= STABLE_SECONDS and steps >= STABLE_STEPS and inputs >= STABLE_INPUTS:
            return dict(seconds=seconds, steps=steps, inputs=inputs)


def verify_snapshot(child_path, fingerprint, job):
    folder = Path(child_path).parent
    marker = read_json(folder.parent / SNAPSHOT_MARKER)
    if (folder.resolve().parent.parent != SNAPSHOT_ROOT.resolve() or folder.name != "tools"
            or not fingerprint or not Path(child_path).is_file() or not isinstance(marker, dict)
            or marker.get("job") != job or marker.get("fingerprint") != fingerprint
            or marker.get("source") != str(TOOLS) or guard.code_fingerprint(folder) != fingerprint):
        raise SnapshotError("SNAPSHOT_MISMATCH：快照、工作或程式指紋不符")
    import sleep_reference as reference
    try:
        loaded = reference.check(folder.parent / reference.RELATIVE)
    except (OSError, ValueError) as exc:
        raise SnapshotError("SNAPSHOT_MISMATCH：辨識資料未核實 " + str(exc)) from exc
    if marker.get("reference") != loaded:
        raise SnapshotError("SNAPSHOT_MISMATCH：辨識資料標記不符")
    return loaded


class Supervisor:
    def __init__(self, child_args, *, popen=subprocess.Popen, clock=time.monotonic, wall=time.time,
                 sleep=time.sleep, processes=other_patrol_processes, killer=None, log=None, interactive=None,
                 snapshot=make_snapshot):
        self.child_args = list(child_args)
        self.finite_results = {}
        for arg in self.child_args:
            name = "--cycles" if arg.startswith("--cycles=") else arg
            self.finite_results.update(FINITE_RESULTS.get(name, {}))
        self.popen, self.clock, self.wall, self.sleep = popen, clock, wall, sleep
        self.processes, self.killer, self.snapshot = processes, killer, snapshot
        self.service = os.environ.get("PMS_BACKGROUND_SESSION")
        self.job = guard.safe_id(self.service) if self.service else uuid.uuid4().hex
        self.owned = None
        self.paused = False
        self.stop_source = None
        self.dirty = False
        self.last_save = 0.
        self.rules_hash = None
        self.log = log or Log(self.job)
        # v14: start_background sets PMS_BACKGROUND=1 (stdin NUL still reports a tty).
        self.interactive = ((sys.stdin.isatty() and not os.environ.get("PMS_BACKGROUND"))
                            if interactive is None else interactive)
        self.child_path, self.fingerprint = CHILD, None
        self.state = {"job": self.job, "version": SUPERVISOR_VERSION, "started_at": stamp(),
                      "consecutive_resets": 0, "launches": 0, "resets": [], "serial": None,
                      "log": str(self.log.directory), "code": None, "snapshot": None}
        # The wrapper keeps its session across external supervisor restarts.
        # Never overwrite an unreadable pin or silently adopt edited sources.
        self.pin = STATE_PATH.with_name(f"service-{self.job}.json") if self.service else None
        self.initialized = False

    def prepare(self):
        if not self.initialized:
            if self.pin and self.pin.exists():
                saved = read_json(self.pin)
                if (not isinstance(saved, dict) or saved.get("job") != self.job or not saved.get("code")
                        or not saved.get("rules_sha256") or not saved.get("snapshot")):
                    raise SnapshotError("SERVICE_STATE_INVALID：無法核實背景工作")
                if (not isinstance(saved.get("resets"), list)
                        or any(type(saved.get(k)) is not int or saved[k] < 0
                               for k in ("launches", "consecutive_resets"))
                        or not isinstance(saved["snapshot"], str)):
                    raise SnapshotError("SERVICE_STATE_INVALID：計數或快照路徑無法核實")
                self.state.update(saved)
                previous = self.heartbeat(saved.get("pid"))
                if (previous and previous.get("state") == "stopped"
                        and previous.get("reason") in USER_STOP_REASONS):
                    self.stop_source = previous["reason"]
                    self.initialized = True
                    raise KeyboardInterrupt  # Original child recorded a genuine stop.
                self.state["log"] = str(self.log.directory)
                self.child_path = Path(saved["snapshot"]) / CHILD.name
                self.fingerprint = saved["code"]
                self.rules_hash = saved["rules_sha256"]
                if guard.code_fingerprint(TOOLS) != self.fingerprint:
                    raise SnapshotError("SERVICE_SOURCE_CHANGED：監督重入來源已變更")
            else:
                self.rules_hash = guard.rules()["sha256"]
                self.child_path, self.fingerprint = self.snapshot(self.job)
                self.state.update(code=self.fingerprint, snapshot=str(Path(self.child_path).parent),
                                  rules_sha256=self.rules_hash)
            self.initialized = True
            self.event(f"監督工作 {self.job}，快照 {self.child_path.parent}，指紋 {self.fingerprint}",
                       kind="snapshot", code=self.fingerprint, path=str(self.child_path))
        if guard.rules()["sha256"] != self.rules_hash:
            raise SnapshotError("RULES_CHANGED：規則與啟動時不符")
        data = verify_snapshot(self.child_path, self.fingerprint, self.job)
        if isinstance(data, dict):
            if self.state.get("reference", data) != data:
                raise SnapshotError("SNAPSHOT_MISMATCH：背景工作資料版本不符")
            self.state["reference"] = data

    @staticmethod
    def diagnostic(exc):
        try:
            print(f"[監督] {stamp()} 診斷寫入失敗 {exc}", file=sys.stderr, flush=True)
        except OSError:
            pass

    def event(self, message, **details):
        try:
            self.log.write(message, **details)
        except OSError as exc:
            self.diagnostic(exc)

    def save(self):
        if self.pin and self.initialized:
            write_json(self.pin, self.state)
        write_json(STATE_PATH, self.state)

    def checkpoint(self):
        self.last_save = self.clock()
        try:
            self.save()
            self.dirty = False
        except OSError as exc:
            self.dirty = True
            self.diagnostic(exc)

    def stop_requested(self):
        control = guard.DATA / "control"
        if self.interactive:
            while msvcrt.kbhit():
                key = msvcrt.getwch().lower()
                if key in ("q", "\x03"):
                    self.stop_source = "USER_Q" if key == "q" else "CTRL_C"
                    try:
                        guard.atomic_json(control / "USER_Q",
                                          {"event": uuid.uuid4().hex, "at": guard.now(), "pid": os.getpid()})
                    except OSError as exc:
                        self.diagnostic(exc)
                    return True
                if key == "p":
                    flag = control / "USER_P"
                    if flag.exists():
                        if flag.read_text(encoding="utf-8").strip() == self.job:
                            flag.unlink()
                            self.paused = False
                    else:
                        self.paused = True
                        control.mkdir(parents=True, exist_ok=True)
                        flag.write_text(self.job, encoding="utf-8")
        expected = os.environ.get("PMS_CONSOLE_Q")
        if expected:
            try:
                marker = control / "USER_Q"
                current = guard.digest(marker.read_bytes()) if marker.exists() else "absent"
                if current != expected:
                    self.stop_source = "USER_Q_CHANGED"
                    return True
            except OSError as exc:
                # An unreadable control marker prevents input but is not user intent.
                raise OSError("無法核實 Q 停止標記") from exc
        stop = control / "STOP"
        if stop.exists():
            try:
                marker = stop.read_text(encoding="utf-8-sig")[:240].strip()
            except (OSError, UnicodeError):
                marker = ""
            self.stop_source = "STOP_FILE"
            self.state["stop_marker"] = marker
            return True
        return False

    def held(self):
        control = guard.DATA / "control"
        return self.paused or (control / "PAUSE").exists() or (control / "USER_P").exists()

    def protection_left(self):
        path = guard.DATA / "state" / "protected_wait.json"
        if not path.exists():
            return 0.
        saved = read_json(path)
        if protection_span(saved) is None:
            return None  # Invalid persistent protection requires repair.
        if self.clock() < saved["started"]:
            # New monotonic epoch. Child re-arms a full protection before discovery.
            return 0.
        return max(0., saved["until"] - self.clock())

    def heartbeat(self, pid):
        data = read_json(HEARTBEAT_PATH)
        return data if isinstance(data, dict) and data.get("pid") == pid and data.get("job") == self.job else None

    def launch(self, resume):
        if self.owned is not None:
            raise RuntimeError("尚有本工作持有的子程序")
        self.prepare()
        others = self.processes()
        if others:
            raise RuntimeError(f"偵測到其他巡場程序仍在執行（PID {others}），為避免多程序控制手機，不啟動新程序")
        args = list(self.child_args)
        if resume and "--resume" not in args:
            args.append("--resume")
        if self.state.get("serial") and "--serial" not in args:
            args += ["--serial", self.state["serial"]]
        self.state.update(status="launching", pid=None)
        self.save()  # Fail closed until we can persist the identity before Popen.
        env = dict(os.environ, PMS_SUPERVISOR_JOB=self.job, PMS_SUPERVISOR_LAUNCH=str(self.state["launches"] + 1),
                   PMS_PREVIOUS_SEGMENT=self.state.get("last_segment") or "", PYTHONUTF8="1",
                   PMS_PROJECT_ROOT=str(guard.ROOT), PMS_CODE_FINGERPRINT=self.fingerprint,
                   PMS_SUPERVISOR_PID=str(os.getpid()),
                   PMS_RULES_SHA256=self.rules_hash, PYTHONDONTWRITEBYTECODE="1")
        HEARTBEAT_PATH.unlink(missing_ok=True)
        if self.stop_requested():
            raise KeyboardInterrupt
        if self.held() or self.protection_left() != 0:
            raise RuntimeError("保護等待，暫不啟動")
        child = self.owned = self.popen([sys.executable, "-u", str(self.child_path), *args], env=env)
        self.state.update(status="watching", pid=child.pid, launches=self.state["launches"] + 1)
        self.event(f"啟動巡場程序 PID {child.pid}（第 {self.state['launches']} 次啟動，參數 {' '.join(args) or '無'}，"
                       f"程式碼指紋 {self.fingerprint or '未建立快照'}）",
                       kind="launch", pid=child.pid, args=args, launch=self.state["launches"], code=self.fingerprint)
        self.checkpoint()
        return child

    def watch(self, child):
        """Return (outcome, detail): exit/hang information for one child."""
        started = self.clock()
        last_loop = started
        grace_until = 0.0
        last_hb = None
        code_logged = False
        healthy = HealthyRun()
        while True:
            code = child.poll()
            if code is not None:
                return ("exit", code, self.heartbeat(child.pid) or last_hb)
            now = self.clock()
            if now - last_loop > 30:
                # The host itself was suspended; give the child time to reconnect.
                grace_until = now + SUSPEND_GRACE_SECONDS
                self.event(f"偵測到監督迴圈停頓 {now-last_loop:.0f} 秒（電腦可能曾睡眠），給予巡場程序 "
                               f"{SUSPEND_GRACE_SECONDS:.0f} 秒恢復時間", kind="host_gap", seconds=now-last_loop)
            last_loop = now
            if self.dirty and now - self.last_save >= 5:
                self.checkpoint()
            hb = self.heartbeat(child.pid)
            recovery = healthy.observe(hb, now, self.wall()) if self.state["consecutive_resets"] else None
            if hb:
                last_hb = hb
                if (hb.get("code") != self.fingerprint or
                        hb.get("rules_sha256", self.rules_hash) != self.rules_hash):
                    self.event("心跳程式指紋不符，停止本工作子程序", kind="code_mismatch", heartbeat=hb)
                    self.reap_owned()
                    return ("mismatch", child.poll(), hb)
                if not code_logged:
                    code_logged = True
                    self.event(f"巡場程序已載入程式碼指紋 {hb['code']}（{hb.get('program')}）",
                                   kind="code_loaded", code=hb["code"], expected=self.fingerprint, match=True,
                                   rules_sha256=self.rules_hash)
                if hb.get("serial") and not self.state.get("serial"):
                    self.state["serial"] = hb["serial"]
                    self.checkpoint()
                if hb.get("segment"):
                    self.state["last_segment"] = hb["segment"]
                if recovery:
                    self.event(f"已恢復連續穩定巡場 {recovery}，連續 Reset 計數歸零",
                               kind="recovered", **recovery)
                    self.state["consecutive_resets"] = 0
                    if self.state["resets"]:
                        self.state["resets"][-1]["result"] = "RECOVERED"
                    self.checkpoint()
            reference = (last_hb or {}).get("updated")
            silent = (self.wall() - reference) if reference else (now - started)
            if silent > HANG_SECONDS and (guard.DATA / "control" / "STOP").exists():
                self.event("心跳已逾時且收到 STOP，僅收回本工作子程序", kind="stop_hung")
                self.reap_owned()
                return ("exit", 0, last_hb)
            if (silent > HANG_SECONDS and now > grace_until and not self.held()
                    and self.protection_left() == 0 and (last_hb or {}).get("state") != "user_paused"):
                self.event(f"巡場程序 {silent:.0f} 秒沒有心跳（最後狀態 {(last_hb or {}).get('state')}），判定失去回應",
                               kind="hang", silent=silent, heartbeat=last_hb)
                self.reap_owned()
                return ("hang", child.poll(), last_hb)
            self.sleep(POLL_SECONDS)

    def reap_owned(self):
        """Keep ownership until exit is proven. Never target a PID found on disk."""
        while self.owned is not None:
            child = self.owned
            try:
                if child.poll() is None:
                    if self.killer:
                        self.killer(child.pid)  # Injected test double only.
                    else:
                        child.kill()  # Windows process handle, not a reusable PID.
                    child.wait(timeout=30)
                self.owned = None
            except (OSError, subprocess.TimeoutExpired) as exc:
                self.event(f"等待本工作子程序退出 {exc}", kind="reap_wait")
                self.sleep(POLL_SECONDS)

    def wait_before_reset(self, seconds):
        until = self.clock() + seconds
        last = None
        while True:
            try:
                if self.stop_requested():
                    return False
                left = self.protection_left()
                status = ("user_paused" if self.held() else "protection_invalid" if left is None
                          else "protected_wait" if left else "cooldown")
                if status == "cooldown" and self.clock() >= until:
                    return True
                if status != last:
                    self.state.update(status=status, wait_seconds=seconds)
                    self.event(f"監督等待 {status}，P 暫停／繼續，Q 或 STOP 結束", kind=status)
                    if self.initialized:
                        self.checkpoint()
                    last = status
                elif self.initialized and self.dirty:
                    # A failed status replacement must not leave a stale wait
                    # for the entire backoff. Use the next normal poll, after
                    # STOP, protection and pause checks, without resetting until.
                    self.checkpoint()
            except OSError as exc:
                self.diagnostic(exc)
            self.sleep(1.)

    def run(self):
        try:
            try:
                result = self._run()
            except KeyboardInterrupt:
                if not self.stop_source and not self.interactive:
                    self.event("背景監督遭中斷，未收到可核實的停止命令", kind="unexpected_interrupt")
                    return EXIT_UNATTESTED
                self.stop_source = self.stop_source or "CTRL_C"
                result = 0
            if self.stop_source:
                self.state.update(status="ended", pid=None, exit_reason=self.stop_source, exit_code=result,
                                  ended_at=stamp(), attempt=os.environ.get("PMS_BACKGROUND_ATTEMPT"))
                self.event(f"工作結束，來源 {self.stop_source}，代碼 {result}", kind="end",
                           reason=self.stop_source, code=result, stop_marker=self.state.get("stop_marker"))
                self.checkpoint()
            flag = guard.DATA / "control" / "USER_P"
            try:
                if flag.exists() and flag.read_text(encoding="utf-8").strip() == self.job:
                    flag.unlink()  # End this keyboard pause only on explicit service stop.
            except OSError as exc:
                self.diagnostic(exc)
            return result
        finally:
            self.reap_owned()

    def _run(self):
        resume = "--resume" in self.child_args
        self.event(f"監督程序啟動（{SUPERVISOR_VERSION}），工作 {self.job}", kind="start",
                   version=SUPERVISOR_VERSION)
        while self.wait_before_reset(0):
            try:
                child = self.launch(resume)
            except (RuntimeError, OSError, ValueError) as exc:
                if self.owned is not None:
                    self.reap_owned()
                    resume = True
                self.event(f"未啟動，等待重新核對 {exc}", kind="refused")
                if not self.wait_before_reset(RESET_WAITS[0]):
                    return 0
                continue
            try:
                outcome, code, hb = self.watch(child)
            finally:
                self.reap_owned()
            self.state.update(pid=None, status="exited")
            exited = self.clock()
            child_state = (hb or {}).get("state")
            child_reason = (hb or {}).get("reason")
            if outcome == "exit":
                if self.stop_requested():
                    return 0
                if child_state == "stopped" and child_reason in USER_STOP_REASONS:
                    self.stop_source = child_reason
                    return 0
                if child_state == "rule_stop" and child_reason in RULE_STOP_REASONS:
                    self.stop_source = child_reason
                    return 0
                if self.finite_results:
                    if (child_state == "finite_end" and child_reason in self.finite_results
                            and self.finite_results[child_reason] == code):
                        self.stop_source = child_reason
                        return code
                    self.event("指定次數或專測提前退出，未取得結果", kind="finite_incomplete", code=code)
                    return code or EXIT_UNATTESTED
                if code == 0 and self.service:
                    # The wrapper can correlate the host event log before deciding
                    # whether a background attempt may resume.
                    self.state.update(status="unexpected_exit", exit_reason="UNEXPECTED_ZERO")
                    self.event("巡場退出代碼 0，缺少明確停止來源，交背景執行器核對",
                               kind="unexpected_exit", code=code, heartbeat=hb)
                    self.checkpoint()
                    return EXIT_UNATTESTED
            manual = manual_related(child_state, child_reason)
            if child_state in ("manual_wait", "auto_wait") and not (
                    guard.DATA / "state" / "protected_wait.json").exists():
                # Even a failed protection-file write must not shorten a manual
                # wait (120 s) or the fixed program-error wait (30 s).
                if not self.wait_before_reset(MANUAL_RESET_WAIT if manual else PROGRAM_ERROR_WAIT):
                    return 0
            if not self.wait_before_reset(0):  # Preserve a pending no-touch handoff before counting.
                return 0
            kind = ("HANG" if outcome == "hang" else "CODE_MISMATCH" if outcome == "mismatch"
                    else "SAFETY_RECHECK" if code == EXIT_SAFETY_STOP else
                    "RESET_REQUESTED" if code == EXIT_RESET_REQUESTED else
                    "UNEXPECTED_ZERO" if code == 0 else "CRASH")
            reason = (hb or {}).get("reason") or f"exit code {code}"
            if self.state["resets"] and self.state["resets"][-1].get("result") == "PENDING":
                self.state["resets"][-1]["result"] = "FAILED"
            self.state["consecutive_resets"] += 1
            count = self.state["consecutive_resets"]
            if kind in ("SAFETY_RECHECK", "CODE_MISMATCH"):
                wait = RESET_WAITS[min(count, len(RESET_WAITS)) - 1]
            else:
                # v35e-03 (F.70): fixed, never escalating; the no-touch time
                # already spent since the child stopped counts (no stacking).
                base = MANUAL_RESET_WAIT if manual else PROGRAM_ERROR_WAIT
                wait = max(0., base - max(0., self.clock() - exited))
            record = {"at": stamp(), "kind": kind, "reason": reason, "exit_code": code, "count": count,
                      "last_heartbeat": hb, "segment": self.state.get("last_segment"), "result": "PENDING",
                      "wait_seconds": round(wait, 3)}
            self.state["resets"].append(record)
            self.checkpoint()
            self.event(f"異常 {kind} {reason}，第 {count} 次，{wait:.0f} 秒後重新核對並續作",
                       kind="reset", record=record)
            if not self.wait_before_reset(wait):
                return 0
            resume = True
        return 0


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
