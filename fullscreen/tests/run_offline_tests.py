"""Run the bundled offline tests in a private temporary copy of this folder.

usage (from the folder that holds start.ps1):
    py -3.12 -B tests\\run_offline_tests.py            # every bundled test module
    py -3.12 -B tests\\run_offline_tests.py test_fs_bag_flow test_oss_setup_wizard
    py -3.12 -B tests\\run_offline_tests.py --keep     # keep the temporary copy for inspection

Why a copy: several tests read patrol_data/config/devices.json and write state
files under patrol_data/. The copy gets the fixed test device profile
tests/fixtures/oss/devices.json, so your own devices.json, runtime.json,
logs and screenshots are never read or changed, and the result does not
depend on which emulator you configured.

Safety: every test module runs in its own process with an audit hook that
refuses to start adb, MuMu tools or the patrol/supervisor/background
scripts, and refuses writes outside the private copy. The tests never touch
an emulator or the game.

Test cases listed in tests/oss_excluded.json are not run; each entry gives
its reason (most replay the author's private gameplay recordings, which are
not distributed; a few are legacy portrait-era tests or start background
services). Exit code 0 means every remaining test passed.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).resolve().parent / "oss_offline_worker.py"
FIXTURE = ROOT / "tests" / "fixtures" / "oss" / "devices.json"
# Top-level folders copied into the private test folder. Everything the user
# creates at run time (patrol_data/state, runs, locks, config, ...) stays out.
COPY_DIRS = ("tools", "scripts", "tests", "data", "images", "setup")
COPY_DATA = ("datasets",)
COPY_FILES = ("AGENTS.md", "start.ps1", "setup.ps1", "控制台.ps1", "requirements.txt")


def build_copy(target: Path) -> None:
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "*.lnk", "platform-tools")
    for name in COPY_DIRS:
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, target / name, ignore=skip)
    for name in COPY_DATA:
        source = ROOT / "patrol_data" / name
        if source.is_dir():
            shutil.copytree(source, target / "patrol_data" / name, ignore=shutil.ignore_patterns(
                "__pycache__", "intercepted_*", "anomalies"))
    for name in COPY_FILES:
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, target / name)
    config = target / "patrol_data" / "config"
    config.mkdir(parents=True, exist_ok=True)
    for template in (ROOT / "patrol_data" / "config").glob("*.template.json"):
        shutil.copy2(template, config / template.name)
    shutil.copy2(FIXTURE, config / "devices.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("modules", nargs="*", help="test module names (default: all tests/test_*.py)")
    parser.add_argument("--keep", action="store_true", help="keep the temporary copy")
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        print("需要 Python 3.12 以上 / Python 3.12 or newer is required")
        return 2
    modules = args.modules or sorted(p.stem for p in (ROOT / "tests").glob("test_*.py"))
    work = Path(tempfile.mkdtemp(prefix="pms-oss-tests-"))
    copy = work / "project"
    temp = work / "temp"
    temp.mkdir()
    print(f"建立測試用暫存副本 / private copy: {copy}")
    started = time.time()
    build_copy(copy)
    env = {key: value for key, value in os.environ.items() if not key.startswith("PMS_")}
    env.update(TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    totals = {"modules": 0, "tests": 0, "skipped": 0, "excluded": 0, "failed_modules": []}
    try:
        for module in modules:
            out = work / f"{module}.json"
            try:
                proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(copy / "tests" / WORKER.name),
                                       str(copy), str(temp), module, str(out)],
                                      cwd=copy, env=env, stdin=subprocess.DEVNULL, timeout=1800)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
            row = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"crash": f"no result ({code})"}
            totals["modules"] += 1
            totals["tests"] += row.get("tests", 0)
            totals["skipped"] += row.get("skipped", 0)
            totals["excluded"] += row.get("excluded", 0)
            bad = len(row.get("failures", [])) + len(row.get("errors", [])) + (1 if row.get("crash") else 0)
            state = "OK" if not bad else "FAIL"
            if bad:
                totals["failed_modules"].append(module)
            print(f"{state:4s} {module}  tests={row.get('tests', 0)} skipped={row.get('skipped', 0)} "
                  f"excluded={row.get('excluded', 0)} ({row.get('seconds', 0)} s)", flush=True)
            for item in row.get("failures", []) + row.get("errors", []):
                print("     ", item)
            for text in row.get("detail", []):
                print("       " + text.replace("\n", "\n       "))
            if row.get("crash"):
                print("      ", str(row["crash"])[-1500:])
    finally:
        if args.keep:
            print("保留暫存副本 / kept:", work)
        else:
            shutil.rmtree(work, ignore_errors=True)
    minutes = (time.time() - started) / 60
    print(f"\n模組 {totals['modules']}，測試 {totals['tests']}，略過 {totals['skipped']}，"
          f"排除（見 tests\\oss_excluded.json）{totals['excluded']}，未通過模組 {len(totals['failed_modules'])}，{minutes:.1f} 分鐘")
    print(f"modules {totals['modules']}, tests {totals['tests']}, skipped {totals['skipped']}, "
          f"excluded {totals['excluded']}, failing modules {len(totals['failed_modules'])}")
    return 0 if not totals["failed_modules"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
