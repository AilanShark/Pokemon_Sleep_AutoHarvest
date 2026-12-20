"""One isolated test module run, started by tests/run_offline_tests.py.

usage: oss_offline_worker.py COPY TEMP MODULE RESULT.json

* Writes outside COPY and TEMP raise PermissionError.
* Starting adb, MuMu tools or the patrol, supervisor or background scripts
  raises RuntimeError, so a test can never reach an emulator or the game.
* Test ids listed in tests/oss_excluded.json are not run; they are counted
  as "excluded" with their reason.
"""
import json
import os
import sys
import time
import traceback
import unittest
from pathlib import Path

COPY = Path(sys.argv[1]).resolve()
TEMP = Path(sys.argv[2]).resolve()
MODULE = sys.argv[3]
RESULT = Path(sys.argv[4]).resolve()
OUTSIDE_OK = (COPY, TEMP, RESULT.parent)
FORBIDDEN = ("adb", "mumu", "sleep_cmd.py", "sleep_supervisor.py", "run_background", "start_background",
             "console_start", "release_handover")
EXTENDED = "\\\\?\\"


def resolve(value):
    try:
        text = os.fsdecode(value)
    except TypeError:
        return None
    if text.lower() in ("nul", "\\\\.\\nul"):
        return None
    if text.startswith(EXTENDED):
        text = text[len(EXTENDED):]
    try:
        return Path(text).resolve()
    except (OSError, ValueError):
        return None


def allowed(path):
    return any(path.is_relative_to(base) for base in OUTSIDE_OK)


def audit(event, args):
    if event == "open":
        path, mode, flags = args
        if path is None or isinstance(path, int):
            return
        writing = (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)) \
            or (isinstance(mode, str) and any(c in mode for c in "wax+"))
        target = resolve(path) if writing else None
        if target is not None and not allowed(target):
            raise PermissionError("offline test tried to write outside its private copy: " + str(target))
    elif event in ("os.remove", "os.rmdir", "os.rename", "os.replace", "os.mkdir", "shutil.rmtree", "os.truncate",
                   "os.link", "os.symlink", "os.chmod", "os.utime"):
        for value in args[:2]:
            if isinstance(value, (str, bytes, os.PathLike)):
                target = resolve(value)
                if target is not None and not allowed(target):
                    raise PermissionError(f"offline test tried {event} outside its private copy: {target}")
    elif event == "subprocess.Popen":
        executable, argv = args[0], args[1]
        text = (" ".join(map(str, argv if isinstance(argv, (list, tuple)) else [argv])) + " " + str(executable)).lower()
        if any(word in text for word in FORBIDDEN):
            raise RuntimeError("offline test refused to start: " + text[:200])
    elif event == "os.system":
        raise RuntimeError("offline test refused os.system")


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def main():
    os.chdir(COPY)
    sys.path[:0] = [str(COPY / "tests"), str(COPY / "tools"), str(COPY / "scripts")]
    excluded = json.loads((COPY / "tests" / "oss_excluded.json").read_text(encoding="utf-8")).get("tests", {}) \
        if (COPY / "tests" / "oss_excluded.json").is_file() else {}
    sys.addaudithook(audit)
    import cv2
    cv2.setNumThreads(1)
    result = {"module": MODULE}
    started = time.time()
    try:
        loaded = unittest.defaultTestLoader.loadTestsFromName(MODULE)
        kept, skipped_ids = unittest.TestSuite(), []
        for test in flatten(loaded):
            name = test.id()
            if any(name == key or name.startswith(key + ".") for key in excluded):
                skipped_ids.append(name)
            else:
                kept.addTest(test)
        log = RESULT.with_suffix(".txt").open("w", encoding="utf-8")
        with log:
            outcome = unittest.TextTestRunner(stream=log, verbosity=2).run(kept)
        result.update(tests=outcome.testsRun, skipped=len(outcome.skipped), excluded=len(skipped_ids),
                      failures=[test.id() for test, _ in outcome.failures],
                      errors=[test.id() for test, _ in outcome.errors])
        if outcome.failures or outcome.errors:
            result["detail"] = [text[-1200:] for _, text in outcome.failures + outcome.errors][:5]
    except BaseException:  # noqa: a broken import must still produce a result
        result["crash"] = traceback.format_exc()[-3000:]
    result["seconds"] = round(time.time() - started, 1)
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
