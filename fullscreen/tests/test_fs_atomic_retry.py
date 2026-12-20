import unittest, tempfile, json, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))   # runnable on its own
import patrol_guard as guard

class AtomicTests(unittest.TestCase):
    def test_runtime_bytes_and_old_ledger_survive_encoding_error(self):
        with tempfile.TemporaryDirectory() as parent:
            dest = Path(parent) / "runtime.json"
            ledger = {"revision": 153, "accounts": {"主帳號": {"transactions": [{"quantity": 11}]}}}
            guard.atomic_json(dest, ledger)
            expected = (json.dumps(ledger, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            self.assertEqual(dest.read_bytes(), expected)
            with self.assertRaises(TypeError):
                guard.atomic_json(dest, {"unsupported": object()})
            self.assertEqual(dest.read_bytes(), expected)
            self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_shared_windows_file(self):
        with tempfile.TemporaryDirectory() as parent:
            dest = Path(parent)/"sample.json"
            guard.atomic_json(dest, {"old":1})
            replace = guard.os.replace
            calls = []
            def busy(src, dest):
                calls.append(src)
                if len(calls)<3:
                    raise PermissionError(13,"busy",str(dest),5)
                return replace(src,dest)
            with patch.object(guard.os,"replace",busy),patch.object(guard.time,"sleep"):
                guard.atomic_json(dest,{"ok":1})
            self.assertEqual(len(calls),3)
            self.assertEqual(len(set(calls)),1)
            self.assertEqual(json.loads(dest.read_text()),{"ok":1})

    def test_denied_preserves_original(self):
        with tempfile.TemporaryDirectory() as parent:
            dest=Path(parent)/"sample.json"
            guard.atomic_json(dest,{"old":1})
            with patch.object(guard.os,"replace",side_effect=PermissionError(13,"busy",str(dest),32)) as rep, patch.object(guard.time,"sleep"):
                with self.assertRaises(PermissionError):
                    guard.atomic_json(dest,{"ok":1})
            self.assertEqual(rep.call_count,7)
            self.assertEqual(json.loads(dest.read_text()),{"old":1})
            self.assertEqual(list(dest.parent.iterdir()),[dest])
