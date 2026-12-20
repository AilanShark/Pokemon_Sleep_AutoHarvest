"""Offline checks of the independent data snapshot and actual in-memory load."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sleep_reference as ref
import sleep_supervisor as sup


class SnapshotDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.job = "5fa" * 11
        self.snaps = self.home / "snaps"
        self.child, self.code = sup.make_snapshot(self.job, source=sup.TOOLS, root=self.snaps)
        self.data = self.child.parents[1] / ref.RELATIVE
        change = patch.object(sup, "SNAPSHOT_ROOT", self.snaps)
        change.start()
        self.addCleanup(change.stop)

    def verify(self):
        return sup.verify_snapshot(self.child, self.code, self.job)

    def test_complete_copy_not_link(self):
        self.assertEqual(ref.identity(), self.verify())
        for k in ref.SHA256:
            self.assertFalse((self.data/k).samefile(ref.HOME/k))
        self.assertEqual(len(list(self.data.iterdir())), len(ref.SHA256))

    def test_missing_data_before_spawn(self):
        (self.data/"species_index.json").unlink()
        with self.assertRaises(sup.SnapshotError):
            self.verify()

    def test_byte_change_before_restart(self):
        with (self.data/"drop_model.json").open("ab") as out:
            out.write(b" ")
        with self.assertRaises(sup.SnapshotError):
            self.verify()

    def test_wrong_marker(self):
        p = self.child.parents[1] / sup.SNAPSHOT_MARKER
        m = json.loads(p.read_bytes())
        m["reference"]["sha256"] = "0" * 64
        p.write_text(json.dumps(m), encoding="utf8")
        with self.assertRaises(sup.SnapshotError):
            self.verify()

    def test_immutable_load_disallows_mixed_set(self):
        with patch.object(ref, "HOME", self.data):
            ref.pack.cache_clear()
            self.addCleanup(ref.pack.cache_clear)
            prior = ref.identity()
            (self.data/"poses.json").write_bytes(b"{}")
            self.assertEqual(ref.identity(), prior)
            self.assertGreater(len(ref.pack()["poses.json"]), 10)
            ref.pack.cache_clear()
            with self.assertRaises(ValueError):
                ref.identity()

    def test_corrupt_source_no_partial_activation(self):
        source = self.home / "fixture"
        shutil.copytree(self.data, source/ref.RELATIVE)
        (source/"tools").mkdir()
        for name in ("sleep_cmd.py", "sleep_reference.py"):
            shutil.copy2(sup.TOOLS/name, source/"tools"/name)
        (source/ref.RELATIVE/"gallery.json").write_bytes(b"[]")
        with self.assertRaises(sup.SnapshotError):
            sup.make_snapshot("badpack", source=source/"tools", root=self.snaps)
        self.assertEqual(list(self.snaps.iterdir()), [self.child.parents[1]])
