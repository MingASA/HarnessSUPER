"""The auditor consumes existing journals without invoking another task."""

import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from harness_super.audit_meta import audit
from harness_super.evolution import Design, evolve
from tests.test_runtime import World


class TournamentAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.task = World()
        design = Design(prefix=4, calls=24, screen=1, holdout=2, budget=252)
        cls.saved = evolve(cls.task, cls.root, design)

    def test_consistency_and_no_writes(self):
        def timestamps():
            return {f: f.stat().st_mtime_ns for f in self.root.rglob("*")}

        before = timestamps()
        result = audit(self.root)
        self.assertEqual(timestamps(), before)
        self.assertEqual(self.task.calls, 252)
        self.assertEqual(result["journals"], 13)
        self.assertEqual(result["version"], self.saved["version"])
        self.assertEqual(result["usage"], self.saved["usage"])
        self.assertEqual(result["usage"]["gpu_s"], 126)

    def test_rejects_corrupt_precommit_gates_accounting_and_final_policy(self):
        for filename, keys, wrong in (
            ("design.json", ("seeds", 0, "screen", 0), -1),
            ("round-1/proposals.json", ("proposals", "timing", "version"), "bogus"),
            ("round-1/finalist.json", ("winner",), "fixed"),
            ("round-1/decision.json", ("tests", "fixed", "passed"), None),
            ("result.json", ("usage", "calls"), 251),
            ("policy.json", ("schema",), 0),
        ):
            with self.subTest(file=filename):
                path = self.root / filename
                original = path.read_bytes()
                record = obj = json.loads(original)
                for k in keys[:-1]:
                    obj = obj[k]
                obj[keys[-1]] = wrong
                try:
                    path.write_text(json.dumps(record))
                    with self.assertRaisesRegex(ValueError, path.name):
                        audit(self.root)
                finally:
                    path.write_bytes(original)

    def test_missing_measurement_in_private_copy_invalidates_consistent_exports(self):
        with tempfile.TemporaryDirectory() as scratch:
            copied = Path(scratch) / "copy"
            shutil.copytree(self.root, copied)
            path = next((copied / "round-1").glob("holdout-*/incumbent/journal.sqlite"))
            with closing(sqlite3.connect(path)) as db, db:
                db.execute(
                    "DELETE FROM events WHERE id=(SELECT min(id) FROM events WHERE kind='measurement')"
                )
            with self.assertRaisesRegex(ValueError, "accounting"):
                audit(copied)
