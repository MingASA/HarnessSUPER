import re
import tempfile
import unittest
from pathlib import Path

from harness_super import Observation, Options, run
from harness_super.report import generate


class Flat:
    """Constant latent task, with strings that must remain inert in the report."""

    name = "archive"
    fingerprint = "flat-v1"
    initial = {"tile": 0, "y": 0}
    space = {"tile": list(range(16)), "y": [0, 1]}

    def evaluate(self, config, seed):
        return Observation(True, 1.0, [1.0], '<img src="x">', "</pre><script>alert(1)</script>")


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_static_evidence_links_and_journal_integrity(self):
        run(Flat(), self.path, Options(calls=36))
        db = self.path / "journal.sqlite"
        before = db.read_bytes()
        page = generate(self.path)
        document = page.read_text()
        self.assertEqual(before, db.read_bytes())
        self.assertEqual(page.stat().st_mode & 0o077, 0)
        self.assertNotIn("<script", document)
        self.assertNotIn("<img", document)
        self.assertIn("&lt;script&gt;", document)
        self.assertIn("首步项", document)
        self.assertIn("剩余项", document)
        self.assertIn("没有新增 GPU 测量", document)
        ids = re.findall(r' id="([^"]+)"', document)
        self.assertEqual(len(ids), len(set(ids)))
        for href in re.findall(r' href="([^"]+)"', document):
            self.assertTrue(href.startswith("#"))
            self.assertIn(href[1:], ids)
        self.assertEqual(document.count("<circle "), 36)

    def test_no_interventions_or_measurements(self):
        run(Flat(), self.path, Options(mode="fixed", wall_s=0))
        document = generate(self.path).read_text()
        self.assertIn("未完成", document)
        self.assertIn("没有触发研究层评议", document)
        self.assertIn("暂无有效计时", document)
