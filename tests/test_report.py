import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness_super import Observation, Options, run
from harness_super.journal import events
from harness_super.report import generate, trial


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

    def test_cross_shows_four_paths_and_two_conditioned_effects(self):
        plan = dict(horizon=2, margin=0.01, metric="endpoint", bridge=True, cross=True)
        pair = dict(
            repeat=0,
            ids={"old": [2, 5], "new": [3, 6], "transfer": [3, 7], "reverse": [2, 8]},
            scores={"old": 0, "new": 0.6, "transfer": 0.4, "reverse": 0.3},
            total=0.6,
            first=0.4,
            residual=0.2,
            after_new=0.2,
            after_old=0.3,
            first_if_new=0.3,
            interaction=-0.1,
        )
        doc = trial(4, plan, [pair], "new")
        self.assertEqual(doc.count('href="#e2"'), 2)
        self.assertEqual(doc.count('href="#e3"'), 2)
        self.assertIn('href="#e8"', doc)
        self.assertIn("反向移交臂", doc)
        self.assertIn("交互项", doc)
        self.assertIn(
            "<td>+0.4000</td><td>+0.3000</td><td>+0.3000</td><td>+0.2000</td><td>-0.1000</td>", doc
        )
        self.assertIn("三项分别过关", doc)
        # Legacy three-arm journals have no cross flag or reverse outcomes.
        del plan["cross"]
        for k in ("interaction", "first_if_new", "after_new", "after_old"):
            del pair[k]
        for k in ("scores", "ids"):
            del pair[k]["reverse"]
        doc = trial(4, plan, [pair], "transfer")
        self.assertNotIn("反向移交", doc)
        self.assertIn("剩余项", doc)

    def test_policy_configuration_and_version_are_escaped(self):
        run(Flat(), self.path, Options(calls=36))

        def versioned(db):
            for e in events(db):
                if e["type"] == "start":
                    e["data"]["options"]["policy"] = {"name": "<active>"}
                elif e["type"] == "review":
                    e["data"]["policy_version"] = "<version>"
                yield e

        with patch("harness_super.report.events", versioned):
            doc = generate(self.path).read_text()
        self.assertIn("研究策略配置", doc)
        self.assertIn("本次评议的研究策略版本", doc)
        self.assertIn("&lt;active&gt;", doc)
        self.assertIn("&lt;version&gt;", doc)
