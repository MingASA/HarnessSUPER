from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from harness_super import Options, run
from harness_super.journal import events, read
from harness_super.rehearse import rehearse
from harness_super.research_policy import ResearchPolicy
from tests.test_runtime import World


class RehearsalTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = ResearchPolicy(rank="def score(f, x):\n    return -1")
        self.task = World()
        run(self.task, self.root, Options(calls=54, policy=asdict(self.base)))

    def test_first_divergence_and_no_task_cost(self):
        same = rehearse(self.root, asdict(self.base))
        self.assertIsNone(same["first_change"])
        self.assertGreater(len(same["reviews"]), 1)
        before = (self.root / "journal.sqlite").read_bytes()
        edited = replace(self.base, rank="def score(f, x):\n    return 1")
        result = rehearse(self.root, asdict(edited))
        self.assertEqual(result["first_change"], same["reviews"][0]["review"])
        self.assertEqual(len(result["reviews"]), 1)
        self.assertEqual(result["reviews"][0]["old"]["decision"], "continue")
        self.assertEqual(result["reviews"][0]["new"]["decision"], "challenge")
        self.assertEqual(result["new_calls"], 0)
        self.assertEqual(self.task.calls, 54)
        self.assertEqual(before, (self.root / "journal.sqlite").read_bytes())

    def test_price_and_unsupported_changes(self):
        costlier = replace(self.base, price_weight=0.8)
        first = rehearse(self.root, asdict(costlier))["reviews"][0]
        with closing(read(self.root)) as db:
            bid = next(r["data"] for r in events(db, "review") if r["id"] == first["review"])[
                "bids"
            ][0]
        self.assertAlmostEqual(
            first["new"]["keep"] - first["old"]["keep"],
            (0.8 - self.base.price_weight) * bid["features"]["budget_fraction"],
        )
        with self.assertRaisesRegex(ValueError, "live forks"):
            rehearse(self.root, asdict(replace(self.base, panel="solo")))
