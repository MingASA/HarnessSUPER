import json
import re
import tempfile
import unittest
from pathlib import Path

from harness_super.evolution import select
from harness_super.meta_report import generate, render


def tournament():
    def arm(artifact, us, calls=28):
        return dict(
            artifact=artifact,
            final_us=us,
            usage=dict(calls=calls, wall_s=0.1),
            outcomes=[dict(id="probe", result="reject")],
        )

    def case(seed):
        return dict(
            seed=seed,
            prefix=arm("base", 10, 5),
            arms=dict(
                fixed=arm("matching", 5.1), incumbent=arm("previous", 6), timing=arm("matching", 5)
            ),
        )

    screening = case(1)
    screening["arms"]["allocation"] = arm("matching", 5)
    validation = [case(2), case(3)]
    verdict, tests = select(validation, "timing", 0.01)
    initial = {"stall": 2, "rank": "return 0"}
    proposal = dict(
        policy=dict(stall=3, rank="return 0"), version="one", reason={"hypothesis": "wait"}
    )
    other = dict(
        policy=dict(stall=2, rank="return new_score"),
        version="two",
        reason={"outcomes": {"retain": 1}},
    )
    design = dict(
        task="forge-humming-h200-fixture",
        initial=initial,
        required=295,
        design=dict(
            seed=0, calls=28, prefix=5, budget=300, margin=0.01, start="local", mode="cross"
        ),
    )
    generation = dict(
        generation=1,
        before="previous",
        after="previous",
        screen=[screening],
        holdout=validation,
        tests=tests,
        verdict=verdict,
        finalist="timing",
        proposals=dict(timing=proposal, allocation=other),
    )
    result = dict(
        version="previous",
        policy=initial,
        generations=[generation],
        usage=dict(calls=295, wall_s=1.3, gpu_s=0, models=0, tokens=0, dollars=0),
    )
    return design, result


class MetaReportTests(unittest.TestCase):
    def test_offline_paired_results_and_prefix_accounting(self):
        design, result = tournament()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename, content in (("design", design), ("result", result)):
                (root / f"{filename}.json").write_text(json.dumps(content))
            path = generate(root)
            self.assertEqual(path, root / "report.html")
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            html = path.read_text()
        for part in (
            "screening scores tied",
            "rollback",
            "same artifact as fixed search",
            "1.2000×",
            "1.0000×",
            "No new GPU measurements",
            "Shared prefixes 15",
            "Screening forks 112",
            "Validation forks 168",
            "295 calls",
        ):
            self.assertIn(part, html)
        self.assertNotIn("do not reconcile", html)
        for href in re.findall(r' href="([^"]*)"', html):
            self.assertTrue(href.startswith("#"))
            self.assertIn(f'id="{href[1:]}"', html)

    def test_escape_policy_code_extra_reasons_and_evidence(self):
        design, result = tournament()
        attack = '</pre><script>alert(1)</script><img src="fake">'
        g = result["generations"][0]
        g["proposals"]["timing"]["reason"] = {"hypothesis": attack, "optional": attack}
        g["proposals"]["allocation"]["policy"]["rank"] = attack
        g["holdout"][0]["arms"]["incumbent"]["outcomes"][0]["id"] = attack
        page = render(design, result)
        self.assertNotIn("<script", page)
        self.assertNotIn("<img", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("optional", page)
        self.assertIn("Ranking code changes", page)

    def test_successful_policy_is_next_generation_parent(self):
        design, result = tournament()
        first = result["generations"][0]
        for c in first["holdout"]:
            c["arms"]["fixed"].update(artifact="other", final_us=7)
        first["verdict"], first["tests"] = select(first["holdout"], "timing", 0.01)
        first["after"] = "one"
        result["generations"].append({**first, "generation": 2, "before": "one"})
        design["required"] = result["usage"]["calls"] = 590
        design["design"]["budget"] = 600
        result.update(version="one", policy=first["proposals"]["timing"]["policy"])
        page = render(design, result)
        self.assertIn("cleared both comparisons", page)
        self.assertIn("<td>stall</td><td>3</td><td><b>2</b>", page.split('id="g2"')[1])
        self.assertNotIn("do not reconcile", page)
