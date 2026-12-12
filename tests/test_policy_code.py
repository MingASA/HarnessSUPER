import unittest
from textwrap import indent

from harness_super.policy_code import DEFAULT_SOURCE, compile_score, edit_line


def policy(body):
    return "def score(f, x):\n" + indent(body, "    ") + "\n"


class TestEditedScore(unittest.TestCase):
    def setUp(self):
        self.features = {"fit", "rarity", "risk"}
        self.space = {"block": [8, 16], "schedule": [0, 1]}

    def build(self, source):
        return compile_score(source, self.features, self.space)

    def test_exact_line_edit_changes_ranking_and_preserves_context(self):
        old = '    return f["fit"] + 0.3 * f["rarity"]'
        new = '    return f["fit"] + 2 * f["rarity"]'
        self.assertEqual(edit_line(DEFAULT_SOURCE, 2, old, new), policy(new.strip()))
        text = DEFAULT_SOURCE.replace("\n", "\r\n") + "# keep this comment"
        edited = edit_line(text, 2, old, new)
        self.assertEqual(edited, text.replace(old, new))
        a, b = dict(fit=1, rarity=0), dict(fit=0, rarity=1)
        baseline, changed = self.build(text), self.build(edited)
        self.assertGreater(baseline(a, {}), baseline(b, {}))
        self.assertLess(changed(a, {}), changed(b, {}))
        self.assertEqual(edit_line("a\nb", 2, "b", "c"), "a\nc")

    def test_bad_line_number_stale_preimage_and_multiline_rejected(self):
        for args in [
            (0, "a", "c"),
            (3, "b", "c"),
            (True, "a", "c"),
            (1, " b", "x"),
            (1, "a\n", "c"),
            (2, "b", "y\n"),
            (1, "a", "x\ry"),
            (1, "a", "x\u2028y"),
            (1, "a", 3),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                edit_line("a\nb", *args)

    def test_closures_definite_assignment_and_early_return(self):
        score = self.build(
            policy(
                'a = -f["risk"]\n'
                'if x["block"] == 16 and not (a < -3):\n'
                '    bonus = max(1, f["fit"], +2)\n'
                'elif a == 0 or x["schedule"] != 0:\n'
                "    return 0\n"
                "else:\n"
                "    bonus = 0.5\n"
                "a = a + bonus\n"
                "return min(10, a) if a >= 1 else a / 2"
            )
        )
        self.space["block"].clear()
        features = dict(fit=5, risk=1)
        self.assertEqual(score(features, dict(block=16, schedule=0)), 4)
        self.assertEqual(score(features, dict(block=8, schedule=1)), 0)
        self.assertEqual(score(features, dict(block=8, schedule=0)), -0.25)
        self.assertEqual(features, dict(fit=5, risk=1))
        self.assertIsInstance(score(dict(fit=2, risk=0), dict(block=8, schedule=0)), float)

    def test_safe_arithmetic(self):
        for expr, expected in [
            ("1 / 0", 0),
            ("2 - 3 * 4", -10),
            ("-1 / 1e-320", -1e6),
            ("1e6 * 1e6", 1e6),
        ]:
            self.assertEqual(self.build(policy("return " + expr))({}, {}), expected)

    def test_static_rejection_even_when_branch_would_not_run(self):
        bodies = [
            "return",
            "pass",
            "return True",
            "return f",
            "return unknown",
            "return x['fit']",
            "return f['bad']",
            "return f[x['block']]",
            "return 2 if 1 == 1 else x['unused']",
            "if 1 == 2:\n    return 1",
            "if x['block'] == 8:\n    a = 1\nreturn a",
            "a = a + 2\nreturn a",
            "if 1:\n    return 0\nreturn 1",
            "return 1\nreturn 2",
            "return 1e999",
            "return 1000001",
            "return 1j",
            "return '1'",
            "return 1 > 0",
            "return min(1)",
            "return max(1, 2, key=f)",
            "return min(*[2, 3])",
            "f = 3\nreturn f",
            "x['block'] = 8\nreturn 1",
            "return f.__class__",
            "return __import__('os')",
            "import os\nreturn 0",
            "return (lambda: 1)()",
            "for i in x:\n    return i",
            "while True:\n    pass",
            "return 2 ** 1000",
            "return [i for i in x]",
            "return (a := 1)",
            "return score(f, x)",
            "return 0 if 0 == 0 else open('file')",
            "global x\nreturn 1",
        ]
        bad = [policy(body) for body in bodies]
        bad += [
            "",
            DEFAULT_SOURCE * 2,
            "@deco\n" + DEFAULT_SOURCE,
            "async " + DEFAULT_SOURCE,
            "return 1",
            "def score(f, x) -> float: return 1",
            "def score(f, x):\n" + "  return " + "1+" * 120 + "2",
            policy("return " + "-" * 1800 + "1"),
            "#x\n" * 65 + DEFAULT_SOURCE,
            policy("return 1") + "#" + "é" * 1010,
        ]
        bad += [
            f"def score({args}): return 1"
            for args in ["f", "x, f", "f, x=2", "f, x, *args", "f, x, **kw", "f, *, x", "f: int, x"]
        ]
        for text in bad:
            with self.subTest(text=text[:90]), self.assertRaises(ValueError):
                self.build(text)

    def test_compile_requires_valid_input_schema(self):
        for domain in ([], [True], [2.0], [10**7], None):
            with self.assertRaises(ValueError):
                compile_score(policy('return x["k"]'), set(), {"k": domain})
        with self.assertRaises(ValueError):
            compile_score(DEFAULT_SOURCE, "fit rarity", {})

    def test_runtime_inputs_must_be_numeric_and_knobs_in_domain(self):
        score = self.build(policy('return f["fit"] + x["block"]'))
        for f, x in [
            ({}, {"block": 8}),
            ({"fit": 1}, {}),
            ({"fit": True}, {"block": 8}),
            ({"fit": float("nan")}, {"block": 8}),
            ({"fit": 1}, {"block": 8.0}),
            ({"fit": object()}, {"block": 8}),
            ({"fit": 1}, {"block": 19}),
        ]:
            with self.assertRaises(ValueError):
                score(f, x)
