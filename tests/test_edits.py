"""Integration controls for policy code, whole-team replacement and permissions."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from harness_super import Observation, Options, plugins, run
from harness_super.council import route
from harness_super.edits import SCOPES, apply_edit, authorize
from harness_super.journal import events, read, snapshot
from harness_super.meta import Board
from harness_super.working import digest, node, preset


class Ladder:
    """The old worker only knows a flat plateau. Each new rung halves latency."""

    name = "ladder"
    fingerprint = "ladder-v1"
    space = {"x": list(range(80))}
    initial = {"x": 0}

    def __init__(self, cap):
        self.cap = cap

    def evaluate(self, config, seed):
        x = config["x"]
        value = 100 / (2 ** min(max(0, x - 40), self.cap))
        return Observation(True, value, [value], "controlled", str(x))


class EditTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_eight_scopes_no_escape_or_backdoor(self):
        lab = preset("lab")
        self.assertEqual(len(SCOPES), 8)
        for path, scope, before, after in (
            ("window", "memory", 32, 8),
            ("nodes.1.parent", "topology", 0, -1),
            ("nodes.1.count", "schedule", 6, 8),
            ("estimate", "evaluation", "conservative", "median"),
            ("feedback", "feedback", "repair", "restart"),
        ):
            change = dict(base=digest(lab), mode="point", path=path, before=before, after=after)
            _, audit = apply_edit(lab, change, Ladder.space, [scope])
            self.assertEqual(audit["changes"][0]["scope"], scope)
            with self.assertRaises(ValueError):
                apply_edit(lab, change, Ladder.space, SCOPES - {scope})
            with self.assertRaises(ValueError):
                apply_edit(lab, dict(change, before=after), Ladder.space)
        with self.assertRaisesRegex(ValueError, "outside grants"):
            authorize(lab, preset("local"), Ladder.space, SCOPES - {"team"})
        with self.assertRaises(ValueError):
            apply_edit(lab, dict(mode="swap", base="stale", preset="mcts"), Ladder.space)
        with self.assertRaises(ValueError):
            authorize(lab, dict(lab, oracle="pass"), Ladder.space, SCOPES)

    def test_point_must_change_code_without_changing_other_fields(self):
        lab = preset("lab")
        change = dict(
            mode="point",
            line=2,
            base=digest(lab),
            before=lab["score"]["python"].splitlines()[1],
            after='    return x["x"]',
        )
        program, audit = apply_edit(lab, change, Ladder.space, ["evolution"])
        self.assertNotEqual(lab, program)
        self.assertEqual(audit["rollback"], digest(lab))
        with self.assertRaises(ValueError):
            apply_edit(lab, dict(change, after="    return open('example')"), Ladder.space)

    def test_no_unauthorized_comparison(self):
        for i, (edits, grants) in enumerate([("point", ["search"]), ("swap", ["memory"])]):
            folder = self.root / str(i)
            agenda = [
                dict(at=1, hypothesis="test", edit=dict(mode="swap", node=0, search="anneal"))
            ]
            run(Ladder(5), folder, Options(start="mcts", edits=edits, grants=grants, agenda=agenda))
            with closing(read(folder)) as db:
                review = next(events(db, "review"))["data"]
                self.assertIn("agenda", review["veto"])
                self.assertFalse(list(events(db, "precommit")))
                self.assertEqual(snapshot(db)["program"], preset("mcts"))

    def test_live_code_and_operator_edits_are_applied_and_reverted(self):
        with patch.dict(plugins._REGISTRY):
            plugins.register("flat", lambda task, h, b, s: {"x": len(h)}, "v1")
            plugins.register("step", lambda task, h, b, s: {"x": 40 + len(h)}, "v1")
            for mode in ("point", "swap"):
                for cap, outcome in [(1, "graft"), (4, "rollback"), (20, "retain")]:
                    start = preset("local")
                    start["nodes"] = [node("plugin:flat")]
                    change = {"mode": "swap", "node": 0, "search": "plugin:step"}
                    if mode == "point":
                        start["nodes"].append(node("plugin:step"))
                        start["score"] = {"python": 'def score(f, x):\n    return 0 - x["x"]\n'}
                        change = dict(
                            mode=mode,
                            line=2,
                            before='    return 0 - x["x"]',
                            after='    return x["x"]',
                        )
                    folder = self.root / (mode + str(cap))
                    options = Options(
                        program=start, agenda=[dict(at=1, hypothesis="known ladder", edit=change)]
                    )
                    run(Ladder(cap), folder, options)
                    with closing(read(folder)) as db:
                        state = snapshot(db)
                        record = state["credit"][0]
                        self.assertEqual(record["result"], outcome)
                        self.assertEqual(record["patch"]["mode"], mode)
                        self.assertEqual(state["program"] == start, outcome != "retain")
                        self.assertTrue(any(h["config"]["x"] > 40 for h in state["history"]))
                        if outcome == "rollback":
                            self.assertEqual(len(state["versions"]), 3)
                            self.assertEqual(state["versions"][0], state["versions"][-1])

    def test_meta_organization_learns_and_critic_can_only_veto(self):
        _, ledger = route("auto", [dict(panel="solo", result="reject")] * 6, 50, 1)
        self.assertEqual(ledger["solo"]["failure"], 7)
        state = dict(
            program=preset("lab"),
            credit=[],
            gains=[],
            history=[dict(event=i, config={"x": i}, us=100, valid=True, noise=0) for i in range(4)],
        )
        req = dict(problem="plateau", request=["help"], evidence=[1, 2, 3], noise=0, stall=4)

        def veto(role, prompt, ctx, seed):
            return {"veto": [c["id"] for c in ctx["alternatives"]] + ["injected"], "reason": "weak"}

        result = Board().investigate(Ladder(1), state, req, 50, 1, True, critique=veto)
        self.assertEqual(len(result["critique"]["veto"]), 3)
        self.assertFalse(set(result["critique"]["veto"]) & {x["id"] for x in result["bids"]})
        solo = Board(panel="solo").investigate(Ladder(1), state, req, 50, 1, True)
        self.assertEqual(len(solo["bids"]), 1)
