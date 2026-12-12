"""Search algorithms receive archived observations, never an objective callback."""

import math
import unittest
from copy import deepcopy
from types import SimpleNamespace

from harness_super.search import SEARCH_OPS, choose
from harness_super.working import preset, propose, valid_config

BINARY = {"x": [0, 1], "y": [0, 1]}
ORIGIN = {"x": 0, "y": 0}


def row(x, y, us):
    return {"config": {"x": x, "y": y}, "valid": us is not None, "us": us}


class SearchTests(unittest.TestCase):
    def test_seed_changes_future_proposals_and_replay_is_pure(self):
        task = SimpleNamespace(name="example", space={"y": [0, 1, 2], "x": [0, 1, 2]})
        history = [row(0, 0, 100)]
        snapshot = deepcopy((task.space, history))
        for op in SEARCH_OPS:
            with self.subTest(op=op):
                choices = set()
                for seed in range(16):
                    first, trace = propose(task, history, preset(op), seed)
                    second, _ = propose(task, history, preset(op), seed)
                    self.assertEqual(first, second)
                    self.assertEqual(trace["winner"], 0)
                    choices.add((first["x"], first["y"]))
                self.assertGreater(len(choices), 1)
                self.assertEqual((task.space, history), snapshot)

    def test_covers_space_then_returns_an_independent_copy(self):
        space = {"x": [0, 3, -1, 5], "y": [0, 7, 1]}
        for op in SEARCH_OPS:
            with self.subTest(op=op):
                history = []
                for i in range(math.prod(map(len, space.values()))):
                    config = choose(op, space, history, ORIGIN, i)
                    self.assertTrue(valid_config(config, space))
                    self.assertNotIn(config, [h["config"] for h in history])
                    history.append(row(**config, us=100 - i if i % 3 else None))
                after = choose(op, space, history, ORIGIN, 40)
                self.assertIsNot(after, ORIGIN)
                self.assertEqual(after, ORIGIN)
                repeated = {"x": [0, 0], "y": [0]}
                self.assertEqual(choose(op, repeated, [row(0, 0, 1)], ORIGIN, 4), ORIGIN)

    def test_greedy_measures_siblings_before_moving_to_best_neighbor(self):
        space = {"x": [0, 1, 2], "y": [0, 1]}
        history = [row(0, 0, 100), row(1, 0, 80), row(0, 1, None)]
        # x=1 was an improvement, but x=2 still belongs to the original sweep.
        self.assertEqual(
            choose("greedy", space, history, history[1]["config"], 9), {"x": 2, "y": 0}
        )
        history.append(row(2, 0, 20))
        self.assertEqual(
            choose("greedy", space, history, history[-1]["config"], 9), {"x": 2, "y": 1}
        )

    def test_metropolis_warm_acceptance_and_cooled_rejection(self):
        # Both proposed centers have just one unmeasured neighbor. With the
        # stable draws for this path a 10% deterioration passes only while hot.
        start, uphill = row(0, 0, 100), row(1, 0, 110)
        for seed in (1, 20, 300):
            self.assertEqual(
                choose("anneal", BINARY, [start, uphill], ORIGIN, seed), {"x": 1, "y": 1}
            )
            self.assertEqual(
                choose("anneal", BINARY, [start] * 100 + [uphill], ORIGIN, seed), {"x": 0, "y": 1}
            )
            self.assertEqual(
                choose("anneal", BINARY, [start, row(1, 0, None)], ORIGIN, seed), {"x": 0, "y": 1}
            )

    def test_uct_balances_rewards_and_visit_counts_without_duplicate_leaves(self):
        fast, slow = row(0, 0, 10), row(1, 0, 100)
        # The first rollout expands a new prefix before revisiting a known one.
        result = choose("mcts", BINARY, [fast], ORIGIN, 12)
        self.assertEqual(result["x"], 1)
        # Equal visits prefer the better sibling. Repeated evidence eventually
        # changes the UCT choice, even though it never fills the missing leaf.
        self.assertEqual(choose("mcts", BINARY, [fast, slow], ORIGIN, 12), {"x": 0, "y": 1})
        self.assertEqual(choose("mcts", BINARY, [fast] * 25 + [slow], ORIGIN, 12), {"x": 1, "y": 1})
        self.assertEqual(
            choose("mcts", BINARY, [fast] * 25 + [slow, row(1, 1, 10)], ORIGIN, 12),
            {"x": 0, "y": 1},
        )

    def test_sparse_large_space_only_needs_a_single_rollout(self):
        domain = {str(i): [0, 1] for i in range(64)}
        base = dict.fromkeys(domain, 0)
        history = [{"config": base, "valid": True, "us": 1.0}]
        choice = choose("mcts", domain, history, base, 22)
        self.assertTrue(valid_config(choice, domain))
        self.assertEqual(choice["0"], 1)

    def test_unsupported_algorithm_or_empty_axis(self):
        with self.assertRaises(ValueError):
            choose("other", BINARY, [], ORIGIN, 1)
        with self.assertRaises(ValueError):
            choose("anneal", {"x": []}, [], {"x": 0}, 1)
