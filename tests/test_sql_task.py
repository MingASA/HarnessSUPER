import math
import sqlite3
import unittest
from contextlib import closing
from itertools import product
from statistics import median
from unittest.mock import patch

from harness_super import sql_task


class TestSQLiteTask(unittest.TestCase):
    def setUp(self):
        self.task = sql_task.make_sql()

    def test_all_32_rewrites_meet_python_oracle(self):
        space = self.task.space
        sources = set()
        for values in product(*space.values()):
            config = dict(zip(space, values))
            with self.subTest(config=config):
                obs = self.task.evaluate(config, 17)
                self.assertTrue(obs.valid, obs.detail)
                self.assertEqual(len(obs.samples_us), 9)
                self.assertTrue(all(math.isfinite(x) and x > 0 for x in obs.samples_us))
                self.assertEqual(obs.latency_us, median(obs.samples_us))
                self.assertIn("IDs verified", obs.detail)
                self.assertEqual(obs.gpu_seconds, 0)
                sources.add(obs.source)
        self.assertEqual(len(sources), 32)

    def test_seed_changes_data_not_source(self):
        with closing(sqlite3.connect(":memory:")) as db:
            expected = sql_task._populate(db, 11)
            self.assertEqual([row for row in expected if row[0] < 4], [(0,)])
        with closing(sqlite3.connect(":memory:")) as db:
            self.assertNotEqual(expected, sql_task._populate(db, 12))
        config = self.task.initial | {"orders_index": 3}
        first = self.task.evaluate(config, 11)
        same = self.task.evaluate(dict(reversed(config.items())), 11)
        second = self.task.evaluate(config, 12)
        self.assertTrue(first.valid and same.valid and second.valid)
        self.assertEqual(first.detail, same.detail)
        self.assertEqual(first.source, same.source)
        self.assertEqual(first.source, second.source)
        self.assertEqual(self.task.fingerprint, sql_task.make_sql().fingerprint)
        with patch.object(sql_task.sqlite3, "sqlite_version", "changed"):
            self.assertNotEqual(self.task.fingerprint, sql_task.make_sql().fingerprint)

    def test_caller_cannot_inject_sql_or_extend_space(self):
        self.task.space["rewrite"].append(4)
        with patch.object(sql_task.sqlite3, "connect") as connect:
            for update in (
                {"rewrite": 4},
                {"orders_index": -1},
                {"customers_index": False},
                {"rewrite": 1.0},
                {"rewrite": "SELECT 0"},
                {"sql": "SELECT 0"},
            ):
                obs = self.task.evaluate(self.task.initial | update, 17)
                self.assertFalse(obs.valid)
                self.assertIsNone(obs.latency_us)
                self.assertEqual(obs.source, "")
            connect.assert_not_called()

    def test_duplicated_rows_wrong_cutoff_and_invalid_queries_are_rejected(self):
        sql = sql_task._source(self.task.initial | {"rewrite": 2})
        for damaged in (
            sql.replace("DISTINCT", ""),
            sql.replace(">= 90", "> 90"),
            "SELECT * FROM missing",
            "DELETE FROM orders",
        ):
            with patch.object(sql_task, "_source", return_value=damaged):
                obs = self.task.evaluate(self.task.initial, 18)
            self.assertFalse(obs.valid)
            self.assertEqual(obs.source, damaged)
            self.assertIsNone(obs.latency_us)
            self.assertEqual(obs.samples_us, [])
