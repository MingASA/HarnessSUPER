"""Synthetic ledgers only. The private H200 archive is not a test dependency."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from statistics import geometric_mean

from harness_super.archive import make_archive


def rows(number, times):
    return [
        {
            "round": number,
            "archive_round": number + 10,
            "evaluation_archive_round": number + 20,
            "measurement_id": f"test-{number}",
            "m": m,
            "status": "PASSED",
            "finite_and_correct": True,
            "timing_exclusion": "",
            "failed_recheck_jobs": "",
            "gpu_condition": "dedicated_recheck",
            "max_cosine_error": 1e-6,
            "us": t,
            "correctness_input_groups": 3,
            "timed_input_groups": 3,
            "intent": "private note",
            "speedup": 999,
        }
        for m, t in zip((8, 128, 1024), times)
    ]


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "results").mkdir()

    def task(self, data):
        with (self.root / "results/candidate_shapes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        return make_archive(str(self.root))

    def test_dispatch_is_one_frozen_observation(self):
        task = self.task(rows(2, [1, 100, 40]) + rows(1, [3, 10, 50]))
        config = {"m8": 1, "m128": 0, "m1024": 1}
        result = task.evaluate(config, seed=7)
        self.assertTrue(result.valid)
        self.assertEqual(task.evaluate(config, seed=42), result)
        self.assertEqual(result.samples_us, [result.latency_us])
        self.assertEqual(result.gpu_seconds, 0)
        self.assertAlmostEqual(result.latency_us, geometric_mean([1, 10, 40]))
        self.assertNotIn("private note", result.source)
        dispatch = json.loads(result.source)["dispatch"]
        self.assertEqual(dispatch["m8"], {"archive_round": 12, "evaluation_archive_round": 22})
        self.assertEqual(dispatch["m128"]["archive_round"], 11)

    def test_exclude_whole_candidate_even_if_fast_on_other_shapes(self):
        bad = [
            {"status": "SMOKE_ONLY"},
            {"finite_and_correct": False},
            {"timing_exclusion": "contention"},
            {"failed_recheck_jobs": "7"},
            {"us": 0},
            {"us": "nan"},
            {"us": "inf"},
            {"max_cosine_error": 0.3},
            {"max_cosine_error": "nan"},
            {"gpu_condition": "external_overlap"},
            {"timed_input_groups": 0},
            {"correctness_input_groups": 1},
        ]
        data = rows(1, [10, 10, 10]) + rows(2, [1, 1])
        for i, patch in enumerate(bad, start=3):
            candidate = rows(i, [1, 1, 1])
            candidate[1].update(patch)
            data.extend(candidate)
        task = self.task(data)
        self.assertEqual(task.space["m8"], [0])
        self.assertAlmostEqual(task.evaluate(task.initial, 0).latency_us, 10)

    def test_fail_closed_on_ambiguous_provenance_and_invalid_indices(self):
        data = rows(1, [1, 2, 3])
        task = self.task(data)
        for index in (-1, 1, False, 0.0):
            with self.assertRaises(ValueError):
                task.evaluate({**task.initial, "m8": index}, 123)
        with self.assertRaises(ValueError):
            task.evaluate({"m8": 0}, 0)
        with self.assertRaises(ValueError):
            self.task(data[:2])
        with self.assertRaises(ValueError):
            self.task(data + data)
        data[1]["measurement_id"] = "different"
        with self.assertRaises(ValueError):
            self.task(data)

    def test_workload_and_ledger_are_versioned_separately_from_holdout(self):
        data = rows(1, [1, 2, 3])
        original = self.task(data)
        (self.root / "results/best_candidates.json").write_text("unreadable")
        self.assertEqual(self.task(data).fingerprint, original.fingerprint)
        (self.root / "experiment_variant.json").write_text('{"name":"down-w4a8"}')
        down = self.task(data)
        self.assertNotEqual(down.fingerprint, original.fingerprint)
        data[0]["us"] = 1000
        self.assertNotEqual(self.task(data).fingerprint, down.fingerprint)
        self.assertAlmostEqual(
            original.evaluate(original.initial, 0).latency_us, geometric_mean([1, 2, 3])
        )
