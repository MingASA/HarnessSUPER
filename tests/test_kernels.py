import math
import os
import shutil
import statistics
import sys
import unittest
from unittest.mock import patch

from harness_super import kernels


@unittest.skipUnless(shutil.which("gcc"), "CPU backend requires GCC")
class TestCPU(unittest.TestCase):
    def setUp(self):
        self.task = kernels.make_task("cpu")

    def test_schedules_and_tail_checks(self):
        task = self.task
        first = task.evaluate(task.initial, 73)
        tiled = task.evaluate({"schedule": 1, "bm": 32, "bn": 64, "bk": 64}, -3)
        for obs in (first, tiled):
            self.assertTrue(obs.valid, obs.detail)
            self.assertEqual(len(obs.samples_us), 9)
            self.assertTrue(all(math.isfinite(x) and x > 0 for x in obs.samples_us))
            self.assertEqual(obs.latency_us, statistics.median(obs.samples_us))
            self.assertEqual(obs.gpu_seconds, 0.0)
            self.assertIn("void gemm", obs.source)
            self.assertNotIn("verify(", obs.source)
        self.assertNotEqual(first.source, tiled.source)
        self.assertEqual(first.source, kernels._cpu_source(dict(reversed(task.initial.items()))))
        self.assertEqual(task.fingerprint, kernels.make_task("cpu").fingerprint)

    def test_rejects_invalid_or_extra_parameters_before_compilation(self):
        task = self.task
        task.space["bm"].append(3)
        with patch("subprocess.run") as run:
            for config in (
                {},
                {"bm": 3},
                {"bm": True},
                {"bm": "1\n#error"},
                {"bm": 1.0},
                {"SAMPLES": 1},
            ):
                proposed = task.initial | config if config else {}
                obs = task.evaluate(proposed, 0)
                self.assertFalse(obs.valid)
                self.assertIsNone(obs.latency_us)
            run.assert_not_called()

    def test_oracle_rejects_wrong_and_missing_outputs(self):
        task = self.task
        source = kernels._cpu_source(task.initial)
        for fault in ("if (n == 71) c[0] += 1;", 'if (m == 80) c[9] = __builtin_nanf("");'):
            damaged = source.rsplit("}", 1)[0] + fault + "}"
            with patch.object(kernels, "_cpu_source", return_value=damaged):
                obs = task.evaluate(task.initial, 123)
            self.assertFalse(obs.valid)
            self.assertIsNone(obs.latency_us)
            self.assertEqual(obs.samples_us, [])
            self.assertIn("wrong output", obs.detail)
            self.assertEqual(obs.source, damaged)


class TestSelection(unittest.TestCase):
    def test_no_silent_fallback(self):
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                kernels.make_task("triton")
        with self.assertRaises(ValueError):
            kernels.make_task("unknown")

    @unittest.skipUnless(os.environ.get("HS_TEST_CUDA") == "1", "set HS_TEST_CUDA=1 on CUDA")
    def test_triton(self):
        task = kernels.make_task("triton")
        obs = task.evaluate(task.initial, 731)
        self.assertTrue(obs.valid, obs.detail)
        self.assertGreater(obs.gpu_seconds, 0)
        self.assertEqual(obs.latency_us, statistics.median(obs.samples_us))
        self.assertIn("CONFIG =", obs.source)
        self.assertIn("@triton.jit", obs.source)
