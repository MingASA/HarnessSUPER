"""Finite, typed kernel generators and fixed external acceptance tests.

All shapes are (M, N, K). Neither the input seed nor the timing harness is a
search parameter. Sources are recorded even if compilation or validation fails.
"""

import hashlib
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from .contracts import Observation

_CPU_SPACE = {
    "schedule": [0, 1],
    "bm": [1, 4, 8, 16, 32],
    "bn": [8, 16, 32, 64, 128],
    "bk": [8, 16, 32, 64, 128],
}
_GPU_SPACE = {
    "bm": [16, 32, 64, 128],
    "bn": [16, 32, 64, 128],
    "bk": [16, 32, 64],
    "warps": [2, 4, 8],
    "stages": [2, 3, 4],
}
_FLAGS = ("-O3", "-march=native", "-std=c11")
_SAMPLES = 9
_REPS = 4
_CHECK_SHAPES = ((3, 5, 2), (37, 71, 53))


def _valid(config, space):
    return (
        isinstance(config, dict)
        and config.keys() == space.keys()
        and all(type(config[k]) is int and config[k] in allowed for k, allowed in space.items())
    )


def _invalid(detail, source="", gpu_seconds=0.0):
    return Observation(
        valid=False,
        latency_us=None,
        samples_us=[],
        detail=detail,
        source=source,
        gpu_seconds=gpu_seconds,
    )


def _measured(samples, source, detail, gpu_seconds=0.0):
    if len(samples) != _SAMPLES or not all(math.isfinite(x) and x > 0 for x in samples):
        return _invalid("invalid clock samples", source, gpu_seconds)
    return Observation(
        valid=True,
        latency_us=statistics.median(samples),
        samples_us=samples,
        detail=detail,
        source=source,
        gpu_seconds=gpu_seconds,
    )


def _fingerprint(*parts):
    # Any edit to acceptance, templates, or benchmarking must segregate experience.
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(repr(parts).encode())
    return digest.hexdigest()


_CPU_PREAMBLE = r"""
#include <string.h>
static inline int cap(int a, int b) { return a < b ? a : b; }

// The benchmark calls this function repeatedly with identical pointers.
__attribute__((noipa))
void gemm(int m, int n, int k, const float *restrict a,
          const float *restrict b, float *restrict c) {
    memset(c, 0, (size_t)m * n * sizeof(float));
    for (int row = 0; row < m; row += BM)
        for (int col = 0; col < n; col += BN)
            for (int p = 0; p < k; p += BK)
                for (int i = row; i < cap(row+BM,m); ++i) {
"""
_CPU_SCHEDULES = (
    r"""                    for (int j = col; j < cap(col+BN,n); ++j) {
                        float acc = c[i*n+j];
                        for (int u = p; u < cap(p+BK,k); ++u)
                            acc += a[i*k+u] * b[u*n+j];
                        c[i*n+j] = acc;
                    }
""",
    r"""                    for (int u = p; u < cap(p+BK,k); ++u) {
                        float x = a[i*k+u];
                        for (int j = col; j < cap(col+BN,n); ++j)
                            c[i*n+j] += x * b[u*n+j];
                    }
""",
)


def _cpu_source(config):
    defines = "".join(f"#define {k.upper()} {config[k]}\n" for k in ("bm", "bn", "bk"))
    return defines + _CPU_PREAMBLE + _CPU_SCHEDULES[config["schedule"]] + "                }\n}\n"


# A separate translation unit keeps the oracle and the measurement loop out
# of the generated source. No fast-math, so NaNs cannot bypass the comparison.
_CPU_DRIVER = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
extern void gemm(int, int, int, const float *, const float *, float *);
static uint32_t state;
static float draw(void) {
    state = state*1664525u + 1013904223u;
    return (float)(state >> 8) / 8388608.0f - 1.0f;
}
static double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(2);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void verify(int m, int n, int k, const float *a, const float *b, const float *c) {
    for (int i=0; i<m; ++i)
        for (int j=0; j<n; ++j) {
            double ref=0;
            for (int u=0; u<k; ++u)
                ref += (double)a[i*k+u] * b[u*n+j];
            float got = c[i*n+j];
            if (!isfinite(got) || fabs(got-ref) > 2e-5 + 1e-5*fabs(ref)) {
                fprintf(stderr, "wrong output (%d,%d,%d) [%d,%d] %.9g vs %.9g",
                        m,n,k,i,j,got,ref);
                exit(1);
            }
        }
}
static void trial(int m, int n, int k, int samples, int reps) {
    float *a=malloc(m*k*sizeof(float)), *b=malloc(k*n*sizeof(float));
    float *c=malloc(m*n*sizeof(float));
    if (!a || !b || !c) exit(3);
    for (int i=0; i<m*k; ++i) a[i]=draw();
    for (int i=0; i<k*n; ++i) b[i]=draw();
    for (int i=0; i<m*n; ++i) c[i]=NAN;
    gemm(m,n,k,a,b,c);
    verify(m,n,k,a,b,c);
    if (samples) {
        for (int i=0; i<3; ++i) gemm(m,n,k,a,b,c);
        for (int s=0; s<samples; ++s) {
            double start=seconds();
            for (int r=0; r<reps; ++r) gemm(m,n,k,a,b,c);
            printf("%.9f\n", (seconds()-start)*1e6/reps);
        }
        verify(m,n,k,a,b,c);
    }
    free(a); free(b); free(c);
}
int main(int argc, char **argv) {
    state=(uint32_t)strtoul(argv[1],NULL,10);
    for (int i=2; i+2<argc; i+=3)
        trial(atoi(argv[i]),atoi(argv[i+1]),atoi(argv[i+2]),
              i+3==argc ? SAMPLES : 0,REPS);
}
"""


class CPU:
    name = "cpu"
    shape = (80, 128, 96)
    initial = {"schedule": 0, "bm": 1, "bn": 128, "bk": 128}

    @property
    def space(self):
        return {k: v.copy() for k, v in _CPU_SPACE.items()}

    def __init__(self):
        self.compiler = shutil.which("gcc")
        if not self.compiler:
            raise RuntimeError("CPU GEMM requires gcc on PATH")
        # GCC scans PATH to find the linker. Avoid costly WSL host path lookups.
        self.tool_path = os.pathsep.join((str(Path(self.compiler).parent), os.defpath))
        version = subprocess.check_output([self.compiler, "--version"], text=True).splitlines()[0]
        info = Path("/proc/cpuinfo")
        model = platform.processor()
        if info.exists():
            model = next(
                (
                    x.split(":", 1)[1].strip()
                    for x in info.read_text().splitlines()
                    if x.startswith("model name")
                ),
                model,
            )
        self.fingerprint = _fingerprint(
            self.name, self.shape, platform.machine(), model, version, _FLAGS
        )

    def evaluate(self, config: dict[str, int], seed: int) -> Observation:
        if not _valid(config, _CPU_SPACE):
            return _invalid("config outside CPU generator space")
        source = _cpu_source(config)
        dimensions = [str(x) for shape in (*_CHECK_SHAPES, self.shape) for x in shape]
        try:
            with tempfile.TemporaryDirectory(prefix="hs-gemm-") as tmp:
                root = Path(tmp)
                (root / "candidate.c").write_text(source)
                (root / "driver.c").write_text(_CPU_DRIVER)
                subprocess.run(
                    [
                        self.compiler,
                        *_FLAGS,
                        f"-DSAMPLES={_SAMPLES}",
                        f"-DREPS={_REPS}",
                        "candidate.c",
                        "driver.c",
                        "-o",
                        "run",
                        "-lm",
                    ],
                    env={**os.environ, "PATH": self.tool_path},
                    cwd=tmp,
                    check=True,
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                proc = subprocess.run(
                    ["./run", str(seed & 0xFFFFFFFF), *dimensions],
                    cwd=tmp,
                    check=True,
                    text=True,
                    capture_output=True,
                    timeout=5,
                )
                samples = [float(x) for x in proc.stdout.splitlines()]
        except subprocess.CalledProcessError as exc:
            return _invalid((exc.stderr or str(exc))[:800], source)
        except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
            return _invalid(str(exc)[:800], source)
        return _measured(samples, source, f"FP64 oracle passed, CPU FP32 GEMM {self.shape}")


class Triton:
    name = "triton"
    shape = (1024, 1024, 512)
    initial = {"bm": 16, "bn": 16, "bk": 16, "warps": 2, "stages": 2}

    @property
    def space(self):
        return {k: v.copy() for k, v in _GPU_SPACE.items()}

    def __init__(self):
        try:
            import torch

            from . import kernel_triton
        except ImportError as exc:
            raise RuntimeError("Triton GEMM requires CUDA PyTorch and Triton") from exc
        if not torch.version.cuda or not torch.cuda.is_available():
            raise RuntimeError("Triton GEMM requires an available NVIDIA CUDA GPU")
        self.torch = torch
        self.launch = kernel_triton.launch
        self.source = Path(kernel_triton.__file__).read_text()
        self.fingerprint = _fingerprint(
            self.name,
            self.shape,
            self.source,
            torch.cuda.get_device_name(),
            torch.cuda.get_device_capability(),
            torch.version.cuda,
            torch.__version__,
            kernel_triton.triton.__version__,
        )

    def evaluate(self, config: dict[str, int], seed: int) -> Observation:
        if not _valid(config, _GPU_SPACE):
            return _invalid("config outside Triton generator space")
        source = self.source + f"\nCONFIG = {dict(sorted(config.items()))!r}\n"
        start = time.perf_counter()
        try:
            samples = self._benchmark(config, seed)
        except Exception as exc:
            # A tile exceeding the device resource limit is a failed candidate.
            return _invalid(
                f"{type(exc).__name__}: {exc}"[:800], source, time.perf_counter() - start
            )
        # Charge device reservation including initialization, JIT, and validation.
        return _measured(
            samples,
            source,
            f"FP64 oracle passed, GPU FP32 GEMM {self.shape}",
            time.perf_counter() - start,
        )

    def _benchmark(self, config, seed):
        torch = self.torch
        rng = torch.Generator(device="cuda").manual_seed(seed & 0xFFFFFFFF)
        samples = []
        for m, n, k in (*_CHECK_SHAPES, self.shape):
            opts = {"generator": rng, "device": "cuda", "dtype": torch.float32}
            a = torch.rand((m, k), **opts) * 2 - 1
            b = torch.rand((k, n), **opts) * 2 - 1
            c = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float32)
            expected = a.double() @ b.double()
            self.launch(a, b, c, config)
            torch.testing.assert_close(c.double(), expected, atol=1e-4, rtol=2e-5)
            if (m, n, k) == self.shape:
                for _ in range(3):
                    self.launch(a, b, c, config)
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                for _ in range(_SAMPLES):
                    begin.record()
                    for _ in range(_REPS):
                        self.launch(a, b, c, config)
                    end.record()
                    end.synchronize()
                    samples.append(begin.elapsed_time(end) * 1e3 / _REPS)
                torch.testing.assert_close(c.double(), expected, atol=1e-4, rtol=2e-5)
        return samples


def make_task(name: str):
    if name == "cpu":
        return CPU()
    if name == "triton":
        return Triton()
    raise ValueError(f"unknown workload {name!r}")
