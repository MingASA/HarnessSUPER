"""Row-major GEMM. Load this module only for the CUDA task.

See https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
and https://triton-lang.org/main/python-api/generated/triton.language.dot.html
"""

import triton
import triton.language as tl


@triton.jit
def gemm(a, b, c, m, n, k, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    total = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(k, BK)):
        p = block * BK + tl.arange(0, BK)
        left = tl.load(
            a + rows[:, None] * k + p[None, :], (rows[:, None] < m) & (p[None, :] < k), other=0.0
        )
        right = tl.load(
            b + p[:, None] * n + cols[None, :], (p[:, None] < k) & (cols[None, :] < n), other=0.0
        )
        total = tl.dot(left, right, total, input_precision="ieee")
    tl.store(
        c + rows[:, None] * n + cols[None, :], total, (rows[:, None] < m) & (cols[None, :] < n)
    )


def launch(a, b, c, config):
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, config["bm"]), triton.cdiv(n, config["bn"]))
    gemm[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        BM=config["bm"],
        BN=config["bn"],
        BK=config["bk"],
        num_warps=config["warps"],
        num_stages=config["stages"],
    )
