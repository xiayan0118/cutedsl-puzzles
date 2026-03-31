"""
# Puzzle 3: Layout Algebra

Layouts are THE core abstraction in CuTe. A Layout is a pair (shape, stride)
that maps logical coordinates to linear memory offsets.

    offset = coord[0] * stride[0] + coord[1] * stride[1] + ...

For a 4x3 matrix:
    Row-major (C order): shape=(4,3), stride=(3,1) — rows are contiguous
    Col-major (F order): shape=(4,3), stride=(1,4) — cols are contiguous

This puzzle asks you to use layouts to copy a 2D matrix from one buffer
to another, transposing it in the process. You'll read with a row-major
layout and write with a col-major layout (or vice versa).

## What you'll learn
- cute.make_layout(shape, stride) to create layouts
- cute.make_tensor(ptr, layout) to create a tensor view over memory
- How shape and stride determine row-major vs col-major
- Indexing into 2D CuTe tensors: tensor[i, j]

## Rules
- Only modify code inside the YOUR CODE HERE blocks
- Transpose a 4x8 matrix: out[j, i] = in[i, j]
- Use a flat 1D launch: one thread per element
"""

import cutlass
import cutlass.cute as cute
import torch

from lib.harness import check


M = 4
N = 8


# ============================================================
# REFERENCE: Expected behavior (PyTorch)
# ============================================================
def reference(a):
    return a.T.contiguous()


# ============================================================
# PUZZLE: Fill in the YOUR CODE HERE blocks
# ============================================================

@cute.kernel
def transpose_kernel(
    A: cute.Tensor,   # Input:  MxN, row-major
    B: cute.Tensor,   # Output: NxM, row-major
    m: cutlass.Constexpr[int],
    n: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    gid = bidx * bdim + tidx

    # Step 1: Convert flat global_id to 2D coordinates (i, j) in the MxN input
    # i = row index, j = col index
    # === YOUR CODE HERE ===

    # Step 2: Read A[i, j] and write to B[j, i]
    # === YOUR CODE HERE ===

    pass
    # === END YOUR CODE ===


@cute.jit
def transpose_host(a: cute.Tensor):
    m = M
    n = N

    # Create output tensor (NxM)
    b_torch = torch.empty(n, m, dtype=torch.float16, device="cuda")
    b = cute.from_dlpack(b_torch)

    total_elements = m * n
    threads = 32
    blocks = (total_elements + threads - 1) // threads

    transpose_kernel(a, b, m, n).launch(
        grid=(blocks, 1, 1), block=(threads, 1, 1)
    )

    return b_torch


# ============================================================
# TEST
# ============================================================
if __name__ == "__main__":
    a = torch.randn(M, N, dtype=torch.float16, device="cuda")

    check(
        name="Puzzle 3: Layout Algebra (Transpose)",
        cute_fn=transpose_host,
        ref_fn=reference,
        inputs={"a": a},
    )


# ============================================================
# HINTS (uncomment progressively if stuck)
# ============================================================
# HINT 1: For a row-major MxN matrix, flat index gid maps to:
#         i = gid // n   (row)
#         j = gid % n    (col)
#
# HINT 2: Bounds check: if gid < m * n:
#
# HINT 3: The transpose is simply: B[j, i] = A[i, j]
#         CuTe tensors support 2D indexing if they were created
#         with a 2D layout. If A is passed as a flat pointer,
#         you may need to compute linear indices yourself:
#             a_val = A[i * n + j]      # read from row-major A
#             B[j * m + i] = a_val      # write to row-major B (which is NxM)
