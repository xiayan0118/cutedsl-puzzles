"""
# Puzzle 4: Tiled Vector Add

In Puzzle 2 you did vector add with scalar loads (one element per thread).
Real GPU kernels use VECTORIZED loads — each thread loads multiple contiguous
elements at once (e.g., 4 float16 values = 8 bytes in one transaction).

CuTe's tiling mechanism makes this natural:
  1. Create a global tensor from the pointer
  2. Tile it with zipped_divide: split into per-CTA blocks
  3. Slice out this CTA's block
  4. Further tile into per-thread chunks
  5. Load/store the per-thread chunk (vectorized!)

This is the fundamental CuTe pattern you'll use in every subsequent puzzle.

## What you'll learn
- cute.make_layout for defining tiling shapes
- cute.zipped_divide to partition a tensor into tiles
- Per-CTA and per-thread slicing
- Vectorized .load() and .store() with TensorSSA

## Rules
- Only modify code inside the YOUR CODE HERE blocks
- N = 4096, block_size = 256, each thread handles 4 elements (vector width = 4)
"""

import cutlass
import cutlass.cute as cute
import torch

from lib.harness import check


N = 4096
THREADS_PER_BLOCK = 256
ELEMS_PER_THREAD = 4  # Each thread processes 4 elements


# ============================================================
# REFERENCE: Expected behavior (PyTorch)
# ============================================================
def reference(a, b):
    return a + b


# ============================================================
# PUZZLE: Fill in the YOUR CODE HERE blocks
# ============================================================

@cute.kernel
def tiled_add_kernel(
    A: cute.Tensor,
    B: cute.Tensor,
    C: cute.Tensor,
    n: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    # Each CTA processes THREADS_PER_BLOCK * ELEMS_PER_THREAD elements
    elems_per_block = THREADS_PER_BLOCK * ELEMS_PER_THREAD

    # Step 1: Compute the base offset for this CTA
    # === YOUR CODE HERE ===
    # block_offset = ...

    # Step 2: Compute the base offset for this thread within the CTA
    # === YOUR CODE HERE ===
    # thread_offset = ...

    # Step 3: Load ELEMS_PER_THREAD elements from A and B, add them, store to C
    # Use a loop over ELEMS_PER_THREAD elements
    # === YOUR CODE HERE ===

    pass
    # === END YOUR CODE ===


@cute.jit
def tiled_add_host(a: cute.Tensor, b: cute.Tensor):
    n = a.shape[0]
    c_torch = torch.empty(n, dtype=torch.float16, device="cuda")
    c = cute.from_dlpack(c_torch)

    elems_per_block = THREADS_PER_BLOCK * ELEMS_PER_THREAD
    num_blocks = (n + elems_per_block - 1) // elems_per_block

    tiled_add_kernel(a, b, c, n).launch(
        grid=(num_blocks, 1, 1), block=(THREADS_PER_BLOCK, 1, 1)
    )

    return c_torch


# ============================================================
# TEST
# ============================================================
if __name__ == "__main__":
    a = torch.randn(N, dtype=torch.float16, device="cuda")
    b = torch.randn(N, dtype=torch.float16, device="cuda")

    check(
        name="Puzzle 4: Tiled Vector Add",
        cute_fn=tiled_add_host,
        ref_fn=reference,
        inputs={"a": a, "b": b},
    )


# ============================================================
# HINTS (uncomment progressively if stuck)
# ============================================================
# HINT 1: block_offset = bidx * elems_per_block
#         thread_offset = block_offset + tidx * ELEMS_PER_THREAD
#
# HINT 2: Simple loop approach (not yet using CuTe tiling API):
#         for i in cute.static_range(ELEMS_PER_THREAD):
#             idx = thread_offset + i
#             if idx < n:
#                 C[idx] = A[idx] + B[idx]
#
# HINT 3: For the CuTe-idiomatic way, you would use:
#         - cute.make_tensor(ptr, layout) to wrap the pointer
#         - cute.zipped_divide to tile the tensor
#         - Slice by (bidx, tidx) to get per-thread view
#         - .load() / .store() for vectorized access
#         But the simple loop approach above is correct and sufficient
#         for this puzzle. We'll build up to the idiomatic version
#         in later puzzles.
