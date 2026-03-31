"""
# Puzzle 2: Vector Add

Add two vectors element-wise on the GPU: C[i] = A[i] + B[i].

This teaches you how CuTeDSL passes data between PyTorch and GPU kernels.
The key insight: CuTeDSL kernels receive `cute.Tensor` objects, which you
can index into just like NumPy arrays. The host (@cute.jit) function
converts PyTorch tensors to cute.Tensor via DLPack automatically.

To compute the global index for each thread:
    global_id = block_idx * block_dim + thread_idx

## What you'll learn
- Passing PyTorch tensors into @cute.jit (auto DLPack conversion)
- Getting block/thread indices: cute.arch.block_idx(), thread_idx(), block_dim()
- Reading and writing tensor elements by index
- Choosing grid/block dimensions for a 1D problem

## Rules
- Only modify code inside the YOUR CODE HERE blocks
- N = 1024, use 256 threads per block
"""

import cutlass
import cutlass.cute as cute
import torch

from lib.harness import check

N = 1024
THREADS_PER_BLOCK = 256


# ============================================================
# REFERENCE: Expected behavior (PyTorch)
# ============================================================
def reference(a, b):
    return a + b


# ============================================================
# PUZZLE: Fill in the YOUR CODE HERE blocks
# ============================================================


@cute.kernel
def vector_add_kernel(
    A: cute.Tensor,
    B: cute.Tensor,
    C: cute.Tensor,
    n: cutlass.Int32,
):
    # Step 1: Compute global thread index
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    global_id = bidx * bdim + tidx

    # Step 2: Bounds check (global_id < n)
    if global_id < n:
        # Step 3: Read A[global_id] and B[global_id], add, write to C[global_id]
        C[global_id] = A[global_id] + B[global_id]


@cute.jit
def vector_add_host(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
    n = a.shape[0]

    # Compute grid dimensions
    grid = ((n + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK, 1, 1)
    block = (THREADS_PER_BLOCK, 1, 1)

    # Launch kernel
    vector_add_kernel(A=a, B=b, C=c, n=n).launch(grid=grid, block=block)

    return c


# ============================================================
# TEST
# ============================================================
if __name__ == "__main__":
    a = torch.randn(N, dtype=torch.float16, device="cuda")
    b = torch.randn(N, dtype=torch.float16, device="cuda")
    c = torch.empty(N, dtype=torch.float16, device="cuda")

    check(
        name="Puzzle 2: Vector Add",
        cute_fn=vector_add_host,
        ref_fn=reference,
        inputs={"a": a, "b": b, "c": c},
    )


# ============================================================
# HINTS (uncomment progressively if stuck)
# ============================================================
# HINT 1: Thread index: tidx, _, _ = cute.arch.thread_idx()
#         Block index:  bidx, _, _ = cute.arch.block_idx()
#         Block dim:    bdim, _, _ = cute.arch.block_dim()
#         Global id:    gid = bidx * bdim + tidx
#
# HINT 2: Bounds check: if gid < n:
#             val_a = A[gid]
#             val_b = B[gid]
#             C[gid] = val_a + val_b
#
# HINT 3: For output allocation, you may need to use torch instead:
#             c_torch = torch.empty(n, dtype=torch.float16, device="cuda")
#         And pass it as an argument to the kernel.
#         Check the official CuTeDSL examples for the idiomatic way to
#         allocate output tensors and return results.
#
# HINT 4: Grid size: grid = ((n + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK, 1, 1)
#         Block size: block = (THREADS_PER_BLOCK, 1, 1)
#         Launch: vector_add_kernel(A, B, C, n).launch(grid=grid, block=block)
