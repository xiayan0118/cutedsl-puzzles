"""
# Puzzle 1: Hello Thread

Your first CuTeDSL kernel! The goal is simple: launch a GPU kernel that
prints the thread ID for each thread in the first warp.

CuTeDSL has two key decorators:
  - @cute.kernel  = a CUDA __global__ function (runs on GPU)
  - @cute.jit     = a host function (runs on CPU, can launch kernels)

Python's `print()` in decorated functions runs at COMPILE time and only
sees static values. Use `cute.printf()` for RUNTIME printing of dynamic values.

## What you'll learn
- How to define a @cute.kernel and @cute.jit function
- How to get the thread index with cute.arch.thread_idx()
- How to launch a kernel with .launch(grid=..., block=...)
- The difference between print() and cute.printf()

## Rules
- Only modify code inside the YOUR CODE HERE blocks
- Each thread should print: "Thread <thread_id>"
- Launch with 1 block of 32 threads (one warp)
"""

import cutlass.cute as cute

from lib.harness import check_print

# ============================================================
# PUZZLE: Fill in the YOUR CODE HERE blocks
# ============================================================


@cute.kernel
def hello_kernel():
    # Get this thread's x-index (ignore y, z components)
    # === YOUR CODE HERE ===
    tidx, _, _ = cute.arch.thread_idx()
    cute.printf("Thread %d\n", tidx)


@cute.jit
def hello_host():
    # Launch hello_kernel with 1 block of 32 threads
    hello_kernel().launch(grid=(1, 1, 1), block=(32, 1, 1))


# ============================================================
# TEST
# ============================================================
if __name__ == "__main__":
    check_print(
        name="Puzzle 1: Hello Thread",
        cute_fn=hello_host,
    )


# ============================================================
# HINTS (uncomment progressively if stuck)
# ============================================================
# HINT 1: To get thread index: tidx, _, _ = cute.arch.thread_idx()
#
# HINT 2: To print at runtime: cute.printf("Thread %d\n", tidx)
#
# HINT 3: To launch: hello_kernel().launch(grid=(1, 1, 1), block=(32, 1, 1))
