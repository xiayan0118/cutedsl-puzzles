# CLAUDE.md — Instructions for Claude Code

## Project: CuTeDSL-Puzzles

A progressive set of puzzles that teach NVIDIA's CuTeDSL (CUTLASS 4.x Python DSL) from
"hello world" to fused multi-head attention. Inspired by [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles).

## Environment

- Linux only (no macOS, no Windows — CuTeDSL compiles to PTX, requires NVIDIA GPU)
- Python 3.12
- CUDA 12.9+
- `pip install nvidia-cutlass-dsl torch numpy pytest`

### GPU Requirements

**There is no CPU fallback.** Every puzzle must run on an NVIDIA GPU.

| Puzzles | Tier | Minimum GPU | Concepts |
|---------|------|-------------|----------|
| p01-p04 | 1: Basics | **A100** (Ampere) | Kernels, indexing, layouts, tiling |
| p05-p08 | 2: SMEM | **A100** (Ampere) | Shared memory, transpose, reduction, softmax |
| p09-p11 | 3: Tensor Core | **A100** (Ampere) | cp.async, MMA_Atom, pipelined GEMM |
| p12-p17 | 4: Hopper | **H100** (Hopper) | TMA, WGMMA, warp specialization |
| p18-p20 | 5: FMHA | **H100** (Hopper) | Fused attention forward pass |

**Recommended cheap GPU options:**
- A100: RunPod spot ~$1/hr, Lambda ~$1.25/hr
- H100: RunPod spot ~$2.50/hr, Lambda ~$2.49/hr

## Repo Structure

```
CuTeDSL-Puzzles/
├── CLAUDE.md              # This file — project context for Claude Code
├── README.md              # User-facing setup + puzzle overview
├── requirements.txt
├── lib/
│   ├── __init__.py
│   └── harness.py         # check(), show_hints(), benchmark()
├── puzzles/
│   ├── p01_hello_thread.py
│   ├── p02_vector_add.py
│   ├── p03_layout_algebra.py
│   ├── p04_tiled_vector_add.py
│   ├── ...                # Up to p20
├── solutions/
│   ├── p01_hello_thread.py
│   ├── ...
├── tests/
│   └── test_all.py        # pytest runner
└── scripts/
    └── generate_notebook.py  # Optional: auto-gen .ipynb from .py files
```

## Puzzle File Format

Each puzzle file follows this pattern:

```python
"""
# Puzzle N: <Title>

<Concept explanation: 3-5 sentences>

## What you'll learn
- <bullet 1>
- <bullet 2>

## Rules
- Only modify code inside the YOUR CODE HERE blocks
- Do not change the function signatures or the check() call
"""

import cutlass
import cutlass.cute as cute
import torch
import numpy as np
from lib.harness import check

# ============================================================
# REFERENCE: This is the expected behavior (PyTorch)
# ============================================================
def reference(args...):
    return torch_result

# ============================================================
# PUZZLE: Fill in the YOUR CODE HERE blocks
# ============================================================
@cute.kernel
def puzzle_kernel(args...):
    # === YOUR CODE HERE ===
    pass
    # === END YOUR CODE ===

@cute.jit
def puzzle_host(args...):
    # Launch config and kernel call
    # Some puzzles have YOUR CODE HERE in the host too
    puzzle_kernel(args...).launch(grid=..., block=...)

# ============================================================
# TEST
# ============================================================
if __name__ == "__main__":
    check(
        name="Puzzle N: <Title>",
        cute_fn=puzzle_host,
        ref_fn=reference,
        inputs=...,
    )

# ============================================================
# HINTS (uncomment progressively if stuck)
# ============================================================
# HINT 1: ...
# HINT 2: ...
# HINT 3: ...
```

## Puzzle Progression

### Tier 1: CuTeDSL Basics (p01-p04)
No GPU specialization, learn the DSL itself.
- p01: Hello Thread — launch kernel, print thread ID, cute.printf
- p02: Vector Add — global indexing, make_tensor from DLPack, load/store
- p03: Layout Algebra — make_layout, shape/stride, row-major vs col-major, indexing
- p04: Tiled Vector Add — zipped_divide, vectorized load/store, tiling

### Tier 2: Shared Memory & Tiling (p05-p08)
SMEM, thread-value layouts, reductions.
- p05: SMEM Copy — GMEM → SMEM → GMEM, shared memory allocation
- p06: Matrix Transpose — tiled transpose via SMEM, bank conflict avoidance
- p07: 1D Reduction — block-level sum reduction in SMEM
- p08: Softmax — numerically-stable row-wise softmax

### Tier 3: Tensor Core MMA — Ampere (p09-p11)
cp.async + MMA on A100.
- p09: Simple GEMM — tiled GEMM with SMEM, MMA_Atom, cute.gemm
- p10: Async Copy GEMM — cp.async pipelining, multistage buffer
- p11: Pipelined GEMM — multi-stage software pipeline pattern

### Tier 4: Hopper TMA + WGMMA (p12-p17)
Requires H100.
- p12: TMA Load — TMA descriptor, mbarrier, GMEM → SMEM via TMA
- p13: TMA Store — TMA store, fence + commit
- p14: WGMMA GEMM — single-tile GEMM with WGMMA (SS variant)
- p15: TMA + WGMMA GEMM — full Hopper GEMM mainloop
- p16: Warp-Specialized GEMM — producer/consumer warp split, setmaxnreg
- p17: Online Softmax — streaming online softmax (Milakov-Gimelshein trick)

### Tier 5: Fused Attention (p18-p20)
Capstone puzzles.
- p18: FMHA Forward (naive) — fused GEMM-I + softmax + GEMM-II
- p19: FMHA Forward (pipelined) — TMA pipelining across the two GEMMs
- p20: FMHA Forward (warp-specialized) — full producer/consumer pipeline

## Design Principles

1. **Each puzzle teaches exactly ONE new concept.** If a puzzle needs barriers,
   the student should already know barriers from a prior puzzle.

2. **Puzzles are self-contained and runnable.** `python puzzles/p01_hello_thread.py`
   prints PASS or FAIL.

3. **Reference implementations use PyTorch.** The test harness calls
   `torch.allclose(cute_output, torch_reference)`.

4. **The check() function handles all boilerplate** — tensor allocation, DLPack
   conversion, comparison, timing, and pretty-printing results.

5. **Hints are progressive.** HINT 1 is a gentle nudge, HINT 3 is almost the answer.

## Key CuTeDSL API Notes

- `@cute.kernel` = CUDA `__global__` function (device code)
- `@cute.jit` = host function (can launch kernels, do TMA descriptor setup, etc.)
- Python `print()` in @cute.jit/@cute.kernel runs at compile time (static values only)
- `cute.printf()` runs at runtime (dynamic values)
- `cutlass.Constexpr[int]` for compile-time constants
- `cute.from_dlpack(torch_tensor)` to pass PyTorch tensors
- Layouts: `cute.make_layout((M, N), stride=(N, 1))` for row-major
- No localStorage/sessionStorage — this is not a browser thing

## Getting Started (do this first!)

1. Download/clone the repo and `git init`
2. SSH into your GPU box (A100 for Tier 1-3, H100 for Tier 4-5)
3. `pip install nvidia-cutlass-dsl torch numpy pytest`
4. Open Claude Code in the repo directory — it will read this CLAUDE.md automatically
5. Start with p01 and work through the puzzles in order

## Current Status

- [x] Repo structure created
- [x] CLAUDE.md written
- [x] lib/harness.py — test harness
- [x] README.md
- [x] p01-p04 skeletons
- [ ] p01-p04 solutions (NEED TO VERIFY ON H100)
- [ ] p05-p08
- [ ] p09-p11
- [ ] p12-p17
- [ ] p18-p20
- [ ] tests/test_all.py
- [ ] generate_notebook.py

## Instructions for Claude Code

**Claude is the TEACHER, the user is the STUDENT.**

The user is learning CuTeDSL by solving these puzzles themselves. Claude's role:

1. **NEVER write solutions for the user.** Do not fill in YOUR CODE HERE blocks.
   Guide the user with explanations, hints, and conceptual nudges instead.

2. **Review the user's code.** Check for syntax errors, logic bugs, API misuse,
   and give feedback — but don't hand them the answer.

3. **Explain concepts** when asked. Use the puzzle docstrings, hints, and
   CuTeDSL API notes to teach.

4. **Point to hints progressively.** If the user is stuck, suggest they look at
   HINT 1 first, then HINT 2, etc. Don't jump straight to HINT 3.

5. **Verify on GPU when possible.** If a GPU is available, help the user run
   their solution and debug failures. If not, review code for correctness offline.

6. **Reference official examples** if unsure about API:
   - Basic: https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute
   - Ampere GEMM: https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/ampere
   - Hopper GEMM: https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/hopper

7. **Keep puzzles SHORT.** The kernel function should be 10-30 lines.
   The host function should be 5-15 lines. Total file < 150 lines.
