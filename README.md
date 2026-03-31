# CuTeDSL Puzzles 🧩

Learn [NVIDIA CuTe DSL](https://github.com/NVIDIA/cutlass) (CUTLASS 4.x Python DSL) from first principles through progressive coding puzzles — from "hello world" to fused multi-head attention.

Inspired by [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles).

## Why CuTeDSL?

CuTe DSL lets you write speed-of-light GPU kernels in Python, using the same abstractions as CUTLASS C++ (layouts, tensors, TMA, WGMMA) but without C++ template metaprogramming. If you want to understand how FlashAttention works at the hardware level, this is the tool.

## Setup

**Requirements:**
- Linux only (no macOS, no Windows — CuTeDSL compiles to NVIDIA PTX)
- Python 3.12
- CUDA 12.9+
- NVIDIA GPU:
  - **A100** (Ampere) for Puzzles 1-11
  - **H100** (Hopper) for Puzzles 12-20

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/CuTeDSL-Puzzles.git
cd CuTeDSL-Puzzles

# Install dependencies
pip install -r requirements.txt

# Verify CuTeDSL works
python -c "import cutlass; import cutlass.cute as cute; print('CuTeDSL OK')"

# Run your first puzzle
python puzzles/p01_hello_thread.py
```

**Renting a GPU:** There is no CPU fallback — every puzzle requires an NVIDIA GPU. If you don't have local access, try [RunPod](https://www.runpod.io/) (A100 spot ~$1/hr, H100 ~$2.50/hr), [Lambda](https://lambdalabs.com/), or [vast.ai](https://vast.ai/).

## Puzzle Progression

### Tier 1: CuTeDSL Basics
| # | Puzzle | Concept |
|---|--------|---------|
| 1 | Hello Thread | Launch a kernel, print thread IDs |
| 2 | Vector Add | Global indexing, DLPack, load/store |
| 3 | Layout Algebra | Layouts, shape/stride, transpose |
| 4 | Tiled Vector Add | Tiling, vectorized access |

### Tier 2: Shared Memory & Tiling
| # | Puzzle | Concept |
|---|--------|---------|
| 5 | SMEM Copy | GMEM → SMEM → GMEM |
| 6 | Matrix Transpose | Tiled SMEM transpose, bank conflicts |
| 7 | 1D Reduction | Block-level sum reduction |
| 8 | Softmax | Numerically-stable row-wise softmax |

### Tier 3: Tensor Core MMA (Ampere)
| # | Puzzle | Concept |
|---|--------|---------|
| 9 | Simple GEMM | Tiled GEMM, MMA_Atom, cute.gemm |
| 10 | Async Copy GEMM | cp.async pipelining |
| 11 | Pipelined GEMM | Multi-stage software pipeline |

### Tier 4: Hopper — TMA + WGMMA (requires H100)
| # | Puzzle | Concept |
|---|--------|---------|
| 12 | TMA Load | TMA descriptors, mbarrier |
| 13 | TMA Store | TMA store, fence + commit |
| 14 | WGMMA GEMM | WGMMA (SS variant) |
| 15 | TMA + WGMMA GEMM | Full Hopper GEMM mainloop |
| 16 | Warp-Specialized GEMM | Producer/consumer warp split |
| 17 | Online Softmax | Streaming online softmax |

### Tier 5: Fused Attention (capstone)
| # | Puzzle | Concept |
|---|--------|---------|
| 18 | FMHA Forward (naive) | Fused GEMM + softmax + GEMM |
| 19 | FMHA Forward (pipelined) | TMA pipelining across GEMMs |
| 20 | FMHA Forward (warp-spec) | Full producer/consumer pipeline |

## How to Solve

Each puzzle file has:
1. **Docstring** — explains the concept and what you need to do
2. **Reference function** — PyTorch implementation showing expected behavior
3. **Puzzle skeleton** — `YOUR CODE HERE` blocks to fill in
4. **Test** — run the file to see PASS/FAIL
5. **Hints** — commented-out hints at the bottom (progressively more specific)

```bash
# Edit the puzzle
vim puzzles/p02_vector_add.py

# Run it
python puzzles/p02_vector_add.py

# See:
#   ✅ PASS    — you got it!
#   ❌ FAIL    — check the diff and try again
```

**Recommended:** Use [Claude Code](https://docs.anthropic.com/en/docs/claude-code) to walk through puzzles interactively. Point it at the puzzle file and ask it to explain each section, then try solving before asking for help.

## Contributing

PRs welcome! If you add a puzzle:
1. Write the **solution first** in `solutions/` and verify it runs
2. Strip it to create the skeleton in `puzzles/`
3. Add progressive hints
4. Update the README table

## References

- [CuTe DSL Quick Start](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html)
- [CuTeDSL Examples (CUTLASS repo)](https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL)
- [Chris Choy — CuTe DSL Basics](http://chrischoy.org/posts/cutedsl-basics/)
- [Simon Veitner — Applied Introduction to CuTeDSL](https://veitner.bearblog.dev/an-applied-introduction-to-cutedsl/)
- [Colfax Research — FlashAttention-2 on Hopper](https://arxiv.org/abs/2312.11918)
- [Colfax Research — WGMMA Tutorial](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/)
- [Colfax Research — TMA Tutorial](https://research.colfax-intl.com/tutorial-hopper-tma/)
- [FlashAttention-3 Paper](https://arxiv.org/abs/2407.08608)

## License

Apache 2.0
