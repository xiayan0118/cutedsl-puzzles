"""
CuTeDSL-Puzzles test harness.

Provides check() for verifying puzzle solutions against PyTorch references,
and utility functions for pretty-printing results.
"""

import inspect
import time
import sys
import torch
import numpy as np


def check(
    name: str,
    cute_fn,
    ref_fn,
    inputs: dict,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    num_warmup: int = 2,
    num_bench: int = 10,
    bench: bool = False,
):
    """
    Run a CuTeDSL puzzle function and compare against a PyTorch reference.

    Args:
        name: Display name of the puzzle (e.g. "Puzzle 1: Hello Thread")
        cute_fn: The CuTeDSL host function (@cute.jit) to test.
                 Should accept **inputs and return a torch.Tensor (or None for print-only puzzles).
        ref_fn: The PyTorch reference function.
                Should accept **inputs and return a torch.Tensor (or None).
        inputs: Dict of input tensors/values to pass to both functions.
        atol: Absolute tolerance for torch.allclose.
        rtol: Relative tolerance for torch.allclose.
        num_warmup: Number of warmup runs before benchmarking.
        num_bench: Number of benchmark runs.
        bench: If True, also print timing information.
    """
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    # Compute reference (only pass args that ref_fn accepts)
    try:
        ref_params = inspect.signature(ref_fn).parameters
        ref_inputs = {k: v for k, v in inputs.items() if k in ref_params}
        ref_result = ref_fn(**ref_inputs)
    except Exception as e:
        print(f"  ❌ REFERENCE FAILED: {e}")
        return False

    # Run CuTeDSL function
    try:
        cute_result = cute_fn(**inputs)
    except Exception as e:
        print(f"  ❌ KERNEL FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

    # For print-only puzzles (no output tensor)
    if ref_result is None and cute_result is None:
        print(f"  ✅ PASS (print-only puzzle, verify output above)")
        return True

    if ref_result is None or cute_result is None:
        print(f"  ❌ FAIL: One function returned None, the other didn't")
        return False

    # Ensure both are torch tensors on CPU for comparison
    if not isinstance(ref_result, torch.Tensor):
        ref_result = torch.tensor(ref_result)
    if not isinstance(cute_result, torch.Tensor):
        cute_result = torch.tensor(cute_result)

    ref_result = ref_result.cpu().float()
    cute_result = cute_result.cpu().float()

    # Shape check
    if ref_result.shape != cute_result.shape:
        print(f"  ❌ FAIL: Shape mismatch")
        print(f"     Expected: {ref_result.shape}")
        print(f"     Got:      {cute_result.shape}")
        return False

    # Value check
    if torch.allclose(cute_result, ref_result, atol=atol, rtol=rtol):
        print(f"  ✅ PASS")
        max_diff = (cute_result - ref_result).abs().max().item()
        print(f"     Max absolute difference: {max_diff:.2e}")
    else:
        print(f"  ❌ FAIL: Values don't match")
        diff = (cute_result - ref_result).abs()
        print(f"     Max absolute difference: {diff.max().item():.2e}")
        print(f"     Mean absolute difference: {diff.mean().item():.2e}")
        # Show first few mismatches
        mask = ~torch.isclose(cute_result, ref_result, atol=atol, rtol=rtol)
        num_wrong = mask.sum().item()
        total = mask.numel()
        print(f"     Wrong elements: {num_wrong}/{total} ({100*num_wrong/total:.1f}%)")
        if num_wrong <= 5:
            indices = torch.nonzero(mask)
            for idx in indices:
                idx_tuple = tuple(idx.tolist())
                print(f"       [{idx_tuple}] expected={ref_result[idx_tuple].item():.4f}, got={cute_result[idx_tuple].item():.4f}")
        return False

    # Optional benchmarking
    if bench:
        torch.cuda.synchronize()
        # Warmup
        for _ in range(num_warmup):
            cute_fn(**inputs)
        torch.cuda.synchronize()
        # Benchmark
        start = time.perf_counter()
        for _ in range(num_bench):
            cute_fn(**inputs)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / num_bench
        print(f"     Avg time: {elapsed*1e3:.3f} ms")

    return True


def check_print(name: str, cute_fn, inputs: dict = {}):
    """
    Simplified check for print-only puzzles (Puzzle 1, etc.)
    Just runs the kernel and lets the user verify stdout.
    """
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    try:
        cute_fn(**inputs)
        print(f"\n  ✅ KERNEL LAUNCHED SUCCESSFULLY")
        print(f"     (Verify the printed output above is correct)")
        return True
    except Exception as e:
        print(f"  ❌ KERNEL FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def make_inputs(**kwargs):
    """Helper to create CUDA input tensors for puzzles."""
    result = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            result[k] = v.cuda()
        else:
            result[k] = v
    return result
