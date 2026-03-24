"""Benchmark: three approaches for indexer + top-k.

  1. Old:     tilelang fwd (full logits) + torch.topk
  2. Chunked: tilelang fwd (chunked)     + torch.topk
  3. 2-Kern:  tilelang fwd (chunked)     + tilelang radix top-k

#2 and #3 share the same forward kernel; the only difference is
torch.topk vs our tilelang radix top-k. This isolates the top-k cost.

Run from the slime directory:
    cd /path/to/slime
    python tests/slime_plugins/models/ops/bench_fused_indexer_topk.py
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

from slime_plugins.models.glm5.ops.tilelang_indexer_fwd import indexer_fwd_interface
from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk


def make_inputs(seq_len, seq_len_kv, heads, index_dim, device="cuda"):
    index_q = torch.randn(seq_len, heads, index_dim, dtype=torch.bfloat16, device=device)
    index_k = torch.randn(seq_len_kv, index_dim, dtype=torch.bfloat16, device=device)
    weights = torch.rand(seq_len, heads, dtype=torch.float32, device=device) + 0.1
    cu_ks = torch.zeros(seq_len, dtype=torch.int32, device=device)
    cu_ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int32, device=device)
    return index_q, index_k, weights, cu_ks, cu_ke


def _timed(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


# ── 1. Old: full logits + torch.topk ──

def bench_old(iq, ik, w, ks, ke, topk, warmup=3, iters=10):
    def run():
        logits = indexer_fwd_interface(iq, ik, w, ks, ke)
        return torch.topk(logits, topk, dim=-1)
    t = _timed(run, warmup, iters)
    mem = iq.shape[0] * ik.shape[0] * 4 / (1024 * 1024)
    return t, mem


# ── 2. Chunked: chunked fwd + torch.topk ──

def chunked_indexer_topk(index_q, index_k, weights, cu_ks, cu_ke, topk, chunk_q=1024):
    seq_len = index_q.shape[0]
    topk_scores = torch.empty(seq_len, topk, device=index_q.device, dtype=torch.float32)
    topk_indices = torch.empty(seq_len, topk, device=index_q.device, dtype=torch.int32)

    for q_start in range(0, seq_len, chunk_q):
        q_end = min(q_start + chunk_q, seq_len)
        logits = indexer_fwd_interface(
            index_q[q_start:q_end],
            index_k,
            weights[q_start:q_end],
            cu_ks[q_start:q_end],
            cu_ke[q_start:q_end],
        )
        sc, idx = torch.topk(logits, topk, dim=-1)
        topk_scores[q_start:q_end] = sc
        topk_indices[q_start:q_end] = idx.to(torch.int32)
    return topk_scores, topk_indices


def bench_chunked(iq, ik, w, ks, ke, topk, warmup=3, iters=10):
    def run():
        return chunked_indexer_topk(iq, ik, w, ks, ke, topk)
    t = _timed(run, warmup, iters)
    chunk_q = 1024
    mem = min(chunk_q, iq.shape[0]) * ik.shape[0] * 4 / (1024 * 1024)
    return t, mem


# ── 3. Two-kernel: chunked fwd + tilelang radix top-k ──

def bench_two_kernel(iq, ik, w, ks, ke, topk, warmup=3, iters=10):
    def run():
        return two_kernel_indexer_topk(iq, ik, w, ks, ke, topk)
    t = _timed(run, warmup, iters)
    chunk_q = 1024
    mem = min(chunk_q, iq.shape[0]) * ik.shape[0] * 4 / (1024 * 1024)
    return t, mem


def fmt_time(t):
    if t < 1e-3:
        return f"{t * 1e6:.0f}us"
    return f"{t * 1e3:.1f}ms"


def safe_bench(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, None


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    print("=" * 100)
    print("  Indexer + Top-K Benchmark")
    print(f"  Device: {torch.cuda.get_device_name()}")
    print("=" * 100)

    heads = 32
    index_dim = 64
    topk = 128

    configs = [
        (1024, 1024, "1Kx1K"),
        (2048, 2048, "2Kx2K"),
        (4096, 4096, "4Kx4K"),
        (8192, 8192, "8Kx8K"),
        (8192, 32768, "8Kx32K"),
        (16384, 16384, "16Kx16K"),
        (16384, 32768, "16Kx32K"),
        (32768, 32768, "32Kx32K"),
        (32768, 65536, "32Kx64K"),
        (49152, 49152, "48Kx48K"),
        (65536, 65536, "64Kx64K"),
        (81920, 81920, "80Kx80K"),
        (102400, 102400, "100Kx100K"),
        (131072, 131072, "128Kx128K"),
    ]

    print(f"\n  heads={heads}, dim={index_dim}, topk={topk}, warmup=3, iters=10")
    print(f"\n  Old     = fwd(full)    + torch.topk")
    print(f"  Chunked = fwd(chunked) + torch.topk")
    print(f"  2-Kern  = fwd(chunked) + radix topk kernel")
    print(f"\n  Chunked vs 2-Kern isolates: torch.topk vs tilelang radix topk")

    hdr = (
        f"\n  {'Config':<10} {'Old':<10} {'Chunked':<10} {'2-Kern':<10} "
        f"{'C/O':<8} {'2K/O':<8} {'2K/C':<8} {'Old MB':<10} {'Chnk MB':<10}"
    )
    print(hdr)
    print(
        f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10} "
        f"{'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*10}"
    )

    for seq_len, seq_len_kv, desc in configs:
        torch.manual_seed(42)
        iq, ik, w, ks, ke = make_inputs(seq_len, seq_len_kv, heads, index_dim)

        t_old, m_old = safe_bench(bench_old, iq, ik, w, ks, ke, topk)
        torch.cuda.empty_cache()
        t_chunked, m_chunked = safe_bench(bench_chunked, iq, ik, w, ks, ke, topk)
        torch.cuda.empty_cache()
        t_2kern, m_2kern = safe_bench(bench_two_kernel, iq, ik, w, ks, ke, topk)
        torch.cuda.empty_cache()

        def f(t):
            return fmt_time(t) if t else "OOM"
        def ratio(a, b):
            if a and b:
                return f"{a/b:.2f}x"
            if a is None and b:
                return "OOM->ok"
            return "N/A"

        print(
            f"  {desc:<10} {f(t_old):<10} {f(t_chunked):<10} {f(t_2kern):<10} "
            f"{ratio(t_chunked, t_old):<8} {ratio(t_2kern, t_old):<8} {ratio(t_2kern, t_chunked):<8} "
            f"{m_old or 0:.0f}{'MB':<6} {m_chunked or 0:.0f}{'MB':<6}"
        )

        del iq, ik, w, ks, ke
        torch.cuda.empty_cache()

    print(f"\n  C/O  = chunked / old           (chunking overhead)")
    print(f"  2K/O = two-kernel / old         (overall vs baseline)")
    print(f"  2K/C = two-kernel / chunked     (radix topk vs torch.topk)")
    print(f"\n{'=' * 100}")
