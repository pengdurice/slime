Fused Indexer + Top-K for Dynamic Sparse Attention


1. The Challenge

In Dynamic Sparse Attention (DSA), the indexer computes attention scores (logits) between every query token and every key token, then selects the top-K keys per query. The original implementation does this in two steps:

    # Step 1: compute full logits tensor — O(seq_len × seq_len_kv) memory
    logits = indexer_fwd_interface(index_q, index_k, weights, cu_ks, cu_ke)

    # Step 2: select top-k from the full tensor
    scores, indices = torch.topk(logits, topk, dim=-1)

This creates a [seq_len, seq_len_kv] fp32 tensor. At long context lengths, this becomes prohibitively large:

    32K × 32K     →   4 GB
    64K × 64K     →  16 GB
    128K × 128K   →  64 GB

During training, GPU memory is occupied by model weights, optimizer states, and activations — there isn't room for a 16–64 GB intermediate tensor. The goal is to reduce this memory footprint while maintaining (or improving) speed.


2. Solution: Two-Kernel Approach

The key insight: we cannot combine T.Pipelined (which needs TMA + warp specialization for fast GEMM) and T.atomic_add (which needs them disabled for radix top-k) in a single Tilelang kernel, because these are whole-kernel compilation flags. The solution is to split into two separately compiled kernels, each with optimal compiler settings.

Kernel 1 — the existing optimized forward kernel, compiled with TMA + warp specialization enabled:

    # T.Pipelined overlaps memory loads with compute (3 stages)
    # block_Q=4 queries per block amortizes k-vector loads
    # block_N=256 for large GEMM tiles
    for nbn_i in T.Pipelined(T.ceildiv(...), num_stages=3):
        T.copy(IndexK[...], index_k_shared)
        T.gemm(index_k_shared, index_q_shared, s, policy=T.GemmWarpPolicy.FullCol)

Kernel 2 — standalone radix top-k, compiled with explicit thread bindings:

    # Multi-pass radix selection: O(n) with ~5 passes over the data
    # Stage 1: 8-bit coarse histogram on fp16 keys
    # Stage 2: 4 rounds of 8-bit fine histogram on fp32 keys
    # Stage 3: deterministic tie-breaking (smallest index wins via rank)
    for si in T.serial(T.ceildiv(seq_len_kv, num_threads)):
        T.atomic_add(s_histogram[bin_id], 1)

Python wrapper chunks queries and calls both kernels per chunk:

    def two_kernel_indexer_topk(index_q, index_k, weights, cu_ks, cu_ke, topk, chunk_q=1024):
        scratch = torch.empty(chunk_q, seq_len_kv, ...)  # small buffer

        for q_start in range(0, seq_len, chunk_q):
            fwd_kernel(q_chunk, index_k, scratch, ...)     # fast pipelined GEMM
            topk_kernel(scratch, ks, ke, indices, scores)   # radix top-k

        return topk_scores, topk_indices


3. Benchmark Results

Tested on NVIDIA H100 80GB HBM3, heads=32, index_dim=64, topk=128, warmup=3, iters=10.

    Old     = fwd(full logits)    + torch.topk
    Chunked = fwd(chunked)        + torch.topk
    2-Kern  = fwd(chunked)        + radix topk kernel

    Config     Old        Chunked    2-Kern     C/O      2K/O     2K/C     Old MB    Chnk MB
    ---------- ---------- ---------- ---------- -------- -------- -------- --------- ---------
    1Kx1K      131us      196us      103us      1.50x    0.79x    0.53x    4         4
    2Kx2K      229us      382us      200us      1.67x    0.87x    0.52x    16        8
    4Kx4K      665us      831us      564us      1.25x    0.85x    0.68x    64        16
    8Kx8K      2.1ms      2.6ms      1.9ms      1.23x    0.89x    0.73x    256       32
    16Kx16K    7.5ms      9.3ms      6.7ms      1.24x    0.89x    0.72x    1024      64
    32Kx32K    29.0ms     34.3ms     25.6ms     1.18x    0.88x    0.75x    4096      128
    64Kx64K    118.2ms    128.1ms    100.3ms    1.08x    0.85x    0.78x    16384     256
    80Kx80K    185.1ms    195.3ms    163.2ms    1.06x    0.88x    0.84x    25600     320
    100Kx100K  291.0ms    302.9ms    253.5ms    1.04x    0.87x    0.84x    40000     400
    128Kx128K  474.2ms    480.4ms    407.1ms    1.01x    0.86x    0.85x    65536     512

Key columns:
    2K/O = two-kernel vs old baseline: 11–21% faster across all sizes
    2K/C = radix topk vs torch.topk (same fwd kernel): 15–47% faster
    Old MB vs Chnk MB: 64–128× less memory at large sizes

Why is the two-kernel approach faster than the original?

(a) Radix top-k is O(n) with ~5 passes vs torch.topk's O(n log k) partial sort. Our radix kernel also doesn't sort the output, which we don't need.

(b) No clean_logits_ kernel. The original path needs an extra kernel launch to set out-of-range positions to -inf so torch.topk ignores them. Our radix top-k handles ranges natively via cu_ks/cu_ke bounds checks inside the kernel.

(c) Better cache behavior at large sizes. The chunked 256 MB scratch buffer has better TLB/L2 locality than a 16 GB full logits tensor.


4. Test Results

8 tests covering correctness, determinism, tie-breaking, variable-length ranges, and edge cases — all passing on H100:

    8 passed, 0 failed — ALL PASSED

    Two-kernel correctness                       — overlap=1.000
    Two-kernel determinism                       — identical index sets
    Two-kernel tie-breaking                      — smallest-index-wins
    Two-kernel tie-breaking determinism (10 runs) — identical index sets
    Two-kernel score values                      — max_diff < 1.0
    Two-kernel variable-length ranges            — overlap=1.000, ranges valid
    Two-kernel range < topk                      — counts & ranges correct
    Old path vs two-kernel                       — overlap=1.000

The overlap is measured as the fraction of the PyTorch fp32 reference's top-k set that is also present in the kernel's top-k set. 1.000 means an exact match. Slight differences (<1.0) can occur at scale due to bf16 GEMM rounding near the selection boundary, but are not observed at these test sizes.


5. Integration

The two-kernel approach is wired into the training pipeline via a flag in indexer.py:

    USE_TWO_KERNEL_TOPK = True

    class IndexerFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, index_q, index_k, weights, cu_seqlen_ks, cu_seqlen_ke, topk, topk_indices=None):
            if USE_TWO_KERNEL_TOPK and topk_indices is None:
                index_score, topk_indices = two_kernel_indexer_topk(
                    index_q, index_k, weights, cu_seqlen_ks, cu_seqlen_ke, topk,
                )
            else:
                # fallback: original path (full logits + torch.topk)
                logits = indexer_fwd_interface(...)
                index_score, topk_indices = torch.topk(logits, topk, dim=-1)

The backward pass is unchanged — it uses topk_indices for sparse score recomputation, which is independent of how the indices were selected. Setting USE_TWO_KERNEL_TOPK = False reverts to the original behavior.


6. File Layout

    tilelang_fused_indexer_topk.py   — Production: radix top-k kernel + two_kernel_indexer_topk
    tilelang_indexer_fwd.py          — Optimized pipelined forward GEMM kernel (unchanged)
    indexer.py                       — Training integration with USE_TWO_KERNEL_TOPK flag
    test_fused_indexer_topk.py       — 8-test suite
    bench_fused_indexer_topk.py      — Benchmark comparing all 3 approaches


7. Summary

    Approach               Speed vs Old       Memory              Status
    ────────────────────── ────────────────── ─────────────────── ──────────
    Old (full + topk)      1.00×              O(S × S_kv)         Fallback
    Chunked (fwd + topk)   ~0.9× (slower)     O(chunk × S_kv)     Comparison
    Two-kernel             1.1–1.2× (faster)  O(chunk × S_kv)     Production

The two-kernel approach is a strict upgrade: faster at every scale, 64–128× less peak memory at long context, and a clean fallback path.
