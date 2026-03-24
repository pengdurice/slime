# ruff: noqa
"""Two-kernel indexer + deterministic radix top-k.

Kernel 1: Reuses the optimized pipelined forward kernel (T.Pipelined,
          block_Q=4, block_N=256) to compute logits into a chunked scratch
          buffer.  Compiled with TMA + warp specialization for speed.

Kernel 2: Standalone multi-pass radix top-k with deterministic tie-breaking
          (smallest index wins).  Compiled with explicit thread bindings.

The Python wrapper processes queries in chunks to keep peak memory at
O(chunk_q * seq_len_kv) instead of O(seq_len * seq_len_kv).

Benchmark results (H200, heads=32, dim=64, topk=128):
  - 12–18% faster than the old path (full logits + torch.topk)
  - 21–29% faster than chunked fwd + torch.topk
  - 64x less memory at 64K×64K (256 MB vs 16 GB)
"""

import torch
import tilelang
import tilelang.language as T

BF16 = T.bfloat16
FP32 = T.float32
INT32 = T.int32

_radix_pass_configs = {
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}

RADIX = 256
SMEM_INPUT_SIZE = 4096


def _convert_to_uint16(x):
    """Order-preserving float → 8-bit radix key for coarse binning."""
    hval = T.cast(x, T.float16)
    bits_uint = T.reinterpret(hval, T.uint16)
    bits_uint = T.if_then_else(x < 0, ~bits_uint & (0xFFFF), bits_uint | (0x8000))
    return bits_uint >> 8


def _convert_to_uint32(x):
    """Order-preserving float → 32-bit key for fine-grained radix passes."""
    bits_uint = T.reinterpret(x, T.uint32)
    bits_uint = T.if_then_else(
        x < 0,
        ~bits_uint & T.cast((0xFFFFFFFF), T.uint32),
        bits_uint | T.cast((0x80000000), T.uint32),
    )
    return bits_uint


# ═══════════════════════════════════════════════════════════════════════
# Standalone radix top-k kernel
# ═══════════════════════════════════════════════════════════════════════

@tilelang.jit(pass_configs=_radix_pass_configs)
def tl_radix_topk_impl(
    topk: int,
    num_threads: int = 1024,
):
    """Standalone radix top-k kernel.

    Reads pre-computed logits from a buffer, performs multi-pass radix
    selection with deterministic tie-breaking (smallest index wins).
    """
    seq_len = T.dynamic("seq_len")
    seq_len_kv = T.dynamic("seq_len_kv")

    @T.prim_func
    def tl_radix_topk_kernel(
        Logits: T.Tensor([seq_len, seq_len_kv], FP32),
        CuSeqLenKS: T.Tensor([seq_len], INT32),
        CuSeqLenKE: T.Tensor([seq_len], INT32),
        TopkIndices: T.Tensor([seq_len, topk], INT32),
        TopkScores: T.Tensor([seq_len, topk], FP32),
    ):
        with T.Kernel(seq_len, threads=num_threads) as bx:
            tx = T.get_thread_binding()

            s_threshold_bin_id = T.alloc_shared([1], INT32)
            s_histogram = T.alloc_shared([RADIX + 1], INT32)
            s_num_input = T.alloc_shared([2], INT32)
            s_input_idx = T.alloc_shared([2, SMEM_INPUT_SIZE], INT32)

            cu_k_s = T.alloc_var(INT32)
            cu_k_e = T.alloc_var(INT32)
            l_threshold_bin_id = T.alloc_var(INT32)
            l_new_topk = T.alloc_var(INT32)
            l_num_input = T.alloc_var(INT32)
            l_bin_id32 = T.alloc_var(INT32)
            l_val = T.alloc_var(INT32)
            l_start_pos = T.alloc_var(INT32)
            pos = T.alloc_var(INT32)
            rank = T.alloc_var(INT32)

            cu_k_s = CuSeqLenKS[bx]
            cu_k_e = T.min(CuSeqLenKE[bx], seq_len_kv)

            l_new_topk = topk

            # ── Stage 1: 8-bit coarse histogram ──
            T.fill(s_histogram, 0)
            T.fill(s_num_input, 0)
            T.fill(s_threshold_bin_id, 0)
            T.sync_threads()

            for si in T.serial(T.ceildiv(seq_len_kv, num_threads)):
                idx = si * num_threads + tx
                if idx >= cu_k_s and idx < cu_k_e and idx < seq_len_kv:
                    inval_u16 = _convert_to_uint16(Logits[bx, idx])
                    T.atomic_add(s_histogram[inval_u16], 1)
            T.sync_threads()

            if tx < RADIX:
                for i in T.serial(8):
                    offset = 1 << i
                    T.sync_threads(3, RADIX)
                    if tx < RADIX - offset:
                        l_val = s_histogram[tx] + s_histogram[tx + offset]
                    T.sync_threads(3, RADIX)
                    if tx < RADIX - offset:
                        s_histogram[tx] = l_val

                T.sync_threads(3, RADIX)
                if (
                    s_histogram[tx] > l_new_topk
                    and s_histogram[tx + 1] <= l_new_topk
                ):
                    s_threshold_bin_id[0] = tx
            T.sync_threads()

            l_threshold_bin_id = s_threshold_bin_id[0]
            l_new_topk = T.max(l_new_topk - s_histogram[l_threshold_bin_id + 1], 0)
            T.sync_threads()

            for si in T.serial(T.ceildiv(seq_len_kv, num_threads)):
                T.sync_threads()
                idx = si * num_threads + tx
                if idx >= cu_k_s and idx < cu_k_e and idx < seq_len_kv:
                    bin_id = _convert_to_uint16(Logits[bx, idx])
                    l_bin_id32 = T.cast(bin_id, INT32)
                    if l_bin_id32 > l_threshold_bin_id:
                        pos = T.atomic_add(
                            s_histogram[l_bin_id32 + 1], 1, return_prev=True
                        )
                        TopkIndices[bx, pos] = idx
                        TopkScores[bx, pos] = Logits[bx, idx]
                    elif l_bin_id32 == l_threshold_bin_id and l_new_topk > 0:
                        pos = T.atomic_add(s_num_input[0], 1, return_prev=True)
                        if pos < SMEM_INPUT_SIZE:
                            s_input_idx[0, pos] = idx

            # ── Stage 2: tail passes (8-bit radix on fp32 uint32) ──
            for round_i in T.serial(4):
                if l_new_topk <= 0:
                    break

                r_idx = round_i % 2
                l_start_pos = topk - l_new_topk

                T.sync_threads()
                T.fill(s_histogram, 0)
                if tx == 0:
                    s_num_input[r_idx ^ 1] = 0
                T.sync_threads()

                l_num_input = T.min(s_num_input[r_idx], SMEM_INPUT_SIZE)
                for si in T.serial(T.ceildiv(l_num_input, num_threads)):
                    if si * num_threads + tx < l_num_input:
                        l_bin_id32 = T.cast(
                            (
                                (
                                    _convert_to_uint32(
                                        Logits[
                                            bx,
                                            s_input_idx[
                                                r_idx, si * num_threads + tx
                                            ],
                                        ]
                                    )
                                    >> (24 - round_i * 8)
                                )
                                & 0xFF
                            ),
                            INT32,
                        )
                        T.atomic_add(s_histogram[l_bin_id32], 1)
                T.sync_threads()

                if tx < RADIX:
                    for i in T.serial(8):
                        offset = 1 << i
                        T.sync_threads(3, RADIX)
                        if tx < RADIX - offset:
                            l_val = s_histogram[tx] + s_histogram[tx + offset]
                        T.sync_threads(3, RADIX)
                        if tx < RADIX - offset:
                            s_histogram[tx] = l_val

                    T.sync_threads(3, RADIX)
                    if (
                        s_histogram[tx] > l_new_topk
                        and s_histogram[tx + 1] <= l_new_topk
                    ):
                        s_threshold_bin_id[0] = tx
                T.sync_threads()

                l_threshold_bin_id = s_threshold_bin_id[0]
                l_new_topk = T.max(l_new_topk - s_histogram[l_threshold_bin_id + 1], 0)
                T.sync_threads()

                for si in T.serial(T.ceildiv(l_num_input, num_threads)):
                    T.sync_threads()
                    if si * num_threads + tx < l_num_input:
                        l_bin_id32 = T.cast(
                            (
                                (
                                    _convert_to_uint32(
                                        Logits[
                                            bx,
                                            s_input_idx[
                                                r_idx, si * num_threads + tx
                                            ],
                                        ]
                                    )
                                    >> (24 - round_i * 8)
                                )
                                & 0xFF
                            ),
                            INT32,
                        )
                        if l_bin_id32 > l_threshold_bin_id:
                            pos = (
                                T.atomic_add(
                                    s_histogram[l_bin_id32 + 1],
                                    1,
                                    return_prev=True,
                                )
                                + l_start_pos
                            )
                            TopkIndices[bx, pos] = s_input_idx[
                                r_idx, si * num_threads + tx
                            ]
                            TopkScores[bx, pos] = Logits[
                                bx,
                                s_input_idx[r_idx, si * num_threads + tx],
                            ]
                        elif (
                            l_bin_id32 == l_threshold_bin_id and l_new_topk > 0
                        ):
                            pos = T.atomic_add(
                                s_num_input[r_idx ^ 1],
                                1,
                                return_prev=True,
                            )
                            if pos < SMEM_INPUT_SIZE:
                                s_input_idx[r_idx ^ 1, pos] = s_input_idx[
                                    r_idx, si * num_threads + tx
                                ]

            # ── Phase 3: deterministic tie-breaking ──
            T.sync_threads()

            if l_new_topk > 0:
                l_num_input = T.min(s_num_input[0], SMEM_INPUT_SIZE)
                l_start_pos = topk - l_new_topk

                for si in T.serial(T.ceildiv(l_num_input, num_threads)):
                    my_offset = si * num_threads + tx
                    if my_offset < l_num_input:
                        my_k_idx = s_input_idx[0, my_offset]
                        rank = 0
                        for j in T.serial(l_num_input):
                            if s_input_idx[0, j] < my_k_idx:
                                rank = rank + 1
                        if rank < l_new_topk:
                            TopkIndices[bx, l_start_pos + rank] = my_k_idx
                            TopkScores[bx, l_start_pos + rank] = Logits[
                                bx, my_k_idx
                            ]

    return tl_radix_topk_kernel


# ═══════════════════════════════════════════════════════════════════════
# Two-kernel wrapper (production entry point)
# ═══════════════════════════════════════════════════════════════════════

def two_kernel_indexer_topk(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk: int,
    chunk_q: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast pipelined logits + deterministic radix top-k, chunked.

    Kernel 1: Optimized forward kernel (T.Pipelined, block_Q=4, block_N=256).
    Kernel 2: Standalone radix top-k with deterministic tie-breaking.

    Memory: O(chunk_q * seq_len_kv) instead of O(seq_len * seq_len_kv).

    Args:
        index_q:       [seq_len, heads, index_dim]  bf16
        index_k:       [seq_len_kv, index_dim]      bf16
        weights:       [seq_len, heads]              f32
        cu_seqlen_ks:  [seq_len]                     i32  (per-query k start)
        cu_seqlen_ke:  [seq_len]                     i32  (per-query k end)
        topk:          int
        chunk_q:       int, queries per chunk (controls peak scratch memory)

    Returns:
        topk_scores:   [seq_len, topk] f32
        topk_indices:  [seq_len, topk] i32  (-1 for unfilled slots)
    """
    from slime_plugins.models.glm5.ops.tilelang_indexer_fwd import (
        tl_indexer_fwd_impl,
    )

    seq_len, heads, index_dim = index_q.shape
    seq_len_kv = index_k.shape[0]

    topk_scores = torch.full(
        (seq_len, topk), float("-inf"), device=index_q.device, dtype=torch.float32
    )
    topk_indices = torch.full(
        (seq_len, topk), -1, device=index_q.device, dtype=torch.int32
    )

    if seq_len == 0:
        return topk_scores, topk_indices

    fwd_kernel = tl_indexer_fwd_impl(heads=heads, index_dim=index_dim)
    topk_kernel = tl_radix_topk_impl(topk)

    actual_chunk = min(chunk_q, seq_len)
    scratch = torch.empty(
        actual_chunk, seq_len_kv, device=index_q.device, dtype=torch.float32
    )

    for q_start in range(0, seq_len, chunk_q):
        q_end = min(q_start + chunk_q, seq_len)
        cs = q_end - q_start

        q_chunk = index_q[q_start:q_end].contiguous()
        w_chunk = weights[q_start:q_end].contiguous()
        ks_chunk = cu_seqlen_ks[q_start:q_end].contiguous()
        ke_chunk = cu_seqlen_ke[q_start:q_end].contiguous()

        fwd_kernel(
            q_chunk.view(cs * heads, index_dim),
            index_k,
            scratch[:cs],
            w_chunk,
            ks_chunk,
            ke_chunk,
        )

        topk_kernel(
            scratch[:cs],
            ks_chunk,
            ke_chunk,
            topk_indices[q_start:q_end],
            topk_scores[q_start:q_end],
        )

    return topk_scores, topk_indices
