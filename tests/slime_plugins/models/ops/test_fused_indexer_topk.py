"""Tests for the two-kernel indexer + radix top-k.

Compares the two-kernel radix top-k against:
  1. A pure-PyTorch reference (fp32 logits + deterministic topk)
  2. The old tilelang forward kernel + torch.topk

Also verifies determinism and correct tie-breaking (smallest index wins).

Run from the slime directory:
    cd /path/to/slime
    python tests/slime_plugins/models/ops/test_fused_indexer_topk.py
"""

import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


# ---------------------------------------------------------------------------
# Reference helpers
# ---------------------------------------------------------------------------

def reference_logits(index_q, index_k, weights, cu_seqlen_ks, cu_seqlen_ke):
    """Pure-PyTorch logits: sum_h relu(q·k) * w, masked to [ks, ke)."""
    seq_len = index_q.shape[0]
    seq_len_kv = index_k.shape[0]

    dots = torch.einsum("qhd,kd->qhk", index_q.float(), index_k.float())
    logits = (torch.relu(dots) * weights.float().unsqueeze(-1)).sum(dim=1)

    mask = torch.ones(seq_len, seq_len_kv, dtype=torch.bool, device=logits.device)
    ks_cpu = cu_seqlen_ks.cpu()
    ke_cpu = cu_seqlen_ke.cpu().clamp(max=seq_len_kv)
    for q in range(seq_len):
        mask[q, : ks_cpu[q]] = False
        mask[q, ke_cpu[q] :] = False
    logits[~mask] = float("-inf")
    return logits


def deterministic_topk_ref(logits, topk):
    """Deterministic top-k: stable descending sort so smaller index wins ties."""
    seq_len = logits.shape[0]
    indices_out = torch.full((seq_len, topk), -1, dtype=torch.int32, device=logits.device)
    scores_out = torch.full((seq_len, topk), float("-inf"), dtype=torch.float32, device=logits.device)

    for q in range(seq_len):
        order = torch.argsort(-logits[q], stable=True)
        top = order[:topk]
        vals = logits[q, top]
        n_valid = (vals > float("-inf")).sum().item()
        indices_out[q, :n_valid] = top[:n_valid].to(torch.int32)
        scores_out[q, :n_valid] = vals[:n_valid]
    return scores_out, indices_out


def make_inputs(seq_len, seq_len_kv, heads, index_dim, device="cuda"):
    index_q = torch.randn(seq_len, heads, index_dim, dtype=torch.bfloat16, device=device)
    index_k = torch.randn(seq_len_kv, index_dim, dtype=torch.bfloat16, device=device)
    weights = torch.rand(seq_len, heads, dtype=torch.float32, device=device) + 0.1
    cu_ks = torch.zeros(seq_len, dtype=torch.int32, device=device)
    cu_ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int32, device=device)
    return index_q, index_k, weights, cu_ks, cu_ke


def index_set_overlap(a, b):
    """Fraction of set-a covered by set-b (ignoring -1 sentinels)."""
    sa = set(a[a >= 0].cpu().tolist())
    sb = set(b[b >= 0].cpu().tolist())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_two_kernel_correctness():
    """Two-kernel path should match PyTorch reference."""
    from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk

    torch.manual_seed(42)
    configs = [
        (16, 256, 64, 64, 32),
        (32, 1024, 64, 64, 64),
        (8, 2048, 64, 64, 128),
        (16, 1024, 32, 64, 64),
    ]
    for sl, skv, h, d, k in configs:
        tag = f"seq={sl} kv={skv} h={h} d={d} k={k}"
        iq, ik, w, ks, ke = make_inputs(sl, skv, h, d)

        ref_logits = reference_logits(iq, ik, w, ks, ke)
        _, ref_idx = deterministic_topk_ref(ref_logits, k)

        _, two_idx = two_kernel_indexer_topk(iq, ik, w, ks, ke, k)

        overlaps = [index_set_overlap(ref_idx[q], two_idx[q]) for q in range(sl)]
        avg = sum(overlaps) / len(overlaps)
        assert avg == 1.0, f"[{tag}] overlap {avg:.3f} != 1.0"
        print(f"  [{tag}] overlap={avg:.3f} ✓")


def test_two_kernel_determinism():
    """Two-kernel path should produce deterministic index sets."""
    from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk

    torch.manual_seed(123)
    iq, ik, w, ks, ke = make_inputs(32, 1024, 64, 64)
    topk = 64
    sl = iq.shape[0]

    _, base_idx = two_kernel_indexer_topk(iq, ik, w, ks, ke, topk)
    for run in range(1, 6):
        _, idx = two_kernel_indexer_topk(iq, ik, w, ks, ke, topk)
        for q in range(sl):
            base_set = set(base_idx[q].cpu().tolist())
            run_set = set(idx[q].cpu().tolist())
            assert base_set == run_set, (
                f"Run {run}, query {q}: index sets differ"
            )
    print("  two-kernel: 5 runs, identical index sets ✓")


def test_two_kernel_tie_breaking():
    """Two-kernel path: tied logits must select smallest k-indices."""
    from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk

    seq_len, heads, dim, topk = 4, 64, 64, 8
    seq_len_kv = 20

    index_k = torch.zeros(seq_len_kv, dim, dtype=torch.bfloat16, device="cuda")
    template = torch.abs(torch.randn(dim, dtype=torch.bfloat16, device="cuda")) + 0.5
    index_k[0] = template
    for i in range(5, seq_len_kv):
        index_k[i] = template

    index_q = torch.abs(torch.randn(seq_len, heads, dim, dtype=torch.bfloat16, device="cuda")) + 0.1
    weights = torch.ones(seq_len, heads, dtype=torch.float32, device="cuda")
    cu_ks = torch.zeros(seq_len, dtype=torch.int32, device="cuda")
    cu_ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int32, device="cuda")

    _, indices = two_kernel_indexer_topk(index_q, index_k, weights, cu_ks, cu_ke, topk)

    expected = {0, 5, 6, 7, 8, 9, 10, 11}
    for q in range(seq_len):
        got = set(indices[q].cpu().tolist()) - {-1}
        assert got == expected, f"Query {q}: expected {sorted(expected)}, got {sorted(got)}"
    print("  two-kernel: smallest-index-wins ✓")


def test_two_kernel_tie_determinism():
    """Tied inputs produce the same SET of selected indices across many runs."""
    from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk

    seq_len, heads, dim, topk = 8, 64, 64, 16
    seq_len_kv = 64

    index_k = torch.randn(seq_len_kv, dim, dtype=torch.bfloat16, device="cuda")
    template = index_k[0].clone()
    index_k[10:50] = template

    index_q = torch.randn(seq_len, heads, dim, dtype=torch.bfloat16, device="cuda")
    weights = torch.ones(seq_len, heads, dtype=torch.float32, device="cuda")
    cu_ks = torch.zeros(seq_len, dtype=torch.int32, device="cuda")
    cu_ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int32, device="cuda")

    _, base = two_kernel_indexer_topk(index_q, index_k, weights, cu_ks, cu_ke, topk)
    for run in range(1, 11):
        _, idx = two_kernel_indexer_topk(index_q, index_k, weights, cu_ks, cu_ke, topk)
        for q in range(seq_len):
            base_set = set(base[q].cpu().tolist())
            run_set = set(idx[q].cpu().tolist())
            assert base_set == run_set, (
                f"Tied-input run {run}, query {q}: sets differ "
                f"base={sorted(base_set)}, got={sorted(run_set)}"
            )
    print("  tied inputs: 10 runs, identical index sets ✓")


def test_two_kernel_score_values():
    """Two-kernel scores should match recomputed logits."""
    from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk

    torch.manual_seed(99)
    sl, skv, h, d, k = 8, 512, 64, 64, 32
    iq, ik, w, ks, ke = make_inputs(sl, skv, h, d)

    ref_logits = reference_logits(iq, ik, w, ks, ke)
    sc, idx = two_kernel_indexer_topk(iq, ik, w, ks, ke, k)

    for q in range(sl):
        valid_mask = idx[q] >= 0
        vidx = idx[q][valid_mask].long()
        expected_scores = ref_logits[q, vidx]
        actual_scores = sc[q][valid_mask]
        diff = (actual_scores - expected_scores).abs()
        max_diff = diff.max().item()
        assert max_diff < 1.0, f"Q{q}: max score diff {max_diff:.4f} >= 1.0"
    print(f"  two-kernel: score values close to reference (max_diff < 1.0) ✓")


def test_two_kernel_variable_length():
    """Two-kernel: per-query [cu_k_s, cu_k_e) ranges must be respected."""
    from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk

    seq_len, seq_len_kv, heads, dim, topk = 8, 512, 64, 64, 32
    torch.manual_seed(7)
    iq, ik, w, _, _ = make_inputs(seq_len, seq_len_kv, heads, dim)

    cu_ks = torch.tensor([0, 0, 50, 100, 0, 200, 0, 0], dtype=torch.int32, device="cuda")
    cu_ke = torch.tensor([100, 256, 200, 300, 512, 400, 50, 512], dtype=torch.int32, device="cuda")

    ref_logits = reference_logits(iq, ik, w, cu_ks, cu_ke)
    _, ref_idx = deterministic_topk_ref(ref_logits, topk)
    _, two_idx = two_kernel_indexer_topk(iq, ik, w, cu_ks, cu_ke, topk)

    for q in range(seq_len):
        valid = two_idx[q][two_idx[q] >= 0]
        lo, hi = cu_ks[q].item(), cu_ke[q].item()
        assert (valid >= lo).all() and (valid < hi).all(), (
            f"Query {q}: index outside [{lo}, {hi})"
        )

    overlaps = [index_set_overlap(ref_idx[q], two_idx[q]) for q in range(seq_len)]
    avg = sum(overlaps) / len(overlaps)
    assert avg == 1.0, f"overlap {avg:.3f} != 1.0"
    print(f"  two-kernel variable length: overlap={avg:.3f}, ranges valid ✓")


def test_two_kernel_range_smaller_than_topk():
    """Two-kernel: when valid range has fewer elements than topk."""
    from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk

    seq_len, heads, dim, topk = 4, 64, 64, 32
    seq_len_kv = 256
    iq = torch.randn(seq_len, heads, dim, dtype=torch.bfloat16, device="cuda")
    ik = torch.randn(seq_len_kv, dim, dtype=torch.bfloat16, device="cuda")
    w = torch.ones(seq_len, heads, dtype=torch.float32, device="cuda")

    cu_ks = torch.tensor([0, 50, 100, 200], dtype=torch.int32, device="cuda")
    cu_ke = torch.tensor([10, 60, 110, 210], dtype=torch.int32, device="cuda")

    _, indices = two_kernel_indexer_topk(iq, ik, w, cu_ks, cu_ke, topk)

    for q in range(seq_len):
        lo, hi = cu_ks[q].item(), cu_ke[q].item()
        valid = indices[q][indices[q] >= 0]
        unfilled = (indices[q] == -1).sum().item()
        n_expected = hi - lo
        assert len(valid) == n_expected, (
            f"Q{q}: expected {n_expected} valid, got {len(valid)}"
        )
        assert unfilled == topk - n_expected, (
            f"Q{q}: expected {topk - n_expected} unfilled, got {unfilled}"
        )
        assert (valid >= lo).all() and (valid < hi).all()
    print("  two-kernel range < topk: counts & ranges correct ✓")


def test_old_vs_two_kernel():
    """Compare old path (tilelang fwd + torch.topk) vs two-kernel."""
    from slime_plugins.models.glm5.ops.tilelang_indexer_fwd import indexer_fwd_interface
    from slime_plugins.models.glm5.ops.tilelang_fused_indexer_topk import two_kernel_indexer_topk

    torch.manual_seed(42)
    configs = [
        (16, 256, 64, 64, 32),
        (32, 1024, 64, 64, 64),
        (8, 2048, 64, 64, 128),
    ]
    for sl, skv, h, d, k in configs:
        tag = f"seq={sl} kv={skv} h={h} d={d} k={k}"
        iq, ik, w, ks, ke = make_inputs(sl, skv, h, d)

        logits = indexer_fwd_interface(iq, ik, w, ks, ke)
        _, old_idx = torch.topk(logits, k, dim=-1)
        old_idx = old_idx.to(torch.int32)

        _, new_idx = two_kernel_indexer_topk(iq, ik, w, ks, ke, k)

        overlaps = [index_set_overlap(old_idx[q], new_idx[q]) for q in range(sl)]
        avg = sum(overlaps) / len(overlaps)
        assert avg == 1.0, f"[{tag}] overlap {avg:.3f} != 1.0"
        print(f"  [{tag}] overlap={avg:.3f} ✓")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Two-Kernel Indexer + Radix Top-K  —  Test Suite")
    print("=" * 60)
    assert torch.cuda.is_available(), "CUDA required"
    print(f"  Device: {torch.cuda.get_device_name()}\n")

    tests = [
        ("Two-kernel correctness", test_two_kernel_correctness),
        ("Two-kernel determinism", test_two_kernel_determinism),
        ("Two-kernel tie-breaking", test_two_kernel_tie_breaking),
        ("Two-kernel tie-breaking determinism (10 runs)", test_two_kernel_tie_determinism),
        ("Two-kernel score values", test_two_kernel_score_values),
        ("Two-kernel variable-length ranges", test_two_kernel_variable_length),
        ("Two-kernel range < topk", test_two_kernel_range_smaller_than_topk),
        ("Old path vs two-kernel", test_old_vs_two_kernel),
    ]

    n_repeats = 5
    passed = failed = 0
    for name, fn in tests:
        for rep in range(1, n_repeats + 1):
            label = f"{name} [run {rep}/{n_repeats}]"
            print(f"\n[TEST] {label}")
            try:
                fn()
                passed += 1
            except Exception as e:
                print(f"  ✗ FAILED: {e}")
                traceback.print_exc()
                failed += 1

    total = passed + failed
    print(f"\n{'=' * 60}")
    status = "ALL PASSED" if failed == 0 else f"{failed} FAILED"
    print(f"  {passed}/{total} passed, {failed} failed  —  {status}")
    print("=" * 60)
    sys.exit(failed)
