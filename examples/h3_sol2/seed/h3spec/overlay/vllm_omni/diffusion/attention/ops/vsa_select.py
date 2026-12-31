# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One-pass fused top-k block selection for the VSA coarse route.

The coarse router keeps ``topk`` of the ``num_sparse_blocks`` video blocks per
(head, query block). Upstream that is ``scores[..., P:].topk(keep)`` followed by
``.sort()`` of the chosen indices. For the H3 geometries ATen dispatches its
multi-block radix select, which streams the whole ``[B, H, Q, N]`` fp32 score
matrix once per radix pass (``computeBlockDigitCounts``,
``computeBlockwiseWithinKCumsum``, ``computeDigitCumSum``, ``gatherTopK``) and
then sorts the ``keep`` survivors -- four full reads of a 63 MB tensor plus a
sort, for what is logically one read and a 64-int write.

This module does the whole selection in one Triton program per row:

* the row is loaded once and stays in registers;
* the k-th largest key is found by bisection over the monotone int32 image of
  the fp32 bit pattern -- the *same* order ATen's ``TopKTypeConfig<float>``
  radix uses, so the selected set is identical, tie for tie;
* the survivors are compacted by an exclusive ``cumsum`` of the keep predicate
  and scattered straight into the caller's index arena at their own rank, so
  the emitted list is ascending by construction and no sort is needed.

Only the SET matters downstream: the consumer sorts it ascending (or, here,
receives it already ascending) and the fine kernel walks it in that order, so
every softmax rounding is untouched.

Ties: ATen's radix select keeps every value strictly above the k-th, then fills
the remaining slots with values equal to the k-th in ascending index order.
``eq_rank < need`` below is exactly that rule.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Rows wider than this keep ATen's select: the row must fit in one program's
# registers, and every graded H3 geometry is far below the cap (the widest is
# off_long at 1452 video blocks).
MAX_BLOCK_N = 4096


@triton.jit
def _topk_ascending_kernel(
    scores_ptr,          # [B, H, Q, logical] fp32, contiguous
    idx_ptr,             # [B, H, Q, width] int32, contiguous
    rows_per_bh,         # Q - P: video rows per (batch, head)
    Q, P, N,
    stride_srow, stride_irow,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // rows_per_bh
    r = pid % rows_per_bh
    row = bh * Q + P + r

    offs = tl.arange(0, BLOCK_N)
    valid = offs < N
    x = tl.load(scores_ptr + row.to(tl.int64) * stride_srow + P + offs,
                mask=valid, other=0.0)
    # Monotone fp32 -> int32: non-negative bit patterns are already ordered;
    # negative ones run backwards, so flip their payload bits. Equal floats
    # map to equal keys and the order matches ATen's radix convert exactly.
    bits = x.to(tl.int32, bitcast=True)
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    key = tl.where(valid, key, -2147483647 - 1)

    # Bisect the integer interval [min, max] for the K-th largest key.
    # Invariant: count(key >= lo) >= K and count(key >= hi + 1) < K.
    lo = tl.min(tl.where(valid, key, 2147483647), 0).to(tl.int64)
    hi = tl.max(key, 0).to(tl.int64)
    while lo < hi:
        mid = (lo + (hi - lo + 1) // 2).to(tl.int32)
        cnt = tl.sum((key >= mid).to(tl.int32), 0)
        if cnt >= K:
            lo = mid.to(tl.int64)
        else:
            hi = mid.to(tl.int64) - 1
    kth = lo.to(tl.int32)

    gt = key > kth
    eq = (key == kth) & valid
    need = K - tl.sum(gt.to(tl.int32), 0)
    eq_i = eq.to(tl.int32)
    pred = gt | (eq & (tl.cumsum(eq_i, 0) - eq_i < need))
    p_i = pred.to(tl.int32)
    rank = tl.cumsum(p_i, 0) - p_i
    tl.store(idx_ptr + row.to(tl.int64) * stride_irow + P + rank,
             (offs + P).to(tl.int32), mask=pred)


def _num_warps(block_n: int) -> int:
    # Measured on GB200: one warp per program wins up to 1024 lanes. The
    # bisection's count is then an intra-thread sum plus five warp shuffles,
    # with no cross-warp barrier per iteration; more warps trade that for a
    # shared-memory reduction every step and lose (0.227 ms vs 0.334 at 4 warps
    # and 0.495 at 8, N=528). At 2048 lanes one warp would hold 64 floats per
    # thread, so the row is split across four instead.
    return 1 if block_n <= 1024 else 4


def fused_select_ok(scores: torch.Tensor, P: int, N: int, K: int,
                    width: int) -> bool:
    """Declared-fact guards for the fused select; anything else keeps ATen.

    The destination is the caller's own contiguous int32 CUDA arena of shape
    ``scores.shape[:3] + (width,)``; only the source and the geometry need
    checking here.
    """
    if not scores.is_cuda or scores.dtype != torch.float32:
        return False
    if scores.dim() != 4 or not scores.is_contiguous():
        return False
    if scores.requires_grad:
        return False
    if not (0 < K < N <= MAX_BLOCK_N):
        return False
    Q = scores.shape[2]
    if not (0 <= P < Q) or P + N != scores.shape[3]:
        return False
    return width >= P + K


def fused_topk_ascending(scores: torch.Tensor, idx: torch.Tensor,
                         P: int, N: int, K: int) -> None:
    """Write the ascending top-K video block ids into ``idx[:, :, P:, P:P+K]``.

    ``scores`` is ``[B, H, Q, P + N]``; the selected ids are offset by ``P`` so
    they address the packed sequence's block space, exactly as the ATen route's
    ``topk(...).indices + P`` does.
    """
    B, H, Q, _ = scores.shape
    rows = B * H * (Q - P)
    block_n = triton.next_power_of_2(N)
    _topk_ascending_kernel[(rows,)](
        scores, idx, Q - P, Q, P, N,
        scores.stride(2), idx.stride(2),
        K=K, BLOCK_N=block_n, num_warps=_num_warps(block_n),
    )
