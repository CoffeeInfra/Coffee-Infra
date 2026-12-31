# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Transport-stripped copy of FastVideo's Triton block-sparse *forward*.

The installed ``fastvideo_kernel.triton_kernels.block_sparse_attn_triton``
forward is written for training: it always materialises and stores the
log-sum-exp tensor ``M`` (``[B, H, Tq]`` fp32) that only the backward reads,
and it applies a ``BLOCK_N``-wide column mask to every key tile even though
most tiles are full, where that mask is the identity.

This module vendors the forward kernel with two changes, neither of which
touches an arithmetic operation on a value that reaches the output:

* ``NEED_LSE`` is a ``tl.constexpr``. When it is False the ``M`` store is
  compiled out and the wrapper does not allocate the tensor at all. The
  accumulator, the online-softmax recurrence and the ``Out`` store are
  byte-for-byte the installed kernel's.
* the column mask is applied only when the tile is actually partial
  (``block_size < BLOCK_N``). ``tl.where(all_true, qk, -inf)`` is ``qk``, so
  skipping it on a full tile is an identity, and the per-tile order of the
  online softmax is unchanged.

Everything else -- the block-pointer layouts, the ``exp2`` recurrence, the
bf16 cast of ``p`` before the second dot, the autotune config list and its
key -- is copied verbatim so the selected kernel and its numerics match the
installed provider. The backward kernels are not vendored: this route is
guarded on inference-only inputs and falls back to the installed provider
whenever a gradient is required.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# Same structural block sizes and the same autotune space as the installed
# provider (BLOCK_M/BLOCK_N are fixed at 64 by the metadata granularity).
configs = [
    triton.Config({'BLOCK_M': BM, 'BLOCK_N': BN}, num_stages=s, num_warps=w)
    for BM in [64]
    for BN in [64]
    for s in [2, 3, 4, 5, 6, 7]
    for w in [4, 8]
]


@triton.autotune(configs, key=["N_CTX_Q", "HEAD_DIM"])
@triton.jit
def _attn_fwd_sparse(
        Q,
        K,
        V,
        sm_scale,
        q2k_index,
        q2k_num,
        max_kv_blks,
        variable_block_sizes,
        M,
        Out,
        stride_qz,
        stride_qh,
        stride_qm,
        stride_qk,
        stride_kz,
        stride_kh,
        stride_kn,
        stride_kk,
        stride_vz,
        stride_vh,
        stride_vk,
        stride_vn,
        stride_oz,
        stride_oh,
        stride_om,
        stride_on,
        Z,
        H,
        N_CTX_Q,
        N_CTX_KV,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        STAGE: tl.constexpr,
        NEED_LSE: tl.constexpr):
    """64x64 block-sparse forward; LSE store and full-tile mask are optional."""

    q_blk = tl.program_id(0)
    off_hz = tl.program_id(1)
    b = off_hz // H
    h = off_hz % H
    q_tiles = N_CTX_Q // BLOCK_M
    meta_base = ((b * H + h) * q_tiles + q_blk)

    kv_blocks = tl.load(q2k_num + meta_base)
    kv_ptr = q2k_index + meta_base * max_kv_blks

    q_off = (b.to(tl.int64) * stride_qz + h.to(tl.int64) * stride_qh)
    k_off = (b.to(tl.int64) * stride_kz + h.to(tl.int64) * stride_kh)
    v_off = (b.to(tl.int64) * stride_vz + h.to(tl.int64) * stride_vh)
    o_off = (b.to(tl.int64) * stride_oz + h.to(tl.int64) * stride_oh)

    Q_ptr = tl.make_block_ptr(base=Q + q_off,
                              shape=(N_CTX_Q, HEAD_DIM),
                              strides=(stride_qm, stride_qk),
                              offsets=(q_blk * BLOCK_M, 0),
                              block_shape=(BLOCK_M, HEAD_DIM),
                              order=(1, 0))

    K_base = tl.make_block_ptr(base=K + k_off,
                               shape=(HEAD_DIM, N_CTX_KV),
                               strides=(stride_kk, stride_kn),
                               offsets=(0, 0),
                               block_shape=(HEAD_DIM, BLOCK_N),
                               order=(0, 1))

    v_order: tl.constexpr = (0, 1) if V.dtype.element_ty == tl.float8e5 else (1, 0)
    V_base = tl.make_block_ptr(base=V + v_off,
                               shape=(N_CTX_KV, HEAD_DIM),
                               strides=(stride_vk, stride_vn),
                               offsets=(0, 0),
                               block_shape=(BLOCK_N, HEAD_DIM),
                               order=v_order)

    O_ptr = tl.make_block_ptr(base=Out + o_off,
                              shape=(N_CTX_Q, HEAD_DIM),
                              strides=(stride_om, stride_on),
                              offsets=(q_blk * BLOCK_M, 0),
                              block_shape=(BLOCK_M, HEAD_DIM),
                              order=(1, 0))

    offs_m = q_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504  # 1/ln2
    q = tl.load(Q_ptr)

    for i in range(0, kv_blocks):
        kv_idx = tl.load(kv_ptr + i).to(tl.int32)
        block_size = tl.load(variable_block_sizes + kv_idx)
        K_ptr = tl.advance(K_base, (0, kv_idx * BLOCK_N))
        V_ptr = tl.advance(V_base, (kv_idx * BLOCK_N, 0))

        k = tl.load(K_ptr)
        qk = tl.dot(q, k)
        # A full tile's mask is the identity: only partial tiles pay for it.
        if block_size < BLOCK_N:
            mask = tl.arange(0, BLOCK_N) < block_size
            qk = tl.where(mask[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
        l_ij = tl.sum(p, 1)

        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v = tl.load(V_ptr)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]
    if NEED_LSE:
        m_i += tl.math.log2(l_i)
        tl.store(M + off_hz * N_CTX_Q + offs_m, m_i)
    tl.store(O_ptr, acc.to(Out.type.element_ty))


def fine_forward(q, k, v, q2k_index, q2k_num, variable_block_sizes,
                 out=None, need_lse=False):
    """Launch the vendored forward. Returns ``out`` (or ``(out, M)``).

    Same contract as ``triton_block_sparse_attn_forward`` minus the LSE
    allocation: 64-token blocks, int32 compact index list, ``[B,H,S,D]``
    operands. ``out`` may be a caller-owned buffer of ``q``'s shape.
    """
    B, H, Tq, D = q.shape
    Tkv = k.shape[2]
    sm_scale = 1.0 / math.sqrt(D)
    max_kv_blks = q2k_index.shape[-1]
    assert Tq % 64 == 0, f"q length must be a multiple of 64, but got {Tq}"
    assert Tkv % 64 == 0, f"kv length must be a multiple of 64, but got {Tkv}"
    assert q2k_num.shape[-1] == Tq // 64, "shape mismatch: q2k_num vs Tq // 64"
    assert variable_block_sizes.numel() == Tkv // 64, (
        f"shape mismatch, variable_block_sizes must have length {Tkv // 64}, "
        f"got {variable_block_sizes.numel()}")
    o = torch.empty_like(q) if out is None else out
    if need_lse:
        M = torch.empty((B, H, Tq), dtype=torch.float32, device=q.device)
    else:
        # The store is compiled out under NEED_LSE=False; no tensor is needed.
        M = o

    grid = lambda _: (triton.cdiv(Tq, 64), B * H, 1)
    _attn_fwd_sparse[grid](q,
                           k,
                           v,
                           sm_scale,
                           q2k_index,
                           q2k_num,
                           max_kv_blks,
                           variable_block_sizes,
                           M,
                           o,
                           q.stride(0),
                           q.stride(1),
                           q.stride(2),
                           q.stride(3),
                           k.stride(0),
                           k.stride(1),
                           k.stride(2),
                           k.stride(3),
                           v.stride(0),
                           v.stride(1),
                           v.stride(2),
                           v.stride(3),
                           o.stride(0),
                           o.stride(1),
                           o.stride(2),
                           o.stride(3),
                           B,
                           H,
                           Tq,
                           Tkv,
                           HEAD_DIM=D,
                           STAGE=3,
                           NEED_LSE=need_lse)

    return (o, M) if need_lse else o
