# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused fp32 scaled-residual + RMSNorm + fp16 downcast for the H3 video VAE.

The ViT decoder's residual stream is fp32 for all 36 blocks: ``vae_vit.py``
cats fp16 patch tokens with fp32 register/cls tokens and type promotion wins,
while every GEMM runs in fp16 under the pipeline's CUDA autocast. Each
half-block therefore pays three full passes over a ``[rows, 2048]``
activation -- RMSNorm (read fp32 + write fp32), the autocast input downcast
(read fp32 + write fp16) and the scaled residual update (read fp32 + read
fp16 + write fp32). The norm's fp32 output is consumed by nothing except the
downcast, so the residual update, the norm and the fp16 rounding can share a
single pass: read the fp32 residual and the fp16 branch once, write the fp32
residual and the fp16 normed activation.

Exactness. torch's fp32 RMSNorm dispatches to ``aten::_fused_rms_norm`` ->
``vectorized_layer_norm_kernel<float, float, /*is_rms_norm=*/true>``, whose
sum of squares is a *sequential FMA* over strided vec4 chunks: with 128
threads laid out ``dim3(32, 4)``, thread t owns chunks t, t+128, t+256,
t+384 of four consecutive floats and folds all sixteen into one accumulator
with ``fma.rn.f32``; the cross-thread tree is SHFL.DOWN 16/8/4/2/1 then a
cross-warp reduce. ``_nrm_step``/``_res_step`` below reproduce that order
(``tl.math.fma``, strided vec4, ``tl.sum`` over 128 lanes at num_warps=4),
and the residual update keeps the eager ``mul.rn``/``add.rn`` boundary so it
cannot contract into an FMA. The affine apply is two rounded multiplies,
``(x * inv_rms) * weight``, matching the kernel's ``gamma * (rstd * X)``.
Both fusions are checked against torch on the target device at install time
and are not installed unless they are bit-identical.

The strided-vec4 ownership above must be issued as *vector* accesses: a scalar
``load(ptr + (k*128 + t)*4 + j)`` puts neighbouring lanes 16 bytes apart, so a
warp touches four sectors per instruction and the kernel runs at ~1.8 TB/s
instead of ~7 TB/s -- slower than the three passes it replaces. Each chunk is
therefore loaded as a ``(128, 4)`` block (one ``LDG.E.128`` per thread) and
peeled into lanes with ``tl.reshape`` + ``tl.split``, which preserves the
accumulation order exactly.
"""

from __future__ import annotations

from types import MethodType
from typing import Any

import torch
import torch.nn as nn
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.logger import init_logger

logger = init_logger(__name__)

# The decoder hidden size is fixed by the checkpoint (``_decoder_block_linears``
# already validates it). 128 threads x 4 vec4 chunks x 4 lanes = 2048.
HIDDEN = 2048
THREADS = 128

if HAS_TRITON:

    @triton.jit
    def _mul_rn_f32(x, y):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[x, y],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _split4(v, threads: tl.constexpr):
        # (threads, 4) -> its four lanes in lane order. tl.split peels a last
        # dim of size 2, so reshape first: [t, i, j] is lane 2i + j.
        a, b = tl.split(tl.reshape(v, (threads, 2, 2)))
        v0, v2 = tl.split(a)
        v1, v3 = tl.split(b)
        return v0, v1, v2, v3

    @triton.jit
    def _sq4(u, acc, threads: tl.constexpr):
        # torch folds the squares into one accumulator with fma.rn.f32 in lane
        # order; a tree over separately rounded squares is a different value.
        u0, u1, u2, u3 = _split4(u, threads)
        acc = tl.math.fma(u0, u0, acc)
        acc = tl.math.fma(u1, u1, acc)
        acc = tl.math.fma(u2, u2, acc)
        acc = tl.math.fma(u3, u3, acc)
        return acc

    @triton.jit
    def _norm_cast_kernel(x_ptr, w_ptr, no_ptr, eps,
                          hidden: tl.constexpr, threads: tl.constexpr):
        row = tl.program_id(0)
        xb = x_ptr + row * hidden
        nb = no_ptr + row * hidden
        t = tl.arange(0, threads)
        idx = t[:, None] * 4 + tl.arange(0, 4)[None, :]
        step = threads * 4
        acc = tl.zeros((threads,), tl.float32)
        a = tl.load(xb + idx)
        b = tl.load(xb + idx + step)
        c = tl.load(xb + idx + 2 * step)
        d = tl.load(xb + idx + 3 * step)
        acc = _sq4(a, acc, threads)
        acc = _sq4(b, acc, threads)
        acc = _sq4(c, acc, threads)
        acc = _sq4(d, acc, threads)
        inv = tl.rsqrt(tl.sum(acc) / hidden + eps)
        tl.store(nb + idx, ((a * inv) * tl.load(w_ptr + idx)).to(tl.float16))
        tl.store(nb + idx + step, ((b * inv) * tl.load(w_ptr + idx + step)).to(tl.float16))
        tl.store(nb + idx + 2 * step, ((c * inv) * tl.load(w_ptr + idx + 2 * step)).to(tl.float16))
        tl.store(nb + idx + 3 * step, ((d * inv) * tl.load(w_ptr + idx + 3 * step)).to(tl.float16))

    @triton.jit
    def _res_norm_cast_kernel(r_ptr, b_ptr, s_ptr, w_ptr, ro_ptr, no_ptr, eps,
                              hidden: tl.constexpr, threads: tl.constexpr):
        row = tl.program_id(0)
        rb = r_ptr + row * hidden
        bb = b_ptr + row * hidden
        rob = ro_ptr + row * hidden
        nb = no_ptr + row * hidden
        t = tl.arange(0, threads)
        idx = t[:, None] * 4 + tl.arange(0, 4)[None, :]
        step = threads * 4
        i1 = idx + step
        i2 = idx + 2 * step
        i3 = idx + 3 * step
        # mul.rn then add.rn: the eager residual boundary, never an FMA.
        a = tl.load(rb + idx) + _mul_rn_f32(tl.load(bb + idx).to(tl.float32), tl.load(s_ptr + idx))
        b = tl.load(rb + i1) + _mul_rn_f32(tl.load(bb + i1).to(tl.float32), tl.load(s_ptr + i1))
        c = tl.load(rb + i2) + _mul_rn_f32(tl.load(bb + i2).to(tl.float32), tl.load(s_ptr + i2))
        d = tl.load(rb + i3) + _mul_rn_f32(tl.load(bb + i3).to(tl.float32), tl.load(s_ptr + i3))
        tl.store(rob + idx, a)
        tl.store(rob + i1, b)
        tl.store(rob + i2, c)
        tl.store(rob + i3, d)
        acc = tl.zeros((threads,), tl.float32)
        acc = _sq4(a, acc, threads)
        acc = _sq4(b, acc, threads)
        acc = _sq4(c, acc, threads)
        acc = _sq4(d, acc, threads)
        inv = tl.rsqrt(tl.sum(acc) / hidden + eps)
        tl.store(nb + idx, ((a * inv) * tl.load(w_ptr + idx)).to(tl.float16))
        tl.store(nb + i1, ((b * inv) * tl.load(w_ptr + i1)).to(tl.float16))
        tl.store(nb + i2, ((c * inv) * tl.load(w_ptr + i2)).to(tl.float16))
        tl.store(nb + i3, ((d * inv) * tl.load(w_ptr + i3)).to(tl.float16))


def _base_ok(x: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and torch.version.hip is None
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == torch.float32
        and x.ndim >= 1
        and x.shape[-1] == HIDDEN
        and x.numel() > 0
        and x.is_contiguous()
    )


def _vec_ok(v: torch.Tensor, ref: torch.Tensor) -> bool:
    return (
        isinstance(v, torch.Tensor)
        and v.dtype == torch.float32
        and v.shape == (HIDDEN,)
        and v.device == ref.device
        and v.is_contiguous()
    )


def try_norm_cast(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    """fp16(RMSNorm(x)) in one pass, or ``None`` outside the exact contract."""
    if not (_base_ok(x) and _vec_ok(weight, x)):
        return None
    rows = x.numel() // HIDDEN
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    _norm_cast_kernel[(rows,)](
        x, weight, out, eps, hidden=HIDDEN, threads=THREADS, num_warps=4,
    )
    return out


def try_residual_norm_cast(
    residual: torch.Tensor,
    branch: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(residual + branch*scale, fp16(RMSNorm(that))) in one pass, or ``None``."""
    if not (
        _base_ok(residual)
        and branch.is_cuda
        and branch.dtype == torch.float16
        and branch.shape == residual.shape
        and branch.device == residual.device
        and branch.is_contiguous()
        and _vec_ok(scale, residual)
        and _vec_ok(weight, residual)
    ):
        return None
    rows = residual.numel() // HIDDEN
    updated = torch.empty_like(residual)
    normed = torch.empty(residual.shape, dtype=torch.float16, device=residual.device)
    _res_norm_cast_kernel[(rows,)](
        residual, branch, scale, weight, updated, normed, eps,
        hidden=HIDDEN, threads=THREADS, num_warps=4,
    )
    return updated, normed


def _fused_transformer_block(
    self: nn.Module,
    hidden_states: torch.Tensor,
    rotary_pos_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    pack_info: dict[str, Any] | None = None,
) -> torch.Tensor:
    """One norm+cast pass and one residual+norm+cast pass per half-block pair."""
    pack_info = {} if pack_info is None else pack_info
    fallback = self._omni_parent_block_forward
    if torch.compiler.is_compiling() or hidden_states.dtype != torch.float32:
        return fallback(hidden_states, rotary_pos_emb, pack_info)

    normed = try_norm_cast(hidden_states, self.norm1.weight, float(self.norm1.eps))
    if normed is None:
        return fallback(hidden_states, rotary_pos_emb, pack_info)
    attention_output = self.attn(normed, rotary_pos_emb, pack_info)

    fused = try_residual_norm_cast(
        hidden_states, attention_output, self.scale1,
        self.norm2.weight, float(self.norm2.eps),
    )
    if fused is None:
        return fallback(hidden_states, rotary_pos_emb, pack_info)
    hidden_states, normed2 = fused

    feed_forward_output = self.ff(normed2)
    updated = self._omni_scaled_residual(hidden_states, feed_forward_output, self.scale2)
    if updated is None:
        updated = hidden_states + feed_forward_output * self.scale2
    return updated


def _fusions_exact(device: torch.device) -> bool:
    """Check both fusions against torch on this device before installing them.

    Runs once at engine construction on a private generator, so it neither
    touches the request RNG stream nor depends on a request having run.
    """
    try:
        with torch.no_grad(), torch.cuda.device(device):
            return _fusions_exact_inner(device)
    except Exception:
        return False


def _fusions_exact_inner(device: torch.device) -> bool:
    gen = torch.Generator(device=device)
    gen.manual_seed(20261128)
    rows = 256
    x = torch.randn(rows, HIDDEN, device=device, dtype=torch.float32, generator=gen) * 0.7
    branch = (torch.randn(rows, HIDDEN, device=device, dtype=torch.float32, generator=gen) * 0.1).half()
    weight = torch.randn(HIDDEN, device=device, dtype=torch.float32, generator=gen)
    scale = torch.randn(HIDDEN, device=device, dtype=torch.float32, generator=gen)
    eps = 1e-6
    ref_updated = x + branch.float() * scale
    ref_n1 = torch.nn.functional.rms_norm(x, (HIDDEN,), weight, eps).half()
    ref_n2 = torch.nn.functional.rms_norm(ref_updated, (HIDDEN,), weight, eps).half()
    got_n1 = try_norm_cast(x, weight, eps)
    got = try_residual_norm_cast(x, branch, scale, weight, eps)
    if got_n1 is None or got is None:
        return False
    got_updated, got_n2 = got
    return (
        torch.equal(got_n1, ref_n1)
        and torch.equal(got_updated, ref_updated)
        and torch.equal(got_n2, ref_n2)
    )


def install_fused_decoder_blocks(decoder: nn.Module, *, device: torch.device) -> bool:
    """Collapse the decoder block's six elementwise passes into three.

    Requires the upstream ``install_h3_vae_optimizations`` to have run (it
    persists the fp16 GEMM weights and installs ``_omni_scaled_residual``);
    the previous block forward is kept as the general fallback.
    """
    if not getattr(decoder, "_omni_h3_vae_optimizations_installed", False):
        return False
    if getattr(decoder, "_omni_h3_fused_blocks_installed", False):
        return True
    blocks = getattr(decoder, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList) or not blocks:
        return False
    if device.type != "cuda" or not HAS_TRITON or torch.version.hip is not None:
        return False
    for block in blocks:
        if not (
            callable(getattr(block, "_omni_parent_block_forward", None))
            or callable(getattr(block, "forward", None))
        ):
            return False
        if not (
            isinstance(getattr(block, "norm1", None), nn.RMSNorm)
            and isinstance(getattr(block, "norm2", None), nn.RMSNorm)
            and block.norm1.weight is not None
            and block.norm2.weight is not None
            and block.norm1.weight.dtype == torch.float32
            and block.norm2.weight.dtype == torch.float32
            and block.norm1.normalized_shape == (HIDDEN,)
            and block.norm2.normalized_shape == (HIDDEN,)
            and callable(getattr(block, "_omni_scaled_residual", None))
        ):
            return False
    if not _fusions_exact(device):
        logger.warning(
            "MiniMax-H3 VAE fused residual+norm+cast is not bit-exact on this "
            "device; keeping the three-pass decoder block"
        )
        return False
    for block in blocks:
        block._omni_parent_block_forward = block.forward
        block.forward = MethodType(_fused_transformer_block, block)
    decoder._omni_h3_fused_blocks_installed = True
    logger.info(
        "MiniMax-H3 VAE fused residual+RMSNorm+fp16 downcast installed on %d "
        "decoder blocks (bit-exact)", len(blocks)
    )
    return True


__all__ = [
    "install_fused_decoder_blocks",
    "try_norm_cast",
    "try_residual_norm_cast",
]
