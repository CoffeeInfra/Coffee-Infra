# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VSA prefix routing, tile layout, and learned compression gate.

Runtime specialisation (lossless): the per-call glue around the block-sparse
kernel is rewritten to move far fewer bytes while computing the same floats.

Stock, every one of the ~200 attention calls per request:
  * allocates and zero-fills four full-size BSHD arenas (q/k/v/gate),
  * materialises a full-size gather temp per tensor before scattering it,
  * transposes q/k/v to BHSD and the output back inside the kernel wrapper,
  * builds a full-size gate*compressed product temp and a fresh output tensor,
  * gathers the untiled output and zero-fills a full-size pad-restore buffer.

Here the arenas are persistent BHSD buffers (zeroed once; pad rows are never
written so they stay zero), a fused Triton kernel gathers straight into them
(no temp, no transpose), the kernel wrapper consumes BHSD directly, the gate
epilogue is a single fused in-place kernel that reproduces torch's two-step
bf16 rounding exactly, and the untile gather writes the final BSHD rows in one
pass. The pooled scores, the top-k block map and the sparse kernel itself are
unchanged, so the delivered tensor is bit-identical to stock.

Three further transport-only costs are gone:
  * the even-block ``pair_pad`` is the native sm100a CTA-pair kernel's contract,
    not the Triton provider's, so on the Triton route the arenas are exactly
    the logical length and the wrapper's three full-size ``.contiguous()``
    copies and output pad never happen;
  * there is no fourth (gate) arena: the epilogue reads the model's own gate
    tensor through a loop-invariant arena-row -> source-row table;
  * the coarse compression branch runs before the fine kernel and softmaxes
    the score buffer in place, so one fp32 ``[B,H,blocks,blocks]`` tensor is
    live at a time instead of two, and it is gone before the fine kernel
    allocates.

Block selection no longer round-trips through a bool map either: the kept set
is closed form (a prefix row keeps every block, a video row keeps the prefix
columns plus its top-k), so the ascending KV index list the provider consumes
is written directly instead of being scanned out of a ``blocks^2`` mask. The
fine kernel itself is the vendored inference forward (``ops/vsa_fine.py``),
which drops the never-read LSE store and the identity mask on full tiles.

Two more full-arena HBM passes per tensor are gone, because the passes that
produced them already visit every element:

  * the coarse mean-pool is accumulated *inside* the row gather. The gather is
    reoriented from one program per source token to one program per
    (batch, head, tile), so it writes the arena as one contiguous 16 KiB run
    instead of H scattered 256 B rows, and the fp32 tile sum is formed in
    registers as the rows stream through. ``mean_pool_tiles_bhsd``'s three
    full-arena re-reads per call disappear. The sum reproduces ATen's reduce
    order exactly (see ``_gather_pool_kernel``), so the pooled scores -- and
    therefore the top-k kept set -- are bit-identical.
  * the gate epilogue runs *inside* the untile gather. The output arena is
    read once and written straight to its final BSHD row, instead of being
    read+written in place by the epilogue and then read again by the untile.

Both fusions keep torch's rounding: the pool divides with ``div_rn`` (Triton's
``/`` is not IEEE-rounded) and the gate product is pinned to ``cvt.rn.bf16.f32``
before the add, because Triton otherwise folds the bf16 round-trip away.

Every fast path is guarded on the declared facts (CUDA, bf16, a VSA gate,
batch geometry) and falls back to the original implementation otherwise.
"""

from __future__ import annotations

import functools
import math
import os

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.fastvideo_vsa import (
    FastVideoVSAImpl,
    _construct_variable_block_sizes,
    _get_gate_compress,
    _get_non_pad_index,
    _get_tile_partition_indices,
)
from vllm_omni.diffusion.attention.ops.block_sparse import (
    build_prefix_dense_block_map,
    build_prefix_dense_indices,
    fastvideo_block_sparse_attn_bhsd,
    fastvideo_block_sparse_attn_bhsd_idx,
    fastvideo_block_sparse_attn_bshd,
    mean_pool_tiles,
    mean_pool_tiles_bhsd,
)

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    _TRITON_OK = True
except Exception:  # pragma: no cover - triton is a hard dep of the VSA kernel
    _TRITON_OK = False


@functools.lru_cache(maxsize=32)
def _get_h3_tile_metadata(
    prefix_segments: tuple[int, ...],
    video_shape: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Official FastVideo H3 geometry: pure prefix chunks + 3-D video tiles."""
    block_size = (4, 4, 4)
    block_elements = 64
    prefix_len = sum(prefix_segments)
    prefix_sizes: list[int] = []
    for segment in prefix_segments:
        full, remainder = divmod(segment, block_elements)
        prefix_sizes.extend([block_elements] * full)
        if remainder:
            prefix_sizes.append(remainder)

    video_indices = _get_tile_partition_indices(video_shape, block_size, device) + prefix_len
    video_sizes = _construct_variable_block_sizes(video_shape, block_size, device)
    partition = torch.cat([torch.arange(prefix_len, device=device, dtype=torch.long), video_indices])
    sizes = torch.cat([torch.tensor(prefix_sizes, device=device, dtype=torch.int32), video_sizes.to(torch.int32)])
    non_pad = _get_non_pad_index(sizes, block_elements)
    untile = non_pad[torch.argsort(partition)]
    total = prefix_len + math.prod(video_shape)
    if int(sizes.sum()) != total or untile.numel() != total:
        raise ValueError(
            f"invalid H3 VSA geometry: prefix={prefix_segments}, video={video_shape}, "
            f"sizes_sum={int(sizes.sum())}, total={total}"
        )
    # Inverse of the gather: arena row -> the model's own sequence row (-1 on a
    # pad row). Loop-invariant per geometry, so the gate epilogue can read the
    # model's gate tensor directly instead of a fourth tiled arena.
    src_row = torch.full((len(sizes) * block_elements,), -1, device=device, dtype=torch.int32)
    src_row[non_pad] = partition.to(torch.int32)
    return partition, sizes, non_pad, untile, src_row, len(prefix_sizes), int(video_sizes.numel())


def _get_h3_layout(
    attn_metadata: AttentionMetadata | None,
) -> tuple[tuple[int, ...], tuple[int, int, int], int] | None:
    if attn_metadata is None or attn_metadata.video_layout is None:
        return None
    prefix = attn_metadata.extra.get("vsa_h3_prefix_segments")
    if not isinstance(prefix, (tuple, list)):
        return None
    target = next(
        (span for span in reversed(attn_metadata.video_layout.video_spans) if span.role == "target"),
        None,
    )
    if target is None:
        return None
    return tuple(int(x) for x in prefix if int(x) > 0), target.latent_grid, target.start


if _TRITON_OK:

    @triton.jit
    def _gather_rows_kernel(
        src_ptr, dst_ptr, part_ptr, nonpad_ptr,
        T, S, sb, ss, sh, sd,
        H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        # dst[b, h, non_pad[i], :] = src[b, partition[i], h, :]  (BSHD -> BHSD)
        # src may be a non-contiguous view (the model's q/k/v are slices of a
        # fused qkv projection), so honour its real strides. dst is contiguous.
        pid = tl.program_id(0)
        b = pid // T
        i = pid % T
        sr = tl.load(part_ptr + i)
        dr = tl.load(nonpad_ptr + i)
        offs_d = tl.arange(0, BLOCK_D)
        md = offs_d < D
        src_base = b * sb + sr * ss
        dst_base = b * H * S * D + dr * D
        for h in range(H):
            val = tl.load(src_ptr + src_base + h * sh + offs_d * sd, mask=md)
            tl.store(dst_ptr + dst_base + h * S * D + offs_d, val, mask=md)

    @triton.jit
    def _rn_bf16(x):
        # torch rounds the gate product to bf16 *before* the add. Triton folds
        # a plain .to(bf16).to(f32) round-trip away in some tile layouts, which
        # silently turns the two-step rounding into one step; pin it.
        return tl.inline_asm_elementwise(
            "cvt.rn.bf16.f32 $0, $1;", "=h,r", [x],
            dtype=tl.bfloat16, is_pure=True, pack=1,
        )

    @triton.jit
    def _chain4(x, D: tl.constexpr):
        # ((x0 + x1) + x2) + x3 -- ATen's sequential accumulator combine.
        # tl.split peels a last dim of size 2, so [d, i] is reshaped to
        # [d, i_hi, i_lo] first: lane i is 2*i_hi + i_lo.
        a, b = tl.split(tl.reshape(x, (D, 2, 2)))
        i0, i2 = tl.split(a)
        i1, i3 = tl.split(b)
        return ((i0 + i1) + i2) + i3

    @triton.jit
    def _gather_pool_kernel(
        src_ptr, dst_ptr, pool_ptr, srcrow_ptr, sizes_ptr,
        S, blocks, sb, ss, sh, sd,
        H: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        # One program per (b, h, tile): gather the tile's rows into the arena
        # AND accumulate its fp32 mean-pool, so the arena is never re-read.
        #
        # The accumulation order is ATen's, not a tree. For a 64-element
        # reduction over a strided dim, setReduceConfig picks block_width=32,
        # block_height=4 and vt0=4: thread y starts at row y with stride 4 and
        # keeps four accumulators, so acc_i(y) = sum_j row[y + 4i + 16j] in j
        # order; the four are combined ((a0+a1)+a2)+a3; block_y_reduce then
        # halves across the four threads, giving (t0+t2)+(t1+t3).
        #
        # Here acc[p] (p = 4i + y) is summed over the four 16-row groups j,
        # which is exactly acc_i(y); the split chain below reassembles the
        # combine and the halving tree. Every add is the same fp32 add on the
        # same operands in the same order, so the pool is bit-identical.
        pid = tl.program_id(0)
        blk = pid % blocks
        h = (pid // blocks) % H
        b = pid // (blocks * H)
        offs_d = tl.arange(0, BLOCK_D)
        md = offs_d < D
        dst_base = b.to(tl.int64) * H * S * D + h * S * D
        src_base = b.to(tl.int64) * sb + h * sh
        acc = tl.zeros([16, BLOCK_D], dtype=tl.float32)
        for j in range(BS // 16):
            rr = blk * BS + j * 16 + tl.arange(0, 16)
            row = tl.load(srcrow_ptr + rr).to(tl.int64)
            m = (row >= 0)[:, None] & md[None, :]
            v = tl.load(src_ptr + src_base + row[:, None] * ss + offs_d[None, :] * sd,
                        mask=m, other=0.0)
            # Pad rows are never written, so the persistent arena keeps the
            # zeros the reference glue put there.
            tl.store(dst_ptr + dst_base + rr[:, None] * D + offs_d[None, :], v, mask=m)
            acc += v.to(tl.float32)
        at = tl.reshape(tl.trans(acc), (BLOCK_D, 4, 2, 2))   # [d, i, y_hi, y_lo]
        e, o = tl.split(at)
        q0, q2 = tl.split(e)                                 # y = 0, 2
        q1, q3 = tl.split(o)                                 # y = 1, 3
        res = (_chain4(q0, BLOCK_D) + _chain4(q2, BLOCK_D)) + \
              (_chain4(q1, BLOCK_D) + _chain4(q3, BLOCK_D))
        sz = tl.maximum(tl.load(sizes_ptr + blk), 1).to(tl.float32)
        po = b.to(tl.int64) * H * blocks * D + h * blocks * D + blk * D + offs_d
        # div_rn, not '/': Triton's fp32 division is not IEEE-rounded.
        tl.store(pool_ptr + po, tl.math.div_rn(res, sz), mask=md)

    @triton.jit
    def _untile_gate_kernel(
        out_ptr, gate_ptr, comp_ptr, dst_ptr, untile_ptr, srcrow_ptr,
        valid, S, blocks, db, dt, dh, dd, gb, gt, gh, gd,
        H: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        # dst[b, t, h, :] = bf16( out[b,h,untile[t],:] + bf16(comp*gate) ).
        # The epilogue and the untile are one pass: the output arena is read
        # once and the result goes straight to its final BSHD row, instead of
        # being rewritten in place and then read a second time.
        #
        # src_row[untile[t]] is the model's own row for output token t, so the
        # gate is read from the model's tensor (no tiled gate arena). A row
        # with no source (a pad) contributes gate 0, which is what the separate
        # epilogue left there; the two-step bf16 rounding is unchanged.
        pid = tl.program_id(0)
        b = pid // valid
        t = pid % valid
        ur = tl.load(untile_ptr + t).to(tl.int64)
        row = tl.load(srcrow_ptr + ur).to(tl.int64)
        blk = ur // BS
        offs_d = tl.arange(0, BLOCK_D)
        md = offs_d < D
        ok = row >= 0
        src_base = b.to(tl.int64) * H * S * D + ur * D
        dst_base = b.to(tl.int64) * db + t.to(tl.int64) * dt
        gate_base = b.to(tl.int64) * gb + row * gt
        comp_base = b.to(tl.int64) * H * blocks * D + blk * D
        for h in range(H):
            o = tl.load(out_ptr + src_base + h * S * D + offs_d, mask=md).to(tl.float32)
            g = tl.load(gate_ptr + gate_base + h * gh + offs_d * gd,
                        mask=md & ok, other=0.0).to(tl.float32)
            c = tl.load(comp_ptr + comp_base + h * blocks * D + offs_d, mask=md).to(tl.float32)
            p = _rn_bf16(c * g).to(tl.float32)
            r = (o + p).to(tl.bfloat16)
            tl.store(dst_ptr + dst_base + h * dh + offs_d * dd, r, mask=md)


def _gather_pool(src: torch.Tensor, dst: torch.Tensor, pool: torch.Tensor,
                 src_row: torch.Tensor, sizes: torch.Tensor, H: int, D: int) -> None:
    B, S = dst.shape[0], dst.shape[2]
    blocks = int(sizes.numel())
    sb, ss, sh, sd = src.stride()
    BLOCK_D = triton.next_power_of_2(D)
    _gather_pool_kernel[(B * H * blocks,)](
        src, dst, pool, src_row, sizes, S, blocks, sb, ss, sh, sd,
        H=H, D=D, BS=64, BLOCK_D=BLOCK_D, num_warps=2,
    )


def _pool_fuse_ok(src: torch.Tensor, H: int, D: int, blocks: int) -> bool:
    """Does the fused pool reproduce ATen's reduce order for these operands?

    The order is fixed by the reduction length (64, the VSA block granularity)
    and by ATen picking block_height=4 / output_vec_size=4, which needs a
    4-element-vectorisable contiguous head dim and enough outputs to fill the
    block. Anything else keeps the gather + ``mean_pool_tiles_bhsd`` pair.
    """
    return (
        src.dtype == torch.bfloat16
        and D % 4 == 0
        and 0 < D <= 256
        and blocks > 0
        and src.shape[0] * H * blocks * D >= 512
    )


def _untile_gate_rows(out: torch.Tensor, gate: torch.Tensor, compressed: torch.Tensor,
                      dst: torch.Tensor, untile: torch.Tensor, src_row: torch.Tensor,
                      valid: int, H: int, D: int) -> None:
    B, S = out.shape[0], out.shape[2]
    blocks = compressed.shape[2]
    db, dt, dh, dd = dst.stride()
    gb, gt, gh, gd = gate.stride()
    BLOCK_D = triton.next_power_of_2(D)
    _untile_gate_kernel[(B * valid,)](
        out, gate, compressed, dst, untile, src_row, valid, S, blocks,
        db, dt, dh, dd, gb, gt, gh, gd,
        H=H, D=D, BS=64, BLOCK_D=BLOCK_D, num_warps=2,
    )


def _gather_rows(src: torch.Tensor, dst: torch.Tensor, partition: torch.Tensor,
                 non_pad: torch.Tensor, H: int, D: int) -> None:
    B = src.shape[0]
    S = dst.shape[2]
    T = partition.numel()
    sb, ss, sh, sd = src.stride()
    BLOCK_D = triton.next_power_of_2(D)
    _gather_rows_kernel[(B * T,)](src, dst, partition, non_pad, T, S, sb, ss, sh, sd,
                                  H=H, D=D, BLOCK_D=BLOCK_D, num_warps=4)


# Persistent tile arenas. The geometry (and therefore every pad-row position)
# is loop-invariant within a request and lru_cached, so an arena zeroed once
# stays correct across all ~200 calls: the gather only ever writes non_pad
# rows. Keyed by the full geometry + tensor shape; capped at one geometry so
# resident memory never grows with the number of distinct shapes served.
_ARENA_CACHE: dict = {}


def _get_arenas(key, shape, device, dtype, pool_shape=None):
    hit = _ARENA_CACHE.get(key)
    if hit is None:
        _ARENA_CACHE.clear()
        q = torch.zeros(shape, device=device, dtype=dtype)
        hit = (q, torch.zeros_like(q), torch.zeros_like(q))
        if pool_shape is not None:
            # The coarse pools are fully rewritten by every gather, so they can
            # live beside the arenas instead of being reallocated 600 times a
            # request.
            p = torch.empty(pool_shape, device=device, dtype=torch.float32)
            hit = hit + (p, torch.empty_like(p), torch.empty_like(p))
        _ARENA_CACHE[key] = hit
    return hit


class MiniMaxH3VSAImpl(FastVideoVSAImpl):
    """Apply H3 tile64 routing after shared parallel attention dispatch."""

    def _forward_h3_fast(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor,
        prefix_segments: tuple[int, ...],
        video_shape: tuple[int, int, int],
        final_out: torch.Tensor | None,
    ) -> torch.Tensor | None:
        B, T, H, D = query.shape
        partition, sizes, non_pad, untile, src_row, prefix_blocks, video_blocks = _get_h3_tile_metadata(
            prefix_segments, video_shape, query.device
        )
        logical_blocks = int(sizes.numel())
        # The even-block contract belongs to the native sm100a CTA-pair kernel
        # alone. On the Triton provider the synthetic partner block is pure
        # transport: it forces three full-size q/k/v copies and an output pad
        # in the wrapper, which slices it straight back off.
        native = os.environ.get("FASTVIDEO_VSA_SM100A", "0") == "1"
        pair_pad = (logical_blocks % 2) if native else 0
        kernel_blocks = logical_blocks + pair_pad
        S = kernel_blocks * 64
        dev, dt = query.device, query.dtype

        akey = (prefix_segments, video_shape, str(dev), B, H, D, dt, kernel_blocks)
        logger.info_once(
            "FASTVIDEO_VSA H3 fast routing: seq_len=%d, prefix_segments=%s, video_shape=%s, "
            "prefix_blocks=%d, video_blocks=%d, topk=%d, kernel_blocks=%d, pair_pad=%d",
            T, prefix_segments, video_shape, prefix_blocks, video_blocks,
            min(self.topk, video_blocks), kernel_blocks, pair_pad,
        )
        pool_shape = (B, H, logical_blocks, D)
        fuse_pool = (
            _pool_fuse_ok(query, H, D, logical_blocks)
            and key.dtype == query.dtype and value.dtype == query.dtype
            and key.shape == query.shape and value.shape == query.shape
        )
        arenas = _get_arenas(akey, (B, H, S, D), dev, dt,
                             pool_shape if fuse_pool else None)
        q_a, k_a, v_a = arenas[:3]
        if fuse_pool:
            # One pass per tensor: the gather writes the arena and forms the
            # coarse pool in registers, so the arena is never re-read.
            q_pool, k_pool, v_pool = arenas[3:]
            _gather_pool(query, q_a, q_pool, src_row, sizes, H, D)
            _gather_pool(key, k_a, k_pool, src_row, sizes, H, D)
            _gather_pool(value, v_a, v_pool, src_row, sizes, H, D)
        else:
            _gather_rows(query, q_a, partition, non_pad, H, D)
            _gather_rows(key, k_a, partition, non_pad, H, D)
            _gather_rows(value, v_a, partition, non_pad, H, D)
            q_pool = mean_pool_tiles_bhsd(q_a, sizes, 64)
            k_pool = mean_pool_tiles_bhsd(k_a, sizes, 64)

        scores = torch.matmul(q_pool, k_pool.transpose(-2, -1)) * self.softmax_scale
        kernel_sizes = sizes
        if native:
            block_map = build_prefix_dense_block_map(scores, prefix_blocks, video_blocks, self.topk)
            if pair_pad:
                block_map = torch.nn.functional.pad(block_map, (0, 1, 0, 1), value=False)
                kernel_sizes = torch.nn.functional.pad(sizes, (0, 1), value=0)
        else:
            # Closed-form ascending KV list: the bool map and the serial scan
            # that compacts it are both transport, and both scale as blocks^2.
            q2k_idx, q2k_num = build_prefix_dense_indices(
                scores, prefix_blocks, video_blocks, self.topk
            )

        # Coarse compression branch first: it is independent of the fine kernel,
        # and finishing it here lets the [B,H,blocks,blocks] fp32 score buffer go
        # before the fine kernel allocates its output and index arenas. The
        # softmax runs in place (same kernel, same values, one buffer not two).
        if not fuse_pool:
            v_pool = mean_pool_tiles_bhsd(v_a, sizes, 64)
        torch.ops.aten._softmax.out(scores, -1, False, out=scores)
        compressed = torch.matmul(scores, v_pool).to(dt)
        del scores, q_pool, k_pool, v_pool

        if native:
            out = fastvideo_block_sparse_attn_bhsd(
                q_a, k_a, v_a, block_map.contiguous(), kernel_sizes.contiguous(), logical_blocks
            )
            del block_map
        else:
            out = fastvideo_block_sparse_attn_bhsd_idx(
                q_a, k_a, v_a, q2k_idx, q2k_num, kernel_sizes, logical_blocks
            )
            del q2k_idx, q2k_num

        provided = final_out is not None
        if not provided:
            final_out = torch.empty((B, T, H, D), device=dev, dtype=dt)
        # Gate epilogue and untile in one pass: the output arena is read once
        # and written straight to its final BSHD row.
        _untile_gate_rows(out, gate, compressed, final_out, untile, src_row, T, H, D)
        return None if provided else final_out

    def _forward_h3(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
        final_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        layout = _get_h3_layout(attn_metadata)
        if layout is None:
            raise ValueError("incomplete VSA-H3 layout metadata")
        prefix_segments, video_shape, target_start = layout
        if sum(prefix_segments) != target_start:
            raise ValueError(f"VSA-H3 prefix segments sum to {sum(prefix_segments)}, target starts at {target_start}")
        expected = target_start + math.prod(video_shape)
        if query.shape[1] != expected:
            raise ValueError(f"VSA-H3 layout has {expected} rows but attention received {query.shape[1]}")
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"VSA-H3 requires fp16/bf16 tensors, got {query.dtype}")
        gate = _get_gate_compress(attn_metadata)
        if gate is not None:
            if gate.shape[0] != query.shape[0] or gate.shape[2:] != query.shape[2:] or gate.shape[1] < query.shape[1]:
                raise ValueError(f"gate_compress shape {gate.shape} cannot cover query shape {query.shape}")
            gate = gate[:, : query.shape[1]]

        # Fast path guards: declared facts only (CUDA, bf16, a VSA gate). The
        # fused epilogue reproduces bf16 rounding; fp16 or a missing gate takes
        # the original glue. Any unexpected fast-path fault falls back too.
        # The persistent arenas and the in-place score softmax are inference
        # only, so a graph-recording input keeps the reference glue.
        if (
            _TRITON_OK
            and query.device.type == "cuda"
            and query.dtype == torch.bfloat16
            and gate is not None
            and not (query.requires_grad or key.requires_grad or value.requires_grad or gate.requires_grad)
        ):
            try:
                return self._forward_h3_fast(
                    query, key, value, gate, prefix_segments, video_shape, final_out
                )
            except torch.AcceleratorError:
                raise
            except Exception as exc:
                logger.warning_once("VSA-H3 fast glue fell back to reference: %s", exc)
                return self._forward_h3_ref(query, key, value, attn_metadata)
        return self._forward_h3_ref(query, key, value, attn_metadata)

    def _forward_h3_ref(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Original BSHD glue, kept verbatim as the guarded fallback."""
        layout = _get_h3_layout(attn_metadata)
        if layout is None:
            raise ValueError("incomplete VSA-H3 layout metadata")
        prefix_segments, video_shape, target_start = layout
        if sum(prefix_segments) != target_start:
            raise ValueError(f"VSA-H3 prefix segments sum to {sum(prefix_segments)}, target starts at {target_start}")
        expected = target_start + math.prod(video_shape)
        if query.shape[1] != expected:
            raise ValueError(f"VSA-H3 layout has {expected} rows but attention received {query.shape[1]}")
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"VSA-H3 requires fp16/bf16 tensors, got {query.dtype}")
        gate = _get_gate_compress(attn_metadata)
        if gate is not None:
            if gate.shape[0] != query.shape[0] or gate.shape[2:] != query.shape[2:] or gate.shape[1] < query.shape[1]:
                raise ValueError(f"gate_compress shape {gate.shape} cannot cover query shape {query.shape}")
            gate = gate[:, : query.shape[1]]

        partition, sizes, non_pad, untile, _src_row, prefix_blocks, video_blocks = _get_h3_tile_metadata(
            prefix_segments, video_shape, query.device
        )
        logical_blocks = int(sizes.numel())
        pair_pad = (logical_blocks % 2) if os.environ.get("FASTVIDEO_VSA_SM100A", "0") == "1" else 0
        kernel_blocks = logical_blocks + pair_pad
        target_shape = (query.shape[0], kernel_blocks * 64, query.shape[2], query.shape[3])
        q_tiled = torch.zeros(target_shape, device=query.device, dtype=query.dtype)
        k_tiled = torch.zeros_like(q_tiled)
        v_tiled = torch.zeros_like(q_tiled)
        q_tiled[:, non_pad] = query[:, partition]
        k_tiled[:, non_pad] = key[:, partition]
        v_tiled[:, non_pad] = value[:, partition]

        q_pool = mean_pool_tiles(q_tiled[:, : logical_blocks * 64], sizes, block_size=64)
        k_pool = mean_pool_tiles(k_tiled[:, : logical_blocks * 64], sizes, block_size=64)
        scores = torch.matmul(q_pool, k_pool.transpose(-2, -1)) * self.softmax_scale
        block_map = build_prefix_dense_block_map(scores, prefix_blocks, video_blocks, self.topk)
        kernel_sizes = sizes
        if pair_pad:
            block_map = torch.nn.functional.pad(block_map, (0, 1, 0, 1), value=False)
            kernel_sizes = torch.nn.functional.pad(sizes, (0, 1), value=0)

        logger.info_once(
            "FASTVIDEO_VSA H3 routing: seq_len=%d, prefix_segments=%s, video_shape=%s, "
            "prefix_blocks=%d, video_blocks=%d, topk=%d, kernel_blocks=%d",
            query.shape[1],
            prefix_segments,
            video_shape,
            prefix_blocks,
            video_blocks,
            min(self.topk, video_blocks),
            kernel_blocks,
        )
        output = fastvideo_block_sparse_attn_bshd(
            q_tiled.contiguous(),
            k_tiled.contiguous(),
            v_tiled.contiguous(),
            block_map.contiguous(),
            kernel_sizes.contiguous(),
            logical_blocks,
        )[:, : logical_blocks * 64]

        if gate is not None:
            gate_tiled = torch.zeros_like(q_tiled[:, : logical_blocks * 64])
            gate_tiled[:, non_pad] = gate[:, partition]
            v_pool = mean_pool_tiles(v_tiled[:, : logical_blocks * 64], sizes, block_size=64)
            compressed = torch.matmul(torch.softmax(scores, dim=-1), v_pool)
            compressed = compressed.permute(0, 2, 1, 3).to(output.dtype)
            output = (
                output.view(output.shape[0], logical_blocks, 64, output.shape[2], output.shape[3])
                + compressed.unsqueeze(2)
                * gate_tiled.view(gate_tiled.shape[0], logical_blocks, 64, gate_tiled.shape[2], gate_tiled.shape[3])
            ).view_as(output)
        return output[:, untile].contiguous()

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if _get_h3_layout(attn_metadata) is None:
            return super().forward_cuda(query, key, value, attn_metadata)

        original_query, original_key, original_value = query, key, value
        original_seq_len = query.shape[1]
        valid_seq_len = original_seq_len
        if attn_metadata is not None and attn_metadata.packed_padding is not None:
            valid_seq_len = attn_metadata.packed_padding.q_length
            if attn_metadata.packed_padding.kv_length != valid_seq_len:
                return self._fallback(
                    original_query, original_key, original_value, attn_metadata, "packed Q/KV lengths must match"
                )
            query = query[:, :valid_seq_len]
            key = key[:, :valid_seq_len]
            value = value[:, :valid_seq_len]

        try:
            if valid_seq_len == original_seq_len:
                out = self._forward_h3(query, key, value, attn_metadata)
                return out if out is not None else self._forward_h3_ref(query, key, value, attn_metadata)
            # Pad restore: the packed doc is aligned to 64 rows, so only the
            # (<64) tail rows need zeroing. Write the untiled rows straight into
            # the restored buffer when the fast path owns it (no extra copy).
            restored = torch.empty_like(original_query)
            out = self._forward_h3(query, key, value, attn_metadata, final_out=restored)
            if out is not None:
                restored[:, :valid_seq_len] = out
            restored[:, valid_seq_len:].zero_()
            return restored
        except Exception as exc:
            if isinstance(exc, torch.AcceleratorError):
                raise
            if not self.fallback_on_error:
                raise
            return self._fallback(
                original_query, original_key, original_value, attn_metadata, f"VSA-H3 kernel failed: {exc}"
            )
