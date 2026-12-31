# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared pooling, routing and provider calls for explicit block-sparse attention."""

import os

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


if not hasattr(torch.ops.vllm_omni, "fastvideo_block_sparse_attn_bshd"):

    @torch.library.custom_op("vllm_omni::fastvideo_block_sparse_attn_bshd", mutates_args=())
    def fastvideo_block_sparse_attn_bshd(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_map: torch.Tensor,
        variable_block_sizes: torch.Tensor,
        logical_blocks: int,
    ) -> torch.Tensor:
        """Run explicit block-sparse attention on BSHD tensors in 64-row blocks.

        Inputs and the block map may include transport-only blocks after
        ``logical_blocks``. The Triton provider sees only logical blocks and
        the wrapper restores the original row count. Native provider selection
        and its supported-input checks remain owned by FastVideo.
        """
        q = query.transpose(1, 2).contiguous()
        k = key.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).contiguous()

        # Prefer the explicitly selected native provider when it supports
        # these tensors; retain the existing Triton provider otherwise.
        if os.environ.get("FASTVIDEO_VSA_SM100A", "0") == "1":
            try:
                from fastvideo_kernel import block_sparse_attn_sm100a
                from fastvideo_kernel.triton_kernels.index import map_to_index

                if block_sparse_attn_sm100a.is_supported(q, variable_block_sizes):
                    q2k_idx, q2k_num = map_to_index(block_map)
                    out, _ = block_sparse_attn_sm100a.block_sparse_attn_sm100a(
                        q,
                        k,
                        v,
                        q2k_idx.to(torch.int32).contiguous(),
                        q2k_num.to(torch.int32).contiguous(),
                        variable_block_sizes.to(torch.int32).contiguous(),
                        need_lse=False,
                    )
                    return out.transpose(1, 2).contiguous()
            except torch.AcceleratorError:
                # A device fault can poison the context; do not launch another kernel.
                raise
            except (ImportError, RuntimeError) as exc:
                logger.warning_once(
                    "FASTVIDEO_VSA_SM100A=1 requested but the native Blackwell forward is "
                    "unavailable (%s); using the Triton block-sparse route instead.",
                    exc,
                )

        from fastvideo_kernel.block_sparse_attn import block_sparse_attn

        logical_len = logical_blocks * 64
        out, _ = block_sparse_attn(
            q[:, :, :logical_len].contiguous(),
            k[:, :, :logical_len].contiguous(),
            v[:, :, :logical_len].contiguous(),
            block_map[..., :logical_blocks, :logical_blocks].contiguous(),
            variable_block_sizes[:logical_blocks].to(torch.int32).contiguous(),
        )
        out = out.transpose(1, 2).contiguous()
        if out.shape[1] != query.shape[1]:
            out = torch.nn.functional.pad(out, (0, 0, 0, 0, 0, query.shape[1] - out.shape[1]))
        return out

    @fastvideo_block_sparse_attn_bshd.register_fake
    def _(query, key, value, block_map, variable_block_sizes, logical_blocks):
        del key, value, block_map, variable_block_sizes, logical_blocks
        return torch.empty_like(query)


fastvideo_block_sparse_attn_bshd = torch.ops.vllm_omni.fastvideo_block_sparse_attn_bshd


def _fine_route_ok(q, k, v, block_map, sizes) -> bool:
    """Does the vendored inference forward support these operands?

    Declared-fact guards only: CUDA, half precision, no autograd, 64-token
    block granularity and a power-of-two head dim the block pointers can tile.
    Anything else keeps the installed provider (which also owns the backward).
    """
    if not _fine_operands_ok(q, k, v, sizes):
        return False
    if block_map.dtype != torch.bool or block_map.dim() != 4:
        return False
    return block_map.shape[-1] == q.shape[2] // 64


def _fine_operands_ok(q, k, v, sizes) -> bool:
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return False
    if q.dtype not in (torch.bfloat16, torch.float16):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if q.requires_grad or k.requires_grad or v.requires_grad:
        return False
    if q.dim() != 4 or k.shape != q.shape or v.shape != q.shape:
        return False
    if q.shape[2] % 64 or q.shape[3] == 0:
        return False
    d = q.shape[3]
    if d & (d - 1) or d > 256:
        return False
    return int(sizes.numel()) == q.shape[2] // 64


if not hasattr(torch.ops.vllm_omni, "fastvideo_block_sparse_attn_bhsd"):

    @torch.library.custom_op("vllm_omni::fastvideo_block_sparse_attn_bhsd", mutates_args=())
    def fastvideo_block_sparse_attn_bhsd(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_map: torch.Tensor,
        variable_block_sizes: torch.Tensor,
        logical_blocks: int,
    ) -> torch.Tensor:
        """Block-sparse attention on BHSD tensors in 64-row blocks.

        Same provider selection and numerics as the BSHD entry point, but the
        caller already holds ``[B, H, S, D]`` tiles, so the three input
        transposes and the output transpose the BSHD wrapper performs are gone.
        The pooled scores / top-k map are computed by the caller and are
        unaffected; only the layout fed to the kernel changes.
        """
        q, k, v = query, key, value

        if os.environ.get("FASTVIDEO_VSA_SM100A", "0") == "1":
            try:
                from fastvideo_kernel import block_sparse_attn_sm100a
                from fastvideo_kernel.triton_kernels.index import map_to_index

                if block_sparse_attn_sm100a.is_supported(q, variable_block_sizes):
                    q2k_idx, q2k_num = map_to_index(block_map)
                    out, _ = block_sparse_attn_sm100a.block_sparse_attn_sm100a(
                        q,
                        k,
                        v,
                        q2k_idx.to(torch.int32).contiguous(),
                        q2k_num.to(torch.int32).contiguous(),
                        variable_block_sizes.to(torch.int32).contiguous(),
                        need_lse=False,
                    )
                    return out
            except torch.AcceleratorError:
                raise
            except (ImportError, RuntimeError) as exc:
                logger.warning_once(
                    "FASTVIDEO_VSA_SM100A=1 requested but the native Blackwell forward is "
                    "unavailable (%s); using the Triton block-sparse route instead.",
                    exc,
                )

        logical_len = logical_blocks * 64
        qs = q[:, :, :logical_len]
        ks = k[:, :, :logical_len]
        vs = v[:, :, :logical_len]
        bm = block_map[..., :logical_blocks, :logical_blocks]
        bs = variable_block_sizes[:logical_blocks]

        # Inference-only Triton route: call the vendored fine kernel directly.
        # It skips the LSE tensor the installed forward always stores (only its
        # backward reads it) and the identity mask on full key tiles. The index
        # list is built by the same provider helper, so the kept set, its order
        # and every float are the installed route's.
        if _fine_route_ok(qs, ks, vs, bm, bs):
            from fastvideo_kernel.triton_kernels.index import map_to_index

            from vllm_omni.diffusion.attention.ops.vsa_fine import fine_forward

            q2k_idx, q2k_num = map_to_index(bm.contiguous())
            out = fine_forward(
                qs.contiguous(), ks.contiguous(), vs.contiguous(),
                q2k_idx, q2k_num, bs.to(torch.int32).contiguous(),
            )
            if out.shape[2] != query.shape[2]:
                out = torch.nn.functional.pad(
                    out, (0, 0, 0, query.shape[2] - out.shape[2], 0, 0)
                )
            return out

        from fastvideo_kernel.block_sparse_attn import block_sparse_attn

        out, _ = block_sparse_attn(
            qs.contiguous(),
            ks.contiguous(),
            vs.contiguous(),
            bm.contiguous(),
            bs.to(torch.int32).contiguous(),
        )
        if out.shape[2] != query.shape[2]:
            # out is [B, H, S, D]; pad the S axis (dim 2) back to the arena length
            # so it shares the gate arena's stride pattern in the fused epilogue.
            out = torch.nn.functional.pad(out, (0, 0, 0, query.shape[2] - out.shape[2], 0, 0))
        return out

    @fastvideo_block_sparse_attn_bhsd.register_fake
    def _(query, key, value, block_map, variable_block_sizes, logical_blocks):
        del key, value, block_map, variable_block_sizes, logical_blocks
        return torch.empty_like(query)


fastvideo_block_sparse_attn_bhsd = torch.ops.vllm_omni.fastvideo_block_sparse_attn_bhsd


if not hasattr(torch.ops.vllm_omni, "fastvideo_block_sparse_attn_bhsd_idx"):

    @torch.library.custom_op("vllm_omni::fastvideo_block_sparse_attn_bhsd_idx", mutates_args=())
    def fastvideo_block_sparse_attn_bhsd_idx(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q2k_idx: torch.Tensor,
        q2k_num: torch.Tensor,
        variable_block_sizes: torch.Tensor,
        logical_blocks: int,
    ) -> torch.Tensor:
        """BHSD block-sparse attention from an already-compact KV index list.

        Same provider selection and numerics as the bool-map entry point, minus
        the bool map and the serial scan that compacts it: the caller built the
        ascending list in closed form. Only the first ``q2k_num[b,h,q]`` entries
        of a row are dereferenced, exactly as the provider's own kernel does.
        """
        q, k, v = query, key, value
        logical_len = logical_blocks * 64
        qs = q[:, :, :logical_len]
        ks = k[:, :, :logical_len]
        vs = v[:, :, :logical_len]
        bs = variable_block_sizes[:logical_blocks].to(torch.int32).contiguous()

        if os.environ.get("FASTVIDEO_VSA_SM100A", "0") == "1":
            try:
                from fastvideo_kernel import block_sparse_attn_sm100a

                if block_sparse_attn_sm100a.is_supported(q, variable_block_sizes):
                    out, _ = block_sparse_attn_sm100a.block_sparse_attn_sm100a(
                        q, k, v,
                        q2k_idx.to(torch.int32).contiguous(),
                        q2k_num.to(torch.int32).contiguous(),
                        variable_block_sizes.to(torch.int32).contiguous(),
                        need_lse=False,
                    )
                    return out
            except torch.AcceleratorError:
                raise
            except (ImportError, RuntimeError) as exc:
                logger.warning_once(
                    "FASTVIDEO_VSA_SM100A=1 requested but the native Blackwell forward is "
                    "unavailable (%s); using the Triton block-sparse route instead.",
                    exc,
                )

        if (
            _fine_operands_ok(qs, ks, vs, bs)
            and q2k_idx.dtype == torch.int32
            and q2k_num.dtype == torch.int32
            and q2k_idx.dim() == 4
            and q2k_num.shape == q2k_idx.shape[:3]
        ):
            from vllm_omni.diffusion.attention.ops.vsa_fine import fine_forward

            qc, kc, vc = qs.contiguous(), ks.contiguous(), vs.contiguous()
            # The forward writes every row of its output, so the buffer can be
            # resident instead of being allocated and released 200 times a
            # request. Capped at one geometry, like the q/k/v arenas.
            out = fine_forward(
                qc, kc, vc,
                q2k_idx.contiguous(), q2k_num.contiguous(), bs,
                out=_get_out_arena(qc.shape, qc.device, qc.dtype),
            )
        else:
            from fastvideo_kernel.block_sparse_attn import block_sparse_attn_from_indices

            out, _ = block_sparse_attn_from_indices(
                qs.contiguous(), ks.contiguous(), vs.contiguous(),
                q2k_idx, q2k_num, bs,
            )
        if out.shape[2] != query.shape[2]:
            out = torch.nn.functional.pad(out, (0, 0, 0, query.shape[2] - out.shape[2], 0, 0))
        return out

    @fastvideo_block_sparse_attn_bhsd_idx.register_fake
    def _(query, key, value, q2k_idx, q2k_num, variable_block_sizes, logical_blocks):
        del key, value, q2k_idx, q2k_num, variable_block_sizes, logical_blocks
        return torch.empty_like(query)


fastvideo_block_sparse_attn_bhsd_idx = torch.ops.vllm_omni.fastvideo_block_sparse_attn_bhsd_idx


# Resident output arena for the vendored fine forward. The kernel writes every
# row it is given, so a buffer of the right shape can be reused across calls
# instead of being allocated and freed once per attention call. Capped at one
# geometry so residency never grows with the number of shapes served.
_OUT_CACHE: dict = {}


def _get_out_arena(shape, device, dtype):
    key = (tuple(shape), str(device), dtype)
    hit = _OUT_CACHE.get(key)
    if hit is None:
        _OUT_CACHE.clear()
        hit = torch.empty(shape, device=device, dtype=dtype)
        _OUT_CACHE[key] = hit
    return hit


# The index arena's geometry part is loop-invariant: prefix rows dereference
# every logical block, video rows dereference columns [0, P) then their top-k
# tail, and every count is fixed by (P, keep). Only the tail moves per call, so
# the arena is filled once per geometry and the fused select refreshes just
# that tail. Capped at one geometry, like the q/k/v arenas, so residency never
# grows with the number of shapes served.
_IDX_CACHE: dict = {}


def build_prefix_dense_indices(
    scores: torch.Tensor,
    num_prefix_blocks: int,
    num_sparse_blocks: int,
    topk: int,
    width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ascending KV index list + counts for the prefix-dense route, in closed form.

    ``build_prefix_dense_block_map`` keeps every block for a prefix row and
    ``[0, P)`` plus the top-k video blocks for a video row; ``map_to_index``
    then compacts that bool map by scanning every column in ascending order.
    The kept set is known without the map, so the ascending list is written
    directly: no ``[B,H,blocks,blocks]`` bool tensor, no ``-1`` fill of an
    equally large int32 arena, and no serial dependent-load scan.

    The select itself is one fused Triton pass per row (``vsa_select``): the
    row is read once, the k-th largest is found by bisection over the same
    monotone key order ATen's radix select uses, and the survivors are scattered
    at their own ascending rank. That replaces ATen's four full passes over the
    fp32 score matrix plus a separate sort of the indices. The emitted list is
    the same set in the same ascending order, so the fine kernel's KV loop --
    and every softmax rounding -- is unchanged. Slots past ``q2k_num`` are never
    dereferenced by the provider's kernel.
    """
    B, H, Q, _ = scores.shape
    P = num_prefix_blocks
    keep = min(topk, num_sparse_blocks)
    logical = P + num_sparse_blocks
    dev = scores.device
    w = logical if width is None else width

    if keep < num_sparse_blocks and _fused_select_ok(scores, P, num_sparse_blocks, keep, w):
        from vllm_omni.diffusion.attention.ops.vsa_select import fused_topk_ascending

        key = (B, H, Q, logical, w, P, keep, str(dev))
        hit = _IDX_CACHE.get(key)
        if hit is None:
            _IDX_CACHE.clear()
            idx = torch.empty((B, H, Q, w), dtype=torch.int32, device=dev)
            num = torch.empty((B, H, Q), dtype=torch.int32, device=dev)
            # Every row starts as the full ascending list: that is already the
            # answer for a prefix row, and for a video row it supplies the exact
            # prefix columns [0, P). The select overwrites [P, P + keep).
            idx[..., :logical] = torch.arange(logical, dtype=torch.int32, device=dev)
            num.fill_(P + keep)
            num[:, :, :P] = logical
            hit = (idx, num)
            _IDX_CACHE[key] = hit
        idx, num = hit
        fused_topk_ascending(scores, idx, P, num_sparse_blocks, keep)
        return idx, num

    idx = torch.empty((B, H, Q, w), dtype=torch.int32, device=dev)
    num = torch.empty((B, H, Q), dtype=torch.int32, device=dev)
    ar = torch.arange(logical, dtype=torch.int32, device=dev)
    if keep == num_sparse_blocks:
        idx[..., :logical] = ar
        num.fill_(logical)
        return idx, num
    # Prefix rows attend every logical block, ascending.
    idx[:, :, :P, :logical] = ar
    num[:, :, :P] = logical
    # Video rows: the exact prefix columns, then their top-k video blocks in
    # ascending block order (the order the bool-map scan would emit). The top-k
    # call spans the same rows and the same column slice as the map builder's,
    # so tie-breaking cannot move; only the video rows' result is stored.
    sel = scores[..., P:].topk(keep, dim=-1).indices + P
    idx[:, :, P:, :P] = ar[:P]
    idx[:, :, P:, P:P + keep] = sel[:, :, P:].sort(dim=-1).values.to(torch.int32)
    num[:, :, P:] = P + keep
    return idx, num


def _fused_select_ok(scores, P, N, keep, width) -> bool:
    try:
        from vllm_omni.diffusion.attention.ops.vsa_select import fused_select_ok
    except Exception:  # pragma: no cover - triton missing or unsupported device
        return False
    return fused_select_ok(scores, P, N, keep, width)



def mean_pool_tiles(x: torch.Tensor, sizes: torch.Tensor, block_size: int) -> torch.Tensor:
    """Mean-pool zero-padded BSHD tiles with FP32 accumulation.

    ``sizes`` gives the number of valid rows in each tile.
    """
    batch, seq_len, heads, dim = x.shape
    blocks = seq_len // block_size
    pooled = x.view(batch, blocks, block_size, heads, dim).sum(dim=2, dtype=torch.float32)
    pooled = pooled / sizes.view(1, -1, 1, 1).clamp_min(1)
    return pooled.permute(0, 2, 1, 3)


def mean_pool_tiles_bhsd(x: torch.Tensor, sizes: torch.Tensor, block_size: int) -> torch.Tensor:
    """Mean-pool zero-padded BHSD tiles with FP32 accumulation.

    Bit-identical to ``mean_pool_tiles`` on the transposed tensor: the same 64
    values are summed per (block, head, dim) in the same order, and the divide
    is the same elementwise FP32 op. Returns ``[B, H, blocks, D]`` contiguous,
    which is exactly the layout the score matmul consumes (no permute needed).
    """
    batch, heads, seq_len, dim = x.shape
    blocks = sizes.numel()
    tiles = x.view(batch, heads, seq_len // block_size, block_size, dim)[:, :, :blocks]
    pooled = tiles.sum(dim=3, dtype=torch.float32)
    pooled = pooled / sizes.view(1, 1, -1, 1).clamp_min(1)
    return pooled


def build_prefix_dense_block_map(
    scores: torch.Tensor,
    num_prefix_blocks: int,
    num_sparse_blocks: int,
    topk: int,
) -> torch.Tensor:
    """Keep prefix queries/keys dense and select top-k non-prefix keys per row."""
    keep_sparse = min(topk, num_sparse_blocks)
    if keep_sparse == num_sparse_blocks:
        return torch.ones_like(scores, dtype=torch.bool)
    block_map = torch.zeros_like(scores, dtype=torch.bool)
    indices = scores[..., num_prefix_blocks:].topk(keep_sparse, dim=-1).indices + num_prefix_blocks
    block_map.scatter_(-1, indices, True)
    block_map[..., :num_prefix_blocks] = True
    block_map[:, :, :num_prefix_blocks, :] = True
    return block_map
