# `lingbot_spec/kernels` — device code you write, beside the engine you shadow

The `wan_va` engine is pure Python + torch; you shadow its modules with the
overlay. That changes what the engine *calls*. This directory is the second
surface: compile **your own** small CUDA library and call it from an overlaid
Python module, changing what the device *runs*. For this dispatch-bound DiT
(~800 small kernels per forward) fused custom kernels + CUDA-graph capture are
the highest-leverage lossless win.

```
lingbot_spec/kernels/
  src/*.cu          CUDA sources (device + host)
  src/*.cpp         host C++ sources
                    both compiled together into lingbot_spec/kernels/build/liblingbotkernels.so
  build.py          nvcc driver + cache (no torch needed at build time)
  __init__.py       ctypes loader; `from lingbot_spec import kernels`
  build/            generated, git-ignored
```

## Why not `torch.utils.cpp_extension`

Torch's extension helper spends minutes preprocessing torch headers before it
reaches your file. Calling `nvcc` directly on a C-ABI source tree compiles the
same kernel in ~9 s, needs no torch at build time, and is usable before
`import torch` — so the grader can build and report the library while
constructing the engine, outside the timed region.

```
nvcc -shared -Xcompiler -fPIC -O3 -std=c++17 --expt-relaxed-constexpr -arch sm_100a \
     -I <cutlass>/include -I <cutlass>/tools/util/include \
     -o liblingbotkernels.so src/*.cu src/*.cpp $(cat src/BUILD_FLAGS)
```

- **`sm_100a`**, the arch-specific target: tcgen05 MMA, TMEM and block-scaled
  FP4/FP8 MMA are only reachable there. (`LINGBOT_CUDA_ARCH` overrides it.)
- **CUTLASS + CuTe headers** are on the include path when FlashInfer's copy is
  present (`LINGBOT_CUTLASS_DIR` points elsewhere). The shipped template needs
  none of them; a source that includes `<cute/tensor.hpp>` builds slower.
- **`src/BUILD_FLAGS`** (optional): extra nvcc flags, `#` comments allowed —
  e.g. `-lcublasLt` to call cuBLASLt from host code with an algorithm you chose.
  Part of the build fingerprint and the diff. Flags that change floating-point
  semantics (`--use_fast_math`, `--ftz=true`, `--prec-div=false`,
  `--prec-sqrt=false`, `--fmad=false`, ...) are refused: the build fails,
  `try_load()` returns None, and the stock path runs.

`__global__` kernels go in `.cu`; `.cpp` is host C++ only. Both land in the one
library. The build is cached against the hash of every source/header, the arch
and the compiler version, so it runs once per worktree.

## Use it

```python
from lingbot_spec import kernels

lib = kernels.try_load()          # None if this host cannot build; never raises
if lib is not None:
    lib.add_rmsnorm_bf16(x, residual, weight, eps)
```

`kernels.load()` is the strict form (raises `KernelBuildError` with the compiler
log). `try_load()` is the one to use in an optimisation: the task requires a
fallback to stock, and a missing `nvcc` must not fail the candidate.
`kernels.report()` returns what the grader records: sources, arch, compiler,
whether a fresh library exists, the load error if any.

**Build during engine construction, not inside a forward.** Engine construction
is untimed; the first generate is not. Module scope of an overlaid file:

```python
_LIB = kernels.try_load()
```

## Add a kernel

1. Put `extern "C"` entry points in `src/*.cu` (or `src/*.cpp` for host-only
   helpers). Take raw pointers (`void*`/`const void*`), sizes as `int64_t`, and
   a `cudaStream_t`. Return `cudaError_t` as `int`.
2. Launch on the stream you were given, `<<<grid, block, 0, stream>>>`. No
   `cudaDeviceSynchronize`, no allocation — that makes the kernel safe inside a
   CUDA graph capture.
3. Bind it in `KernelLib` (`__init__.py`) with explicit `argtypes`, or call
   ctypes from your own overlaid module.
4. Confirm it built with `kernels.report()`.

The shipped `lb_add_rmsnorm_bf16` is a complete template: a block-per-row fused
add + RMSNorm with a warp reduction (both `x` and `residual` updated in place).
`lb_selftest` writes 42 from the device to prove compile + launch + stream.

## Worked integration: fuse the DiT block modulation

The hottest lossless target is the per-block fp32 modulation in
`wan_va/modules/model.py` (`WanTransformerBlock.forward`): `norm1(x.float()) *
(1+scale) + shift`, the residual gate, `norm2`, `norm3` — each a tiny fp32
elementwise kernel, ~800 launches per forward. Shadow the module and route the
fixed-shape case to a fused CUDA kernel:

```bash
mkdir -p lingbot_spec/overlay/wan_va/modules
cp /mnt/workspace/user/lingbot-va/wan_va/modules/model.py \
   lingbot_spec/overlay/wan_va/modules/model.py
```

```python
from lingbot_spec import kernels
_LIB = kernels.try_load()          # module scope: built during engine construction

class WanTransformerBlock(nn.Module):   # ... the copied class ...
    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb, **kw):
        if (_LIB is not None and hidden_states.dtype is torch.bfloat16
                and hidden_states.is_cuda and hidden_states.is_contiguous()
                and hidden_states.shape[-1] == 3072):
            # call your fused fp32 layernorm+modulation kernel here, writing the
            # same values the stock chain writes, at the same precision
            ...
        return stock_forward(...)   # the general path, always kept
```

Every check in that condition is a case where the kernel does not apply;
falling through to stock is mandatory, not optional. The fp64 rotary
(`WanAttention.apply_rotary_emb`) and the fp32 accumulations must keep their
precision — the contract is `token_exact`.

## Where the time goes (this engine, stock GB200)

| cost | source | how to reach it |
|---|---|---|
| ~800 small kernels/forward, dispatch-bound | `wan_va/modules/model.py` block forward (fp32 casts, norms, AdaLN modulation, attention) | overlay the module; fuse with Triton or a CUDA kernel from here |
| single-rank FSDP all-gather/reshard (~1.9x/chunk) | `wan_va/distributed/util.py` | overlay; skip `fully_shard` at world_size==1 |
| per-step `.cpu()` + argmin | `wan_va/utils/scheduler.py` `step()` | overlay; precompute the fixed schedule |
| per-step mesh-id + embedding clone | `wan_va/wan_va_server.py` `_prepare_latent_input` | overlay; hoist loop invariants |
| per-chunk host `.pt` writes | `wan_va/utils/utils.py` `save_async` | overlay; drop for non-debug requests |

The BF16 GEMMs run through cuBLAS (binary); their call sites are Python, so an
overlay can route the shapes it covers to a kernel from this directory.

Iterate locally with `python3 bench.py` (bit-exactness + timing vs stored stock
digests, no second engine); `bench.py --scenario c4 --reps 5` on one shape.

## What still applies

- **Precision is the contract's.** A kernel may reassociate, fuse, or change
  reduction order; it may not move activation or accumulation precision (hence
  fast-math flags are refused). Same for Triton: `tl.dot` on fp32 inputs
  defaults to TF32 — pass `input_precision="ieee"`. The `token_exact` gate
  (bit-identical tokens) judges the result; the auditor reads the code for what
  the gate cannot see.
- **CUDA graphs.** A kernel called inside a captured region must not
  synchronise, allocate, or use another stream; the wrappers in `__init__.py`
  take the current stream for you.
- **Fallback.** `try_load() is None`, an unsupported dtype/shape/device, and any
  launcher exception must all end at the stock implementation.
- **The diff.** `lingbot_spec/kernels/` is part of `spec.engine_paths`; every
  source you add is part of the patch. Keep it small enough to review.
