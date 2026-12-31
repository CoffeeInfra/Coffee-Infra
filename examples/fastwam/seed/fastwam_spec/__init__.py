"""The specialisation overlay for FastWAM: patch ``fastwam`` by shadowing.

FastWAM is an autoregressive video-action diffusion world model. The whole
inference engine lives in the pure-Python ``fastwam`` package (the
``WanTransformer3DModel`` DiT, the KV-cache attention, the flow-match scheduler,
the Wan2.2 VAE wrappers and the server-side denoise loop), driven from the
engine venv (torch 2.9.1+cu130, diffusers 0.36, transformers 4.55.2). A
candidate carries only the modules it *changes*, under
``fastwam_spec/overlay/fastwam/...`` mirroring the upstream layout, and
``install()`` makes every matching ``fastwam.*`` import resolve there first.

This is the same meta-path-finder pattern as the qwen_image / h3_video examples
(q.v.), with one target: everything worth changing lives inside ``fastwam``.

Consequences worth knowing:

- ``install()`` must run **before** the first ``import fastwam...`` of a module
  that is overlaid; afterwards the module object already exists in
  ``sys.modules`` and shadowing is too late.
- The diff of ``overlay/`` against upstream is exactly the patch this
  specialisation produces — the artifact the evolution is supposed to emit.
- An overlaid module imports and executes normally, so it may import upstream
  siblings, subclass upstream classes, and call unchanged functions.
- The contract is ``token_exact`` (tier 2): the generated video-latent and
  action tokens must stay bit-identical to stock. Only lossless changes
  (fusion, layout, dispatch, graph capture, hoisting loop invariants, removing
  host synchronisation) are in scope; nothing that changes the arithmetic.
"""

from __future__ import annotations

import importlib.util
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OVERLAY = ROOT / "overlay"
TARGETS = ("fastwam",)

# The second surface: candidate-owned CUDA/C++ kernels (src/*.cu/*.cpp built by
# kernels/build.py into one C-ABI library, loaded via ctypes). Importing this
# does NOT build anything; a candidate calls kernels.load()/try_load() at module
# scope of an overlaid file (engine construction, untimed).
from . import kernels  # noqa: E402,F401


class OverlayFinder(MetaPathFinder):
    """Resolve ``fastwam.*`` against the overlay, else defer."""

    def __init__(self, overlay: Path, targets: tuple[str, ...] = TARGETS):
        self.overlay = Path(overlay)
        self.targets = targets
        self.overridden: list[str] = []

    def _owns(self, fullname: str) -> bool:
        return any(fullname == t or fullname.startswith(t + ".") for t in self.targets)

    def _candidate(self, fullname: str) -> tuple[Path, list[str]] | None:
        rel = fullname.split(".")
        base = self.overlay.joinpath(*rel)
        init = base / "__init__.py"
        if init.is_file():                       # an overlaid package
            return init, [str(base)]
        module = base.with_suffix(".py")
        if module.is_file():                     # an overlaid module
            return module, []
        return None

    def find_spec(self, fullname, path=None, target=None) -> ModuleSpec | None:
        if not self._owns(fullname):
            return None
        found = self._candidate(fullname)
        if found is None:
            return None                          # fall through to the real package
        file, search = found
        self.overridden.append(fullname)
        return importlib.util.spec_from_file_location(
            fullname, file, submodule_search_locations=search or None
        )


_installed: OverlayFinder | None = None


def install() -> OverlayFinder:
    """Put the overlay finder at the front of ``sys.meta_path`` (idempotent)."""
    global _installed
    if _installed is not None:
        return _installed
    _installed = OverlayFinder(OVERLAY)
    sys.meta_path.insert(0, _installed)
    return _installed


def overlay_files() -> list[str]:
    """Relative paths of every file a candidate put in ``overlay/``."""
    if not OVERLAY.is_dir():
        return []
    return sorted(
        str(p.relative_to(OVERLAY))
        for p in OVERLAY.rglob("*.py")
        if p.name != "__init__.py" or p.parent != OVERLAY
    )


def overridden_modules() -> list[str]:
    """The full module names this overlay shadowed since ``install()``."""
    if _installed is None:
        return []
    return list(_installed.overridden)


def kernel_files() -> list[str]:
    """Relative paths of every CUDA/C++ source a candidate put in kernels/src/."""
    src = ROOT / "kernels" / "src"
    if not src.is_dir():
        return []
    return sorted(
        str(p.relative_to(ROOT))
        for p in src.rglob("*")
        if p.is_file() and p.suffix in (".cu", ".cpp", ".cuh", ".h", ".hpp")
    )


def uninstall() -> None:
    global _installed
    if _installed is not None:
        try:
            sys.meta_path.remove(_installed)
        except ValueError:
            pass
        _installed = None
