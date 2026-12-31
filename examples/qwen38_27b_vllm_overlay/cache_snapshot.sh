#!/bin/bash
# Save / restore the engine's instance-local JIT caches to the workspace volume.
#
# WHY THIS EXISTS
#   /root/.cache and /tmp are wiped on a container restart on this box; only
#   /mnt/workspace survives. Two caches decide whether an engine load is
#   ~15 minutes or a failure:
#
#     /root/.cache/flashinfer/cubins   TRTLLM/flashinfer cubins, fetched at
#                                      runtime from edge.urm.nvidia.com
#     /root/.cache/vllm                torch AOT compile cache + flashinfer
#                                      autotune configs
#
#   Measured 2026-12-09: with a cold cubin cache the 27B engine died during
#   CUDA-graph capture -- `AssertionError: Failed to get checksums.txt` -- after
#   edge.urm.nvidia.com returned 502 then three read timeouts. The endpoint was
#   fine an hour later. A run that spans 8-10 days will meet that window again,
#   and a restart will wipe the cache that made the load cheap.
#
#   The frozen reference data does NOT depend on these caches (predictions are
#   frozen, timings are re-measured per evaluation), so restoring a snapshot
#   changes load time, never a score.
#
# USAGE
#   ./cache_snapshot.sh save              # after a successful --check
#   ./cache_snapshot.sh restore           # after a container restart, before launching
#   ./cache_snapshot.sh status
set -euo pipefail

DEST=${DEST:-/mnt/workspace/user/engine_cache_snapshots/qwen38_27b_overlay}
SRC_FLASHINFER=/root/.cache/flashinfer
SRC_VLLM=/root/.cache/vllm

case "${1:-status}" in
  save)
    mkdir -p "$DEST"
    for s in "$SRC_FLASHINFER" "$SRC_VLLM"; do
      [ -d "$s" ] || { echo "skip $s (absent)"; continue; }
      n=$(basename "$s")
      # Copy to a temp name then move, so an interrupted save cannot leave a
      # half-written snapshot that a later restore would trust.
      rm -rf "$DEST/.$n.tmp"
      cp -a "$s" "$DEST/.$n.tmp"
      rm -rf "$DEST/$n"
      mv "$DEST/.$n.tmp" "$DEST/$n"
      echo "saved $s -> $DEST/$n ($(du -sh "$DEST/$n" | cut -f1), $(find "$DEST/$n" -type f | wc -l) files)"
    done
    date -Is > "$DEST/SAVED_AT"
    ;;
  restore)
    [ -d "$DEST" ] || { echo "no snapshot at $DEST" >&2; exit 1; }
    for n in flashinfer vllm; do
      [ -d "$DEST/$n" ] || { echo "skip $n (not in snapshot)"; continue; }
      mkdir -p "/root/.cache/$n"
      # Merge, do not replace: a live cache may hold kernels newer than the
      # snapshot, and cp -a without -n would overwrite them with older ones.
      cp -an "$DEST/$n/." "/root/.cache/$n/"
      echo "restored $n ($(find "/root/.cache/$n" -type f | wc -l) files now present)"
    done
    echo "snapshot taken: $(cat "$DEST/SAVED_AT" 2>/dev/null || echo unknown)"
    ;;
  status)
    echo "live flashinfer: $(find $SRC_FLASHINFER -type f 2>/dev/null | wc -l) files, $(du -sh $SRC_FLASHINFER 2>/dev/null | cut -f1)"
    echo "  cubins:        $(find $SRC_FLASHINFER/cubins -type f ! -name '*.lock' 2>/dev/null | wc -l) (0 = cold, a load will download)"
    echo "live vllm:       $(find $SRC_VLLM -type f 2>/dev/null | wc -l) files, $(du -sh $SRC_VLLM 2>/dev/null | cut -f1)"
    if [ -d "$DEST" ]; then
      echo "snapshot:        $DEST  (saved $(cat "$DEST/SAVED_AT" 2>/dev/null || echo unknown))"
      echo "  cubins:        $(find "$DEST/flashinfer/cubins" -type f ! -name '*.lock' 2>/dev/null | wc -l)"
    else
      echo "snapshot:        none at $DEST"
    fi
    ;;
  *)
    echo "usage: $0 {save|restore|status}" >&2; exit 2 ;;
esac
