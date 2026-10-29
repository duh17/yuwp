#!/bin/bash
# Fail if a release binary carries MLX debug-only code, i.e. it was built without NDEBUG.
#
# SwiftPM release builds do not define NDEBUG for C/C++ targets, so mlx's `#ifndef NDEBUG`
# blocks ship unless scripts/build.sh passes -Xcc/-Xcxx -DNDEBUG. Since mlx#4711 those blocks
# track every allocation and verify the graph on every op (Drama 3 decode ran ~3x slower).
#
# Usage: check_ndebug.sh <binary>...
set -euo pipefail

# verify_graph / track_allocation: mlx#4711 debug graph verification.
# ___assert_rtn: any C assert() left live in the linked C++ (mlx, mlx-c, fmt).
DEBUG_SYMBOLS='verify_graph|track_allocation|___assert_rtn'
# fmt's FMT_ASSERT message, also compiled out by NDEBUG.
DEBUG_STRING='assertion failed: %s'

status=0
for binary in "$@"; do
    if [ ! -f "$binary" ]; then
        echo "[yuwp] NDEBUG check: missing $binary" >&2
        status=1
        continue
    fi
    symbols=$(nm "$binary" 2>/dev/null | grep -E "$DEBUG_SYMBOLS" || true)
    if [ -n "$symbols" ] || grep -aqF "$DEBUG_STRING" "$binary"; then
        echo "[yuwp] NDEBUG check FAILED: $binary contains debug-only MLX code" >&2
        [ -n "$symbols" ] && echo "$symbols" | head -n 5 >&2
        echo "[yuwp] Build release with: swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG" >&2
        status=1
    else
        echo "[yuwp] NDEBUG check passed: $(basename "$binary")"
    fi
done
exit $status
