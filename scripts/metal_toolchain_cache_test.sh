#!/bin/bash
# Focused tests for pruning stale Metal toolchain paths from XCBuildData.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=metal_toolchain_cache.sh
source "$ROOT/scripts/metal_toolchain_cache.sh"

fail=0
CURRENT_MOUNT="MobileAsset.MetalToolchain-v27.1.266.1.CURRENT"
CURRENT_METAL="/var/run/com.apple.security.cryptexd/mnt/com.apple.$CURRENT_MOUNT/Metal.xctoolchain/usr/bin/metal"
STALE_METAL="/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.1.266.1.STALE/Metal.xctoolchain/usr/bin/metal"

TMP="$(mktemp -d /tmp/yuwp-metal-cache.XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

# Recorded toolchain matches the mounted one → XCBuildData stays.
CASE="$TMP/current"
mkdir -p "$CASE"
printf 'metal %s\n' "$CURRENT_METAL" > "$CASE/manifest.json"
yuwp_prune_stale_xcbuilddata "$CASE" "$CURRENT_METAL" >/dev/null
if [ -d "$CASE" ]; then
    echo "PASS: matching toolchain keeps XCBuildData"
else
    echo "FAIL: matching toolchain dropped XCBuildData"
    fail=$((fail + 1))
fi

# Recorded toolchain is from an old cryptex mount → only XCBuildData is dropped.
CASE="$TMP/stale"
mkdir -p "$CASE"
printf 'metal %s\n' "$STALE_METAL" > "$CASE/manifest.json"
OUTPUT=$(yuwp_prune_stale_xcbuilddata "$CASE" "$CURRENT_METAL")
if [ ! -d "$CASE" ]; then
    echo "PASS: stale toolchain drops XCBuildData"
else
    echo "FAIL: stale toolchain kept XCBuildData"
    fail=$((fail + 1))
fi
LINES=$(printf '%s\n' "$OUTPUT" | grep -c . || true)
if [ "$LINES" = "1" ] && printf '%s\n' "$OUTPUT" | grep -q "cleared stale XCBuildData"; then
    echo "PASS: stale toolchain prints one-line message"
else
    echo "FAIL: expected one-line message, got: $OUTPUT"
    fail=$((fail + 1))
fi

# No XCBuildData yet or no recorded toolchain → no-op.
yuwp_prune_stale_xcbuilddata "$TMP/missing" "$CURRENT_METAL" >/dev/null
if [ ! -d "$TMP/missing" ]; then
    echo "PASS: missing XCBuildData is a no-op"
else
    echo "FAIL: missing XCBuildData was created"
    fail=$((fail + 1))
fi

CASE="$TMP/no-metal"
mkdir -p "$CASE"
printf 'no toolchain path here\n' > "$CASE/build.db"
yuwp_prune_stale_xcbuilddata "$CASE" "$CURRENT_METAL" >/dev/null
if [ -d "$CASE" ]; then
    echo "PASS: XCBuildData without a MetalToolchain path is kept"
else
    echo "FAIL: XCBuildData without a MetalToolchain path was dropped"
    fail=$((fail + 1))
fi

# Non-cryptex metal resolution (e.g. Xcode toolchain) leaves data alone.
CASE="$TMP/xcode-metal"
mkdir -p "$CASE"
printf 'metal %s\n' "$STALE_METAL" > "$CASE/manifest.json"
yuwp_prune_stale_xcbuilddata "$CASE" "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal" >/dev/null
if [ -d "$CASE" ]; then
    echo "PASS: non-cryptex metal path is a no-op"
else
    echo "FAIL: non-cryptex metal path dropped XCBuildData"
    fail=$((fail + 1))
fi

if [ "$fail" -ne 0 ]; then
    echo "$fail test(s) failed"
    exit 1
fi
echo "All metal toolchain cache tests passed"
