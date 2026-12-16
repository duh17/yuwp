#!/bin/bash
# Swift Build caches the MetalToolchain cryptex mount path in XCBuildData. After a reboot the
# cryptex mounts at a new path (.../MetalToolchain-v<ver>.<random>), so the cached path no
# longer exists and the build fails to spawn metal. Drop only XCBuildData when it disagrees
# with the currently mounted toolchain.

yuwp_prune_stale_xcbuilddata() {
    local xcbuild_data="$1" current_metal="$2" current_mount recorded
    [ -d "$xcbuild_data" ] || return 0
    current_mount=$(printf '%s\n' "$current_metal" \
        | sed -n 's|.*\(MobileAsset\.MetalToolchain-[^/]*\)/.*|\1|p')
    [ -n "$current_mount" ] || return 0
    while IFS= read -r recorded; do
        [ -n "$recorded" ] || continue
        if [ "$recorded" != "$current_mount" ]; then
            rm -rf "$xcbuild_data"
            echo "[yuwp] Metal toolchain mount changed ($recorded -> $current_mount); cleared stale XCBuildData"
            return 0
        fi
    done < <({ LC_ALL=C grep -rhoaE 'MobileAsset\.MetalToolchain-[A-Za-z0-9._-]+' "$xcbuild_data" 2>/dev/null || true; } | sort -u)
}
