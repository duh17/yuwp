#!/bin/bash
# Build a self-contained Yuwp.app, sign it, install to /Applications, then launch.
# YUWP_INSTALL_DIR overrides /Applications (the bundle is staged and swapped in there).
# The app bundle embeds:
#   - Yuwp
#   - yuwp-asr
#   - yuwp-tts
#   - mlx.metallib
#   - the SwiftPM resource bundles (scripts/build.sh --copy-resources)
#   - Sparkle.framework
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIGURATION="release"
VERSION="${YUWP_VERSION:-0.4.0}"
: "${YUWP_INTERNAL_DIAGNOSTICS:=0}"
export YUWP_INTERNAL_DIAGNOSTICS
DEFAULT_SPARKLE_FEED_URL="https://github.com/duh17/yuwp/releases/latest/download/appcast.xml"
DEFAULT_SPARKLE_PUBLIC_ED_KEY="wnLCIfY048anOcj7/J/Iv6Lp9Fmba4zQ0EjCL7k/M+E=" # gitleaks:allow public Sparkle key
SPARKLE_FEED_URL="${YUWP_SPARKLE_FEED_URL:-$DEFAULT_SPARKLE_FEED_URL}"
SPARKLE_PUBLIC_ED_KEY="${YUWP_SPARKLE_PUBLIC_ED_KEY:-$DEFAULT_SPARKLE_PUBLIC_ED_KEY}"
INSTALL_DIR="${YUWP_INSTALL_DIR:-/Applications}"
APP="$INSTALL_DIR/Yuwp.app"
VENDORED_LICENSES_DIR="third_party/licenses"
CAPTURE_RUN_LOG="${YUWP_CAPTURE_RUN_LOG:-0}"
LOGFILE="${YUWP_LOG_FILE:-/tmp/yuwp.log}"
SIGN_IDENTITY="${YUWP_SIGN_IDENTITY:-}"
if [ -z "$SIGN_IDENTITY" ]; then
    SIGN_IDENTITY=$(security find-identity -v -p codesigning 2>/dev/null \
        | awk -F '"' '/Developer ID Application:/ { print $2 }' \
        | awk '!seen[$0]++' \
        | head -n 1)
    if [ -n "$SIGN_IDENTITY" ]; then
        echo "[yuwp] Using auto-detected signing identity: $SIGN_IDENTITY"
    else
        SIGN_IDENTITY="-"
        echo "[yuwp] Warning: no Developer ID Application identity found; falling back to ad-hoc signing"
    fi
elif [ "$SIGN_IDENTITY" = "-" ]; then
    echo "[yuwp] Using ad-hoc signing (YUWP_SIGN_IDENTITY=-)"
else
    echo "[yuwp] Using configured signing identity: $SIGN_IDENTITY"
fi

echo "[yuwp] Internal diagnostics env: $YUWP_INTERNAL_DIAGNOSTICS"
bash scripts/build.sh "$CONFIGURATION"
BIN_DIR=$(swift build --show-bin-path -c "$CONFIGURATION")
# shellcheck source=sparkle_paths.sh
source "$(dirname "$0")/sparkle_paths.sh"
yuwp_resolve_sparkle_paths "$BIN_DIR" "$(pwd)"

# Assemble and sign the complete new bundle beside the installed one, then swap it in with a
# rename on the same volume. Nothing touches the installed app until the new one is whole, so a
# refused copy or a failed signature leaves the old app installed and running.
STAGE_ROOT=$(mktemp -d "$INSTALL_DIR/.Yuwp-install.XXXXXX")
KEEP_STAGE_ROOT=0
trap '[ "$KEEP_STAGE_ROOT" = "1" ] || rm -rf "$STAGE_ROOT"' EXIT
STAGED_APP="$STAGE_ROOT/Yuwp.app"
MACOS_DIR="$STAGED_APP/Contents/MacOS"
RES_DIR="$STAGED_APP/Contents/Resources"
FRAMEWORKS_DIR="$STAGED_APP/Contents/Frameworks"
OPEN_SOURCE_DIR="$RES_DIR/OpenSource"

mkdir -p "$MACOS_DIR" "$RES_DIR" "$FRAMEWORKS_DIR"
cp -f "$BIN_DIR/Yuwp" "$MACOS_DIR/Yuwp"
cp -f "$BIN_DIR/yuwp-asr" "$MACOS_DIR/yuwp-asr"
cp -f "$BIN_DIR/yuwp-tts" "$MACOS_DIR/yuwp-tts"
cp -f "$BIN_DIR/mlx.metallib" "$MACOS_DIR/mlx.metallib"
cp -f "Resources/Yuwp.icns" "$RES_DIR/Yuwp.icns"
bash scripts/build.sh --copy-resources "$BIN_DIR" "$RES_DIR"

if [ ! -d "$VENDORED_LICENSES_DIR" ]; then
    echo "Error: missing vendored licenses at $VENDORED_LICENSES_DIR"
    exit 1
fi
mkdir -p "$OPEN_SOURCE_DIR"
cp -f "LICENSE" "$OPEN_SOURCE_DIR/LICENSE.txt"
cp -f "THIRD_PARTY_NOTICES.md" "$OPEN_SOURCE_DIR/THIRD_PARTY_NOTICES.md"
ditto "$VENDORED_LICENSES_DIR" "$OPEN_SOURCE_DIR/licenses"

# SwiftPM doesn't add the app-bundle Frameworks runpath for this executable.
# Add it here so the packaged app can load Sparkle.framework at runtime.
install_name_tool -add_rpath "@executable_path/../Frameworks" "$MACOS_DIR/Yuwp"

# Embed Sparkle.framework from Swift Build Products, falling back to artifacts.
if [ -n "${SPARKLE_FW:-}" ]; then
    echo "[yuwp] Embedding Sparkle.framework from $SPARKLE_FW"
    ditto "$SPARKLE_FW" "$FRAMEWORKS_DIR/Sparkle.framework"
else
    echo "Warning: Sparkle.framework not found next to $BIN_DIR or in .build/artifacts/sparkle — run 'swift build --product Yuwp' first"
fi

cat > "$STAGED_APP/Contents/Info.plist" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>com.yuwp.app</string>
    <key>CFBundleName</key>
    <string>Yuwp</string>
    <key>CFBundleDisplayName</key>
    <string>Yuwp</string>
    <key>CFBundleExecutable</key>
    <string>Yuwp</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleIconFile</key>
    <string>Yuwp</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Yuwp needs microphone access to transcribe your speech into text.</string>
    <key>SUFeedURL</key>
    <string>$SPARKLE_FEED_URL</string>
    <key>SUPublicEDKey</key>
    <string>$SPARKLE_PUBLIC_ED_KEY</string>
    <key>SUEnableAutomaticChecks</key>
    <true/>
    <key>SUAutomaticallyUpdate</key>
    <true/>
</dict>
</plist>
EOF

# Code sign (inside-out: frameworks → helpers → main → bundle)
# Use hardened runtime when signing with a real identity
RUNTIME_FLAG=""
ENTITLEMENTS_APP=""
ENTITLEMENTS_SERVER=""
if [ "$SIGN_IDENTITY" != "-" ]; then
    RUNTIME_FLAG="--options runtime"
    ENTITLEMENTS_APP="--entitlements Yuwp.entitlements"
    ENTITLEMENTS_SERVER="--entitlements YuwpMLXHelper.entitlements"
fi

# Sparkle framework (XPC services, helpers, then the framework itself)
if [ -d "$FRAMEWORKS_DIR/Sparkle.framework" ]; then
    SPARKLE_VERSION_DIR="$FRAMEWORKS_DIR/Sparkle.framework/Versions/B"
    for xpc in "$SPARKLE_VERSION_DIR"/XPCServices/*.xpc; do
        [ -e "$xpc" ] && codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG "$xpc"
    done
    if [ -d "$SPARKLE_VERSION_DIR/Updater.app" ]; then
        codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG "$SPARKLE_VERSION_DIR/Updater.app"
    fi
    if [ -f "$SPARKLE_VERSION_DIR/Autoupdate" ]; then
        codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG "$SPARKLE_VERSION_DIR/Autoupdate"
    fi
    codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG "$FRAMEWORKS_DIR/Sparkle.framework"
fi

codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG \
    --identifier com.yuwp.app.metallib "$MACOS_DIR/mlx.metallib"

codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG \
    --identifier com.yuwp.app.cohere-kit "$RES_DIR/YuwpKit_CohereKit.bundle"

codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG $ENTITLEMENTS_SERVER \
    --identifier com.yuwp.app.asr "$MACOS_DIR/yuwp-asr"

codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG $ENTITLEMENTS_SERVER \
    --identifier com.yuwp.app.tts "$MACOS_DIR/yuwp-tts"

codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG $ENTITLEMENTS_APP \
    --identifier com.yuwp.app "$MACOS_DIR/Yuwp"

codesign --force --sign "$SIGN_IDENTITY" $RUNTIME_FLAG $ENTITLEMENTS_APP \
    --identifier com.yuwp.app "$STAGED_APP"

codesign --verify --deep --strict "$STAGED_APP"

# :7937 belongs to launchd (com.yuwp.tts) when that agent is loaded. Then leave the port
# alone during the install and hand the freshly installed binary over with kickstart at the end:
# killing a supervised listener here only races the agent into respawning the old binary.
TTS_AGENT="gui/$(id -u)/com.yuwp.tts"
TTS_SUPERVISED=0
if launchctl print "$TTS_AGENT" >/dev/null 2>&1; then
    TTS_SUPERVISED=1
fi
KILL_PORTS="7936"
if [ "$TTS_SUPERVISED" = "0" ]; then
    KILL_PORTS="7936 7937"
fi

# Remember a live TTS sidecar so we can replace it after the new binary is installed.
TTS_RESTART_CMD=""
if [ "$TTS_SUPERVISED" = "0" ]; then
    TTS_PIDS=$(lsof -tiTCP:7937 -sTCP:LISTEN || true)
    if [ -n "$TTS_PIDS" ]; then
        TTS_PID=$(echo "$TTS_PIDS" | awk 'NR==1 { print; exit }')
        TTS_CMD=$(ps -o command= -p "$TTS_PID" 2>/dev/null || true)
        case "$TTS_CMD" in
            *yuwp-tts*) TTS_RESTART_CMD=$TTS_CMD ;;
        esac
    fi
fi

# Stop the previous app and helpers so a restart cannot leave stale HTTP servers.
pkill -f "$APP/Contents/MacOS/Yuwp" >/dev/null 2>&1 || true
pkill -f "$APP/Contents/MacOS/yuwp-asr" >/dev/null 2>&1 || true
if [ "$TTS_SUPERVISED" = "0" ]; then
    pkill -f "$APP/Contents/MacOS/yuwp-tts" >/dev/null 2>&1 || true
fi
for port in $KILL_PORTS; do
    OLD_SERVER_PIDS=$(lsof -tiTCP:$port -sTCP:LISTEN || true)
    if [ -n "$OLD_SERVER_PIDS" ]; then
        kill $OLD_SERVER_PIDS >/dev/null 2>&1 || true
    fi
done
sleep 1

# Swap: the old bundle moves aside, the new one takes its name, and the old one comes back if
# that rename fails. Both are renames inside $INSTALL_DIR, so neither copies anything. A restored
# old app goes through the relaunch steps below like a new one, and the script then exits 1.
PREVIOUS_APP="$STAGE_ROOT/previous.app"
INSTALL_FAILED=0
if [ -e "$APP" ]; then
    mv "$APP" "$PREVIOUS_APP"
fi
if mv "$STAGED_APP" "$APP"; then
    echo "[yuwp] Installed $APP"
else
    echo "[yuwp] Error: could not move the new Yuwp.app into $INSTALL_DIR" >&2
    [ -e "$PREVIOUS_APP" ] || exit 1
    if ! mv "$PREVIOUS_APP" "$APP"; then
        KEEP_STAGE_ROOT=1
        echo "[yuwp] Error: could not restore the previous app; it is at $PREVIOUS_APP" >&2
        exit 1
    fi
    INSTALL_FAILED=1
    echo "[yuwp] Restored the previous $APP; relaunching it" >&2
fi

if [ "$CAPTURE_RUN_LOG" = "1" ]; then
    > "$LOGFILE"
    echo "Launching Yuwp.app (log: $LOGFILE)..."
    open --stdout "$LOGFILE" --stderr "$LOGFILE" "$APP"
    sleep 4
    cat "$LOGFILE"
else
    echo "Launching Yuwp.app..."
    open "$APP"
fi

# A LaunchAgent execs $APP/Contents/MacOS/yuwp-tts, which was just replaced above. kickstart -k
# moves it onto the new inode, but it never re-reads the plist: if the repo copy drifted from the
# installed one, or the job is not loaded, only bootout + bootstrap applies it.
restart_agent() {
    # restart_agent <label>
    local label=$1
    if launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1 \
       && sed "s|__HOME__|$HOME|g" "$(pwd)/scripts/launch-agents/$label.plist" \
            | cmp -s - "$HOME/Library/LaunchAgents/$label.plist"; then
        echo "[yuwp] Restarting LaunchAgent $label onto the installed binary"
        launchctl kickstart -k "gui/$(id -u)/$label" >/dev/null 2>&1 || true
    else
        echo "[yuwp] LaunchAgent $label differs from the repo copy or is not loaded; installing it"
        bash "$(pwd)/scripts/install_launch_agent.sh" --force "$label"
    fi
}

# :7939 belongs to launchd (com.yuwp.realtime) once the Fish Live Voice models are here: the
# 8-bit Thinker and the ATD snapshot its defaults load. Without them the server cannot start, so
# the agent is left out rather than crash-looping. Idle it holds no models.
REALTIME_AGENT="gui/$(id -u)/com.yuwp.realtime"
REALTIME_WANTED=0
if launchctl print "$REALTIME_AGENT" >/dev/null 2>&1 \
   || { [ -d "$HOME/Library/Application Support/Yuwp/models/realtime1-thinker-mlx-8bit" ] \
        && [ -d "$HOME/.cache/huggingface/hub/models--fishaudio--realtime1-mini-atd/snapshots" ]; }; then
    REALTIME_WANTED=1
fi

if [ "$TTS_SUPERVISED" = "1" ]; then
    restart_agent com.yuwp.tts
elif [ -n "$TTS_RESTART_CMD" ]; then
    echo "[yuwp] Relaunching yuwp-tts sidecar on :7937"
    # Command was captured from ps of the previous listener.
    nohup $TTS_RESTART_CMD >>/tmp/yuwp-tts.log 2>&1 &
    disown || true
fi

if [ "$REALTIME_WANTED" = "1" ]; then
    restart_agent com.yuwp.realtime
fi

# A supervised server that cannot spawn is otherwise silent: launchd only logs
# "Unable to get updated LWCR" to the unified log, and nothing fails the install.
wait_for_agent() {
    # wait_for_agent <label> <port> <log name> <variable that skips this check>
    local label=$1 port=$2 log_name=$3 skip_var=$4
    local agent="gui/$(id -u)/$label" ready=0 listen_pid="" job_pid runs_start runs_now
    # Count restart attempts from here: the kickstart above is one run, any further increase
    # before the port answers means the server is crash-looping and waiting cannot help.
    runs_start=$(launchctl print "$agent" 2>/dev/null | awk '/runs = /{print $3; exit}' || true)
    for _ in $(seq 1 "${YUWP_TTS_READY_TIMEOUT:-90}"); do
        # lsof exits 1 when nothing is listening yet, and `set -o pipefail` would turn that into
        # an assignment failure that aborts the whole install, so it must not be fatal here.
        listen_pid=$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null | head -1 || true)
        job_pid=$(launchctl print "$agent" 2>/dev/null | awk '/pid = /{print $3; exit}' || true)
        # Identity matters: any other process on the port would answer /v1/info while the agent is dead.
        if [ -n "$listen_pid" ] && [ "$listen_pid" = "$job_pid" ] \
           && curl -fsS --max-time 1 "http://127.0.0.1:$port/v1/info" >/dev/null 2>&1; then
            ready=1
            break
        fi
        runs_now=$(launchctl print "$agent" 2>/dev/null | awk '/runs = /{print $3; exit}' || true)
        if [ -n "$runs_start" ] && [ -n "$runs_now" ] && [ "$runs_now" -gt "$runs_start" ]; then
            echo "[yuwp] $label restarted while starting (runs $runs_start -> $runs_now); not waiting further." >&2
            break
        fi
        sleep 1
    done
    if [ "$ready" = "1" ]; then
        echo "[yuwp] $label serving on :$port (pid $listen_pid)"
        return
    fi
    echo "[yuwp] WARNING: $label is loaded but :$port is not answering as its own process." >&2
    launchctl print "$agent" 2>&1 | grep -E 'state =|runs|last exit' >&2 || true
    echo "[yuwp]   bash scripts/install_launch_agent.sh --force $label" >&2
    echo "[yuwp]   tail -30 $HOME/Library/Logs/$log_name" >&2
    echo "[yuwp] Set $skip_var=1 to install without waiting for $label." >&2
    exit 3
}

if [ "$TTS_SUPERVISED" = "1" ] && [ "${YUWP_SKIP_TTS_CHECK:-0}" != "1" ]; then
    wait_for_agent com.yuwp.tts 7937 yuwp-tts.log YUWP_SKIP_TTS_CHECK
fi
if [ "$REALTIME_WANTED" = "1" ] && [ "${YUWP_SKIP_REALTIME_CHECK:-0}" != "1" ]; then
    wait_for_agent com.yuwp.realtime 7939 yuwp-realtime.log YUWP_SKIP_REALTIME_CHECK
fi

# `open` returns before the app has spawned its ASR server or loaded the model, so wait for the
# app-owned lane before judging it. A lane that never comes up is a real failure, not a warning.
if [ "${YUWP_SKIP_ASR_CHECK:-0}" != "1" ]; then
    ASR_READY=0
    ASR_TIMEOUT="${YUWP_ASR_READY_TIMEOUT:-60}"
    for _ in $(seq 1 "$ASR_TIMEOUT"); do
        if curl -fsS --max-time 1 http://127.0.0.1:7936/v1/info >/dev/null 2>&1; then
            ASR_READY=1
            break
        fi
        sleep 1
    done
    if [ "$ASR_READY" = "1" ]; then
        echo "[yuwp] yuwp-asr serving on :7936"
    else
        echo "[yuwp] WARNING: the Yuwp app did not bring up yuwp-asr on :7936." >&2
        echo "[yuwp]   open $APP   # then check ~/Library/Logs/yuwp-asr.log and scripts/yuwp_servers.sh" >&2
        echo "[yuwp] Set YUWP_SKIP_ASR_CHECK=1 to install without waiting for ASR." >&2
        exit 4
    fi
fi

if [ "$INSTALL_FAILED" = "1" ]; then
    echo "[yuwp] Install failed: the previous Yuwp.app was restored and relaunched." >&2
    exit 1
fi

# Surface topology drift (a stray Yuwp server off-lane, a foreign process on a Yuwp port) on
# every install. Warn rather than fail: unrelated leftovers should not block an install.
if [ -x "$(pwd)/scripts/yuwp_servers.sh" ]; then
    if ! bash "$(pwd)/scripts/yuwp_servers.sh" >/tmp/yuwp-servers.txt 2>&1; then
        echo "[yuwp] WARNING: local server topology is not one-server-per-lane:" >&2
        tail -n 6 /tmp/yuwp-servers.txt >&2
    fi
fi
