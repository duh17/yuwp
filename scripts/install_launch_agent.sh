#!/bin/bash
# Install (or reinstall) a Yuwp LaunchAgent from the copy checked into this repo.
#
#   com.yuwp.tts       (default) Qwen3-TTS VoiceDesign on 127.0.0.1:7937 for Oppi read-aloud
#                      and Live Voice.
#   com.yuwp.realtime  Fish Live Voice (`serve --realtime`) on 127.0.0.1:7939; idle it holds
#                      no models.
#
# Both jobs are supervised. Two things made them rot silently in the past, and both are handled here:
#
#   1. A plist kept only in ~/Library/LaunchAgents drifts from what the repo expects. The
#      installed plist is now rendered from scripts/launch-agents/, so a fresh machine or a
#      review sees the same file.
#   2. A cached launchd code requirement (LWCR/BTM) that no longer matches the program makes
#      every spawn fail with "Unable to get updated LWCR ... error 0x3" while
#      `launchctl kickstart` keeps the stale requirement. Only bootout + bootstrap re-registers
#      it, so this script always does that and never kickstarts.
#
# Usage: scripts/install_launch_agent.sh [--force] [--dry-run] [com.yuwp.tts|com.yuwp.realtime]
set -euo pipefail

cd "$(dirname "$0")/.."

REPO_ROOT=$(pwd)
LABEL="com.yuwp.tts"
DRY_RUN=0
FORCE=0

for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --force) FORCE=1 ;;
        com.yuwp.tts|com.yuwp.realtime) LABEL="$arg" ;;
        -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

case "$LABEL" in
    com.yuwp.tts) PORT=7937; LOG_NAME=yuwp-tts.log ;;
    com.yuwp.realtime) PORT=7939; LOG_NAME=yuwp-realtime.log ;;
esac
SOURCE_PLIST="$REPO_ROOT/scripts/launch-agents/$LABEL.plist"
INSTALLED_PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"
HEALTH_URL="http://127.0.0.1:$PORT/v1/info"

if [ ! -f "$SOURCE_PLIST" ]; then
    echo "missing $SOURCE_PLIST" >&2
    exit 1
fi
plutil -lint "$SOURCE_PLIST" >/dev/null

# launchd does not expand $HOME in StandardOutPath, so the repo copy says __HOME__ and the
# installed plist is rendered from it.
render_plist() { sed "s|__HOME__|$HOME|g" "$SOURCE_PLIST"; }

if [ ! -x "/Applications/Yuwp.app/Contents/MacOS/yuwp-tts" ]; then
    echo "missing /Applications/Yuwp.app/Contents/MacOS/yuwp-tts — run scripts/run.sh first" >&2
    exit 1
fi

if [ "$DRY_RUN" = "1" ]; then
    echo "[yuwp] would install $SOURCE_PLIST -> $INSTALLED_PLIST and bootstrap $DOMAIN/$LABEL"
    render_plist | diff -u "$INSTALLED_PLIST" - 2>/dev/null || true
    exit 0
fi

mkdir -p "$HOME/Library/LaunchAgents"

plist_changed=0
if ! render_plist | cmp -s - "$INSTALLED_PLIST"; then
    plist_changed=1
fi

listen_pid() {
    # lsof exits 1 when nothing is listening; never let that trip `set -e` / pipefail.
    lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | head -1 || true
}

job_pid() {
    launchctl print "$DOMAIN/$LABEL" 2>/dev/null | awk '/pid = /{print $3; exit}' || true
}

# Healthy means the agent's own process is the one holding its port and it answers. Anything else
# on that port (a stray server, a previous nohup copy) would otherwise look fine.
agent_healthy() {
    local listen
    listen=$(listen_pid)
    [ -n "$listen" ] && [ "$listen" = "$(job_pid)" ] \
        && curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1
}

# Re-bootstrapping costs an outage (and for TTS a model load), so only do it when the plist
# changed, the job is not loaded, or the caller asked for it. Otherwise this script is a no-op.
if [ "$plist_changed" = "0" ] && [ "$FORCE" = "0" ] \
   && launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 \
   && agent_healthy; then
    echo "[yuwp] $LABEL already installed and serving on :$PORT (pid $(listen_pid))"
    exit 0
fi

if [ "$plist_changed" = "1" ]; then
    render_plist > "$INSTALLED_PLIST"
    echo "[yuwp] installed $INSTALLED_PLIST"
fi

# bootout is expected to fail when the job is not loaded; that is fine.
launchctl bootout "$DOMAIN/$LABEL" >/dev/null 2>&1 || true

# bootstrap can fail with "Input/output error" (5) right after bootout while BTM tears the old
# item down; it clears within a few seconds, so wait for the old job to disappear and retry.
bootstrapped=0
for attempt in 1 2 3 4 5; do
    if launchctl bootstrap "$DOMAIN" "$INSTALLED_PLIST" 2>/dev/null; then
        bootstrapped=1
        break
    fi
    echo "[yuwp] bootstrap attempt $attempt failed; retrying" >&2
    sleep 2
done

if [ "$bootstrapped" != "1" ] || ! launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
    echo "[yuwp] could not bootstrap $DOMAIN/$LABEL" >&2
    launchctl print-disabled "$DOMAIN" 2>/dev/null | grep -E "$LABEL|bash" >&2 || true
    echo "[yuwp]   launchctl bootout $DOMAIN/$LABEL; launchctl bootstrap $DOMAIN $INSTALLED_PLIST" >&2
    exit 1
fi

ready=0
ready_timeout="${YUWP_TTS_READY_TIMEOUT:-90}"
runs_start=$(launchctl print "$DOMAIN/$LABEL" 2>/dev/null | awk '/runs = /{print $3; exit}' || true)
for _ in $(seq 1 "$ready_timeout"); do
    if agent_healthy; then
        ready=1
        break
    fi
    runs_now=$(launchctl print "$DOMAIN/$LABEL" 2>/dev/null | awk '/runs = /{print $3; exit}' || true)
    if [ -n "$runs_start" ] && [ -n "$runs_now" ] && [ "$runs_now" -gt "$runs_start" ]; then
        echo "[yuwp] $LABEL restarted while starting (runs $runs_start -> $runs_now); not waiting further." >&2
        break
    fi
    sleep 1
done

if [ "$ready" = "1" ]; then
    echo "[yuwp] $LABEL serving on :$PORT (pid $(listen_pid))"
    exit 0
fi

echo "[yuwp] $LABEL is loaded but :$PORT is not answering as its own process." >&2
launchctl print "$DOMAIN/$LABEL" 2>&1 | grep -E 'state =|runs|last exit' >&2 || true
echo "[yuwp]   :$PORT listener pid $(listen_pid)" >&2
echo "[yuwp]   log show --last 10m --predicate 'process == \"launchd\" AND eventMessage CONTAINS \"$LABEL\"'" >&2
echo "[yuwp]   tail -20 $HOME/Library/Logs/$LOG_NAME" >&2
exit 1
