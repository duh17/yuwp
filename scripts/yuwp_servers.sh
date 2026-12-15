#!/bin/bash
# Report who owns each Yuwp local server lane and flag anything that breaks the
# one-server-per-lane contract.
#
#   :7936  ASR (live + batch)  owned by the Yuwp app, which spawns `yuwp-asr serve`
#                              as its child (--parent-pid). Oppi's asr.sttEndpoint
#                              and the app's own dictation share it.
#   :7937  TTS Qwen3-TTS       owned by launchd `com.yuwp.tts`, installed from
#                              scripts/launch-agents/. Oppi's tts.endpoint and the
#                              Pi voice extension's qwen-design create share it.
#   :7938  TTS Fish Drama 3    on demand, spawned by the Pi voice extension
#                              (voice.ts). Everything reuses the running server;
#                              a second spawn loses the port and exits.
#   :7939  Fish Live Voice     owned by launchd `com.yuwp.realtime` (`yuwp-tts serve
#                              --realtime`), installed from scripts/launch-agents/:
#                              the Thinker and ATD load on the first call and
#                              unload when idle; speech comes from :7937.
#
# Anything else that listens on a Yuwp port, or any yuwp-asr/yuwp-tts process
# listening off-lane, is a violation and makes this script exit 1.
#
# Usage: scripts/yuwp_servers.sh [--json]
set -uo pipefail

JSON=0
case "${1:-}" in
    --json) JSON=1 ;;
    "" ) ;;
    -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

APP_TTS="/Applications/Yuwp.app/Contents/MacOS/yuwp-tts"
APP_ASR="/Applications/Yuwp.app/Contents/MacOS/yuwp-asr"
TTS_AGENT="gui/$(id -u)/com.yuwp.tts"
REALTIME_AGENT="gui/$(id -u)/com.yuwp.realtime"
CANON_PORTS="7936 7937 7938 7939"

problems=0

listener_pid() {
    lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null | head -1 || true
}

proc_path() {
    lsof -p "$1" 2>/dev/null | awk '$4 == "txt" { print $9; exit }' || true
}

info_field() {
    # info_field <port> <json key>
    curl -fsS --max-time 2 "http://127.0.0.1:$1/v1/info" 2>/dev/null \
        | python3 -c 'import json,sys;print(json.load(sys.stdin).get(sys.argv[1],""))' "$2" 2>/dev/null || true
}

job_pid() {
    # job_pid <launchd service target>
    launchctl print "$1" 2>/dev/null | awk '/pid = /{ print $3; exit }' || true
}

job_state() {
    launchctl print "$1" 2>/dev/null | awk -F'= ' '/state = /{ print $2; exit }' || true
}

report() {
    # report <port> <lane> <expected owner> <actual owner> <verdict>
    if [ "$JSON" = "1" ]; then
        printf '{"port":%s,"lane":"%s","expected":"%s","actual":"%s","verdict":"%s"}\n' \
            "$1" "$2" "$3" "$4" "$5"
    else
        printf '  %s  %-14s %-10s %-38s %s\n' "$1" "$2" "$5" "$4" "$6"
    fi
    [ "$5" = "OK" ] || [ "$5" = "IDLE" ] || problems=$((problems + 1))
}

if [ "$JSON" = "0" ]; then
    printf '  %-4s %-14s %-10s %-38s %s\n' port lane verdict owner note
fi

# --- :7936 ASR, app-owned -------------------------------------------------
asr_pid=$(listener_pid 7936)
if [ -z "$asr_pid" ]; then
    report 7936 asr "Yuwp app" "nothing listening" MISSING "start Yuwp.app"
else
    asr_path=$(proc_path "$asr_pid")
    if [ "$asr_path" = "$APP_ASR" ]; then
        report 7936 asr "Yuwp app" "$asr_path (pid $asr_pid)" OK "$(info_field 7936 model)"
    else
        report 7936 asr "Yuwp app" "${asr_path:-unknown} (pid $asr_pid)" STRAY "not the installed app binary"
    fi
fi

# --- :7937 Qwen TTS, launchd-owned ---------------------------------------
tts_pid=$(listener_pid 7937)
tts_job_pid=$(job_pid "$TTS_AGENT")
tts_state=$(job_state "$TTS_AGENT")
if [ -z "$tts_pid" ]; then
    report 7937 tts-qwen "launchd com.yuwp.tts" "nothing listening (job ${tts_state:-not loaded})" MISSING "scripts/install_launch_agent.sh --force"
elif [ -z "$tts_job_pid" ]; then
    report 7937 tts-qwen "launchd com.yuwp.tts" "$(proc_path "$tts_pid") (pid $tts_pid)" STRAY "port is not held by the agent"
elif [ "$tts_pid" != "$tts_job_pid" ]; then
    report 7937 tts-qwen "launchd com.yuwp.tts" "$(proc_path "$tts_pid") (pid $tts_pid, job pid $tts_job_pid)" STRAY "different process owns the port"
else
    report 7937 tts-qwen "launchd com.yuwp.tts" "$(proc_path "$tts_pid") (pid $tts_pid)" OK "$(info_field 7937 model | cut -c1-12)"
fi

# --- :7938 Drama 3, on demand --------------------------------------------
drama_pid=$(listener_pid 7938)
if [ -z "$drama_pid" ]; then
    report 7938 tts-drama3 "voice extension (on demand)" "not running" IDLE "starts on next voice_speak"
else
    drama_path=$(proc_path "$drama_pid")
    case "$drama_path" in
        *yuwp-tts*) report 7938 tts-drama3 "voice extension (on demand)" "$drama_path (pid $drama_pid)" OK "$(info_field 7938 backend)" ;;
        *) report 7938 tts-drama3 "voice extension (on demand)" "${drama_path:-unknown} (pid $drama_pid)" STRAY "not a yuwp-tts server" ;;
    esac
fi

# --- :7939 Fish Live Voice, launchd-owned -----------------------------------
live_pid=$(listener_pid 7939)
live_job_pid=$(job_pid "$REALTIME_AGENT")
live_state=$(job_state "$REALTIME_AGENT")
if [ -z "$live_pid" ] && [ -z "$live_state" ]; then
    report 7939 fish-live-voice "launchd com.yuwp.realtime" "not installed" IDLE "scripts/install_launch_agent.sh com.yuwp.realtime"
elif [ -z "$live_pid" ]; then
    report 7939 fish-live-voice "launchd com.yuwp.realtime" "nothing listening (job $live_state)" MISSING "scripts/install_launch_agent.sh --force com.yuwp.realtime"
elif [ -z "$live_job_pid" ]; then
    report 7939 fish-live-voice "launchd com.yuwp.realtime" "$(proc_path "$live_pid") (pid $live_pid)" STRAY "port is not held by the agent"
elif [ "$live_pid" != "$live_job_pid" ]; then
    report 7939 fish-live-voice "launchd com.yuwp.realtime" "$(proc_path "$live_pid") (pid $live_pid, job pid $live_job_pid)" STRAY "different process owns the port"
else
    report 7939 fish-live-voice "launchd com.yuwp.realtime" "$(proc_path "$live_pid") (pid $live_pid)" OK "models loaded: $(info_field 7939 models_loaded)"
fi

# --- off-lane yuwp servers ------------------------------------------------
off_lane=""
# Ask lsof for listeners directly: its column layout is stable, unlike guessing fields out of
# `lsof -p` output, and this catches a yuwp server on any port, not just the canonical three.
while read -r cmd pid port; do
    [ -n "$port" ] || continue
    case " $CANON_PORTS " in
        *" $port "*) ;;
        *) off_lane="$off_lane $cmd (pid $pid) on :$port;"
           problems=$((problems + 1)) ;;
    esac
done < <(lsof -nP -iTCP -sTCP:LISTEN 2>/dev/null \
    | awk '$1 ~ /^yuwp-(asr|tts)$/ { n = split($9, a, ":"); print $1, $2, a[n] }')
if [ -n "$off_lane" ]; then
    if [ "$JSON" = "1" ]; then
        printf '{"stray":true,"detail":"%s"}\n' "$off_lane"
    else
        echo "  strays: $off_lane"
    fi
fi

# --- consumers ---------------------------------------------------------------
# Oppi's runtime and the Pi voice extension may only start a :7937 server when launchd cannot
# provide one. Both are patched outside this repo, and the Oppi runtime lives in an installed
# npm package that a later install can overwrite, so report which behaviour is deployed.
consumer_state() {
    # consumer_state <file> -> "kickstart-aware" | "SPAWNS ITS OWN :7937" | "absent"
    if [ ! -f "$1" ]; then
        echo "absent"
    elif grep -q "com\.yuwp\.tts" "$1" 2>/dev/null; then
        echo "kickstart-aware"
    else
        echo "SPAWNS ITS OWN :7937"
    fi
}

OPPI_RUNTIME="$HOME/.config/oppi/server-runtime/dist/extensions/voice.js"
PI_VOICE="$HOME/.pi/agent/extensions/voice.ts"

# The live Oppi server runs whatever `oppi` resolves to (a global npm install here), not the
# data-dir runtime copy, so check the CLI's own package or the report lies about which code runs.
oppi_cli_voice() {
    local cli real
    cli=$(command -v oppi 2>/dev/null || true)
    [ -n "$cli" ] || return 1
    real=$(realpath "$cli" 2>/dev/null || echo "$cli")
    # <root>/dist/src/cli.js -> <root>/dist/extensions/voice.js
    dirname "$(dirname "$(dirname "$real")")" | sed 's|$|/dist/extensions/voice.js|'
}

OPPI_CLI_VOICE=$(oppi_cli_voice || echo "")

for consumer in "oppi-cli:${OPPI_CLI_VOICE:-}" "oppi-runtime:$OPPI_RUNTIME" "pi-voice:$PI_VOICE"; do
    name=${consumer%%:*}
    file=${consumer#*:}
    if [ -z "$file" ]; then
        state="absent"
    else
        state=$(consumer_state "$file")
    fi
    case "$state" in
        absent) verdict=IDLE ;;
        kickstart-aware) verdict=OK ;;
        *) verdict=STRAY; problems=$((problems + 1)) ;;
    esac
    if [ "$JSON" = "1" ]; then
        printf '{"consumer":"%s","path":"%s","verdict":"%s"}\n' "$name" "$file" "$state"
    else
        printf '  %-18s %-8s %s\n' "$name" "$verdict" "$state"
    fi
done

if [ "$JSON" = "0" ]; then
    if [ "$problems" = "0" ]; then
        echo "  one server per lane: ok"
    else
        echo "  violations: $problems"
    fi
fi

[ "$problems" = "0" ] || exit 1
