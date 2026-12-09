---
name: yuwp-dev
description: "Triage Yuwp.app and its bundled ASR server: app and server state, health, logs, crashes, TCC and signing, packaging."
---

# Yuwp Dev

Operate from `~/workspace/yuwp`. Start with the command hub; a bare run prints a catch-up overview:

```bash
{baseDir}/scripts/yuwp-workflow.py            # overview
{baseDir}/scripts/yuwp-workflow.py --json status
{baseDir}/scripts/yuwp-workflow.py --help
```

`--json` and `--compact` give structured output; stdout is data, actionable failures go to stderr.

| Subcommand | Shows | Use for |
|---|---|---|
| `status` | app, server, signing, health, TCC, latest crash | "what's running?", a baseline |
| `paths` | important paths with existence checks | |
| `logs [N]` | `/tmp/yuwp.log` (app stdout/stderr from `scripts/run.sh`) | explicit `yuwpLog(...)` lines |
| `unified [30m] [N]` | macOS unified log for `Yuwp` and `asr-server` | AVFAudio, AppKit, dyld, CoreAudio, CFNetwork failures |
| `crash` | latest crash report path(s) | read that exact `.ips`; avoid broad searches under `~/Library` |
| `tcc` | Accessibility and Microphone rows | prompt loops, "I already granted this" |
| `defaults` | persisted `UserDefaults` for `com.yuwp.app` | |
| `health` | `GET /v1/info` | model missing or wrong, server not listening, crash recovery |

Other commands:

```bash
bash scripts/run.sh                    # signed .app bundle: permissions, Sparkle, bundle layout
scripts/release.sh <version>           # release DMG, notarization prep
codesign -dv --verbose=4 /Applications/Yuwp.app 2>&1 | sed -n '1,40p'   # ad-hoc vs Developer ID
```

`scripts/run.sh` exits 3 when a loaded `com.yuwp.tts` LaunchAgent does not answer on
`:7937` as its own process. Repair it with `bash scripts/install_launch_agent.sh --force`;
for packaging-only runs where TTS does not matter, set `YUWP_SKIP_TTS_CHECK=1`.

Deeper context: `references/debug-paths.md`, `references/crash-signatures.md`.

## Key gotchas

- Accessibility grants are tied to code identity, not just bundle ID. `scripts/run.sh` is the real dev launch path; raw `swift run Yuwp` is fine for quick hacking but re-prompts for permissions.
- `scripts/run.sh` auto-detects a local `Developer ID Application` identity. If none is found, it falls back to ad-hoc signing and permissions may re-prompt.
- Yuwp does not auto-download models. Missing-model state on a fresh Mac is expected until the user downloads one from the menu.
- `log show` can reveal failures that never hit `/tmp/yuwp.log`, especially AVFAudio exceptions and dyld loader errors.
- The ASR server is a child subprocess of `Yuwp.app`. If the app is gone but the server remains, inspect PPID and orphaning before assuming the server is healthy.
- Avoid `find ~/...` under TCC-protected folders. Use targeted `ls` or the workflow script.
