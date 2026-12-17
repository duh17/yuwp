# Yuwp — Development Guide

Instructions for AI coding agents working on this codebase.

## Goals

- **Private:** audio and text never leave the Mac. No cloud fallback, no telemetry.
- **Just works:** dictation is always available. Installs and updates never leave it broken; failures fall back instead of stopping.
- **Fast:** text appears as you speak, and the final text lands within a fraction of a second of stopping.
- **One local voice stack:** speech in (dictation, subtitles) and speech out (TTS, Live Voice) share one engine and one settings window.
- **Simple:** good defaults; a setting earns its place only if people change it.

## Architecture

Dictation flows from hotkey → DictationSession → YuwpKit's RemoteDictationEngine (YuwpMicrophone audio, NativeASRStdioTransport or the kit's ASRStreamHTTPTransport) → `yuwp-asr serve` → text injection. StreamingSession owns encoder caching, KV reuse, and prefix rollback.

`yuwp-asr` has two model roles. The live role (`--model`) runs dictation and realtime items and must be a
streaming family (Qwen3-ASR, R2T2 or Cohere Transcribe 2). The batch role (`--batch-model`, default: the live model) serves file
transcription, subtitles and the stop-time final pass, and accepts any batch-capable family, including the
offline Nemotron 3.5 Transcribe. A stop pass on a model other than the live one (`--batch-model` or a
session's `model`) runs on every take and its usable text replaces the live text (`StopPassBatchRole`);
mid-session corrections stay on the live model. `ASRModelDescriptor` resolves a checkpoint's family from `config.json`
(R2T2 from its model card's `base_model`, since its config matches Qwen3-ASR) and each family declares its
capabilities; never sniff model paths.

Cohere Transcribe 2 (2B and Nano) runs on CohereKit, the Metal 4 engine Yuwp shares with Oppi, from the
YuwpKit package (github.com/duh17/yuwp-kit, pinned with `exact:` in `Package.swift`, which carries the version):
`CohereEngine` for the batch role and CohereKit's `CohereLiveSession` (its defaults) for the live role, both
through `Sources/CohereASR`, in verbatim mode (`CohereKitTranscriber.mode`). A Cohere live take ends as in Oppi
(`CohereTakeEnd`): no speech from the server's VAD gives "", a stop pass's text wins even when empty, and the
live text stays only when the pass fails. Its GPU work runs under `inferenceLock` like MLX's. CohereKit needs macOS 26 or
later: below it Yuwp has no Cohere engine, `ASRModelCatalog.available` hides the Cohere models
(`CohereRuntime` is the one switch), and a Cohere `--batch-model` falls back to the live model with a log line.
Weights: Yuwp may keep one locally converted copy per Cohere model in its models folder, made from the official snapshot on first use; the official weights stay.
`CoherePackedModels` is the only code that makes or finds that copy (`models/converted/`), and remakes it when
CohereKit's packed format version or the snapshot changes. Never download a converted or quantized copy.

The native `yuwp-asr serve` process loads the MLX model once and serves either
stdio IPC (default) or HTTP.
Yuwp.app launches it as a child process and usually talks via stdio.
External clients can use the same HTTP API when the server runs with
`--transport http`.

## Build & Run

```bash
# Build everything (app + ASR/TTS CLIs)
# Swift 6.4 SwiftPM uses Swift Build; install Metal first on a fresh machine:
#   xcodebuild -downloadComponent MetalToolchain
swift build
swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG --product yuwp-asr
scripts/build.sh release   # adds the NDEBUG flags and checks them

# CohereKit comes from YuwpKit at one exact tag; a change lands and is tagged in yuwp-kit first.
# Bump: change `exact:` in Package.swift, then re-run swift build (it updates Package.resolved,
# which is committed with the bump), swift test, scripts/build.sh release and a Cohere stream
# on a scratch server. Work against a local checkout without a tag:
swift package edit yuwp-kit --path ~/workspace/yuwp-kit   # needs the pinned tag on GitHub
swift package unedit yuwp-kit
# Before the tag is pushed, edit cannot resolve: use .package(path:) locally and never commit it.

swift run Yuwp
```

Use `scripts/build.sh` to codesign with a stable identifier (preserves
Accessibility/Microphone permissions across rebuilds). Use `scripts/run.sh`
to build and launch as a proper .app bundle with TCC-compatible Info.plist.

### Release (notarized DMG)

```bash
scripts/release.sh <version>
# YUWP_SIGN_IDENTITY is optional (auto-detected like scripts/run.sh).
# Notarization requires either:
#   - YUWP_NOTARY_PROFILE, or
#   - YUWP_TEAM_ID + YUWP_APPLE_ID + YUWP_APP_PASSWORD
```

Sparkle is wired through the generated Info.plist by default. Override the
appcast URL or public key with `YUWP_SPARKLE_FEED_URL` or
`YUWP_SPARKLE_PUBLIC_ED_KEY` when needed. Packaging locates
`Sparkle.framework` next to `swift build --show-bin-path`
(`.build/out/Products/{Debug,Release}/Sparkle.framework`) and falls back to
`.build/artifacts/sparkle/Sparkle/Sparkle.xcframework/macos-arm64_x86_64/Sparkle.framework`.
`sign_update` / `generate_keys` use the same Products-then-artifacts lookup.

### Standalone ASR server (no GUI)

```bash
.build/out/Products/Release/yuwp-asr serve --model <model-dir> --transport http [--port 7936] [--host 127.0.0.1]
```

## Key Components

| File | Purpose |
|------|---------|
| App.swift | NSApplication entry, menu bar, orchestration |
| DictationSession.swift | Take lifecycle on RemoteDictationEngine, injection, Save Recordings from the engine's kept audio |
| NativeASRProvider.swift | Manages the yuwp-asr serve process and builds each take's stdio or HTTP transport |
| NativeASRTransport.swift | stdio DictationTransport over ASRIPC, language-pinning wrapper |
| ModelManager.swift | HF model resolution from cache or local paths |
| HotkeyManager.swift | Carbon global hotkey + Enter interception tap |
| DictationCapture.swift | YuwpMicrophone: YuwpKit DictationMicrophone with Yuwp's level scale and dead-mic warning |
| YuwpDictationAudioSession.swift | Input-device selection and route-change warnings for DictationAudio |
| AXTextInjector.swift | AX API text injection (preferred) |
| CGEventInjector.swift | CGEvent keyboard injection for terminals |
| ClipboardInjector.swift | Clipboard fallback for unsupported apps |
| TextInjectorFactory.swift | Selects injection strategy per app |
| MicPanel.swift | Floating mic indicator (NSPanel) |
| TypewriterAnimator.swift | Character-by-character text reveal |
| Config.swift | UserDefaults-based preferences |
| yuwp-asr/main.swift | ASR CLI entrypoint: transcribe and serve |
| ASRServerSupport/ | ASR server runtime, CLI parsing, HTTP/stdin routing, `transcribe` command |
| ASRServerSupport/ModelRoles.swift | Live/batch role loading and role errors |
| NativeASR/ | MLX model loading, inference, streaming session |
| NativeASR/ASRModelRegistry.swift | Model families, declared capabilities, `BatchASRTranscriber` (batch role API) |
| CohereASR/ | Cohere on CohereKit for both roles: `CohereKitTranscriber` (batch + live model), `CohereKitLiveSession`, `CoherePackedModels` (the converted-copy seam) |
| vad-bench/ | Silero VAD per-frame dump for the dictation replay harness (`vad-bench vad-probs`) |
| NemotronTranscribe/ | Nemotron 3.5 Transcribe batch family: NeMo mel, speech + Sortformer experts, Nemotron-H decoder, CTC timestamp head + NeMo-parity aligner |
| NativeASR/SmartTurn.swift | Smart Turn v3.2 end-of-turn scorer (Accelerate log-mel + Core ML on the Neural Engine) for `semantic_vad` |
| FishRealtime/ | Fish Realtime1 Thinker: causal streaming AuT encoder (reuses the Qwen3-ASR layers), Drama 3 backbone, live session, `convert-realtime1` / `converse` in yuwp-tts. `Atd*`: Realtime1-Mini-ATD turn detector (same encoder, dense backbone, ported decode chain), `atd` in yuwp-tts |
| yuwp-tts/RealtimeVoice*.swift | `serve --realtime` (:7939): Fish Live Voice socket. Thinker + ATD load lazily and unload when idle, share one FIFO MLX queue; eager-end drafts roll back on resume; speech is HTTP TTS (`RealtimeSpeechClient.swift`) |
| NativeMusic/ | YuE2 music: tokenizer, AR score/semantic decode, NAR flow matching, Oobleck VAE |
| yuwp-music/main.swift | Music CLI: generate, render (re-solve saved tokens), decode |

## HTTP API

When transport is HTTP, communication uses this API on `127.0.0.1:7936` by default:

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/v1/info` | Server status and model info |
| `POST` | `/v1/audio/transcriptions` | OpenAI-compatible batch transcription |
| `POST` | `/v1/audio/transcriptions/stream` | Create session |
| `POST` | `/v1/audio/transcriptions/stream/:id` | Feed audio chunk (raw s16le PCM) |
| `DELETE` | `/v1/audio/transcriptions/stream/:id` | Stop session, get final text |
| `GET` | `/v1/realtime?intent=transcription` | WebSocket: OpenAI Realtime transcription session |

Stream create accepts an optional JSON body `{model, stream_config:{contextual_strings:[...]}}`.
Omit `stream_config` when there are no hints; empty bodies stay valid for existing clients.
The response is `{session_id, context_applied}`. `context_applied` is true only when nonempty
hints were consumed. Limits: 100 phrases, 256 UTF-8 bytes each, 8192 aggregate UTF-8 bytes;
no empty/whitespace-only strings or control characters. Client `system_prompt` fields are ignored.
Yuwp turns accepted phrases into a provider-owned vocabulary header internally.
The server merges its dictionary after the client's phrases (same caps; `VocabularyHintSource` in
`Sources/YuwpVocabulary`: Yuwp's `dictionary.json`, then Oppi's saved dictionary), for HTTP and stdio
creates and prompt-less realtime items; `stream_config.default_hints: false` skips it. The app sends no
hints of its own. `yuwp-asr dict add|remove|list|path [--json]` edits Yuwp's file.
`stream_config.endpointing_ms` (0–5000) opts a stream into server endpointing: create returns
`endpointing_applied` (true only with live VAD), and feed responses add `speech_active`,
`trailing_silence_ms`, and one `speech_final` per utterance (`SpeechEndpointTracker`).
Feed and stop updates may add `pause_pass` (`live_text`, `revised_text`, `start_utf16`, `settled_prefix_utf16`), whose offsets are UTF-16 code units into `text`.

`/v1/realtime` speaks the OpenAI Realtime GA transcription-session wire (README has the event list).
Each server-VAD or manual commit is one `StreamingSessionManager` session; the transcription `prompt`
is the R2T2 system context verbatim. Sockets get their own thread (`RealtimeWebSocketServer.swift`);
ASR for a socket runs on a per-socket serial queue and still goes through `inferenceLock`.
`semantic_vad` scores the open turn with the one shared `SmartTurn` (loaded and warmed at HTTP
server start) synchronously on the socket's reader thread, on the audio timeline; it never takes
`inferenceLock`. Its tuning lives in one table, `SemanticTurnPolicy.forEagerness`
(`RealtimeAudio.swift`); keep the README eagerness table in sync. Opt-in
`session.include: ["yuwp.turn_detection.events"]` adds the Yuwp-only `turn_pending` /
`turn_resumed` events (README); without it the wire is plain OpenAI.

`/v1/info` adds `roles.{live,batch}` with `model`, `family` and `capabilities`. Batch requests may ask for
`speaker_labels=true` or `translate_to=<language>` (json/text only); a batch model without that capability
gets a 400 whose `param` names the field. `timestamp_source=native|aligner` picks subtitle word timing; the
default is `native` when the batch model has `native_timestamps` (Nemotron with its `ctc_timestamp/` sidecar from
`scripts/fetch_nemotron_timestamp_head.py`), else the forced aligner. `/v1/info` reports the default as `timestamp_source`.

Override host/port with `--host` / `--port` flags.

## Code Quality

### Swift
- Swift 6 strict concurrency (swift-tools-version: 6.4, Xcode 27 / Swift 6.4)
- AppKit app; SwiftUI only inside Settings. The panes (`SettingsView.swift`) are SwiftUI `Form`s that
  `SettingsWindowController` hosts with `NSHostingController` in an AppKit `NSTabViewController`, and the
  AppKit `ShortcutRecorderView` enters them through `NSViewRepresentable`. App lifecycle, menu bar, hotkeys,
  `MicPanel`, text injection and everything else stay AppKit; add no SwiftUI outside Settings.
- No Xcode project — Swift Package only (`swift build` / `swift run`)
- Target macOS 14+
- No force unwraps in production code
- All async work on dedicated actors or `Task.detached`
- `@MainActor` for all UI, `@unchecked Sendable` for audio thread types
- CGEvent tap callback uses `nonisolated(unsafe)` static state
- MLX is NOT thread-safe — all inference MUST go through inferenceLock

## Design

Keep the app small. Split files around coherent responsibilities, not line-count thresholds.

## Gotchas

- **Release builds need NDEBUG.** SwiftPM release builds do not define `NDEBUG` for
  C/C++ targets, so mlx's `#ifndef NDEBUG` code ships in mlx-swift. Since
  [mlx#4711](https://github.com/ml-explore/mlx/pull/4711) that code tracks every allocation
  and verifies the graph on every op (Drama 3 decode ran ~3× slower on mlx main). Always
  build release with `-Xcc -DNDEBUG -Xcxx -DNDEBUG` (`scripts/build.sh` does);
  `scripts/check_ndebug.sh` fails the build if debug-only mlx symbols are linked.
- **SwiftPM-compiled Metal kernels are not bit-identical to the MLX wheel.** Swift Build compiles
  mlx-swift's `.metal` sources with Metal's default fast math (MLX's CMake passes `-fno-fast-math`), so `default.metallib` drifts from Python's
  `mlx.metallib` at bf16-ulp level, and the mel FFT differs by ~2e-6. For bit-exact parity against an
  mlx-audio reference, swap the wheel's `mlx.metallib` into `mlx-swift_Cmlx.bundle` and feed identical
  features; the Nemotron port is bit-exact that way.
- **MLX's buffer cache is effectively unbounded on large Macs.** Its default limit is 1.5× the GPU's
  recommended working set. Freed buffers of one-off sizes (every variable-length prompt) pile up in the
  footprint (vmmap "IOAccelerator (graphics)") while `Memory.activeMemory` stays flat. Long-lived servers
  must cap or clear it: yuwp-tts `InferenceGate`, yuwp-asr `trimMLXCache`.
- **YuwpKit_CohereKit.bundle ships with yuwp-asr.** It holds YuwpKit's prebuilt Cohere metallibs
  (`CohereKit.metallibURL()`) and the Silero VAD `CohereSileroVAD()` loads. SwiftPM writes it beside
  `yuwp-asr` in the products folder; `scripts/build.sh --copy-resources` (called by `run.sh` and
  `release.sh`) copies it into `Contents/Resources`, and they sign it. A missing bundle makes a Cohere
  load throw.
- **Accessibility permission is tied to the code signing hash**, not the bundle ID.
  Every `swift build` produces a new binary hash. Use `scripts/build.sh` to
  codesign with a stable identifier.
- **Microphone permission is tied to process identity** (bundle ID or hash).
  Same re-granting issue. Use `scripts/run.sh` for a proper .app bundle.
- **Bluetooth audio devices** (e.g., AirPods) often deliver silent audio buffers
  when there's a codec conflict. Detect silent buffers and warn.
- **Bypass `AXIsProcessTrusted()` check** — attempt to create the CGEventTap
  directly. The check itself can return stale results.
- **Global dictation shortcut** uses Carbon hotkeys now. The CGEvent tap is only
  for swallowing Return during active dictation.
- **yuwp-asr must be built before running Yuwp** — the app launches `yuwp-asr serve`
  from the app bundle or `.build/out/Products/Release/yuwp-asr`.
- **Swift 6.4 SwiftPM uses Swift Build.** It compiles mlx-swift Metal into
  `mlx-swift_Cmlx.bundle` and puts binaries in `.build/out/Products/{Debug,Release}`.
  Fresh machines need `xcodebuild -downloadComponent MetalToolchain`.
- **Sparkle.framework** is copied into `.build/out/Products/{Debug,Release}`.
  `scripts/run.sh` and `scripts/release.sh` prefer that copy via
  `swift build --show-bin-path` and fall back to `.build/artifacts/sparkle/...`.
  Do not hardcode the native-only xcframework path.

## Validation

Choose proof for the changed behavior: build and focused Swift tests for code, `/v1/info` readiness and ASR integration tests for server changes, or hotkey → record → transcribe → inject for dictation changes. Do not require every lane for unrelated edits; report checks not run.

See `README.md` for setup, CLI/server usage, development, and benchmarks.
