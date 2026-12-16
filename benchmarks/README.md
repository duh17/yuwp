# Benchmark Tooling

Use one front door:

```bash
uv run benchmarks/cli.py asr <scenario> [options]
```

## ASR scenarios

```bash
# Headline numbers used in the README (hot batch + live stdio + CLI)
uv run benchmarks/cli.py asr headline
# Writes benchmarks/fixtures/public-jfk.json

# R2T2 headline numbers in the README (stdio dictation + CLI transcribe)
uv run benchmarks/cli.py asr headline --skip-batch --skip-tts \
  --asr-model "R2T2-8bit=$HOME/Library/Application Support/Yuwp/models/mlx-community--Confucius4-R2T2-8bit" \
  --asr-model "R2T2-bf16=$HOME/Library/Application Support/Yuwp/models/mlx-community--Confucius4-R2T2-bf16" \
  --json benchmarks/fixtures/public-jfk-r2t2.json

# Local server load / latency / memory across models and concurrency
uv run benchmarks/cli.py asr load small --balanced 5 --concurrency 1 2 4 --json /tmp/yuwp-load.json

# Streaming quality canary against known fixtures
uv run benchmarks/cli.py asr quality --case jfk

# Compare yuwp-asr with local tools such as mlx-audio or qwen-asr
uv run benchmarks/cli.py asr compare --audio Tests/fixtures/jfk.wav --yuwp-model small

# Compare local yuwp-asr with an OpenAI-compatible remote ASR endpoint
uv run benchmarks/cli.py asr remote --remote-url http://127.0.0.1:8000

# Exercise timed subtitle output
uv run benchmarks/cli.py asr subtitles --file sample.wav

# Materialize pinned local-only long-form dev/heldout data
uv run benchmarks/cli.py asr prepare-long-form earnings21

# Long-form en/zh/ja subtitles vs human tracks: Nemotron (native timestamps or
# aligner), Qwen3-ASR 1.7B, R2T2, Cohere Transcribe 2 (batch), each on a scratch
# `yuwp-asr serve`
uv run benchmarks/cli.py asr multilingual-subtitles prepare
uv run benchmarks/cli.py asr multilingual-subtitles run --run-id <id>
uv run benchmarks/cli.py asr multilingual-subtitles score --run-id <id>
```

README clocks (do not mix with cloud “time to final after end of speech”):

- Headline first text: `jfk.wav` energy onset (0.30 s) → first nonempty stdio partial
- Headline finalize: stop request → final transcript
- Transcribe: `yuwp-asr transcribe` wall time on `Tests/fixtures/jfk.wav`
- Speak: `yuwp-tts` wall time to write the WAV (Studio only)
- The 505 ms Studio 1.7B figure is a separate Silero speech-onset canary, not the jfk energy-onset clock
- R2T2 README extra clocks: `asr-stream-test` 160 ms stable-prefix, Silero speech onset → first committed text, speech-active chunk `totalMs`. Do not mix that 800 ms JFK figure with the 990 ms energy-onset headline, or with official 200–600 ms retrospective fuzzy latency

Long-form evaluator runs use explicit batch modes (`vad`, `energy`, or
`automatic`); production `automatic` keeps VAD for inputs up to 120 seconds and
uses energy boundaries for longer batch/subtitle inputs. Explicit `vad` falls
back to energy if batch VAD cannot be loaded. Use `--yuwp-batch-chunking energy`
for a batch-only experiment rather than `--disable-vad`, which also disables
live-stream VAD for legacy compatibility. Yuwp RTF uses the server-reported
decoded duration; other tools retain their existing duration sources. The
compact dev-only result record is
`fixtures/subtitle-external/earnings21-batch-chunking.json`.

Scenario-specific help:

```bash
uv run benchmarks/cli.py asr load --help
uv run benchmarks/cli.py asr compare --help
```

Plot load benchmark JSON:

```bash
uv run benchmarks/cli.py plot /tmp/yuwp-load.json --out-dir /tmp/yuwp-load-plots
```

## Word timing

`timing` measures word, token and character timestamps against reference sets
built from CC BY audio: LibriSpeech test-clean (English) and FM44 (Japanese). A
boundary is kept only when an HMM aligner and a CTC aligner agree within 20 ms.
Any other set can be imported in the same neutral format and scored locally.
Sources, format, method and limits: [fixtures/word-timing/README.md](fixtures/word-timing/README.md).

```bash
uv run benchmarks/cli.py timing setup-mfa        # Montreal Forced Aligner in a scratch micromamba env
uv run benchmarks/cli.py timing fetch            # download + verify, 16 kHz clips, scoring units
uv run benchmarks/cli.py timing align --set fm44 # reference aligners (isolated uv script envs)
uv run benchmarks/cli.py timing build --set librispeech --set fm44
uv run benchmarks/cli.py timing score --set fm44 --hyp /tmp/system-fm44.jsonl
uv run benchmarks/cli.py timing qwen3 --set librispeech --set fm44   # Qwen3 forced aligner via align-test
uv run benchmarks/cli.py timing native --set librispeech --set fm44 --model <dir> --label cohere-2b
uv run benchmarks/cli.py timing spotcheck        # listening pages + TextGrids
```

`native` runs a batch model's own word timing through a scratch `yuwp-asr serve`
(`verbose_json` words): `--mode reference` sends the reference transcript as
`text` (forced alignment), `--mode transcribe` lets the model transcribe and the
scorer matches its text to the reference.

A system's timings are JSONL, one line per clip:
`{"clip": "EMOTION100_001", "items": [{"text": "え", "start": 0.41, "end": 0.52}, ...]}`.

## Realtime turn detection

`turn` evaluates end-of-turn decisions on the `/v1/realtime` socket
(`server_vad` today, `semantic_vad` once the server implements it). Data and
runs live in the local-only `benchmarks/data/semantic-turn/eval/` of the main
checkout (override with `--eval-root` or `YUWP_TURN_EVAL`); the Smart Turn
reference ONNX is read from the sibling `ref/`.

```bash
# 1. Sources: smart-turn-data-v3.2-test clips (download the parquet first) and
#    Yuwp TTS takes of fixtures/semantic-turn/instructions.json, aligned at the filler
uvx --from huggingface_hub hf download pipecat-ai/smart-turn-data-v3.2-test --repo-type dataset \
  --revision dfc179241fee65b0efe81ca37786f41ce26f38ec \
  --local-dir ~/workspace/yuwp/benchmarks/data/semantic-turn/eval/hf/smart-turn-data-v3.2-test
uv run benchmarks/cli.py turn sources human
uv run benchmarks/cli.py turn sources synth \
  --tts-model <Qwen3-TTS-12Hz-1.7B-VoiceDesign snapshot> --aligner-model <Qwen3-ForcedAligner-0.6B-8bit snapshot>

# Optional, private: your saved Yuwp dictation (eval-only; transcripts are read in
# memory to label pauses and never printed or written; everything stays in eval/personal/)
uv run benchmarks/cli.py turn sources personal --aligner-model <Qwen3-ForcedAligner-0.6B-8bit snapshot>
uv run benchmarks/cli.py turn sources personal --check-asr http://127.0.0.1:7950   # second-rule label check

# 2. Trials: 24 kHz PCM16 WAV + per-trial JSON labels; sets/full.json and sets/headline.json
#    (personal_tune / personal_test / personal_headline come from `sources personal`)
uv run benchmarks/cli.py turn build-set

# 3. Real-time replay against a scratch server (never :7936)
.build/out/Products/Release/yuwp-asr serve --transport http --port 7950 \
  --model "$HOME/Library/Application Support/Yuwp/models/mlx-community--Confucius4-R2T2-8bit"
uv run benchmarks/cli.py turn replay --url ws://127.0.0.1:7950 --set headline \
  --turn server_vad:500 --turn server_vad:1000 --turn server_vad:2000
uv run benchmarks/cli.py turn replay --url ws://127.0.0.1:7950 --set personal_headline \
  --turn server_vad:500 --turn server_vad:1000 --turn server_vad:2000
uv run benchmarks/cli.py turn replay --url ws://127.0.0.1:7960 --set headline \
  --turn semantic_vad:high --turn semantic_vad:medium --turn semantic_vad:low
# Faster than real time (audio-time decisions only; latency is meaningless)
uv run benchmarks/cli.py turn replay --url ws://127.0.0.1:7950 --set headline --turn server_vad:500 --speed 8

# 4. Simulator: server_vad reproduction check, then the Smart Turn policy sweep
uv run benchmarks/cli.py turn sim agree <run-id> [<run-id> ...]   # semantic_vad runs: --policy <sim policy>
uv run benchmarks/cli.py turn sim sweep --set full     # also personal_tune, personal_test, headline

# 5. Tables (baselines, agreement, sweep frontier, recommendation, composition)
uv run benchmarks/cli.py turn report --out /tmp/turn-report.md
```

Metrics (definitions in `lib/turn_metrics.py`): false cut-off rate = midthought
pauses with a `committed` arriving before the second segment's first voiced
sample, over midthought pauses (Wilson 95% CI); commits in between_thought pauses
are splits. Turn cut-off rate = trials with any commit inside a segment's voiced
span or a midthought pause (each segment is one user turn or part of one).
A pause counts toward the turn cut-off when either its audio-time or arrival test
fires; the headline false cut-off is the arrival test in real time. Endpoint
latency = arrival of the final `committed` (the first whose decision heard the
last voiced sample s) minus that sample's send-schedule time (s + 1) / 24 kHz
(p50/p90/p95, fraction > 2 s; no commit before the cap counts as infinite). ASR latency = final `committed` to
`transcription.completed`. Fast and simulated runs score audio-time commit points
(`speech_stopped.audio_end_ms`) instead of arrival times.

## Dictation replay

One deterministic replay of recorded audio through the exact live dictation
pipeline, scored on audio time instead of GPU speed.

```bash
# 1. Public assets -> local audio + the committed clip manifest
#    (LibriSpeech test-clean, FLEURS-28, DEMAND office/street/cafeteria noise,
#    the AliMeeting near-field eval meetings, the public ja-pekopeko podcast;
#    ~4.3 GB)
#    Audio, downloads and timelines live in the MAIN checkout's git-ignored
#    benchmarks/data/dictation-replay/ (resolved with `git rev-parse
#    --git-common-dir`), so removing a worktree does not delete them.
#    Override with --root <dir> or YUWP_DICTATION_DATA.
uv run benchmarks/cli.py dictation prepare
uv run benchmarks/cli.py dictation prepare --check-only   # assets and clip audio hashes

# 2. Replay Yuwp's own server route on a scratch `yuwp-asr serve` (a free port,
#    never 7936). Configs, all with the Cohere 2B stop pass: `r2t2` (R2T2 8-bit
#    live, the default), `cohere-nano` and `cohere-2b` (Cohere live on CohereKit).
#    `--binary` picks the yuwp-asr build (default: this checkout's release build);
#    the installed app's is the usual baseline. The run records the server's peak
#    physical footprint (`vmmap --summary` at shutdown), CohereKit's own resident
#    figure from the server log (its memory-mapped weights are not in the
#    footprint), and per-set stop -> final wall time p50/p90.
uv run benchmarks/cli.py dictation run --label yuwp-master \
  --engine yuwp-stream:r2t2 --engine yuwp-stream:cohere-nano --repeat 2
uv run benchmarks/cli.py dictation run --label yuwp-installed --engine yuwp-stream:r2t2 \
  --binary /Applications/Yuwp.app/Contents/MacOS/yuwp-asr --repeat 2
# `report` compares the engine configs both labels ran, or, when each ran a
# single different one (an R2T2 baseline against a Cohere live run), those two.

# 3. Replay Oppi's phone pipeline through YuwpKit's `dictation-replay` CLI at a
#    yuwp-kit ref (`--kit-ref`, or its old name `--oppi-ref`); a ref is looked up
#    in yuwp-kit first (so `main` means yuwp-kit main), and an oppi commit before
#    baf61343e still builds the old CohereBench. The ref's commit is exported
#    from the local yuwp-kit clone to a scratch dir and built with
#    `swift build -c release`, once: the products (`dictation-replay` and its
#    resource bundle with the Cohere metallibs and Silero model) are kept in the
#    build cache (<data root>/cache/oppi-cohere/<sha9>-<digest>/), keyed by the kit
#    commit, the swift build flags and the toolchain (Swift compiler and Xcode
#    versions), so a second run at the same commit builds nothing and a moved
#    branch, a changed flag or a new toolchain builds again. A cached entry that
#    does not match its record is rebuilt; the newest 6 stay. A packed Nano model
#    is converted from the official snapshot at run start and deleted after.
uv run benchmarks/cli.py dictation run --label kit-v0.1.1 \
  --engine oppi-cohere --kit-ref v0.1.1 --repeat 2

# 3b. The Mac mini is the second lane by default: `--jobs J` lanes stay here
#     (default 2) and `--remote host[:N]` adds N there (default `mac-mini:1`),
#     clips interleave over all lanes. Without `--remote`, an oppi-cohere run of the public sets
#     takes one lane on mac-mini when `ssh mac-mini` works without a prompt and
#     the remote macOS meets the build's minimum, and runs on this Mac alone
#     otherwise (and when a `--bench-arg` or `--variant` flag names a file on
#     this Mac, `--silero-probs` or `--silero-model`, which the mini lacks);
#     `--remote none` stays here, and a host you name is never dropped. The
#     fallback is made while preparing: a lane that dies mid-run fails the run.
#     `--personal` refuses `--remote` and never gets the default. Only that
#     lane's WAVs, the built dictation-replay and its resource bundle are copied
#     to ~/yuwp-bench/dictation-lane/<label>/ there, and the scratch is removed
#     when the run ends, on failure too. The converted model goes to
#     ~/yuwp-bench/dictation-cache/model-<content digest>/ and stays, so later
#     runs copy nothing (the newest 3 stay; one unused for two hours may go).
#     Per-clip step rows come back as JSON.
#     A Studio build is copied when the remote macOS meets its minimum version.
#     Quality is machine-independent; timing metrics are not, and each clip row
#     records the host that ran it.
uv run benchmarks/cli.py dictation run --label kit-v0.1.1-local \
  --engine oppi-cohere --kit-ref v0.1.1 --remote none
uv run benchmarks/cli.py dictation run --label kit-v0.1.1-shared \
  --engine oppi-cohere --kit-ref v0.1.1 --jobs 1 --remote mac-mini \
  --set librispeech-50 --set noise-only --limit-per-set 20

# 3c. Screen first: `--fast` replays a fixed, stratified fifth of every clip set
#     (53 of the 252 clips, about a fifth of the audio): sorted by language and
#     recipe category (noise environment, noise source, pause kind, code
#     switching) then duration, evenly spaced ranks, so every set, language
#     group and pause kind is in it, the code-switching Mandarin takes too, and
#     an HFP set samples the same utterances as its clean set. It is a pure
#     function of `clips.jsonl` (`lib/dictation_fast.py`). Give a fast run its
#     own label: its per-set metrics are over fewer clips than a full run's.
uv run benchmarks/cli.py dictation run --label kit-screen-v0.1.1 \
  --engine oppi-cohere --kit-ref v0.1.1 --fast

# 3d. Sweep settings in one process: each `--variant NAME=FLAGS` is a setting of
#     dictation-replay (`--bench-arg`s before them are shared), run over the same
#     clips in one dictation-replay process per lane that loads the model once and
#     makes one pass per variant. Variant NAME (letters, digits, `.`, `-`, `_`,
#     starting with a letter or digit) is scored and written as the run
#     `<label>-NAME`, the same as `--label <label>-NAME --bench-arg ...` alone
#     would have written (its metadata carries `variant` and `sweep`, and its
#     `run_seconds` is its share of the sweep's wall time), so `report` and
#     `evidence` take it as is. A ref whose dictation-replay has no `--variant`
#     runs one process per setting on the same build instead. The build and the
#     model conversion happen once for the whole sweep.
uv run benchmarks/cli.py dictation run --label kit-veto-v0.1.1 \
  --engine oppi-cohere --kit-ref v0.1.1 --fast \
  --variant off='--veto-step-ctc-window off' \
  --variant w08='--veto-step-ctc-window 0.8' \
  --variant w09='--veto-step-ctc-window 0.9'

# 4. Compare two labels per metric and per clip set, with the speech-level
#    breakdown per set
uv run benchmarks/cli.py dictation report \
  --before oppi-main-<sha> --after oppi-live-smooth-ecf484e1b

# 5. Per-step evidence: distributions and the best single noise-veto threshold
#    (fields the adapter carries beyond the shared step schema)
uv run benchmarks/cli.py dictation evidence --label oppi-live-smooth-ecf484e1b \
  --field mean_logprob --field slice_rms
```

Each engine writes one JSONL step timeline per clip
(`{clip, step, audio_end_sample, committed_text, active_text, decoded, at_cap,
forced, step_ms}` plus any per-step engine evidence the adapter emits, such as
`mean_logprob` and `slice_rms`) plus the live and final text, under the
git-ignored `benchmarks/data/dictation-replay/runs/<label>/`; each row there
records the host (`local` or the `--remote` host) that ran the clip. The committed
artifact is `fixtures/dictation-replay/runs/<label>.json` (per-set metrics, run
metadata and the determinism check) and `fixtures/dictation-replay/report.md`.
Each clip record in `fixtures/dictation-replay/clips.jsonl` also carries its
active-speech level (dBFS RMS over the reference unit spans) and, where the take
has one, its noise or pause level.

Metric definitions live in `lib/dictation_metrics.py`: live vs final WER/CER,
time to first word, per-word commit latency (audio time), flicker, burst rate,
script drift (kana or Latin units inside a Mandarin-only reference, Han inside
an English one), live lag at stop (units not yet displayed and the audio the
text is behind), final-pass regressions vs fixes (units live had right and the
final pass broke, e.g. 身体→尸体), phantom words on noise-only takes and in
mid-take pauses, and a runaway check.

### Personal lane (your own saved dictation, local only)

The `--personal` lane replays your saved Yuwp recordings through Oppi's
Cohere live pipeline (`oppi-cohere`, via yuwp-kit's `dictation-replay`) or Yuwp's
own server route (`yuwp-stream:<config>`, with `--binary` as above). Recordings, transcripts, the clip manifest, timelines
and per-clip text stay in the git-ignored `<data root>/personal/`; the committed
`fixtures/dictation-replay/runs/personal-<label>.json` holds aggregate metrics
only (the run refuses to write one with any per-clip value or text field).
Personal clips never leave this Mac: `--remote` is refused and the Mac mini
default does not apply. It shares the build cache, `--fast` and `--variant`
sweeps with the public lane (a sweep writes `personal-<label>-NAME.json` per
variant).

```bash
# Build Yuwp's Silero VAD dump next to yuwp-asr, then pick and label the set:
# ~300 takes of 3-60 s stratified by month x language (zh = has CJK), resampled
# to 16 kHz, topped up when fewer than 30 are quiet or noisy
swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG --product vad-bench
uv run benchmarks/cli.py dictation prepare --personal

# Replay at a yuwp-kit ref (add --bench-arg=--pause-pass --bench-arg=on on refs that have it);
# `--fast` takes a fixed fifth of the takes, stratified by language and level
# subset, from the manifest's tags and durations alone
uv run benchmarks/cli.py dictation run --personal --label personal-kit-v0.1.1 \
  --engine oppi-cohere --kit-ref v0.1.1 --repeat 2 --jobs 3
uv run benchmarks/cli.py dictation run --personal --label personal-installed \
  --engine yuwp-stream:r2t2 --binary /Applications/Yuwp.app/Contents/MacOS/yuwp-asr --repeat 2
uv run benchmarks/cli.py dictation report --personal \
  --before personal-base-<sha> --after personal-main-<sha>
```

Subsets: `has_pause` (a gap of at least 300 ms between Silero speech regions),
`quiet` (speech below -42 dBFS) and `noisy` (noise floor above -50 dBFS or
speech under 20 dB above it). Live and final text are scored against the saved
transcript, which is the Yuwp model's own output, not a human transcript; live
is also scored against Cohere's own final text (live-to-final drift). Phantoms
are counted in the lead-in and trailing silence and in mid-take pauses as shown
words missing from the saved transcript; the transcript has no per-pause split,
so the counts are approximate in both directions. Stray-script units are units in a script the saved
transcript never uses (and kana in Mandarin takes).
These are Mac microphone captures saved by Yuwp, not iPhone audio: the lane
does not cover iPhone voice processing or Voice Isolation.

### Dictionary-term lane (does the final pass write your words?)

The `--dict-terms` lane scores term recall and false insertions against the
dictionary in `fixtures/dictation-replay/dict-terms/dictionary.txt` (one phrase
per line: Oppi's saved dictionary plus a few product names). Three groups:
`synthetic` (the sentences in `dict-terms/plan.json`, voiced by the local
Qwen3-TTS server on port 7937 in five voices at 0.9x/1.0x/1.15x; the TTS reads
the plan's spoken form, such as "Oppy" for Oppi, and the reference keeps the
written form), `negative` (near-miss sentences from the TTS and LibriSpeech
test-clean utterances with near-miss words) and `personal` (your saved takes
whose transcript has a term as written; local only, aggregates and per-term
counts in the committed artifact). It runs on this Mac only.

```bash
uv run benchmarks/cli.py dictation prepare --dict-terms
uv run benchmarks/cli.py dictation run --dict-terms --label dict-main-<sha> \
  --engine oppi-cohere --kit-ref v0.1.1 --jobs 3
# A dictionary-biasing prototype: its dictation-replay takes the file as a flag
uv run benchmarks/cli.py dictation run --dict-terms --label dict-proto --engine oppi-cohere \
  --kit-ref <ref> --variant base= \
  --variant dict="--dictionary $PWD/benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt"
uv run benchmarks/cli.py dictation report --dict-terms --before dict-proto-base --after dict-proto-dict
```

Runs go to `dict-terms/runs/<label>.json` and the report to `dict-terms/report.md`:
per group and run, loose and exact term recall, false insertions, final WER/CER
and the stop-to-final time, then the terms most often missed with what the final
text had instead. Public per-clip rows (synthetic and negative) stay in
`<data root>/dict-terms/runs/<label>/engines/<key>/clips.jsonl`; only personal
rows stay in `<data root>/personal/dict-terms/`.

Apple's on-device recognizers run the same lane as `apple-speech`
(SpeechAnalyzer + SpeechTranscriber) and `apple-dictation` (DictationTranscriber),
set up the way Oppi's Apple dictation path sets them up (`apple-speech/main.swift`,
built with `swiftc` on first use; en-US, so non-English takes are left out). The
CLI feeds 100 ms chunks at real time and times the end of the audio to the last
finalized result; a `--dictionary` variant sets the phrases as the analyzer's
contextual strings and records whether `setContext` succeeded. `report
--language en` rescores every run's personal group on the English takes, so the
columns compare the same clips:

```bash
uv run benchmarks/cli.py dictation run --dict-terms --label dict-apple-dictation \
  --engine apple-dictation --jobs 8 --variant base= \
  --variant dict="--dictionary $PWD/benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt"
uv run benchmarks/cli.py dictation report --dict-terms --language en \
  --before dict-apple-dictation-base --after dict-apple-dictation-dict --after dict-proto-base \
  --out benchmarks/fixtures/dictation-replay/dict-terms/report-apple.md
```

Clips: `lib/dictation_sets.py`; fast subset: `lib/dictation_fast.py`; engine
adapters: `lib/dictation_engines.py`; lanes and their merge:
`lib/dictation_lanes.py`; evidence and threshold search:
`lib/dictation_evidence.py`; personal lane: `lib/dictation_personal.py`;
dictionary-term lane: `lib/dictation_dict.py` and `lib/dictation_terms.py`.

The `evidence` command groups the timelines of one run into `noise-only` decode
steps versus the speech sets (`librispeech-50`, `librispeech-50-hfp`,
`fleurs-28`, `fleurs-28-hfp`, `zh-conversation`). Per field it reports the
distribution on both groups and the best single threshold that vetoes every
noise-only decode step, with the share of speech decode steps it also vetoes;
then the most aggressive threshold that vetoes at most 1% of the speech decode
steps, and how many noise-only steps survive it. Steps without the field are
skipped and counted. With no `--field`, every extra field in the timelines is
analysed.

Determinism is a check, not an assumption: audio is fed in fixed chunks and every
latency uses the audio position of the step that first showed or committed a
word, so `--repeat 2` must reproduce identical timelines on the same clips.

## YuE2 music

`yuwp-music` is compared with [mlx-Yue](https://github.com/vanch007/mlx-Yue) (Python MLX) and [mlx-serve](https://github.com/ddalcu/mlx-serve) (Zig on mlx-c) on one request: the same style, section-only lyrics, supplied ABC score, seed and 32 flow-matching steps. Numbers: [`fixtures/yue2-tvb-m3u.json`](fixtures/yue2-tvb-m3u.json).

```bash
# yuwp-music: per-stage times land in result.json
.build/out/Products/Release/yuwp-music generate --model <mlx-Yue2-3B> \
  --style "$STYLE" --lyrics-file sections.txt --abc-file score.abc --seed 41 --out /tmp/yuwp-yue2

# mlx-Yue: same request, per-stage times in result.json
mlx-yue generate --model models/converted --vae models/mlx-Yue2-3B/vae --precision 8bit --offline \
  --mode full --seed 41 --lyrics-file sections.txt --abc score.abc --style "$STYLE" --output /tmp/mlx-yue

# mlx-serve: a separate process on a spare port, timed from SSE progress (stage + step) events
mlx-serve --model <ddalcu/YuE2-3B-MLX-Serve-8bit> --serve --host 127.0.0.1 --port 11299
curl -N http://127.0.0.1:11299/v1/audio/music-generations -H 'content-type: application/json' \
  -d '{"model":"<id>","prompt":"…","lyrics":"…","cot":"full","abc":"…","seed":41,"steps":32,"stream":true}'
```

Each engine samples its own tokens, so song lengths differ by a few percent; compare tok/s and per-stage times at the recorded frame counts. Flow-matching cost grows faster than linearly with frames.

## Dev-only English diagnostics

`english-parity` is **NON-ACCEPTANCE**: one Qwen/N1/P1 pass, at most 81
trials, no heldout inference or retries. Read
[the dev-only scope lock](fixtures/english-parity/dev-only-addendum.md) and
[the protocol](fixtures/english-parity/protocol.md) before execution.

Supply a JSON object with exactly `Qwen`, `Nemotron`, and `Parakeet` keys.
Each value is the complete executable-and-arguments array for its approved
isolated stdio process; no shell expansion or default model command is used.

```bash
# Plan only: does not spawn a process or read audio payloads.
uv run benchmarks/cli.py asr english-parity \
  --commands /tmp/english-commands.json --output /tmp/english-dev.jsonl

# Only after owner/reviewer sign-off for diagnostic-only work under recorded load:
uv run benchmarks/cli.py asr english-parity \
  --commands /tmp/english-commands.json --output /tmp/english-dev.jsonl \
  --execute --load-status diagnostic-under-load
```

The caller must record approved assets/binaries/settings and control machine
clearance, competing benchmarks, and continuous telemetry. The runner records
load snapshots, not load control; `no_load_control: true` remains explicit.
It uses fresh processes, an unscored first-dev-short warm-up, a clean measured
session, packet-end deadlines, and a four-hour total budget (`--max-seconds`
can shorten it). Output is a new JSONL file with raw framed events, failures,
transcripts, descriptive paired WER/C/S/D/I and latency summaries. Stderr goes
to adjacent per-trial files. Missing metrics stay null; no confidence or
promotion claim is made. Final-pass runtime is unavailable in common ASRIPC.

For approved fake-peer transport checks, add `--case-limit 1 --max-seconds 10
--load-status uncontrolled --execute`; any case limit labels the run as
transport smoke, never a completed dev pass. The default load status blocks
execution. Exit 1 means failed/missing trials; exit 2 means blocked execution
or invalid arguments. No model smoke is authorized by this documentation.

## Layout

```text
benchmarks/
  cli.py              # public entrypoint
  lib/asr.py          # scenario router
  lib/headline.py     # implementation for `asr headline`
  fixtures/public-jfk.json  # last headline numbers used in the README
  lib/native_server.py      # implementation for `asr load`
  lib/stream_quality.py     # implementation for `asr quality`
  lib/batch_compare.py      # implementation for `asr compare`
  lib/openai_asr_compare.py # implementation for `asr remote`
  lib/subtitles.py          # implementation for `asr subtitles`
  lib/external_benchmark_data.py # local-only long-form dataset materializer
  fixtures/subtitle-external/    # pinned plans and data-handling documentation
  lib/multilingual_subtitles.py  # implementation for `asr multilingual-subtitles`
  fixtures/subtitle-multilingual/ # pinned CC BY YouTube manifest, scoring rules, caveats
  lib/plot_native.py        # implementation for `plot`
  lib/timing*.py            # `timing`: sources, units, consensus, scorer, spot check
  lib/timing_voters/        # reference aligners, each a uv script with its own environment
  fixtures/word-timing/     # pinned plan, committed CC BY references, method and limits
  lib/turn*.py              # `turn` area: sources, build-set, replay, sim, metrics, report
  fixtures/semantic-turn/   # coding-agent instructions + voice descriptions for the turn eval
```

Generated outputs should stay outside the repo by default, usually under `/tmp`.
