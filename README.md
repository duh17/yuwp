# Yuwp

[中文](README.zh.md)

Yuwp is free, open-source (MIT) dictation for Apple Silicon Macs. Press a hotkey and talk: your words appear in the app you're using as you speak, and the final text lands a fraction of a second after you stop ([benchmarks](#benchmarks)).

Qwen3-ASR or Confucius4-R2T2 runs on the Mac, ported to Swift and MLX. There is no account, no subscription, no cloud fallback and no telemetry; Yuwp goes online only to download models and check for updates ([Privacy](#privacy)). It inserts text through the Accessibility API, uses key events in terminals, and falls back to the clipboard if those methods fail.

The same engine is a local OpenAI-compatible voice API for your scripts and agents: realtime transcription with end-of-turn detection, file transcription and subtitles, and text-to-speech.

## Requirements

macOS 14+, Apple Silicon, Swift 6.4 / Xcode 27+.

## Install

Download a notarized build: https://github.com/duh17/yuwp/releases/latest

From source:

```bash
git clone https://github.com/duh17/yuwp.git
cd yuwp
xcodebuild -downloadComponent MetalToolchain   # once, on a fresh machine
scripts/run.sh
```

`scripts/run.sh` signs the app and launches `/Applications/Yuwp.app`. It assembles the new bundle
beside the installed one and swaps it in with one rename, so a failed build, copy or signature
leaves the installed app untouched. `YUWP_INSTALL_DIR` installs somewhere other than `/Applications`.

## First launch

1. Open Yuwp from the menu bar.
2. Click **Grant Accessibility Permission** and allow Yuwp in Privacy & Security.
3. Press the hotkey once to trigger the macOS **Microphone** permission prompt.
4. Yuwp opens **Settings… → Transcription** when its model isn't on the Mac. Click **Download** next to the model, or pick another one from the Model pop-up; one that isn't on the Mac downloads first.

## Usage

The default shortcut is **Ctrl+`**. Press it to start dictation; press it again to stop. Press **Esc** while listening to cancel without inserting text. Turn on **Hold to talk** in Settings → General to hold the shortcut while you speak and release it to finish; a quick tap still starts and stops. Double-tap shortcuts stay tap-only.

Settings has three panes:

- **General:** shortcut, hold to talk, microphone, start and stop sounds, mic panel animation, experimental direct insertion.
- **Transcription:** model (with a Download button when the chosen model isn't on the Mac, and one model marked **Recommended for this Mac**: Qwen3-ASR 1.7B bf16 from the [benchmarks](#benchmarks); under 16 GB of memory Qwen3-ASR 0.6B 4-bit, to leave room for other apps), final accuracy pass, language, vocabulary hints, word timestamps.
- **Advanced:** the transcription server (Off, on for this Mac only, or on for your local network), its connection and port, saved recordings, diagnostic logging and **Show Logs**, a read-only status of the local servers (dictation, speech on :7937, Drama 3 on :7938), and what Yuwp uses the network for.

The :7936 HTTP API (Live Voice, realtime, other apps, word timestamps) needs **Connection: Network (HTTP)** in Advanced; **Private pipe (Standard I/O)** opens no port. Word timestamps are used only over HTTP.

### Dictionary

Yuwp's dictionary lists names and terms the speech model should expect: recognition hints, not replacements. Edit it with `yuwp-asr dict`; Settings → Transcription → Vocabulary shows the merged list read-only, with the command to run.

```bash
YUWP_ASR=/Applications/Yuwp.app/Contents/MacOS/yuwp-asr
$YUWP_ASR dict add "Fable" "clanker farm"   # already present (any case) → unchanged, exit 0
$YUWP_ASR dict remove "clanker farm"         # missing → unchanged, exit 0
$YUWP_ASR dict list --json                   # {path, phrases, added, removed, unchanged}
$YUWP_ASR dict path
```

- The file is `~/Library/Application Support/Yuwp/dictionary.json` (`{"phrases": [...]}`), created on the first add and written atomically. `YUWP_DICTIONARY_PATH` points the CLI and the server at another file.
- Limits match `contextual_strings`: 100 phrases, 256 UTF-8 bytes each, 8192 bytes in total; no empty phrases or control characters. Duplicates are matched case-insensitively and the first spelling stays.
- Exit codes: 0 success (also when nothing changed), 1 the file can't be read or written (a corrupt file is never overwritten), 2 usage error or invalid phrase, 3 the add would pass a limit. With `--json`, errors print `{error: {code, message}}`.
- Yuwp merges Oppi's saved dictation dictionary (`~/.config/oppi/settings/dictation-dictionary.json`, or under `OPPI_DATA_DIR`) after its own. The merged list keeps the same limits, with Yuwp's phrases first.
- `yuwp-asr serve` re-reads both files when they change, so edits apply to the next dictation without a restart.

## CLI / Server

Build the ASR and TTS tools:

```bash
swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG --product yuwp-asr
swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG --product yuwp-tts
```

DMGs and app bundles include both tools:

```
/Applications/Yuwp.app/Contents/MacOS/yuwp-asr
/Applications/Yuwp.app/Contents/MacOS/yuwp-tts
```

### Local server lanes

Every consumer (Yuwp itself, Oppi, Pi extensions) shares one server per lane. Do not start a
second one; probe the port and reuse what is already there.

| Port | Lane | Owner | Consumers |
|------|------|-------|-----------|
| 7936 | ASR, live + batch | the Yuwp app, which spawns `yuwp-asr serve` as its child and logs its stderr to `~/Library/Logs/yuwp-asr.log` (5 MB, one rotated `.1`) | Oppi `asr.sttEndpoint`; Yuwp dictation |
| 7937 | TTS, Qwen3-TTS | launchd `com.yuwp.tts`, installed from `scripts/launch-agents/` | Oppi `tts.endpoint`; `voice_create` with `source=qwen-design` |
| 7938 | TTS, Fish Drama 3 | on demand, spawned by the Pi voice extension | `voice_speak`; `voice_create` with `source=drama3` |

Rules that keep that table true:

- `yuwp-tts serve` fails in milliseconds when the port is taken, before loading the model, so a
  losing spawn costs nothing. Clients keep polling the port and reuse the winner.
- Serving runs the `/Applications/Yuwp.app` copy, which only changes when the app is installed.
  The repo `Release` binary is for CLI work, where a newer build matters.
- Never kill a launchd-supervised listener: `launchctl kickstart -k gui/$(id -u)/com.yuwp.tts`
  moves it onto the installed binary, and only `scripts/install_launch_agent.sh` should
  `bootout`/`bootstrap` it.
- Check the topology at any time; the script exits non-zero on a stale lane, a foreign process on
  a Yuwp port, or a Yuwp server listening off-lane (e.g. a leftover `:7999`):

```bash
scripts/yuwp_servers.sh          # table
scripts/yuwp_servers.sh --json   # one JSON object per lane
```

Transcribe a file or make subtitles (subtitles need a local forced aligner, or a batch model with native timestamps):

```bash
.build/out/Products/Release/yuwp-asr transcribe Tests/fixtures/jfk.wav
/Applications/Yuwp.app/Contents/MacOS/yuwp-asr transcribe Tests/fixtures/jfk.wav
.build/out/Products/Release/yuwp-asr transcribe recording.wav --format srt --output recording.srt
```

ASR HTTP server (stdio is the default transport; pass `--transport http`):

```bash
.build/out/Products/Release/yuwp-asr serve --model <asr-model-dir> --transport http --host 127.0.0.1 --port 7936
curl -sf http://127.0.0.1:7936/v1/info | jq .
```

`POST /v1/audio/transcriptions/stream` opens a session and accepts an empty body. Compatible clients can send `{model, stream_config:{contextual_strings:[...]}}`. They must omit `stream_config` when there are no hints.

- The response is `{session_id, context_applied}`. `context_applied` is true only when nonempty hints were used.
- Limits: 100 phrases, 256 UTF-8 bytes per phrase, 8192 bytes total.
- Empty strings, whitespace-only strings, and strings containing control characters are rejected.
- Clients cannot set `system_prompt`; Yuwp writes a short vocabulary header itself.
- The server adds the [dictionary](#dictionary) after the client's phrases, under the same limits, so `context_applied` is true whenever the dictionary has phrases. `stream_config.default_hints: false` leaves it out. Realtime items without a `prompt` use the dictionary as their vocabulary; batch `/v1/audio/transcriptions` takes no hints.

`DELETE /v1/audio/transcriptions/stream/:id` ends a stream and returns its final text. `DELETE …/:id?discard=true` drops it instead, with no final pass and no saved recording, and returns `{session_id, discarded: true}`.

Voice clients can ask the server to detect the end of speech with `stream_config.endpointing_ms` (integer, 0–5000), like Grok's streaming `endpointing`. Create then returns `endpointing_applied: true` when live Silero VAD is loaded. Each feed response on that stream adds:

- `speech_active`: Silero hears speech now (starts at 0.5, ends below 0.35).
- `trailing_silence_ms`: silence since speech last ended; 0 while speaking, absent before the first speech.
- `speech_final`: true on exactly one feed response per utterance, once trailing silence reaches `endpointing_ms`. VAD scores the same chunks the ASR transcribes, so `text` in that response already covers the speech.

Streams without `endpointing_ms` keep the old response shape.

`GET /v1/realtime?intent=transcription` (WebSocket) serves an OpenAI Realtime GA transcription session, so Realtime clients can use Yuwp as a local speech-to-text backend:

- Client events: `session.update` (`session.type: "transcription"`), `input_audio_buffer.append` (base64 PCM16 mono, 24 kHz by default or `audio/pcm` rate 16000), `input_audio_buffer.commit`, `input_audio_buffer.clear`.
- Server events: `session.created/updated`, `input_audio_buffer.speech_started/speech_stopped/committed/cleared`, `conversation.item.input_audio_transcription.delta/completed/failed`, and `error`.
- `turn_detection: {type: "server_vad"}` (the default; `threshold`, `prefix_padding_ms`, `silence_duration_ms`) cuts items with live Silero VAD after a fixed silence; `turn_detection: null` means manual commit. Server VAD needs live VAD (`--disable-vad` turns it off).
- `turn_detection: {type: "semantic_vad", eagerness: "low"|"medium"|"high"|"auto"}` (default `auto`, same as `medium`) ends a turn when the speaker sounds finished, so a finished sentence commits within a few hundred ms and a thinking pause waits longer. Silero still detects speech start (threshold 0.5, 300 ms prefix padding). Once silence reaches the gate, the native [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) model scores the whole turn so far (its last 8 s, padding and trailing silence included). Each score P(complete) sets how much silence the turn needs: $g + (T - g)(1 - P)^{\gamma}$, with gate $g$ and maximum $T$. A sure turn (P near 1) commits at the gate, an unsure one waits up to $T$. Each re-score replaces the previous requirement, so a later, surer score can shorten the wait and a less sure one can extend it. The turn commits at the first frame whose silence reaches the requirement, or at $T$. A failed score leaves the requirement as it was (none yet: wait for $T$). Speech that resumes clears the requirement, and the next pause scores the whole turn again. Silence is measured in 36 ms Silero frames from the end of the last speech-like frame, so each time lands on the first frame reaching it. `speech_stopped.audio_end_ms` is the commit point, and the item's audio runs up to it, as with server VAD. Decisions follow the audio timeline, not the wall clock, so a replay faster than real time cuts at the same places.

  | `eagerness` | Gate $g$ | $\gamma$ | Re-score every | Maximum $T$ |
  | :-- | --: | --: | --: | --: |
  | `low` | 1008 ms | 0.5 | never (once per pause) | 8 s |
  | `medium` / `auto` | 1008 ms | 0.5 | 144 ms | 4 s |
  | `high` | 216 ms | 0.5 | 504 ms | 2 s |

  Differences from OpenAI: the end-of-turn model listens to audio (prosody and phrasing), not to transcribed words. `threshold`, `prefix_padding_ms`, and `silence_duration_ms` are ignored under `semantic_vad`. The session echoes only `{type, eagerness}`, with eagerness as sent (or `auto`); there are no `create_response` / `interrupt_response` fields because transcription sessions have no responses. If Smart Turn did not load (or live VAD is off, or the server runs over stdio), `semantic_vad` gets `turn_detection_unavailable`. Smart Turn is weaker in Chinese than in English (about 90% vs 95% accuracy on its test set); a low score only means a longer wait, never a missed commit.
- Yuwp extension, opt-in: put `"yuwp.turn_detection.events"` in `session.include` (an array of strings or null). OpenAI's `item.input_audio_transcription.logprobs` is accepted but not acted on (transcripts carry no logprobs) and is not echoed; any other value gets `invalid_value`. The effective list is echoed in `session.created/updated`. Under `semantic_vad`, the session then also sends:
  - `input_audio_buffer.turn_pending` `{item_id, audio_end_ms, probability, max_wait_ms}` for each score after which the turn keeps waiting (the gate score and each re-score that doesn't commit on its own frame): `audio_end_ms` is the scored point on the audio timeline, `probability` is P(complete) to 3 decimals, and `max_wait_ms` is the remaining wait: the silence still needed under that score, rounded up to whole 36 ms frames, so it is the commit time if nothing intervenes. A later re-score or resumed speech can change it. A failed score sends nothing.
  - `input_audio_buffer.turn_resumed` `{item_id, audio_ms}` when speech resumes after a `turn_pending` in the same item; `audio_ms` is where it resumed.

  Otherwise a pending turn ends with the usual `speech_stopped` + `committed` (or `cleared`). A manual `input_audio_buffer.commit` during a pending turn sends only `committed`, as under `server_vad`. Without the opt-in, or under `server_vad`, neither event is sent.
- Each item streams append-only `delta` text while audio arrives. Deltas carry only words two consecutive decodes agree on, and the newest word is held back until the next one appears, so a rewritten word or a pause period is never sent. Chinese and Japanese stream per character; Thai, Lao, Khmer, and Burmese, written without spaces between words, stream only at phrase spaces, usually nothing until `completed`. `completed` carries the stop-time decode, with final punctuation, and may differ from the joined deltas.
- At most 8 sockets are open at once; more get a 503 before the upgrade.
- `audio.input.transcription.prompt` becomes the model's system context (dictionary hints such as `Vocabulary: Oppi, Yuwp`); `language` pins the language; `model` is echoed and, when it is an installed Yuwp model id, picks each item's stop-pass model (see [Choosing a model](#choosing-a-model)).

Plain batch transcription uses VAD for short files and energy boundaries for files longer than 120 seconds. Subtitles use VAD boundaries at any length when available, then cut audio to at most 30 seconds **before** ASR. Each clip is transcribed and aligned with its own text. If VAD cannot load, subtitles use capped energy cuts. Supplying `text` with an HTTP subtitle request instead distributes that supplied text across clips approximately; it does not run ASR or guarantee word-level placement. Pass `language` for mixed-script text or all-Kanji Japanese, where the script alone does not identify the language.

### Batch models and Nemotron 3.5 Transcribe

A server has two model roles. `--model` is the live model for dictation and realtime sessions; it must stream (Qwen3-ASR or R2T2, or Cohere Transcribe 2 with `YUWP_EXPERIMENTAL_LIVE_COHERE=1`). `--batch-model` (default: the live model) serves `/v1/audio/transcriptions`, subtitles, and the stop-time final pass of dictation sessions. It can be any batch-capable family, including NVIDIA's offline [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) (30B-A4B speech LM: speech and Sortformer speaker experts, Nemotron-H Mamba/attention/MoE decoder), run natively in Swift/MLX. Yuwp loads the MLX 4-bit export [`nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit`](https://huggingface.co/nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit) (about 19 GB on disk, 20–23 GB peak):

```bash
hf download nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit
yuwp-asr transcribe meeting.m4a --model nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit
yuwp-asr serve --transport http --port 7940 \
  --model <qwen3-asr-dir> --batch-model <nemotron-dir> --aligner-model <forced-aligner-dir>
```

Nemotron uses NVIDIA's verbatim ASR prompt with greedy decoding, thinking off, and the model card's generation-loop guardrail. Stream `contextual_strings` and the realtime `prompt` reach its final pass as NVIDIA's "Context terms:" prompt. Without `language` the prompt says "Language: as spoken"; a request `language` (`zh`, `Japanese`, ...) names the language instead. That reduces, but does not stop, the 4-bit model's habit of answering some Mandarin clips with an English translation, so pass it for Chinese.

Nemotron's own word timestamps come from its CTC timestamp head, which quantized exports drop. Fetch only the head from NVIDIA's BF16 checkpoint (HTTP range reads, about 200 MB, hashes pinned) into a `ctc_timestamp/` sidecar next to the weights:

```bash
scripts/fetch_nemotron_timestamp_head.py --model-dir <nemotron-dir>
```

With the sidecar, the batch role reports `native_timestamps: true`, and subtitles and word timings use the head by default. The head reuses the encoder pass that produced the transcript and force-aligns that transcript to its CTC frames (40 ms). Chinese and Japanese are timed per character, other languages per word. Alignment follows NeMo's `MultiSpeakerSOTWordTimestampAligner` in its no-speaker mode and matches it word for word. A request field `timestamp_source=native|aligner` picks the timing (json, verbose_json, srt and vtt only). `aligner` needs `--aligner-model`; `native` needs the sidecar, otherwise the 400 names `timestamp_source`. `GET /v1/info` reports the default as `timestamp_source`, and `yuwp-asr transcribe` takes `--timestamp-source` (or `--no-timestamps`, which skips word timing and the aligner).

Batch requests can also set `speaker_labels=true` (transcript with `<spk:N>` tags, IDs local to each chunk) or `translate_to=<language>`, with `response_format` `json` or `text`. A batch model that lacks the capability returns a 400 whose `param` names the field. `GET /v1/info` reports `roles.live` and `roles.batch` with each model's family and capabilities.

[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) is a second optional batch-role family: a 2B FastConformer encoder with a Transformer decoder that transcribes the 14 languages `ar de el en es fr it ja ko nl pl pt vi zh` and detects the language when none is given. It is offline only (`streaming: none`), so it cannot be the live model. [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (`cohere-transcribe-2-nano`, 450M: a 24-block, 768-wide encoder and a 4-layer decoder) is the same family with the same languages, prompt, tokenizer and timing heads; everything below applies to both, and Yuwp reads each checkpoint's shape from its `config.json`. Yuwp loads the official snapshot as published, and splits audio longer than 35 s at quiet points rather than truncating it. It has no prompt context and no speaker tags, so `speaker_labels` and `translate_to` are its 400s. Its word times come from the checkpoint's own two heads, in the same encoder pass as the transcript (`nativeTimestamps`, so subtitles default to `timestamp_source=native`): a CTC head on encoder block 8 places each word on 80 ms frames, and a boundary head on block 24 (18 on Nano, as `alignment_head_config` declares) and the log-mel moves each start and end to the best 10 ms frame, as the official `align_word_timestamps` does. Chinese and Japanese are timed per decoder token. The official timer drops a word its alignment tokenizer has no labels for (standalone punctuation, or a character it lacks, such as 磁); Yuwp keeps that text on the next timed word (the last one, at the end) at the official times, so subtitles and word timings keep every character. A supplied transcript longer than one 35 s chunk is split across the chunks in proportion to their length. `timestamp_source=aligner` still selects the forced aligner. Decoding is greedy; `temperature` is not applied. Yuwp runs the dither-free front end that the checkpoint's NeMo lineage and our fp32 parity artifacts use, so on quiet clips the official `transformers` pipeline can differ in its last word or two.

### Word timestamps

`response_format=verbose_json` returns OpenAI's verbose transcription: `task`, `language` (ISO code, as in `json`), `duration`, `text`, `segments` (`id`, `start`, `end`, `text`: the subtitle cues), and `words` (`word`, `start`, `end`) when `timestamp_granularities[]=word` is sent. The field repeats (`segment`, `word`, or both; the name without `[]` works too); without it you get segments only. OpenAI's decoder statistics (`seek`, `tokens`, `avg_logprob`, ...) have no counterpart and are left out. Words come from the same timing as subtitles (the model's own head, or the forced aligner; `timestamp_source` applies), so a request without either gets the same 501 as `srt`. Each word is a token as it was timed, with its punctuation; a token with no span of its own rides with the nearer word. Cohere times Chinese and Japanese per token, so a word there can be several characters.

`response_format=vtt` with `timestamp_granularities[]=word` makes karaoke WebVTT: the usual cues, with an inline `<hh:mm:ss.ttt>` timestamp before each word after the first. In Chinese and Japanese each character gets its own timestamp: a token of several characters shares its time out evenly, and a `NOTE` block after the header says so. `timestamp_granularities` with any other format is a 400.

```bash
curl -sf http://127.0.0.1:7940/v1/audio/transcriptions -F file=@clip.wav -F model=cohere-transcribe-2 \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

### Choosing a model

Clients choose the model; the server never picks one by language.

- `POST /v1/audio/transcriptions` takes `model`: a Yuwp model id from the table below, its Hugging Face repo id, or an installed directory name. Without it the request runs on the batch role. Capability checks (`speaker_labels`, `translate_to`, `timestamp_source`) apply to the model that runs. A name that is not installed gets a 404 with `code: model_not_found`; a model that cannot transcribe files, or whose weights alone exceed the memory budget, gets a 400 with `code: model_not_supported`; one that fails to load gets a 500 with `type: server_error` and `code: model_load_failed`. The id `/v1/info` reports as `model_id` still means the batch role, even when an installed model answers to the same name. JSON responses carry `model`, and every format carries an `X-Yuwp-Model` header naming the model that ran.
- `GET /v1/models` lists the configured roles and every installed model: `id`, `object`, `created`, `owned_by`, `family`, `roles` (the roles it holds on this server), `capabilities` (`streaming`, `batch`, `context_hints`, `speaker_labels`, `translation`, `native_timestamps`, `approx_memory_gb`, and `languages` as ISO codes), `loaded`, `keep_loaded`, and `default` (the model a request without `model` runs on).
- A session can name its stop-pass model: `model` in the stream-create body, `transcription.model` in a realtime session, or `model` in a stdio `create`. An installed Yuwp model id that can transcribe files runs the stop-time final pass; live text and pause corrections stay on the configured models. Any other value, such as a repo id, keeps the configured model and is logged once. Text from a model the session chose replaces the live text, even when it is shorter. The HTTP and stdio stop payloads name in `batch_model` the model whose final pass produced the returned text; it is absent when the live text stood (the pass failed or returned nothing, or the configured R2T2 pass came back shorter than the live text). Realtime `completed` events carry no `batch_model`. When that model takes no prompt context (Cohere), the session's hints and realtime `prompt` reach only the live text, and create returns `context_applied: false`.
- `language` of `auto` or blank means no hint, the same as leaving it out.

| Id | Repo | Dictation |
| :-- | :-- | :-: |
| `qwen3-asr-0.6b` | `mlx-community/Qwen3-ASR-0.6B-4bit` | yes |
| `qwen3-asr-0.6b-bf16` | `mlx-community/Qwen3-ASR-0.6B-bf16` | yes |
| `qwen3-asr-1.7b-4bit` | `mlx-community/Qwen3-ASR-1.7B-4bit` | yes |
| `qwen3-asr-1.7b` | `mlx-community/Qwen3-ASR-1.7B-bf16` | yes |
| `r2t2-8bit` | `mlx-community/Confucius4-R2T2-8bit` | yes |
| `r2t2-bf16` | `mlx-community/Confucius4-R2T2-bf16` | yes |
| `cohere-transcribe-2` | `CohereLabs/cohere-transcribe-2.0` | no |
| `cohere-transcribe-2-nano` | `CohereLabs/cohere-transcribe-2.0-nano` | no |
| `nemotron-3.5-transcribe` | `nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit` | no |

Yuwp looks for these in `~/Library/Application Support/Yuwp/models` and the Hugging Face cache (`$HF_HOME/hub`, `$HUGGINGFACE_HUB_CACHE`, `~/.cache/huggingface/hub`, then `~/Library/Caches/huggingface/hub`), and sees a newly downloaded one on the next request.

Memory: the live and batch models load at startup and stay loaded. Each `--keep-loaded <path-or-id>` (repeatable) loads in the background once the server is up, so dictation starts at once, and then stays loaded; `/v1/models` shows it `loaded: false` until then. A keep-loaded model that cannot be found or loaded is logged and skipped. Any other model a request or session names loads on first use. Before it loads, idle on-demand models are evicted, least recently used first, until the new weights fit `--model-memory-budget <GB>` (default 60% of RAM). Kept models count against the budget but load even beyond it. A model a request is still using is never evicted or loaded twice, so the weights can exceed the budget only while requests use different on-demand models at once; the log says so. `GET /v1/info` adds `roles.live.id` and `roles.batch.id`, `model_memory_budget_gb`, `keep_loaded` (ids), and `memory` (MLX `active_bytes`, `cache_bytes`, `peak_bytes`, `cache_limit_bytes`).

```bash
yuwp-asr serve --transport http --port 7940 --model <r2t2-dir> --batch-model <r2t2-dir> \
  --keep-loaded cohere-transcribe-2
curl -sf http://127.0.0.1:7940/v1/models | jq '.data[] | {id, loaded, keep_loaded}'
curl -sf http://127.0.0.1:7940/v1/audio/transcriptions -F file=@clip.wav -F model=cohere-transcribe-2
```

In the app, Settings → Transcription → Models lists the models on this Mac. The dictation model is always in memory; tick "Keep in memory" for another to load it with the server. Cohere Transcribe 2 and Nano download there from the official CohereLabs repos; a download never changes the dictation model, and batch-only models never appear in the dictation picker.

`--batch-chunking automatic|vad|energy` affects batch jobs, not live streaming. Explicit `vad` falls back to energy if batch VAD cannot load. The legacy `--disable-vad` flag also turns off streaming VAD. `GET /v1/info` reports the requested batch mode, the plain-transcription resolution, and whether batch VAD is available. Subtitle JSON with `debug=true` shows the actual subtitle chunk boundaries.

TTS HTTP server:

```bash
.build/out/Products/Release/yuwp-tts serve --transport http --model <qwen3-tts-model-dir> --host 127.0.0.1 --port 7937
curl -sf http://127.0.0.1:7937/v1/info | jq .
```

```bash
.build/out/Products/Release/yuwp-tts --model <qwen3-tts-model-dir> --text "Hello from Yuwp" --out /tmp/hello.wav
/Applications/Yuwp.app/Contents/MacOS/yuwp-tts --model <qwen3-tts-model-dir> --text "Hello from Yuwp" --out /tmp/hello.wav
```

`POST /v1/audio/speech` returns a WAV. `POST /v1/audio/speech/stream` returns NDJSON events (`metadata`, `audio`, `done`, `error`) with base64-encoded `pcm_s16le` chunks.

`GET /v1/info` reports MLX GPU memory as `memory`: `active_bytes` (live arrays, mostly the weights), `cache_bytes` (freed buffers MLX keeps for reuse), `peak_bytes`, and `cache_limit_bytes`. Every HTTP server backend (Qwen3-TTS, AuK, Drama 3) caps that cache at 2 GB during a request and empties it when no request is running or waiting, so an idle server's footprint stays near its weights. `scripts/tts_memory_soak.ts` sends requests of varied length to a spare server (default: Drama 3 8-bit on port 7948) and fails if the idle footprint grows.

Every `serve` backend also speaks the OpenAI-compatible streaming wire: `POST /v1/audio/speech` with `{"input", "voice", "response_format": "pcm", "stream_format": "audio"}` streams chunked raw PCM16 mono at 24 kHz (`audio/pcm`) as it is generated; Drama 3's 44.1 kHz audio is resampled. Input and voice errors are `{"error": {"message", "type", "param"}}` with a 4xx before any audio; a failure after audio started ends the body without its terminating chunk. `GET /v1/audio/voices` lists the saved voices the loaded model can speak as `{"voices": [{"id", "name", "language"?, "description"?}]}`.

### AuK-Flash and AuK Base (expressive create / clone / edit)

Qwen3-TTS stays the ordinary low-latency default. `yuwp-tts` can also load a native Swift/MLX port of [AuK](https://github.com/Tencent-Hunyuan/AuK): **AuK-Flash** (fixed 4 steps, CFG off, sway off) or **AuK Base** (default `nfe=32`, `cfg=2.0`, `sway=-1.0`). One process loads one model directory; the backend is detected from that directory (`GET /v1/info` reports `backend` `auk-flash` or `auk-base` plus `variant` and the active sampling defaults). Runtime inference does not use Python.

Convert official PyTorch weights once. `--thinker-src` may be Qwen2.5-Omni-3B or an already-converted mlx directory (Base can reuse Flash's thinker):

```bash
.build/out/Products/Release/yuwp-tts convert-auk \
  --src "$HOME/Library/Application Support/Yuwp/models/AuK-Flash" \
  --thinker-src "$HOME/Library/Application Support/Yuwp/models/Qwen2.5-Omni-3B" \
  --out "$HOME/Library/Application Support/Yuwp/models/auk-flash-mlx"

.build/out/Products/Release/yuwp-tts convert-auk \
  --src "$HOME/Library/Application Support/Yuwp/models/AuK" \
  --thinker-src "$HOME/Library/Application Support/Yuwp/models/auk-flash-mlx" \
  --out "$HOME/Library/Application Support/Yuwp/models/auk-base-mlx"
```

Instruct TTS needs `--gen-seconds`. Pass `--ref-audio` for voice cloning or source-audio editing. Base accepts `--nfe --cfg --sway` (ignored on Flash):

```bash
.build/out/Products/Release/yuwp-tts \
  --model "$HOME/Library/Application Support/Yuwp/models/auk-flash-mlx" \
  --instruction "Say the following with the same voice: 'Hello from Yuwp.'" \
  --ref-audio ref_24k.wav \
  --gen-seconds 4 \
  --out /tmp/auk.wav
```

`POST /v1/audio/speech/stream` is honest about latency: for multi-chunk TTS it emits the first playable PCM `audio` event before later chunks generate. A short single utterance may still be one full latent/VAE decode — that is not incremental streaming. NDJSON events are `metadata` (format `pcm_s16le`, `encoding` `base64`, `backend`, `variant`), then `audio` (`chunk`, `samples`, `seconds`, `elapsed_seconds`, `audio`), then `done` (`first_audio_seconds`, `audio_duration_seconds`, `wall_seconds`, `chunks`). Errors are `event=error`.

Long-form **auto-chunk is TTS only**. It preserves sentence boundaries, keeps the same voice/style wrapper on each chunk, and inserts 200 ms of silence between chunks (`--chunk-pause-ms`, `chunk_pause_ms`, or `inter_chunk_pause_seconds`). It runs when `task`/`mode` is `tts`, when `input` is speak-text and `instruction` is voice/style, or when the instruction matches official zero-shot/instruct templates so only the target text is split. Existing-audio edit / enhancement / separation stays a single instruction plus source audio. Requesting auto-chunk on those tasks returns a structured HTTP 400 (`code=auto_chunk_unsupported`) with explicit options rather than splitting the source.

Cookbook-style edits (content replace, pitch/volume/emotion, enhancement, separation) are representable on the same path. **Verified** vs **representable**: content replace and a non-content transform are checked with ASR / pitch-cents / dB in `results/` when weights are present; lyric editing is representable but not claimed verified (upstream Base/Flash/torch also fail the cookbook "rear view" → "like you" case).

### Fish Audio Drama 3 (expressive multi-speaker TTS)

`yuwp-tts` runs a native Swift/MLX port of [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3): a 35B-A3B Qwen3.5-MoE backbone, a 13-layer codebook tower, and the 44.1 kHz Fish codec. Convert the official checkpoint once. The converter dequantizes the block-FP8 experts, reads `codec.pth` without Python, and can quantize to 8 or 4 bits:

```bash
hf download fishaudio/drama-3
.build/out/Products/Release/yuwp-tts convert-drama3 \
  --src ~/.cache/huggingface/hub/models--fishaudio--drama-3/snapshots/<rev> \
  --out "$HOME/Library/Application Support/Yuwp/models/drama3-mlx-8bit" --bits 8

.build/out/Products/Release/yuwp-tts \
  --model "$HOME/Library/Application Support/Yuwp/models/drama3-mlx-8bit" \
  --text "[sighs] Fine. If we miss it, it's on you. [laughs] Well, maybe that's fair." \
  --ref-audio ref.wav --ref-text "Transcript of ref.wav." \
  --out /tmp/drama3.wav
```

`--ref-audio`/`--ref-text` are optional (voice clone). Repeat the pair to cast a scene: pair *i* voices `<|speaker:i|>`, so a narrator plus four characters takes five pairs. Without references the model picks its own voices. Inline tags such as `[laughs]` and `<|speaker:N|>` (0–15) go in `--text`. Sampling defaults match upstream: `--temperature 1.0 --top-p 0.9 --top-k 30`; `--max-tokens` caps frames (21.5 frames per second of audio). `--stream` decodes as frames arrive (first audio after about four frames, then `--streaming-interval`, default 0.2 s) using the same `StreamingWAVWriter` path as Qwen3-TTS.

`serve` loads Drama 3 over HTTP only. Run it on its own port next to the Qwen3-TTS server:

```bash
.build/out/Products/Release/yuwp-tts serve --transport http --port 7938 \
  --model "$HOME/Library/Application Support/Yuwp/models/drama3-mlx-8bit" --voice elena
```

Voices come from the shared voice library (`/v1/voices`, the same one the Qwen3-TTS server writes). A voice is usable when it has reference audio and its transcript; every Qwen VoiceDesign voice gets one from its preview. `POST /v1/audio/speech` (WAV) and `/v1/audio/speech/stream` (NDJSON `metadata`/`audio`/`done`/`error`, 44.1 kHz `pcm_s16le`) take `input` plus either `voice` or `voices`: voice *i* of `voices` speaks `<|speaker:i|>`. Without either, `--voice` is the default. Scripts longer than 900 characters are generated in sentence-aligned chunks that each reopen with the active speaker tag; shorter scripts are sent verbatim, line breaks included. Encoded reference clips are cached until the voice record changes.

Mac Studio M3 Ultra, one sentence (ASR transcript matched the input on every run):

| Weights | Disk | Frames/s | Real-time factor |
| --- | ---: | ---: | ---: |
| bf16 | 68 GB | 21–29 | ~1.0–1.3× |
| 8-bit | 38 GB | 35–37 | ~1.7× |
| 4-bit | 22 GB | ~54 | ~2.5× |

The weights use the Fish Audio Research License; check it before anything beyond personal use.

### YuE2 music (CLI only)

`yuwp-music` runs a native Swift/MLX port of [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B): style tags and lyrics in, a 48 kHz stereo song out. YuE2 first writes an ABC score (melody, plus chords in `full` mode), generates 25 Hz semantic codec ids from it, solves acoustic latents with midpoint flow matching, and decodes them with the Oobleck VAE. It loads the converted [`vanch007/mlx-Yue2-3B`](https://huggingface.co/vanch007/mlx-Yue2-3B) layout (`ar-bf16`, `ar-8bit`, `nar-bf16`, `qwen.tiktoken`, `vae/`). `--precision 8bit|4bit|bf16` picks the token-generation weights (default 8-bit); without an `ar-4bit` file, 4-bit quantizes the bf16 weights at load. Flow matching always uses bf16. Runtime inference does not use Python.

```bash
hf download vanch007/mlx-Yue2-3B --local-dir ~/models/mlx-Yue2-3B
swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG --product yuwp-music

.build/out/Products/Release/yuwp-music generate --model ~/models/mlx-Yue2-3B \
  --style "Mandarin, 1990s Hong Kong TVB wuxia theme, male tenor lead vocal, erhu, guzheng, strings" \
  --lyrics-file lyrics.txt --out /tmp/song
```

Lyrics use section tags on their own lines (`[Verse]`, `[Chorus]`, …). `--mode full|melody|off` picks the score plan; `--abc-file` renders your own score instead. `--steps` sets flow-matching steps (default 32; 8 is about 4× faster on that stage). The output directory holds `audio.wav`, `score.abc`, `prefix.npy`, `semantic.npy`, `noise.npy`, `latent.npy` and `result.json`. `yuwp-music render --from <dir>` re-solves a saved song with other steps, and `decode` runs the VAE alone. Song length is up to the model (at most 360 s). Seeds are stable within `yuwp-music` but do not reproduce mlx-Yue's audio: its MLX version draws different samples from the same key.

Mac Studio M3 Ultra, one 4.4-minute instrumental: the same style, score, seed and 32 steps in each engine, 8-bit token weights. Each engine samples its own tokens, so lengths differ slightly (frames in brackets).

| Stage | mlx-Yue (Python MLX) | mlx-serve 26.10.2 (Zig) | `yuwp-music` |
| --- | ---: | ---: | ---: |
| Semantic tokens | 98.8 tok/s | 136.5 tok/s | **180.9 tok/s** |
| Flow matching, 32 steps | 139.6 s (6683) | 123.4 s (6607) | **121.1 s** (6497) |
| VAE decode | 5.4 s | 7.8 s | **2.1 s** |
| End to end | 212.8 s | 181.6 s | **160.0 s** |

mlx-serve and `yuwp-music` are even on flow matching once length is accounted for (both run bf16 MLX attention over the whole chunk; mlx-Yue is about 10% slower). The gap is token generation, where `yuwp-music` keeps sampling on the GPU and queues the next step before reading the current token back. mlx-serve's end-to-end excludes model load (already resident); the other two include it. Method and raw numbers: [`benchmarks/`](benchmarks/README.md#yue2-music), [`yue2-tvb-m3u.json`](benchmarks/fixtures/yue2-tvb-m3u.json). 4-bit token weights reach 261 tok/s.

On the same tokens and noise, latents match mlx-Yue at 37 dB SNR (cosine 0.9999) and VAE audio at 124 dB. YuE2 weights are CC BY-NC 4.0: personal and research use only.

## Development

```bash
swift build
swift test
scripts/build.sh
scripts/run.sh
```

To work on Settings beside the installed app, run the raw build with `YUWP_SETTINGS_PREVIEW=1`. It opens Settings without starting `yuwp-asr`, the hotkey, the event tap, permission prompts or onboarding, and reads and writes the `Yuwp` defaults domain instead of the installed app's:

```bash
scripts/build.sh release
YUWP_SETTINGS_PREVIEW=1 YUWP_SETTINGS_INITIAL_SECTION=transcription .build/out/Products/Release/Yuwp
```

Add `YUWP_SETTINGS_SNAPSHOT_PATH=/tmp/settings.png` to save a PNG of the window and quit.

Swift 6.4 SwiftPM uses Swift Build. Binaries land in `.build/out/Products/{Debug,Release}`, including `Sparkle.framework`. Packaging scripts prefer that copy (`swift build --show-bin-path`) and fall back to `.build/artifacts/sparkle/...`. Fresh machines need `xcodebuild -downloadComponent MetalToolchain` before `swift build` can compile mlx-swift Metal sources.

## Benchmarks

Same macOS 27.0 (26A428). Reproduce with `uv run benchmarks/cli.py asr headline`. Numbers: [`benchmarks/fixtures/public-jfk.json`](benchmarks/fixtures/public-jfk.json).

Dictation is 100 ms stdio packets on [`jfk.wav`](Tests/fixtures/jfk.wav) (11 s). First text is energy onset (0.30 s of leading quiet) to the first nonempty partial. Stop → final is the stop request to the final transcript. Transcribe is `yuwp-asr transcribe` wall time on the same clip.

Cloud streaming scores such as Meta Muse Voice Transcribe (~0.16 s to final on [Artificial Analysis](https://artificialanalysis.ai), 1 Sep 2026) start at **end of speech**. That is stop → final, not first text while you are still talking. An 80 ms ingest chunk is how often audio is sent, not time-to-first-text.

M3U is a Mac Studio (M3 Ultra, 512 GB). M4P is a Mac mini (M4 Pro, 64 GB).

| Model | First M3U | First M4P | Stop M3U | Stop M4P | Transcribe M3U | Transcribe M4P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B 4-bit | 620 ms | 1210 ms | 94 ms | 176 ms | 1.18 s | 0.71 s |
| 0.6B bf16 | 618 ms | 1247 ms | 132 ms | 247 ms | 1.25 s | 0.84 s |
| 1.7B 4-bit | 625 ms | 1274 ms | 150 ms | 323 ms | 1.23 s | 0.90 s |
| 1.7B bf16 | 644 ms | 1375 ms | 181 ms | 383 ms | 1.55 s | 1.33 s |

On a mixed-speech Silero-onset canary, M3U 1.7B bf16 first text is 505 ms.

**Speak**, Qwen3-TTS 1.7B CustomVoice on M3U: 2.05 s to generate 4.16 s of audio.

### R2T2

Optional Settings model. The 8-bit weights are `mlx-community/Confucius4-R2T2-8bit`: 8-bit affine (group 64) on the language model, bf16 on the audio encoder, not FP8. Settings also offers unquantized bf16 (4.08 GB).

Same headline clocks as the Qwen table, Mac Studio M3 Ultra, macOS 27.2 (26B5091g). Mini R2T2 numbers are not measured. Reproduce with `uv run benchmarks/cli.py asr headline --skip-batch --skip-tts --asr-model LABEL=PATH`. Numbers: [`benchmarks/fixtures/public-jfk-r2t2.json`](benchmarks/fixtures/public-jfk-r2t2.json).

| Model | First M3U | Stop M3U | Transcribe M3U |
| --- | ---: | ---: | ---: |
| R2T2 8-bit | 990 ms | 171 ms | 0.86 s |
| R2T2 bf16 | 939 ms | 206 ms | 1.03 s |

R2T2 commits append-only text every 160 ms and holds one trailing token, so this first-text clock is later than Qwen's rollback/preview path. After the first commit it stays inside the chunk: on `jfk.wav`, Silero speech onset to first text is 800 ms; speech-active 160 ms chunks take 47 ms median and 60 ms p99. Stop → final on that 11 s clip is 171 ms and includes the short-session stop batch. Stream vs batch WER is 0 on `jfk.wav` and `asr_zh.wav`.

Official [Confucius4-R2T2](https://github.com/netease-youdao/Confucius4-R2T2) publishes dataset WER/CER and 200–600 ms average streaming latency (retrospective chunk-wise mean fuzzy latency) for CUDA vLLM / llama.cpp. They do not publish Apple Silicon numbers. That Python path needs NVIDIA CUDA and does not run on this Mac. The table above is Yuwp's MLX Swift port, not a same-hardware comparison with vLLM.

### Nemotron 3.5 Transcribe (batch)

M3U, `--batch-model` with the 4-bit export. The dev set has 27 clips: 12 LibriSpeech test-clean, 9 AMI, and 6 diagnostics. Wall/audio is the median over warm HTTP requests. mlx-audio is the Python reference at commit `92decb7` with the same verbatim prompt. The Qwen3 and R2T2 rows use the default chunking.

| System | LibriSpeech WER | AMI WER | Wall/audio |
| --- | ---: | ---: | ---: |
| Nemotron, whole clip (`--batch-chunking energy`) | 3.05% | 5.46% | 0.045 |
| Nemotron, default chunking | 2.15% | 6.40% | 0.051 |
| mlx-audio Nemotron, whole clip | 2.69% | 5.65% | 0.043 |
| Qwen3-ASR 1.7B bf16 | 1.97% | 12.99% | 0.036 |
| R2T2 8-bit | 3.23% | 15.07% | 0.025 |

Given identical log-mels and MLX's own `mlx.metallib`, the Swift port matches mlx-audio bit for bit through every stage and every generated token, including a 180 s clip with five encoder windows and speaker-cache compression. Yuwp's SwiftPM-built Metal kernels differ from the wheel's at bf16-ulp level, so 9 of 27 whole-clip transcripts change a near-tied word or punctuation mark. With the weights in page cache, the model loads in 1.5–4.5 s.

### Cohere Transcribe 2 vs R2T2 (batch)

M3U. One process per clip through `yuwp-asr transcribe --format json --timestamp-source none`, so no forced aligner loads and every clock and both memory figures belong to the batch model alone. Inference speed is `audio / processingTime` from the CLI's own JSON, the model pass without process start or load (higher is faster); cold wall/audio is `/usr/bin/time` wall over audio for that same process, which adds start, model load and audio decode (lower is faster). Peak memory is `/usr/bin/time`'s peak memory footprint, which also counts MLX's GPU buffers, next to the maximum resident set size. Load is the second of two runs on half a second of silence with the weights in page cache. All numbers were measured while the 1-minute load average stayed below 6. Reproduce both sets with `scripts/cohere_asr_bench.py` (`--corpus librispeech`, `--corpus samples`); it passes `--timestamp-source none`, fails any clip whose JSON still carries word timings, and contrasts one timed run per set to log the aligner's footprint.

| Model | English WER, 50 clips | Inference speed | Cold wall/audio | Peak memory | Load |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2 bf16 | 1.54% | 32.2× | 0.080 | 4.8 GiB footprint, 4.0 GiB RSS | 0.31 s |
| R2T2 8-bit | 2.03% | 34.2× | 0.089 | 5.3 GiB footprint, 2.4 GiB RSS | 0.34 s |

The 50 English clips are LibriSpeech test-clean (38 speakers, 2–26 s), scored after upper-casing, dropping punctuation and collapsing whitespace, identically for both models; these are this Mac's numbers, not the vendor's. On the 28 FLEURS clips in Cohere's own snapshot (two per language across its 14 languages) each model got the language prompt its own tokenizer reads: Cohere the two-letter code its native `<|lang|>` tokens take, R2T2 the English language name Yuwp's own language setting sends (`Chinese`, `Japanese`, …), which makes its prompt `language Chinese<asr_text>`. That matters because the Qwen3 tokenizer family maps only `en`/`english` and pastes anything else into the prompt verbatim, so the bare codes R2T2 used to receive were malformed prompts on 13 of the 14 languages. Cohere's mean per-language error rate is 12.7% against R2T2's 17.9%: better in 11 languages, worse in Korean, tied in German and English. Handing R2T2 the bare codes again gives a 17.1% mean, under a point away, because the prompt form mostly changes formatting — spelled-out numerals on Chinese and Polish clips — rather than how much of the speech it gets right.

| Language | Cohere | R2T2 |
| --- | ---: | ---: |
| Arabic | 7.4% | 11.1% |
| Chinese | 21.4% | 26.2% |
| Dutch | 2.3% | 11.5% |
| English | 7.9% | 7.9% |
| French | 6.2% | 14.8% |
| German | 8.5% | 8.5% |
| Greek | 10.3% | 28.2% |
| Italian | 0.0% | 4.8% |
| Japanese | 4.0% | 7.9% |
| Korean | 35.9% | 33.3% |
| Polish | 9.5% | 20.6% |
| Portuguese | 52.4% | 57.1% |
| Spanish | 2.8% | 4.2% |
| Vietnamese | 9.0% | 14.9% |
| Mean of 14 languages | 12.7% | 17.9% |

Chinese and Japanese are character error rates; the other twelve are word error rates. The peak-memory column is the English set: on the FLEURS clips R2T2 reaches 8.7 GiB of peak footprint on one 25 s Greek clip, the same in both runs.

### Cohere Transcribe 2 (experimental live)

Cohere (2B or Nano) is batch-only unless `YUWP_EXPERIMENTAL_LIVE_COHERE=1` is set for `yuwp-asr`; that switch is the only way to load it as `--model`, and `/v1/info` then reports `decode_mode: windowRedecode`; the family's own capabilities stay `streaming: none`. The live path is affordable because one pass is cheap at a short window — the encoder has a floor near 35 ms and the decoder is paid per generated token, not per audio frame — while a full utterance is not (see the table below). Each 160 ms step re-encodes the last two seconds of audio — the FastConformer has no cache, so no encoder frame survives the next step — decodes that window's transcript from the prompt, and commits only the text two consecutive decodes agree on, holding one word (one character for Chinese and Japanese) back. A commit re-bases the window at the committed boundary plus 0.8 s of context, so a step costs a window, not the utterance. The boundary is where the checkpoint's own word timing heads (the ones subtitles use) place the end of the committed text in that window; inside a Chinese or Japanese token the commit split, it is the committed characters' share of the token. At the cap the window commits everything except the held-back unit, which stays on screen and the next decode confirms. Timing keeps that forced commit to new text: when the decode no longer anchors on committed words, the units it places before the middle of the last committed word are skipped, and a held unit whose audio the re-based window would cut (a pause after it) is committed instead of lost. Committed words carry their times on the session clock, per word or, for Chinese and Japanese, per decoder token as the official splitter does: stream feed responses and stdio responses add `words: [{word, start, end}]` with the words committed since the previous response (other families never send the field, and the final response, whose text is the stop pass, has none). Chinese and Japanese agree on characters, each character carrying its own punctuation, and an unhinted session picks its script from the first window that holds half a second of speech instead of from a short window's guess; a language hint, as a code (`ja-JP`) or a name (`Japanese`), reaches the prompt token on every live step. Nothing commits before the window holds 0.5 s of speech, because a window that short transcribes room tone into "Yeah." and a second decode repeats it; until then the text is a preview. A pause commits nothing, and once its window holds no speech it decodes nothing: the steps that still contain the clip's tail cost one pass each, the rest are free.

M3U, the clocks of the tables above: `benchmarks/cli.py asr headline` for first text (100 ms stdio packets, energy onset 0.30 s) and stop → final; `asr-stream-test` for speech-active 160 ms chunk compute, first committed word and stream-vs-batch error. "First committed word" is the end of the 160 ms chunk that commits it, measured from Silero's speech onset (0.32 s on `jfk.wav`) — the same clock as R2T2's row, not `headline`'s energy-onset dictation clock. The partials before it are previews the next decodes may replace. Committed is not final: at stop the batch role replaces the whole transcript with one full-audio pass, which can rewrite words the live path had committed (`--disable-batch-retranscribe` skips that pass and leaves the live transcript). Stream vs batch therefore scores the transcript as it stands before the stop pass; for Cohere, whose stop pass is the batch decode itself, that is the only stream-vs-batch number that is not the batch output.

| Model | First text | First committed word | Stop → final | Speech-active chunk median / p99 | Stream vs batch WER jfk / asr_zh, before the stop pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2 bf16, opt-in live | 194 ms | 640 ms | 248 ms | 63 / 76 ms | 0 / 0 |
| R2T2 8-bit | 936 ms | 800 ms | 203 ms | 41 / 69 ms | 0 / 0 |

R2T2's first text is already its committed text (append-only, no preview) and it commits its first word 800 ms after Silero's speech onset on `jfk.wav`, at 1.12 s of audio; Cohere commits "And" 640 ms after it, at 0.96 s. Cohere's earlier partial is a preview the next decodes may replace, and in `headline`'s wall-clock dictation its first text lands 194 ms after the energy onset. The R2T2 row is the control on the same `yuwp-asr` binary as Cohere's dictation cells; its pre-stop-pass transcript equals the batch text on both clips, so its 0 / 0 is measured before the stop pass, not inherited from the final one. Cohere's chunk compute and stream-vs-batch cells are `asr-stream-test` on a release build with the machine otherwise idle (1-minute load average under 3). Its live transcript of `jfk.wav` now has the batch pass's 22 words in order — only punctuation and case differ — and `asr_zh.wav` matches exactly. Placing the boundary by the share of units decoded, as Yuwp did before, re-committed context words at the cap instead ("fellow fellow Ask Ask Ask Not what What…", WER 0.27). On the ten clips below (the two fixtures above, `asr_en.wav`, `asr_en_long.wav`, and the snapshot's own en, zh and ja test clips), each scored against its batch pass before the stop pass:

| Clips | Boundary by unit share | Boundary by the timing heads |
| --- | ---: | ---: |
| English, 5 clips, 178 words: WER | 0.270 | 0.045 |
| Chinese, 3 clips, 109 characters: CER | 0.339 | 0.174 |
| Japanese, 2 clips, 130 characters: CER | 0.162 | 0.077 |
| Speech-active step, all 10 clips: median / p95 | 64.8 / 85.3 ms | 67.2 / 85.5 ms |

What remains is recognition from a 2 s window, not the boundary: "obscenity in and fiscal" for "Obscenity Initiative in fiscal", names spelled out in Chinese characters ("巴拉斯巴拉念" for "玛拉·巴拉斯·巴拉曼尼森"), "時期判定" for "磁気判定". The stop pass repairs them. The heads run only on a step that commits or reaches the cap, 258 of the 875 decoded steps: there they cost 1.7 ms median and 2.1 ms p95, 1.0% and 1.3% of the 160 ms cadence (2.3% of that step's own compute); over every decoded step the median is 0.02 ms.

Nano runs the same live path with `--model` set to its snapshot (`/v1/info` reports `decode_mode: windowRedecode`, and feed responses carry `words`). First measurements on the same ten clips, each against Nano's own batch pass, with the 2B as a same-session control that reproduced the table's error rates exactly; the machine was not idle (1-minute load average 14–22), so read the step times as a ratio, not absolutes:

| Clips, before the stop pass | Nano | 2B (control) |
| --- | ---: | ---: |
| English, 5 clips, 178 words: WER / CER | 0.045 / 0.030 | 0.045 / 0.030 |
| Chinese, 3 clips: CER | 0.250 | 0.174 |
| Japanese, 2 clips: CER | 0.120 | 0.077 |
| Speech-active step, all 10 clips: median / p95 / p99 | 34.5 / 50.9 / 61.6 ms | 75.1 / 96.4 / 108.2 ms |

Nano's English error is the 2B's in total but not in kind: on `jfk.wav` a window decodes "what you your country", one inserted word the stop pass removes. Its Chinese and Japanese errors are the same window recognition errors as the 2B's, more of them.

Agreement is a burst, not a drizzle: on `jfk.wav` a step commits 0.39 words on average and 36 of the 46 speech-active steps commit nothing.

One step of the live path over a warm process, bf16, this Mac: encoder + decoder + prompt prefill, no IPC. The encoder has a floor of about 35 ms — 48 layers, a little over 0.6 ms each, whatever the window holds — and grows slowly with frames (13 frames at 1 s is 35 ms, 375 at 30 s is 136 ms); the decoder costs about 3.6 ms per generated token, so it, not the encoder, makes a long window expensive.

| Window | Encoder frames | Tokens decoded | Encoder | Decoder | One pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 s | 13 | 3 | 35 ms | 11 ms | 51 ms |
| 2 s | 25 | 7 | 43 ms | 25 ms | 74 ms |
| 4 s | 50 | 9 | 49 ms | 32 ms | 87 ms |
| 6 s | 75 | 11 | 61 ms | 39 ms | 105 ms |
| 10 s | 125 | 26 | 67 ms | 93 ms | 166 ms |
| 30 s | 375 | 69 | 136 ms | 269 ms | 413 ms |

At the 160 ms cadence the live session's steps stay inside it: median 61 ms and p99 70 ms on `jfk.wav`, 76 and 89 ms on `asr_zh.wav`, with an encoder median of 41 ms and a decoder median of 16 ms on the English clip (30 ms on the Chinese one). The same steps on a machine at load average ~42 (another session's build) were 68 / 79 ms and 86 / 143 ms, so contention eats the headroom but not the cadence. A 2 s cap is what makes that hold; an unbounded window cannot (a 10 s window alone is 166 ms). A pause costs one pass per step only while its window still holds speech: after five seconds of room tone appended to `jfk.wav`, the nine steps that still contain the clip's tail cost 64 ms median and the other 25 run no pass at all (0.0 ms).

### Long-form subtitles: en, zh, ja

M3U. The test set has twelve CC BY YouTube recordings of 15 to 38 minutes, four per language: lectures, conversations, podcasts, panels. Each is scored against its human subtitle track; the dataset and scoring are described in [`benchmarks/fixtures/subtitle-multilingual`](benchmarks/fixtures/subtitle-multilingual/README.md). Every system uses default subtitle chunking (≤30 s clips) and no `language` hint. "In cue" is the share of matched words or characters whose start lies within 0.25 s of their human cue. Human cues are coarse and edited, so compare the rows with each other rather than treating the numbers as absolute accuracy.

| System | en WER | zh CER | ja CER | In cue en / zh / ja | Wall/audio | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron + native timestamps | 9.9% | 88.2% | 18.1% | 98.9 / 94.7 / 87.6% | 0.054–0.064 | 24 GiB |
| Nemotron + forced aligner | 9.9% | 88.2% | 18.1% | 98.8 / 94.9 / 87.4% | 0.063–0.084 | 26 GiB |
| Qwen3-ASR 1.7B bf16 + aligner | 6.4% | 20.3% | 16.1% | 98.6 / 97.3 / 87.5% | 0.044–0.048 | 10.5 GiB |
| R2T2 8-bit + aligner | 5.3% | 20.5% | 34.8% | 98.5 / 97.3 / 86.6% | 0.043–0.055 | 9–18 GiB |
| Cohere Transcribe 2 bf16 + aligner | 7.6% | 20.2% | 13.6% | 98.7 / 97.3 / 87.3% | 0.033–0.034 | 11 GiB |

Native timestamps time words as well as the forced aligner, with one model pass instead of two. Nemotron's error rates come from its transcripts, not the timing:

- **English:** it keeps the fillers that edited subtitles drop (191 of them against 1 for Qwen). NVIDIA's readable-text prompt brings its WER to 7.1%.
- **Chinese:** on two of four recordings, roughly half of the clips come back as English translations. On the other two it is within 1.6 points of Qwen.

Cohere never falls back to English on Chinese or Japanese audio, the failure behind Nemotron's 88% Chinese error: no zh or ja recording came back translated, and the largest share of mostly-Latin segments on any of them is 6 of 611, all of them names or loanwords inside the line (`ChatGPT的API`, `YouTube`). One clip, `zh-animal-thought-roundtable-1`, returned three Vietnamese segments out of 596 (`Đưa lão dậy.`); sending each recording's `language` code instead removes them, moves no corpus rate by more than 0.1 points (en 7.6%, zh 20.2%, ja 13.7%) and no single clip by more than half a point. Its English trails Qwen and R2T2 and leads Nemotron; its Japanese is the table's best. Chinese matches Qwen and R2T2 because the same roundtable dominates all three at 47–49%, a recording whose human track leaves much of the talk unsubtitled.

More scenarios: [`benchmarks/`](benchmarks/README.md).

## Privacy

Audio is processed on the Mac. Yuwp uses the network only to download models from Hugging Face when you choose one, to check GitHub for app updates (Sparkle), and to accept audio from your local network when you turn the transcription server on for it. Recording is off unless you enable **Save recordings**. Detailed diagnostic logging is off unless you turn it on in **Settings… → Advanced**; **Show Logs** there reveals `~/Library/Logs/yuwp-asr.log`.

## Acknowledgments

- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- [Confucius4-R2T2](https://github.com/netease-youdao/Confucius4-R2T2)
- [NVIDIA Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), [NeMo Speech](https://github.com/NVIDIA-NeMo/Speech), [mlx-audio](https://github.com/Blaizzy/mlx-audio) and [mlx-lm](https://github.com/ml-explore/mlx-lm) (Nemotron Transcribe inference references)
- [AuK](https://github.com/Tencent-Hunyuan/AuK) (AuK-Flash and AuK Base MLX architecture reference)
- [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) and [SGLang-Omni](https://github.com/sgl-project/sglang-omni) (Drama 3 inference reference)
- [YuE2](https://github.com/multimodal-art-projection/YuE), [mlx-Yue](https://github.com/vanch007/mlx-Yue) and [mlx-serve](https://github.com/ddalcu/mlx-serve) (YuE2 inference references)
- [MLX](https://github.com/ml-explore/mlx) and [mlx-swift](https://github.com/ml-explore/mlx-swift)
- [qwen-asr](https://github.com/antirez/qwen-asr) (streaming reference ideas)
- [Silero VAD](https://github.com/snakers4/silero-vad)

## License

- [MIT](LICENSE)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
- App bundles and release DMGs include those notices plus vendored upstream licenses under `OpenSource/`
