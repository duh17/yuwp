# Yuwp

[中文](README.zh.md)

Yuwp is free, open-source (MIT) dictation for Apple Silicon Macs. Press a hotkey and talk: your words appear in the app you're using as you speak, and the final text lands a fraction of a second after you stop ([benchmarks](#benchmarks)).

Qwen3-ASR or Confucius4-R2T2 runs on the Mac, ported to Swift and MLX. There is no account, no subscription, no cloud fallback and no telemetry; Yuwp goes online only to download models and check for updates ([Privacy](#privacy)). It inserts text through the Accessibility API, uses key events in terminals, and falls back to the clipboard if those methods fail.

The same engine is a local OpenAI-compatible voice API for your scripts and agents: realtime transcription with end-of-turn detection, file transcription and subtitles, and text-to-speech.

## Requirements

macOS 14+, Apple Silicon, Swift 6.4 / Xcode 27+. Cohere Transcribe 2 and Nano need macOS 26 or later (Metal 4).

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
- **Transcription:** model (with a Download button when the chosen model isn't on the Mac, and one model marked **Recommended for this Mac**: Qwen3-ASR 1.7B bf16 from the [benchmarks](#benchmarks); under 16 GB of memory Qwen3-ASR 0.6B 4-bit, to leave room for other apps), final accuracy pass and its **Final pass model** ("Same as live model", or another installed model such as Cohere Transcribe 2, which then transcribes every dictation again when you stop and stays in memory), language, vocabulary hints, word timestamps.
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
| 7939 | Fish Live Voice (`serve --realtime`: Thinker + ATD, speech from :7937) | launchd `com.yuwp.realtime`, installed from `scripts/launch-agents/` (`scripts/run.sh` installs it once the Thinker is installed); idle it holds no models: they load on the first call and unload after 10 idle minutes | Oppi Live Voice with Fish Realtime |

Rules that keep that table true:

- `yuwp-tts serve` fails in milliseconds when the port is taken, before loading the model, so a
  losing spawn costs nothing. Clients keep polling the port and reuse the winner.
- Serving runs the `/Applications/Yuwp.app` copy, which only changes when the app is installed.
  The repo `Release` binary is for CLI work, where a newer build matters.
- Never kill a launchd-supervised listener: `launchctl kickstart -k gui/$(id -u)/com.yuwp.tts`
  (or `com.yuwp.realtime`) moves it onto the installed binary, and only
  `scripts/install_launch_agent.sh [com.yuwp.tts|com.yuwp.realtime]` should `bootout`/`bootstrap` it.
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
- Cohere Transcribe 2 applies hints by decoder dictionary biasing on its stop-time final pass only (live windows stay unbiased). On a Cohere live model with `--disable-batch-retranscribe` the session still opens, with `context_applied: false`.
- Limits: 100 phrases, 256 UTF-8 bytes per phrase, 8192 bytes total.
- Empty strings, whitespace-only strings, and strings containing control characters are rejected.
- Clients cannot set `system_prompt`; Yuwp writes a short vocabulary header itself.
- The server adds the [dictionary](#dictionary) after the client's phrases, under the same limits, so `context_applied` is true whenever the dictionary has phrases. `stream_config.default_hints: false` leaves it out. Realtime items without a `prompt` use the dictionary as their vocabulary; batch `/v1/audio/transcriptions` takes no hints.

`DELETE /v1/audio/transcriptions/stream/:id` ends a stream and returns its final text. `DELETE …/:id?discard=true` drops it instead, with no final pass and no saved recording, and returns `{session_id, discarded: true}`.

Voice clients can ask the server to detect the end of speech with `stream_config.endpointing_ms` (integer, 0–5000), like Grok's streaming `endpointing`. Create then returns `endpointing_applied: true` when live Silero VAD is loaded. Each feed response on that stream adds:

- `speech_active`: Silero hears speech now (starts at 0.5, ends below 0.35).
- `trailing_silence_ms`: silence since speech last ended; 0 while speaking, absent before the first speech.
- `speech_final`: true on exactly one feed response per utterance, once trailing silence reaches `endpointing_ms`. VAD scores the same chunks the ASR transcribes, so `text` in that response already covers the speech.

Streams without `endpointing_ms` keep the old response shape. Feed and stop responses may also add `pause_pass` (`live_text`, `revised_text`, `start_utf16`, `settled_prefix_utf16`); its offsets are UTF-16 code units into `text`.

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
- Yuwp extension, opt-in: put `"yuwp.turn_detection.events"` in `session.include` (an array of strings or null; `"yuwp.transcription.updated"` is the other Yuwp value, below). OpenAI's `item.input_audio_transcription.logprobs` is accepted but not acted on (transcripts carry no logprobs) and is not echoed; any other value gets `invalid_value`. The effective list is echoed in `session.created/updated`. Under `semantic_vad`, the session then also sends:
  - `input_audio_buffer.turn_pending` `{item_id, audio_end_ms, probability, max_wait_ms}` for each score after which the turn keeps waiting (the gate score and each re-score that doesn't commit on its own frame): `audio_end_ms` is the scored point on the audio timeline, `probability` is P(complete) to 3 decimals, and `max_wait_ms` is the remaining wait: the silence still needed under that score, rounded up to whole 36 ms frames, so it is the commit time if nothing intervenes. A later re-score or resumed speech can change it. A failed score sends nothing.
  - `input_audio_buffer.turn_resumed` `{item_id, audio_ms}` when speech resumes after a `turn_pending` in the same item; `audio_ms` is where it resumed.

  Otherwise a pending turn ends with the usual `speech_stopped` + `committed` (or `cleared`). A manual `input_audio_buffer.commit` during a pending turn sends only `committed`, as under `server_vad`. Without the opt-in, or under `server_vad`, neither event is sent.
- Each item streams append-only `delta` text while audio arrives. Deltas carry only words two consecutive decodes agree on, and the newest word is held back until the next one appears, so a rewritten word or a pause period is never sent. Chinese and Japanese stream per character; Thai, Lao, Khmer, and Burmese, written without spaces between words, stream only at phrase spaces, usually nothing until `completed`. `completed` carries the stop-time decode, with final punctuation, and may differ from the joined deltas.
- Yuwp extension, opt-in: with `"yuwp.transcription.updated"` in `session.include`, each decode that changes an item's text also sends `conversation.item.input_audio_transcription.updated` `{item_id, content_index, transcript}`, as Grok Voice does: the item's whole text so far, newest word included, which a later `updated` may revise. Live captions use it so the last word shows as it is heard rather than only in `completed`. Deltas still go out unchanged.
- At most 8 sockets are open at once; more get a 503 before the upgrade.
- `audio.input.transcription.prompt` becomes the model's system context (dictionary hints such as `Vocabulary: Oppi, Yuwp`); `language` pins the language; `model` is echoed and, when it is an installed Yuwp model id, picks each item's stop-pass model (see [Choosing a model](#choosing-a-model)).
- Yuwp extension, opt-in: `transcription.yuwp_live: true` with `model: "cohere-transcribe-2"` (or `-nano`) runs the session's items live on that Cohere Transcribe 2 instead of the live model: the deltas come from it, and `completed` carries its live text, since such items have no stop-time final pass. The model must be kept in memory and loaded, as `--batch-model` or `--keep-loaded` (one another request loaded on demand does not count); otherwise the update gets `invalid_value` on `transcription.model` and nothing in it applies. `transcription.yuwp_languages` (default `["en", "zh"]`) names the languages the speech may be in: unless it (or `language`) includes `ja`, Cohere never writes kana, and unless it includes `ko`, never Hangul, so a short Chinese window no longer comes out as Japanese. Hints and `prompt` do not reach Cohere. Other sessions, and dictation, keep the live model; no process-wide setting changes.

Plain batch transcription uses VAD for short files and energy boundaries for files longer than 120 seconds. Subtitles use VAD boundaries at any length when available, then cut audio to at most 30 seconds **before** ASR. Each clip is transcribed and aligned with its own text. If VAD cannot load, subtitles use capped energy cuts. Cohere Transcribe 2 skips both for plain transcription and for subtitles timed by its own heads: it gets the audio in windows of up to 120 seconds and splits them at quiet points itself. Subtitles timed by the forced aligner keep the VAD clips and the 30-second cap. Supplying `text` with an HTTP subtitle request instead distributes that supplied text across clips approximately; it does not run ASR or guarantee word-level placement. Pass `language` for mixed-script text or all-Kanji Japanese, where the script alone does not identify the language.

### Batch models and Nemotron 3.5 Transcribe

A server has two model roles. `--model` is the live model for dictation and realtime sessions; it must stream (Qwen3-ASR, R2T2, or Cohere Transcribe 2 and Nano on macOS 26 and later). `--batch-model` (default: the live model) serves `/v1/audio/transcriptions`, subtitles, and the stop-time final pass of dictation sessions. When it is a different model from the live one, that pass runs on every dictation of a second or more with speech, however long, and its text replaces the live text; a pass that fails or returns nothing leaves the live text, and corrections while the user speaks stay on the live model. A `--batch-model` that cannot load, or needs more than the model memory budget, is logged and the live model takes its place. When it is the live model, R2T2's pass runs only on dictations up to 12 s and never shortens the live text. It can be any batch-capable family, including NVIDIA's offline [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) (30B-A4B speech LM: speech and Sortformer speaker experts, Nemotron-H Mamba/attention/MoE decoder), run natively in Swift/MLX. Yuwp loads the MLX 4-bit export [`nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit`](https://huggingface.co/nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit) (about 19 GB on disk, 20–23 GB peak):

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

[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) is a family for both roles: a 2B FastConformer encoder with a Transformer decoder that transcribes the 14 languages `ar de el en es fr it ja ko nl pl pt vi zh` and detects the language when none is given. Live, it re-decodes a bounded window each step (`streaming: window_redecode`, see [Cohere Transcribe 2 live](#cohere-transcribe-2-live)). [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (`cohere-transcribe-2-nano`, 450M: a 24-block, 768-wide encoder and a 4-layer decoder) is the same family with the same languages, prompt, tokenizer and timing heads; everything below applies to both, and Yuwp reads each checkpoint's shape from its `config.json`. Batch transcription and natively timed subtitles give it the audio without VAD pre-splitting, in windows of up to 120 s (aligner-timed subtitles keep the ≤30 s VAD clips), and it splits anything longer than 35 s at quiet points, as the official feature extractor does, rather than truncating it. It has no prompt context (`prompt_context: false`) and no speaker tags, so `speaker_labels` and `translate_to` are its 400s. Hints instead bias its decoder toward the phrases (dictionary biasing with CohereKit's default settings) on every decode that is given them, which is the stop-time final pass, whether it is the live model's or a separate final model's; live windows always decode unbiased (`context_hints: true`). Its word times come from the checkpoint's own two heads, in the same encoder pass as the transcript (`nativeTimestamps`, so subtitles default to `timestamp_source=native`): a CTC head on encoder block 8 places each word on 80 ms frames, and a boundary head on block 24 (18 on Nano, as `alignment_head_config` declares) and the log-mel moves each start and end to the best 10 ms frame, as the official `align_word_timestamps` does. Chinese and Japanese are timed per decoder token. The official timer drops a word its alignment tokenizer has no labels for (standalone punctuation, or a character it lacks, such as 磁); Yuwp keeps that text on the next timed word (the last one, at the end) at the official times, so subtitles and word timings keep every character. A supplied transcript longer than one 35 s chunk is split across the chunks in proportion to their length. `timestamp_source=aligner` still selects the forced aligner. Decoding is greedy in CohereKit's `verbatim` transcript mode (disfluencies kept, as Yuwp's Cohere transcripts always were), live and batch; `temperature` is not applied.

Engine: Yuwp runs Cohere on CohereKit, the Metal 4 engine it shares with Oppi, from the [YuwpKit](https://github.com/duh17/yuwp-kit) package (see [Development](#development) for the pin). It needs macOS 26 or later. Below that Yuwp has no Cohere engine: Settings does not offer the Cohere models, and a Cohere `--batch-model` is logged and the live model takes the batch role.

Weights: Yuwp downloads only the official CohereLabs snapshot. Yuwp may keep one locally converted copy per Cohere model in its models folder, made from the official snapshot on first use; the official weights stay. The copy is `~/Library/Application Support/Yuwp/models/converted/<org--name>-nano8`, written by CohereKit's `CohereConverter` (encoder blocks and decoder as per-row int8), and it is made again when CohereKit's packed format version or the snapshot changes. No converted or quantized copy is ever downloaded.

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
- `GET /v1/models` lists the configured roles and every installed model: `id`, `object`, `created`, `owned_by`, `family`, `roles` (the roles it holds on this server), `capabilities` (`streaming`, `batch`, `context_hints`: hints shape its batch decodes and so the stop-time final pass, `prompt_context`: hints and a realtime `prompt` go in its decoder prompt and so shape live decodes too, `speaker_labels`, `translation`, `native_timestamps`, `approx_memory_gb`, and `languages` as ISO codes), `loaded`, `keep_loaded`, and `default` (the model a request without `model` runs on).
- A session can name its stop-pass model: `model` in the stream-create body, `transcription.model` in a realtime session, or `model` in a stdio `create`. An installed Yuwp model id that can transcribe files runs the stop-time final pass; live text and pause corrections stay on the live model. Any other value, such as a repo id, keeps the configured model and is logged once. Text from a final pass model other than the live one, chosen or configured, replaces the live text, even when it is shorter. The HTTP and stdio stop payloads name in `batch_model` the model whose final pass produced the returned text; it is absent when the live text stood (the pass failed or returned nothing, or R2T2's own pass came back shorter than the live text). Realtime `completed` events carry no `batch_model`. A Cohere final pass applies the session's hints by dictionary biasing, so create returns `context_applied: true`. It takes no prompt context, so a realtime `prompt` still reaches a Qwen3-ASR or R2T2 live model but not the final text, and the server logs `context_dropped_by` naming the Cohere model.
- `language` of `auto` or blank means no hint, the same as leaving it out.

| Id | Repo | Dictation |
| :-- | :-- | :-: |
| `qwen3-asr-0.6b` | `mlx-community/Qwen3-ASR-0.6B-4bit` | yes |
| `qwen3-asr-0.6b-bf16` | `mlx-community/Qwen3-ASR-0.6B-bf16` | yes |
| `qwen3-asr-1.7b-4bit` | `mlx-community/Qwen3-ASR-1.7B-4bit` | yes |
| `qwen3-asr-1.7b` | `mlx-community/Qwen3-ASR-1.7B-bf16` | yes |
| `r2t2-8bit` | `mlx-community/Confucius4-R2T2-8bit` | yes |
| `r2t2-bf16` | `mlx-community/Confucius4-R2T2-bf16` | yes |
| `cohere-transcribe-2` | `CohereLabs/cohere-transcribe-2.0` | yes (macOS 26+) |
| `cohere-transcribe-2-nano` | `CohereLabs/cohere-transcribe-2.0-nano` | yes (macOS 26+) |
| `nemotron-3.5-transcribe` | `nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit` | no |

Yuwp looks for these in `~/Library/Application Support/Yuwp/models` and the Hugging Face cache (`$HF_HOME/hub`, `$HUGGINGFACE_HUB_CACHE`, `~/.cache/huggingface/hub`, then `~/Library/Caches/huggingface/hub`), and sees a newly downloaded one on the next request.

Memory: the live and batch models load at startup and stay loaded. Each `--keep-loaded <path-or-id>` (repeatable) loads in the background once the server is up, so dictation starts at once, and then stays loaded; `/v1/models` shows it `loaded: false` until then. A keep-loaded model that cannot be found or loaded is logged and skipped. Any other model a request or session names loads on first use. Before it loads, idle on-demand models are evicted, least recently used first, until the new weights fit `--model-memory-budget <GB>` (default 60% of RAM). Kept models count against the budget but load even beyond it. A model a request is still using is never evicted or loaded twice, so the weights can exceed the budget only while requests use different on-demand models at once; the log says so. `GET /v1/info` adds `roles.live.id` and `roles.batch.id`, `model_memory_budget_gb`, `keep_loaded` (ids), and `memory` (MLX `active_bytes`, `cache_bytes`, `peak_bytes`, `cache_limit_bytes`).

```bash
yuwp-asr serve --transport http --port 7940 --model <r2t2-dir> --batch-model <r2t2-dir> \
  --keep-loaded cohere-transcribe-2
curl -sf http://127.0.0.1:7940/v1/models | jq '.data[] | {id, loaded, keep_loaded}'
curl -sf http://127.0.0.1:7940/v1/audio/transcriptions -F file=@clip.wav -F model=cohere-transcribe-2
```

In the app, Settings → Transcription → Models lists the models on this Mac. The dictation model is always in memory; tick "Keep in memory" for another to load it with the server. Cohere Transcribe 2 and Nano (macOS 26 and later) download there from the official CohereLabs repos; a download never changes the dictation model, and once one is on this Mac the dictation picker offers it too. Batch-only models never appear in the dictation picker.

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

### Fish Audio Realtime1-Mini Thinker (speech in, spoken reply out)

`yuwp-tts` also runs [Fish Audio Realtime1-Mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker): a causal streaming audio encoder in front of the same 35B-A3B backbone as Drama 3. It listens to raw speech, reasons inside `<think>…</think>`, and replies with text or a tool call. `converse` runs one spoken turn with Drama 3 in the same process. The user WAV is fed in 1 s blocks at real-time pace; each block is encoded once and prefilled as it arrives. Each finished sentence of the reply goes to Drama 3 streaming synthesis; the Thinker and Drama 3 take turns on one thread, so decoding pauses while a sentence is synthesized:

```bash
hf download fishaudio/realtime1-mini-thinker
.build/out/Products/Release/yuwp-tts convert-realtime1 \
  --src ~/.cache/huggingface/hub/models--fishaudio--realtime1-mini-thinker/snapshots/<rev> \
  --out "$HOME/Library/Application Support/Yuwp/models/realtime1-thinker-mlx-8bit" --bits 8

.build/out/Products/Release/yuwp-tts converse \
  --thinker "$HOME/Library/Application Support/Yuwp/models/realtime1-thinker-mlx-8bit" \
  --model "$HOME/Library/Application Support/Yuwp/models/drama3-mlx-8bit" \
  --input question.wav --out reply.wav [--voice elena] [--json] [--warmup]
```

Sampling uses the live voice-agent defaults (`temperature 0.6, top_p 0.9, top_k 30`). Without `--voice`, the first sentence's Drama 3 voice is the reference for the rest of the reply. `--json` reports per-block encode and prefill times, time to first token, first spoken token and first audio, decode speed, Drama 3 real-time factor, and memory. `--warmup` runs the turn once first and reports it as `cold`. `scripts/realtime1_parity.py` compares mel, encoder rows, prompt IDs and first-token logits with the PyTorch reference (`converse --dump`; `--thinker` may be the bf16 snapshot). The weights use the Fish Audio Community License.

#### Turn detection (Realtime1-Mini-ATD)

`yuwp-tts atd` runs [Fish Audio Realtime1-Mini-ATD](https://huggingface.co/fishaudio/realtime1-mini-atd), the suite's streaming turn detector, straight from the official bf16 snapshot (no conversion). Every 320 ms of 16 kHz user audio, plus whether the assistant is speaking, yields one turn event: user silent or speaking, third-party sound, turn taken (barge-in), backchannel, eager end of turn, turn resumed, or end of turn. The model's decode chain (two-chunk aggregator, turn state machine, soft and hard context resets) and the 4-chunk silence preroll run as in the reference `streaming_engine.py`:

```bash
hf download fishaudio/realtime1-mini-atd
S=~/.cache/huggingface/hub/models--fishaudio--realtime1-mini-atd/snapshots/<rev>
.build/out/Products/Release/yuwp-tts atd --model $S --input $S/examples/sample_speech.wav \
  --verify-fixture $S/examples/reference_chunks_preroll4.jsonl [--reply 2.0-5.5] [--json]
```

It prints each chunk whose raw or decoded token is an event, and the step latency. `--reply A-B` marks when the assistant speaks; `--verify-fixture` checks a run against a reference JSONL as `quickstart.py --verify-fixture` does (the multi-turn fixture needs `--soft-reset-chunks 40 --hard-reset-chunks 50 --reply 6.4-9.6 --reply 16.0-17.6`). On a Mac Studio M3 Ultra a chunk takes about 31 ms (mel, encoder, 8-token prefill, decode chain) with about 10 GB resident. The weights use the Fish Audio Community License.

#### Speech-to-speech socket

`yuwp-tts serve --realtime` runs Fish Live Voice with no TTS model of its own: it answers `GET /v1/realtime` (WebSocket) with an OpenAI Realtime speech-to-speech session in which the ATD takes turns, the Thinker listens and answers, and a Yuwp TTS server speaks:

```bash
.build/out/Products/Release/yuwp-tts serve --realtime --transport http [--port 7939] \
  [--thinker <dir>] [--atd <dir>] [--tts-endpoint http://127.0.0.1:7937] [--voice elena] \
  [--turn-detector atd|vad] [--idle-unload-seconds 600]
```

- Models: the Thinker from `--thinker`, or by default `~/Library/Application Support/Yuwp/models/realtime1-thinker-mlx-8bit`; the ATD from `--atd`, or by default the downloaded `fishaudio/realtime1-mini-atd` snapshot (the one `refs/main` names, else the newest). Both load on the first connection, before `session.created` (the Thinker runs one short warm-up turn so the first reply does not build its Metal kernels), and unload after `--idle-unload-seconds` (default 600) with no socket open; the MLX cache is emptied then, so the process drops back to its idle footprint. The next connection loads them again. `GET /v1/info` reports `models_loaded`, MLX memory and the process footprint.
- Speech: each sentence of a reply is one streaming `POST /v1/audio/speech` (`response_format: pcm`, `stream_format: audio`) on `--tts-endpoint` (default the Qwen3-TTS lane, `http://127.0.0.1:7937`; it must be on this Mac). The next sentence's request is sent as soon as it is decoded, so it waits on the TTS server while the one before streams; audio still goes out in order. A barge-in closes the open requests, and the TTS server stops at its next step. Point `--tts-endpoint` at a Drama 3 `serve` to hear Drama 3 instead.
- Turns: with `--turn-detector atd` (the default) every 320 ms of the user's audio goes to Realtime1-Mini-ATD (see above), with the assistant counted as playing from a response's commit (`response.created`) until its audio has played out at 24 kHz, as a client playing it as it arrives would; a barge-in resets it. A `turn_detection` of `server_vad` or `semantic_vad` gets the ATD either way, and the session echoes what the client sent. The ATD's events map onto the OpenAI events:
  - `user_turn_taken` opens a user turn (`speech_started`, its audio starting one chunk before the first voiced chunk); over a playing reply it is a barge-in, and the only event that is. `user_backchannel` over a playing reply changes nothing; while the assistant is idle it opens a turn, and so do the end-of-turn events below after the user spoke.
  - `user_turn_end_eager` ends the user's message for the Thinker and drafts the reply: it decodes and its first sentences are synthesized, but no event or audio goes out. `user_turn_resumed` throws the draft away, closes its speech requests, rolls the conversation back to before it, and the user's audio continues the same message.
  - `user_turn_end` commits the turn: `speech_stopped`, `committed` and `response.created`, then the draft's transcript and audio so far, then the rest as it comes. A turn that ends without an eager end is finished and answered then.
  - `--turn-detector vad` keeps Silero server VAD and Smart Turn semantic VAD, with the same rules as the transcription socket, for A/B runs.
- Mac Studio M3 Ultra, 23 short spoken questions in one call, speech from Qwen3-TTS: with the ATD the first reply audio comes a median 1.08 s after the end of speech (eager end 0.45 s, end of turn 1.07 s, first TTS byte 0.99 s); server VAD takes 2.07 s at 1500 ms silence and 1.00 s at 500 ms. On clips with a 0.85–1.55 s pause mid-thought, 500 ms cut in on 6 of 6, 1500 ms on 1 of 6 and the ATD on 2 of 6. Loaded, the process holds 48.6 GB of MLX memory with the 8-bit Thinker (31.7 GB with the 4-bit one) and the bf16 ATD, about 50 GB footprint; unloaded, about 160 MB. A load takes about 9 s from SSD and 2.3 s from the page cache, including a short warm-up turn.
- Without a Thinker the server does not start; an upgrade whose `Origin` header is not a loopback origin (`localhost`, `127.0.0.1`, `[::1]`), as a browser page elsewhere would send, gets 403; `?intent=transcription` gets a 400 pointing to yuwp-asr.

- Client events: `session.update`, `input_audio_buffer.append` (base64 PCM16 mono, 24 kHz or `audio/pcm` rate 16000), `conversation.item.create` (a user `message` of `input_text`, or a `function_call_output` for a call this session made), `response.create` (its `metadata` is echoed on `response.created` and `response.done`).
- `session.update` takes `instructions`, function `tools`, `turn_detection` (on the session, as xAI sends it, or under `audio.input`; `server_vad` or `semantic_vad`: the ATD takes turns for either, and with `--turn-detector vad` they follow the same Silero and Smart Turn rules as the transcription socket; `null` is refused), `audio.input.format`, `audio.output.format` (`audio/pcm` at 24000 only) and `audio.output.voice` (or `voice` on the session, as xAI sends it): a voice the TTS server lists on `GET /v1/audio/voices`, read once when the socket opens (unknown voice: `invalid_voice`; absent: `--voice`, default `elena`). A socket whose TTS server does not answer gets one `error` with code `tts_unavailable`, and one whose server lacks the `--voice` default gets `invalid_voice`, instead of `session.created`. `transport: "binary"` on input or output (xAI's extension) carries raw PCM16 as binary WebSocket frames instead of base64 events.
- Live captions: when `audio.input.transcription` is an object (its `model` is ignored; `null` turns captions off), each user turn's audio, the same audio the Thinker hears, also goes to the dictation server's transcription socket (`--captions-endpoint`, default `ws://127.0.0.1:7936/v1/realtime?intent=transcription`; it must be on this Mac) with a manual commit at the end of the turn; an eager end and a resumed turn do not split it. There it runs live on Cohere Transcribe 2 (`yuwp_live`, English and Chinese), which the dictation server must already hold as its final-pass model. Its text comes back on the turn's item as `conversation.item.input_audio_transcription.updated` (the whole `transcript` so far with its newest word, which a later `updated` may revise; `yuwp.transcription.updated`) and `.completed` (Cohere's live text with the turn's last words, after `committed`; no full-audio pass runs, so none competes with the reply for the GPU). Captions are display only: the Thinker never sees them. When the dictation server is not running with `Connection: Network (HTTP)`, or has no Cohere Transcribe 2 loaded, the call goes on without captions and the server logs it once per call.
- Server events: `session.created/updated`, `input_audio_buffer.speech_started/speech_stopped/committed`, `conversation.item.input_audio_transcription.updated/completed`, `response.created`, `response.output_audio.delta` (or binary frames), `response.output_audio_transcript.delta` (each sentence as it starts), `response.function_call_arguments.done`, `response.done`, and `error`.
- Every committed turn gets a response. Speech that starts while a response plays stops it at once: no audio of it follows `speech_started`, it ends with `response.done` status `cancelled`, and the conversation keeps only the sentences already started. A reply whose decoded text had reached `<tool_call>` keeps its hand-off: its audio stops, but the call decodes to its end and goes out after `speech_started` as `response.function_call_arguments.done`, then `response.done` status `cancelled` with the call in `output`; the conversation keeps the acknowledgment and the call. A `function_call_output` added while the user speaks goes before their spoken message, next to its call, as the user item exists only from its commit; the cache is rebuilt with it while the user still talks. A message (Oppi's `[Pi says]` update) added while the user speaks or a response runs waits: it joins the conversation only when the client's next `response.create` is accepted, so it is the last thing the Thinker sees when it says it. Until then it waits across new user turns, in order with any message after it, and is dropped only when the socket closes. Each turn's own reply answers what the user said. The next turn's `response.created` follows the cancelled response's `response.done`. A `response.create` while a response runs gets `conversation_already_has_active_response`, and while the user is speaking `user_speaking`.
- The Thinker's `<tool_call>` replies become `function_call` outputs; string parameters stay strings and others are parsed as JSON. A `function_call_output` goes back as a `<tool_response>`; it starts no response by itself.
- The conversation keeps one cache, rendered as the model's chat template: tools and instructions in the system message, earlier replies without their `<think>` once a new user message arrives, consecutive tool results in one user message. A change rewinds the cache to the last message that still matches and prefills from there. User speech is encoded and prefilled in 1 s blocks while the user talks. The reply decodes at full speed while its sentences are spoken; the Thinker's steps and the ATD's chunks take turns on the GPU one call at a time, first come first served, so a chunk waits for at most one step. Near 16k tokens the oldest exchanges are dropped, never the last user message or anything after it.
- At most 2 sockets are open at once; they take turns on the GPU.

`scripts/realtime_voice_harness.ts` drives a whole call the way Oppi's Live Voice does (question, delegated request, `[Pi says]` update, barge-in, follow-up, an update sent while the user talks, a barge-in while the reply's speech waits behind another job on the TTS server, a cross-origin upgrade) and reports the timings. With `--short` WAVs it also runs a call of many short turns per `--short-silence` value and, given `--server-log`, breaks each turn's first-audio latency into stages from the server's `stage` log lines (turn-end decision, eager draft, first spoken token, first TTS byte, first socket audio). `--cutoff` runs clips with a pause mid-thought (`cut-*.wav`) or a finished sentence (`full-*.wav`) and counts turns committed before the speech ended, cancelled replies and discarded drafts. Those turns and the first question also report their captions: the final text, what showed before the turn's commit, and the time from speech to the first caption and to the final one.

`scripts/fish_delegation_harness.ts` scores hand-offs through Oppi's own Live Voice adapter (its built `grok-live-voice.js`, so the instructions and tool are what a real call sends): seven scripted calls of `say` clips, some for Pi (calendar, status, run the tests, follow-ups to what Pi said) and some for Fish (greetings, arithmetic, general knowledge), with Pi's scripted answer sent back after each hand-off, or with `--overlap` while the user already speaks the next turn. Call G sends Pi's answer while a reply plays and then cuts into that reply with a new request, and scores whether the answer is said exactly once and the new request handled. Each turn counts as a hand-off, a missed one (an acknowledgment with no call, or answered itself) or a needless one, and each Pi answer as delivered (a later reply says at least 70% of its words) or lost; a `[Pi says]` line that is not one of Pi's answers counts as fabricated. `--overlap` sends Pi's answer a fixed delay after the next turn's `speech_started`, so it always lands mid-speech. The server log's `reply:` lines count each reply's words and tool calls and say whether tool-call markup failed to parse; with `YUWP_DIAGNOSTIC_LOGGING=1` in the realtime server's environment they also quote what the reply said and the markup, which can hold the user's own words.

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

Cohere runs on CohereKit from [YuwpKit](https://github.com/duh17/yuwp-kit), the package Yuwp shares with Oppi. `Package.swift` pins one tag with `exact:` and `Package.resolved` records it, so they hold the pinned version; a change to CohereKit lands and is tagged in yuwp-kit first, never here. To bump, change `exact:` to the new tag, then re-run `swift build` (which updates `Package.resolved`), `swift test`, `scripts/build.sh release` and a Cohere stream on a scratch `yuwp-asr serve`.

To try an untagged YuwpKit change, point the dependency at a local checkout with `swift package edit yuwp-kit --path ~/workspace/yuwp-kit`, and go back with `swift package unedit yuwp-kit`. `edit` first resolves the pinned tag, so before that tag is on GitHub use a local `.package(path: "~/workspace/yuwp-kit")` instead, and never commit it.

SwiftPM cannot compile CohereKit's Metal 4 shaders, so YuwpKit ships them prebuilt in its resource bundle, `YuwpKit_CohereKit.bundle`, with the Silero VAD its live session uses. SwiftPM writes the bundle next to `yuwp-asr` (`.build/out/Products/{Debug,Release}`), so a bare `swift build` can load a Cohere model; `scripts/run.sh` and `scripts/release.sh` copy it into `Yuwp.app/Contents/Resources` (`scripts/build.sh --copy-resources`) and sign it.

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

### Cohere Transcribe 2 and Nano vs R2T2 (batch)

Measured on Yuwp's former MLX Cohere engine, before CohereKit replaced it; not re-measured on CohereKit.

M3U, macOS 27.3, release build; 1-minute load average at most 3.8 during every run. One process per clip through `yuwp-asr transcribe --format json --timestamp-source none`, so only the batch model loads. Speed is audio ÷ the CLI's own `processingTime`, the model pass alone (higher is faster). Cold wall/audio is the whole process over the audio length, with start, load and decode (lower is faster). Peak memory is `/usr/bin/time`'s peak footprint, which counts MLX's GPU buffers, and maximum RSS. Load is the second of two runs on 0.5 s of silence with the weights in page cache. Reproduce with `scripts/cohere_asr_bench.py --corpus librispeech` and `--corpus samples`.

| Model | English WER, 50 clips | 14 languages, mean | Speed | Cold wall/audio | Peak footprint / RSS | Load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2 (2B), 8-bit decoder | 1.64% | 12.0% | 96.4× | 0.064 | 5.0 / 2.4 GiB | 0.31 s |
| Cohere Transcribe 2 Nano, 8-bit decoder | 1.93% | 13.2% | 182.1× | 0.030 | 1.9 / 0.6 GiB | 0.14 s |
| R2T2 8-bit | 2.03% | 17.9% | 34.1× | 0.089 | 5.3 / 2.4 GiB | 0.35 s |

English is 50 LibriSpeech test-clean clips (38 speakers, 2–26 s, CC BY 4.0), upper-cased with punctuation dropped for every model. The 14 languages are the 28 FLEURS clips (CC BY 4.0) that Cohere ships in its snapshot's `tests/`: two per language, so a direction rather than a measurement, and picked by Cohere. Each model gets the language prompt its tokenizer reads: Cohere the two-letter code, R2T2 the English name Yuwp's language setting sends (`Chinese`, …). Chinese and Japanese are character error rates, the rest word error rates; the mean is over the 14 per-language rates. On these clips peak footprint reaches 5.0 GiB for the 2B, 1.9 GiB for Nano and 8.7 GiB for R2T2 (a 25 s Greek clip).

Batch mode, listed apart because it is not the per-process method above: all 2,620 LibriSpeech test-clean clips (5.4 hours) in one warm process through Cohere's batch path (the former `cohere-bench eval --mode pipeline`), scored with Whisper's English text normalizer. Speed is total audio ÷ total transcription time; median and p95 are per clip; peak is `/usr/bin/time`'s peak footprint.

| Model | WER | Speed | Median / p95 per clip | Peak footprint |
| --- | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2 (2B), 8-bit decoder | 1.51% | 130× | 51 / 100 ms | 5.2 GiB |
| Cohere Transcribe 2 Nano, 8-bit decoder | 1.77% | 332× | 20 / 40 ms | 2.3 GiB |

| Language (2 clips each) | 2B | Nano | R2T2 |
| --- | ---: | ---: | ---: |
| Arabic | 7.4% | 7.4% | 11.1% |
| Chinese | 24.3% | 13.6% | 26.2% |
| Dutch | 2.3% | 3.4% | 11.5% |
| English | 7.9% | 7.9% | 7.9% |
| French | 6.2% | 9.9% | 14.8% |
| German | 10.6% | 4.3% | 8.5% |
| Greek | 10.3% | 10.3% | 28.2% |
| Italian | 0.0% | 3.2% | 4.8% |
| Japanese | 2.4% | 6.3% | 7.9% |
| Korean | 35.9% | 41.0% | 33.3% |
| Polish | 3.2% | 12.7% | 20.6% |
| Portuguese | 52.4% | 52.4% | 57.1% |
| Spanish | 2.8% | 2.8% | 4.2% |
| Vietnamese | 3.0% | 9.0% | 14.9% |

### Word timing accuracy

Word starts and ends against the reference sets in [`benchmarks/fixtures/word-timing`](benchmarks/fixtures/word-timing/README.md), which has the method, coverage and limits: LibriSpeech test-clean (200 clips, English) and FM44 (100 clips, Japanese), both CC BY 4.0. A reference boundary exists only where an HMM aligner (MFA) and a wav2vec2 CTC aligner agree within 20 ms, so an error here is the distance from two agreeing aligners, not from human labels, and the kept boundaries are the easier ones. *Reference text*: the system aligns the set's transcript (`timing qwen3`, and `timing native --mode reference`, which sends it as `text`). *Own transcript*: Cohere transcribes and times in one pass, and only correctly recognised words are scored (`--mode transcribe`). Coverage is the share of reference boundaries scored. Pause-adjacent boundaries (a pause of 100 ms or more, punctuation or a clip edge) are also shown alone. The Cohere rows are this build's; the Qwen3 aligner rows come from an earlier build, and this build leaves the aligner unchanged.

English, LibriSpeech, 3,780 word boundaries (281 pause-adjacent):

| System | Text | Median | Mean | ≤ 20 ms | ≤ 50 ms | Coverage | Pause-adjacent: median / ≤ 20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 forced aligner 0.6B 8-bit | reference | 20 ms | 24 ms | 45% | 93% | 100% | 20 ms / 43% |
| Cohere 2B native | reference | 10 ms | 8 ms | 90% | 99% | 100% | 10 ms / 95% |
| Nano native | reference | 10 ms | 7 ms | 91% | 99% | 100% | 10 ms / 96% |
| Cohere 2B native | own | 10 ms | 8 ms | 91% | 99% | 98% | 10 ms / 96% |
| Nano native | own | 10 ms | 7 ms | 92% | 99% | 98% | 10 ms / 96% |

Japanese, FM44, per UniDic token (804 boundaries, 78 pause-adjacent) and per character (1,130):

| System | Text | Token median / mean | Token ≤ 20 / ≤ 50 ms | Character median / mean | Character ≤ 20 / ≤ 50 ms | Coverage token / character | Pause-adjacent token: median / ≤ 20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 forced aligner 0.6B 8-bit | reference | 20 / 22 ms | 40% / 97% | 20 / 25 ms | 39% / 95% | 100% / 100% | 25 ms / 33% |
| Cohere 2B native | reference | 30 / 40 ms | 27% / 73% | 40 / 52 ms | 22% / 62% | 95% / 95% | 30 ms / 31% |
| Nano native | reference | 30 / 51 ms | 25% / 68% | 40 / 63 ms | 21% / 57% | 95% / 95% | 30 ms / 27% |
| Cohere 2B native | own | 30 / 39 ms | 28% / 74% | 40 / 52 ms | 23% / 63% | 92% / 91% | 30 ms / 31% |
| Nano native | own | 30 / 50 ms | 25% / 68% | 40 / 63 ms | 21% / 57% | 91% / 90% | 30 ms / 27% |

In English, Cohere's heads put about 90% of boundaries within 20 ms of the reference against 45% for the Qwen3 aligner, whose errors fall on whole tens of milliseconds. Japanese is the other way round: the aligner is closer (97% of token edges within 50 ms against 73%). Cohere times Japanese per decoder token, so a character edge inside a multi-character token has no time of its own and is not scored, which is why its coverage stays at 95% even with the reference text. A supplied transcript now times as well as Cohere's own: the reference-text and own-transcript rows are within a point of each other in both languages.

Against Cohere's own `align_word_timestamps` (the 28 snapshot clips with the published transcripts, measured on Yuwp's former MLX port, whose word timer CohereKit carries over; not re-measured on CohereKit), Yuwp's native word times land within 10 ms on 1,871 of 1,884 boundaries for the 2B and 1,905 of 1,906 for Nano; Japanese is the 2B's weakest language (94.7%), and Nano's one miss is Vietnamese.

### Cohere Transcribe 2 live

Cohere Transcribe 2 and Nano (macOS 26 and later) can be the live model, in the app's dictation picker and as `yuwp-asr --model`; `/v1/info` then reports `decode_mode: windowRedecode` and the model's `streaming: window_redecode`. The live session is CohereKit's `CohereLiveSession` with its defaults. Each 160 ms step re-encodes the last two seconds of audio (the FastConformer has no cache), decodes that window from the prompt, and commits only the text two consecutive decodes agree on, holding one unit back; the checkpoint's own word timing heads place the committed boundary so the window re-bases there. On top of that: an RMS speech gate, a Silero VAD pause rule that ends a segment after 900 ms below threshold and decodes each finished segment again as one batch pass, a whole-window CTC blank veto that keeps a step whose window the timing head hears as blank from showing text, and kana/Hangul suppression. A take's language candidates are the stream's `language`, then this Mac's preferred languages (`Locale.preferredLanguages`, as Oppi reads the device's); live steps never write kana unless Japanese is among them, nor Hangul unless Korean is. Contextual hints carry no language and do not change them. Feed responses and stdio responses add `words: [{word, start, end}]` with the words committed since the previous response, timed on the session clock. At stop the batch role transcribes the whole take and its text replaces the live text, even when it is empty: the Cohere 2B in the app's default setup, or the live model itself without a separate `--batch-model`. The live text stays only when that pass fails, and a take the server's VAD heard no speech in ends empty without a pass, as in Oppi. Realtime items on a Cohere live model (and `yuwp_live` items) skip CohereKit's pause pass, which rewrites earlier text, so their append-only deltas keep coming.

M3U, release build, dictation replay harness (`benchmarks/cli.py dictation run`, HTTP stream route, 100 ms chunks, Cohere 2B stop pass for every row; labels `coherekit2-*` and `kit011-*` in `benchmarks/fixtures/dictation-replay/runs`). Live error is the text at stop before the final pass; first word is the audio time from speech onset to the first displayed word, median; stop → final is the wall time of the stop request, median.

| Live model | FLEURS-28 live / final | zh-conversation live / final (CER) | First word, zh-conversation | Phantom words on 12 noise-only takes, shown / in final | Stop → final, FLEURS-28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R2T2 8-bit, installed Yuwp.app 0.4.0 (`kit011-b`) | 23.6% / 11.5% | 9.8% / 20.2% | 0.70 s | 0 / 0 | 174 ms |
| R2T2 8-bit, YuwpKit 0.1.1 (`kit011-n1`) | 23.6% / 11.5% | 9.8% / 20.2% | 0.70 s | 0 / 0 | 168 ms |
| Cohere Transcribe 2 Nano | 31.3% / 11.5% | 22.2% / 20.2% | 0.22 s | 26 / 0 | 143 ms |
| Cohere Transcribe 2 (2B) | 40.3% / 11.5% | 16.0% / 20.2% | 0.22 s | 32 / 0 | 157 ms |
| R2T2 8-bit, installed Yuwp.app 0.4.0, personal takes (`personal-kit011-b`) | en 4.7% / 8.8% | 10.6% / 13.5% | 0.95 s | — | 170 ms (all 299) |
| R2T2 8-bit, YuwpKit 0.1.1, personal takes (`personal-kit011-n1`) | en 4.7% / 6.1% | 10.6% / 11.9% | 0.95 s | — | 172 ms (all 299) |

Cohere live shows words sooner and its stop is faster, but its live text is less accurate than R2T2's and it can show words in noise while you talk. The two personal rows replay the owner's 299 saved takes (214 en, 85 zh) on this Mac only, and commit aggregates only; their columns are the English and Chinese takes rather than FLEURS-28 and zh-conversation, and the set has no noise-only takes. On them the CohereKit stop pass cuts final error from 11.5% to 9.4% with the same live text and first word, and no runaway finals (2 on the installed app).

### Long-form subtitles: en, zh, ja

Measured on Yuwp's former MLX Cohere engine, before CohereKit replaced it; not re-measured on CohereKit.

M3U, same build. The test set has twelve CC BY YouTube recordings of 15 to 38 minutes (5.2 hours), four per language: lectures, conversations, podcasts, panels. Each is scored against its human subtitle track; the dataset and scoring are described in [`benchmarks/fixtures/subtitle-multilingual`](benchmarks/fixtures/subtitle-multilingual/README.md). Every system uses default subtitle chunking and no `language` hint: ≤30 s VAD clips, except Cohere with native timing, which gets windows of up to 120 s (see above). "In cue" is the share of matched words or characters whose start lies within 0.25 s of their human cue. Human cues are coarse and edited, so compare the rows with each other rather than treating the numbers as absolute accuracy. Wall/audio is over all twelve recordings; peak is the server's largest footprint, which for the Cohere rows includes the Qwen3-ASR 0.6B live model the benchmark's server also loads, and for the aligner rows the 0.6B forced aligner. Any recording that started or ended with a 1-minute load average above 4 was rerun. Reproduce with `uv run benchmarks/cli.py asr multilingual-subtitles run --run-id <id>`, then `score`.

| System | en WER | zh CER | ja CER | In cue en / zh / ja | Wall/audio | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R2T2 8-bit + aligner | 5.3% | 20.5% | 34.8% | 98.5 / 97.3 / 86.6% | 0.030 | 18.4 GiB |
| Cohere 2B + native timing | 7.2% | 19.7% | 12.6% | 98.9 / 97.1 / 87.9% | 0.006 | 8.6 GiB |
| Cohere 2B + aligner | 7.5% | 20.2% | 13.7% | 98.7 / 97.3 / 87.2% | 0.016 | 11.2 GiB |
| Nano + native timing | 7.5% | 20.7% | 13.1% | 98.9 / 97.1 / 87.8% | 0.003 | 5.6 GiB |
| Nano + aligner | 7.9% | 21.8% | 14.2% | 98.8 / 97.3 / 87.1% | 0.011 | 7.5 GiB |

Native timing matches the aligner's in-cue share in every language with one model pass instead of two: 60% (2B) and 74% (Nano) less wall time and 2.6 GiB (2B) and 1.9 GiB (Nano) less memory. Its 120 s windows also give the model more context than the aligner path's 30 s clips, and its error rate is lower in every language. On Japanese it puts cue onsets closer to the human cue (median 0.30 s against 0.48 s for the 2B). Cohere and Nano keep Chinese and Japanese in their language: at most 0.7% of segments are mostly Latin script, names and loanwords inside the line. Their English trails R2T2 because they keep fillers that edited subtitles drop; their Japanese is far ahead.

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
