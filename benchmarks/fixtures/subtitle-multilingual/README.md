# Long-form multilingual subtitle benchmark (en, zh, ja)

Twelve long recordings, four per language, judged as transcription and subtitle
timing against their human subtitle tracks. `manifest.json` pins every
recording: URL, video id, title, channel, upload date, license, duration, the
audio format and the subtitle track, and the SHA-256 of both downloaded files.
Audio and subtitles are never committed. They are fetched into
`benchmarks/data/subtitle-multilingual/`, which Git ignores.

```bash
uv run benchmarks/cli.py asr multilingual-subtitles prepare              # download + verify hashes
uv run benchmarks/cli.py asr multilingual-subtitles run --run-id <id>    # all four systems, scratch ports
uv run benchmarks/cli.py asr multilingual-subtitles score --run-id <id>  # tables -> runs/<id>/report.md
```

`run` starts one `yuwp-asr serve` per system on a scratch port (from 7961; never
7936), one at a time, and posts each file with `response_format=json&debug=true`.
Per file it keeps the raw JSON (`debug.chunks[].items` are the timed words or
characters), an SRT, and the wall time and memory peak under
`runs/<id>/<system>/`. `--system`, `--language` and `--id` narrow a run.

| System | `serve` | request |
| :-- | :-- | :-- |
| `nemotron-native` | `--model Qwen3-ASR-0.6B-bf16 --batch-model Nemotron-4bit --aligner-model ForcedAligner` | `timestamp_source=native` |
| `nemotron-aligner` | same | `timestamp_source=aligner` |
| `qwen3-1.7b-aligner` | `--model Qwen3-ASR-1.7B-bf16 --aligner-model ForcedAligner` | — |
| `r2t2-8bit-aligner` | `--model Confucius4-R2T2-8bit --aligner-model ForcedAligner` | — |
| `cohere-2-native` | `--model Qwen3-ASR-0.6B-bf16 --batch-model cohere-transcribe-2.0 --aligner-model ForcedAligner` | `timestamp_source=native` |
| `cohere-2-aligner` | same | `timestamp_source=aligner` |

The Nemotron and Cohere servers carry the 0.6B live model because `serve` needs
a streaming live role; those families are batch-only. Its ~1.2 GB is part of
their memory peak. No request sets `language`, so each system sees the same
unhinted input that a user would send. Every system uses its default subtitle
chunking (VAD pauses, then a hard 30 s cap). `--send-language` sends each
recording's language as the request's `language` field instead; the README
paragraph quotes that run for Cohere (`--system cohere-2-aligner`, with and
without `--send-language`).

## Recordings

All are YouTube uploads whose `license` (yt-dlp) is "Creative Commons
Attribution license (reuse allowed)", i.e. CC BY 3.0. Each has a human
(uploader) subtitle track in the spoken language. Automatic captions are never
used.

| id | Style | Channel | Minutes | Track | Reference character |
| :-- | :-- | :-- | --: | :-- | :-- |
| `en-yale-dawn-of-freedom` | lecture | YaleCourses | 34.9 | en | professional, light cleanup |
| `en-engineerguy-candle-4` | staged lecture (Faraday's text) | engineerguy | 20.0 | en | verbatim of a script |
| `en-nhgri-gwas-panel` | multi-speaker panel | NHGRI | 37.7 | en | near-verbatim, `[Name]` speaker labels |
| `en-sanders-mamdani` | two-person conversation | Zohran Mamdani for NYC | 14.6 | en-US | lightly edited |
| `ja-jwac-accessibility-seminar` | seminar talk | ウェブアクセシビリティ基盤委員会 | 16.9 | ja | edited: fillers and restarts removed |
| `ja-gmo-horie-kumagai` | two-person 対談 | GMOインターネットグループ | 23.8 | ja | lightly edited |
| `ja-niwashi-taidan` | two-person 対談 | Yokohama Meister (Toru Kinoshita) | 35.0 | ja | edited and partial: some speech is not subtitled |
| `ja-pekopeko-podcast-24` | podcast monologue | peko peko vlog | 38.3 | ja | near-verbatim |
| `zh-beijing-girls-podcast-68` | two-host podcast | 听俩北京姑娘闲聊 | 26.8 | zh-CN | near-verbatim, fillers kept |
| `zh-animal-thought-roundtable-1` | Taiwanese roundtable, multi-speaker | 動物當代思潮 | 23.6 | zh-TW | lightly edited, Traditional |
| `zh-lazy-chinese-marriage` | learner podcast, slow | Lazy Chinese | 19.5 | zh-Hans | near-verbatim, with untimed narration gaps |
| `zh-geekerwan-ai-paimon` | tech video, game audio and music | 极客湾Geekerwan | 20.4 | zh-CN | edited |

"Reference character" comes from reading the tracks next to the four systems'
output. It decides how much an error rate says about a model rather than about
the editing.

Attribution, as CC BY requires, is in each manifest entry's `attribution`.
Credit the channel and link the video whenever results quote subtitle text or
show excerpts. Open Yale Courses also publishes the same lecture under CC BY-NC-SA on its own
site. YouTube's CC BY label covers only this upload, and the data stays local.

`prepare` uses yt-dlp's `web_embedded` player client. The default web client
hits YouTube's bot check after a few requests, and the embedded client still
serves these videos' formats and manual tracks. Audio is the original-language
AAC track (`140`, or `140-N` where YouTube lists dubbed tracks). A hash
mismatch means the upstream file changed, so results from different file
versions must not be mixed.

## Scoring

**Normalization**, identical for every system (`transcript_metrics`):

- NFKC folds full-width forms to half-width.
- Text is casefolded.
- Apostrophes inside words are removed.
- Every Unicode punctuation and symbol character is removed.
- Chinese is folded to Simplified (OpenCC `t2s`) on both sides, so a
  Traditional reference and Simplified output compare.
- Numbers are not normalized: "1942" and "nineteen forty-two" differ. Human
  tracks write numbers as digits mostly, as the models do.

On the reference side, the scorer removes:

- markup;
- bracketed or parenthesized annotations (`[Music]`, `（笑）`, `[Dr. Name]`);
- `>>` and leading-dash turn markers;
- `NAME:` labels.

**Transcript error**: corpus WER for English (words), CER for Chinese and
Japanese (characters, whitespace removed), over the whole recording.

**Timing**: reference tokens are aligned to the hypothesis's timed tokens by
minimum edit distance. Only exact matches are timed, and each reference token
belongs to the cue that contains it.

- *Onset in cue ±tol*: share of matched tokens whose start lies inside its
  reference cue, widened by 0.25 s or 1 s.
- *Word onset outside cue*: how far a matched token's start lies outside its
  cue (0 inside). Median and p90.
- *Cue onset / offset error*: for cues whose first (last) token is matched,
  hypothesis start minus cue start (hypothesis end minus cue end). Median of
  absolute values, p90, and the signed median (bias).
- *Missed cues*: cues with no hypothesis token starting within 0.5 s of them.
- *Words in ≥5 s gaps*: hypothesis tokens starting more than 1 s inside a
  stretch of 5 s or more with no cue, as a count and per gap minute. These
  stretches hold music, applause, silence, or speech the editor left out.
  Read the per-file examples before calling a word hallucinated.

**Limits**: human cues are coarse. They are line breaks of readable text,
often edited, sometimes offset by a few hundred milliseconds, and some
recordings leave speech unsubtitled. The timing numbers compare systems
against the same cues; they are not absolute word-boundary accuracy.

**Speed and memory**: wall time of the HTTP request divided by the audio
duration, for each recording and pooled per language. Peak memory is the
server process's `phys_footprint` (MLX buffers live in unified memory and count
there), sampled every 200 ms during the request.
