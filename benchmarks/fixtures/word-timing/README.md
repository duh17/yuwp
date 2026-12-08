# Word-timing reference sets (English, Japanese)

References for scoring word, token and character timestamps (Cohere Transcribe 2 native timing, the
Qwen3 forced aligner). Commands are in [../../README.md](../../README.md#word-timing); `plan.json`
pins every download.

## Public sets

| Set | Language | Clips | Minutes | Licence | Commercial use | Account | In the repo |
| :-- | :-- | --: | --: | :-- | :-- | :-- | :-- |
| [LibriSpeech test-clean](https://www.openslr.org/12) | en | 200 (5 seeded per speaker, 40 speakers) | 26.4 | CC BY 4.0 | yes | no | [`references/librispeech.json`](references/librispeech.json) |
| [FM44 CORPUS Volume 1 v1.1](https://doi.org/10.5281/zenodo.24827034) | ja | 100 (all) | 7.5 | CC BY 4.0 | yes | no | [`references/fm44.json`](references/fm44.json) |

Attribution: LibriSpeech ASR corpus, V. Panayotov, G. Chen, D. Povey, S. Khudanpur (OpenSLR 12),
CC BY 4.0; FM44 CORPUS Volume 1, MATANO Fumiyoshi, doi:10.5281/zenodo.24827034, CC BY 4.0. The
references are derived timing data (our aligners' output over their audio and transcripts); audio is
never committed.

Neither set has human-made word timings. Every reference here is agreement between two aligners, not
ground truth.

## Other sets

`timing import` brings any set into the same layout, so the scorer and the reference aligners run on
it unchanged:

- `--clips`: JSONL, one `{"clip": id, "audio": path, "text": transcript}` per line (any audio ffmpeg
  reads; stored as 16 kHz mono WAV).
- `--meta`: the set's `set.json` without `name`: `language` (`en` or `ja`), `selection`, `sources`
  (`{asset: {url, sha256, license}}`), and `external_voters` (`{voter: family}`) for voters imported
  instead of run.
- `--human` (optional): JSONL of `{"clip": id, "words" | "phones": [[start, end, label], ...]}` in
  seconds: timed words (English) or OpenJTalk phone names (Japanese). With it, `build` checks every
  consensus rule against the human times and every scorer also scores against them.
- `--vote VOTER=PATH` (optional): the same JSONL as one voter's votes, which `align` then leaves alone.

Pass `--root` to keep a set's data apart. Sets whose licence restricts commercial use, or that need an
account or click-through, are scored locally only and stay in the ignored `benchmarks/local/`;
[`../../lib/test_restricted_datasets.py`](../../lib/test_restricted_datasets.py) fails when a tracked
file names one.

## Units

- English: one unit per word (lower case, letters, digits, apostrophes).
- Japanese: the text is split into UniDic short-unit tokens (fugashi + unidic-lite). Inside a token each
  kana mora is a unit and each kanji run is one unit, lined up with the token's spoken form (`pron`):
  particle は and へ map to the わ and え morae, a spelled long vowel (こう, けい, ー) joins the mora before
  it because it has no acoustic edge of its own, small ゃゅょ belong to their mora, っ is its own unit.
  Kanji runs keep only their outer edges (今日 = きょう cannot be split per character). Digits and other
  tokens without a reading are units that the phone aligners cannot time.
- Pause-adjacent boundaries (clip edges, punctuation, or a gap of 100 ms or more) are flagged and
  reported separately: every aligner, and so every reference, is weakest there.

## How references are made

Three aligner families run on every set, each in its own isolated environment:

| Vote | English | Japanese |
| :-- | :-- | :-- |
| HMM (anchor) | Montreal Forced Aligner 3.4.5, `english_us_arpa` 3.0.0 | MFA `japanese_mfa` 3.0.0 |
| CTC wav2vec2 (20 ms) | `facebook/wav2vec2-base-960h` | `reazon-research/japanese-wav2vec2-large-rs35kh` |
| CTC FastConformer (80 ms) | `nvidia/parakeet-ctc-1.1b` | `nvidia/parakeet-tdt_ctc-0.6b-ja` (CTC head) |

Cohere Transcribe and the Qwen3 forced aligner never vote: they are the systems under test. All
models are ungated; none needed an account. The Japanese wav2vec2 voter is
`reazon-research/japanese-wav2vec2-large-rs35kh` (revision `2162c9e`), licensed Apache-2.0 as
published on its model card.

**Consensus rule:** a unit start or end is kept only when the HMM and wav2vec2 voters both time it and
agree within **20 ms** after two corrections; the reference time is the HMM voter's.

1. Where the HMM voter places two units with no pause between them, the CTC voter's end of the first
   unit is taken from its start of the second. A CTC spike marks where a token begins; the frame
   after its last spike says little about where it ends.
2. The CTC voter is shifted by its median offset to the HMM voter over the whole set, for starts and
   ends separately (start / end: +50 / +40 ms on both sets; each reference file records its own).

The FastConformer voters are not part of the rule: their 80 ms frames scatter far more than the other
two. Their votes stay on the spot-check pages.

## Coverage

| Set | Boundaries | Kept | Token edges kept |
| :-- | --: | --: | --: |
| LibriSpeech | 8,446 | 3,780 (44.8%) | same (words) |
| FM44 | 4,054 | 1,130 (27.9%) | 804 / 2,636 (30.5%) |

## Scoring

Input: JSONL, one line per clip, `{"clip": id, "items": [{"text", "start", "end"}]}` in seconds; items
are whatever the system emits. Hypothesis and reference are matched on normalized text (words for
English, characters for Japanese) with Levenshtein `equal` blocks, so only correctly recognised text is
scored. An item's start is scored against the reference start of the unit its first character or word
falls on, when that is also the unit's first; ends likewise. Per boundary, e = hypothesis − reference:
mean, median and p90 |e|, bias (mean e), % within 20 / 50 / 100 ms, and coverage (scored ÷ kept
reference boundaries), for starts, ends and both, all / inner / pause-adjacent. Japanese has two
levels: character (every unit edge) and token (UniDic token edges only).

`timing qwen3` runs today's Qwen3 forced aligner (`align-test`, the reference text, one call per clip)
and `timing native` a batch model's own timing heads through `yuwp-asr serve`; both write
`runs/<system>/<set>.jsonl` and its score. Current numbers: [../../../README.md](../../../README.md#word-timing-accuracy).

## Spot check

`timing spotcheck` writes `<root>/spotcheck/{en,ja}/index.html`: 200 seeded kept boundaries per
language (Japanese: half inside tokens, half at token edges), each with its audio (±0.6 s, embedded),
the text on both sides of the boundary, before / after / ±150 ms playback, the waveform with the
reference (red) and each aligner (grey), and OK / off > 50 ms / wrong text buttons saved in the
browser with a JSON export. The set fails if more than 5% of judged boundaries are off by more than
50 ms. `textgrids/` holds Praat TextGrids (reference and per-aligner point tiers) with the audio of
every sampled clip.

## Limits

- No human timings in the public sets: an error here is distance from two agreeing aligners, and the
  references inherit the HMM aligner's precision (10 ms frames).
- Agreement keeps easy boundaries (inside continuous speech, at clear onsets); absolute errors on the
  kept set flatter every system. Always read coverage next to the error numbers, and compare systems on
  the same set, never across sets.
- Pause-adjacent boundaries are the weakest reference; they are reported separately.
- Read speech only: no spontaneous or conversational speech, no noisy audio.
- Whether any aligner or system under test saw these recordings in training was not checked
  (`japanese_mfa`'s training corpora are not documented; LibriSpeech is in many English training sets).
