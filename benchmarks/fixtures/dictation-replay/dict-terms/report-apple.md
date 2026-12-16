# Dictionary-term eval

Dictionary `benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt` (44 phrases); clips per group: negative 82, personal 273, synthetic 50; personal rows count the `en` takes only, every run rescored on that subset.

Recall counts each term occurrence in a reference (as written, case-sensitive) that the final text contains: *loose* ignores case, punctuation, hyphens and spacing (`Cohere Metal` counts for `cohere-metal`, `coherent metal` does not); *exact* needs the written form. False insertions are term occurrences in the final text above the reference's count (loose: any case; exact: the written form, so `fish` → `Fish` counts), shown as loose / exact counts, loose per clip and loose / exact per hour of audio; every dictionary phrase is active on every clip, including the no-speech `negative/noise` takes. WER on English clips, CER on all. Final ms is the stop-to-final time: CohereBench's final-pass processing time (`final_proc_s`) for oppi-cohere; for apple-speech / apple-dictation (audio fed in 100 ms chunks at real time) the wall time from the end of the audio to the last finalized result after `finalizeAndFinishThroughEndOfInput`. Personal takes' references are the Yuwp server's transcript at recording time; only aggregates are shown.

| group | run | engine | clips | audio min | terms | recall loose | recall exact | false ins. loose / exact | per clip | per hour loose / exact | clips w/ ins. | WER | CER | final ms p50 / p90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic | `dict-apple-speech-base` | apple-speech | 50 | 4.0 | 103 | 58.2% | 16.5% | 2 / 3 | 0.04 | 29.7 / 44.5 | 2 | 23.0% | 5.2% | 74 / 133 |
| synthetic | `dict-apple-speech-dict` | apple-speech | 50 | 4.0 | 103 | 58.2% | 16.5% | 2 / 3 | 0.04 | 29.7 / 44.5 | 2 | 23.0% | 5.2% | 67 / 78 |
| synthetic | `dict-apple-dictation-base` | apple-dictation | 50 | 4.0 | 103 | 41.8% | 10.7% | 1 / 3 | 0.02 | 14.8 / 44.5 | 1 | 30.2% | 11.3% | 72 / 168 |
| synthetic | `dict-apple-dictation-dict` | apple-dictation | 50 | 4.0 | 103 | 69.9% | 64.1% | 1 / 1 | 0.02 | 14.8 / 14.8 | 1 | 19.2% | 8.5% | 71 / 149 |
| synthetic | `dict-proto-base` | oppi-cohere | 50 | 4.0 | 103 | 57.3% | 23.3% | 2 / 3 | 0.04 | 29.7 / 44.5 | 2 | 18.8% | 4.0% | 28 / 48 |
| synthetic | `dict-proto-best` | oppi-cohere | 50 | 4.0 | 103 | 73.8% | 72.8% | 2 / 2 | 0.04 | 29.7 / 29.7 | 2 | 8.9% | 3.5% | 30 / 41 |
| synthetic | `dict-proto-conservative` | oppi-cohere | 50 | 4.0 | 103 | 69.9% | 68.9% | 2 / 2 | 0.04 | 29.7 / 29.7 | 2 | 9.1% | 3.5% | 30 / 50 |
| personal | `dict-apple-speech-base` | apple-speech | 265 | 135.9 | 348 | 55.8% | 39.7% | 11 / 11 | 0.042 | 4.9 / 4.9 | 9 | 13.2% | 8.8% | 55 / 149 |
| personal | `dict-apple-speech-dict` | apple-speech | 265 | 135.9 | 348 | 55.8% | 39.7% | 11 / 11 | 0.042 | 4.9 / 4.9 | 9 | 13.2% | 8.8% | 38 / 123 |
| personal | `dict-apple-dictation-base` | apple-dictation | 265 | 135.9 | 348 | 44.5% | 21.8% | 7 / 8 | 0.026 | 3.1 / 3.5 | 6 | 15.7% | 10.1% | 155 / 226 |
| personal | `dict-apple-dictation-dict` | apple-dictation | 265 | 135.9 | 348 | 55.8% | 47.7% | 18 / 34 | 0.068 | 7.9 / 15.0 | 16 | 15.2% | 9.8% | 165 / 230 |
| personal | `dict-proto-base` | oppi-cohere | 265 | 135.9 | 348 | 89.4% | 77.9% | 19 / 20 | 0.072 | 8.4 / 8.8 | 17 | 9.1% | 6.5% | 71 / 127 |
| personal | `dict-proto-best` | oppi-cohere | 265 | 135.9 | 348 | 91.7% | 89.4% | 25 / 47 | 0.094 | 11.0 / 20.8 | 23 | 8.8% | 6.5% | 86 / 144 |
| personal | `dict-proto-conservative` | oppi-cohere | 265 | 135.9 | 348 | 90.2% | 87.9% | 23 / 45 | 0.087 | 10.2 / 19.9 | 21 | 8.7% | 6.5% | 82 / 156 |
| negative | `dict-apple-speech-base` | apple-speech | 82 | 9.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.1 | 0 | 1.6% | 0.8% | 84 / 206 |
| negative | `dict-apple-speech-dict` | apple-speech | 82 | 9.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.1 | 0 | 1.6% | 0.8% | 71 / 190 |
| negative | `dict-apple-dictation-base` | apple-dictation | 82 | 9.9 | 0 | – | – | 0 / 3 | 0.0 | 0.0 / 18.2 | 0 | 6.0% | 2.8% | 41 / 144 |
| negative | `dict-apple-dictation-dict` | apple-dictation | 82 | 9.9 | 0 | – | – | 1 / 7 | 0.012 | 6.1 / 42.5 | 1 | 6.3% | 2.8% | 60 / 148 |
| negative | `dict-proto-base` | oppi-cohere | 82 | 9.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.1 | 0 | 1.5% | 0.6% | 28 / 52 |
| negative | `dict-proto-best` | oppi-cohere | 82 | 9.9 | 0 | – | – | 1 / 5 | 0.012 | 6.1 / 30.3 | 1 | 1.8% | 0.6% | 31 / 58 |
| negative | `dict-proto-conservative` | oppi-cohere | 82 | 9.9 | 0 | – | – | 0 / 4 | 0.0 | 0.0 / 24.3 | 0 | 1.8% | 0.6% | 31 / 64 |
| negative/tts | `dict-apple-speech-base` | apple-speech | 28 | 1.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 64.2 | 0 | 5.4% | 3.8% | 74 / 94 |
| negative/tts | `dict-apple-speech-dict` | apple-speech | 28 | 1.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 64.2 | 0 | 5.4% | 3.8% | 66 / 85 |
| negative/tts | `dict-apple-dictation-base` | apple-dictation | 28 | 1.9 | 0 | – | – | 0 / 3 | 0.0 | 0.0 / 96.2 | 0 | 9.0% | 6.2% | 34 / 84 |
| negative/tts | `dict-apple-dictation-dict` | apple-dictation | 28 | 1.9 | 0 | – | – | 1 / 7 | 0.036 | 32.1 / 224.6 | 1 | 10.4% | 6.1% | 54 / 102 |
| negative/tts | `dict-proto-base` | oppi-cohere | 28 | 1.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 64.2 | 0 | 4.7% | 2.9% | 23 / 28 |
| negative/tts | `dict-proto-best` | oppi-cohere | 28 | 1.9 | 0 | – | – | 1 / 5 | 0.036 | 32.1 / 160.4 | 1 | 6.1% | 2.9% | 27 / 41 |
| negative/tts | `dict-proto-conservative` | oppi-cohere | 28 | 1.9 | 0 | – | – | 0 / 4 | 0.0 | 0.0 / 128.3 | 0 | 6.1% | 2.9% | 25 / 44 |
| negative/librispeech | `dict-apple-speech-base` | apple-speech | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.6% | 0.1% | 143 / 292 |
| negative/librispeech | `dict-apple-speech-dict` | apple-speech | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.6% | 0.1% | 115 / 286 |
| negative/librispeech | `dict-apple-dictation-base` | apple-dictation | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 5.2% | 2.0% | 84 / 210 |
| negative/librispeech | `dict-apple-dictation-dict` | apple-dictation | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 5.2% | 2.0% | 101 / 208 |
| negative/librispeech | `dict-proto-base` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 40 / 59 |
| negative/librispeech | `dict-proto-best` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 46 / 71 |
| negative/librispeech | `dict-proto-conservative` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 45 / 77 |
| negative/noise | `dict-apple-speech-base` | apple-speech | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 27 / 30 |
| negative/noise | `dict-apple-speech-dict` | apple-speech | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 26 / 30 |
| negative/noise | `dict-apple-dictation-base` | apple-dictation | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 16 / 52 |
| negative/noise | `dict-apple-dictation-dict` | apple-dictation | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 25 / 92 |
| negative/noise | `dict-proto-base` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 25 / 29 |
| negative/noise | `dict-proto-best` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 23 / 30 |
| negative/noise | `dict-proto-conservative` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 25 / 57 |

`setContext` outcome per take (Apple engines; `none` is a run without a dictionary):

- `dict-apple-speech-base` apple-speech: base: none ×397
- `dict-apple-speech-dict` apple-speech: dict: ok ×397
- `dict-apple-dictation-base` apple-dictation: base: none ×397
- `dict-apple-dictation-dict` apple-dictation: dict: ok ×397

## Selected terms

Hits (loose / exact) of the occurrences on public clips and personal takes; heard-as from public clips only.

| term | run | engine | public loose / exact of n | personal loose / exact of n | heard as (public) |
|---|---|---|---:|---:|---|
| Oppi | `dict-apple-speech-base` | apple-speech | 0 / 0 of 7 | 1 / 0 of 11 | “opi” ×3, “appi” ×2, “abi” ×1, “opian” ×1 |
| Oppi | `dict-apple-speech-dict` | apple-speech | 0 / 0 of 7 | 1 / 0 of 11 | “opi” ×3, “appi” ×2, “abi” ×1, “opian” ×1 |
| Oppi | `dict-apple-dictation-base` | apple-dictation | 0 / 0 of 7 | 0 / 0 of 11 | “oppy” ×3, “hobby” ×1, “obby” ×1, “op” ×1, “opie” ×1 |
| Oppi | `dict-apple-dictation-dict` | apple-dictation | 6 / 6 of 7 | 1 / 1 of 11 | “hobby” ×1 |
| Oppi | `dict-proto-base` | oppi-cohere | 0 / 0 of 7 | 1 / 0 of 11 | “opi” ×4, “obi” ×1, “oppie” ×1, “oppy” ×1 |
| Oppi | `dict-proto-best` | oppi-cohere | 6 / 6 of 7 | 6 / 5 of 11 | “obi” ×1 |
| Oppi | `dict-proto-conservative` | oppi-cohere | 6 / 6 of 7 | 6 / 5 of 11 | “obi” ×1 |
| Yuwp | `dict-apple-speech-base` | apple-speech | 0 / 0 of 6 | 1 / 0 of 3 | “yoop” ×2, “(dropped)” ×1, “yup” ×1, “you” ×1, “yuk” ×1 |
| Yuwp | `dict-apple-speech-dict` | apple-speech | 0 / 0 of 6 | 1 / 0 of 3 | “yoop” ×2, “(dropped)” ×1, “yup” ×1, “you” ×1, “yuk” ×1 |
| Yuwp | `dict-apple-dictation-base` | apple-dictation | 0 / 0 of 6 | 0 / 0 of 3 | “(dropped)” ×3, “you” ×3 |
| Yuwp | `dict-apple-dictation-dict` | apple-dictation | 2 / 2 of 6 | 0 / 0 of 3 | “(dropped)” ×2, “you” ×2 |
| Yuwp | `dict-proto-base` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Yuwp | `dict-proto-best` | oppi-cohere | 1 / 1 of 6 | 1 / 1 of 3 | “(dropped)” ×2, “you” ×1, “upe” ×1, “yuki” ×1 |
| Yuwp | `dict-proto-conservative` | oppi-cohere | 0 / 0 of 6 | 1 / 1 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| cohere-metal | `dict-apple-speech-base` | apple-speech | 4 / 0 of 4 | – | – |
| cohere-metal | `dict-apple-speech-dict` | apple-speech | 4 / 0 of 4 | – | – |
| cohere-metal | `dict-apple-dictation-base` | apple-dictation | 3 / 0 of 4 | – | “code here metal” ×1 |
| cohere-metal | `dict-apple-dictation-dict` | apple-dictation | 4 / 4 of 4 | – | – |
| cohere-metal | `dict-proto-base` | oppi-cohere | 3 / 0 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-proto-best` | oppi-cohere | 3 / 3 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-proto-conservative` | oppi-cohere | 3 / 3 of 4 | – | “co hear metal” ×1 |
| Herdr | `dict-apple-speech-base` | apple-speech | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-apple-speech-dict` | apple-speech | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-apple-dictation-base` | apple-dictation | 0 / 0 of 2 | 0 / 0 of 6 | “her” ×1, “her her” ×1 |
| Herdr | `dict-apple-dictation-dict` | apple-dictation | 1 / 1 of 2 | 5 / 5 of 6 | “her her” ×1 |
| Herdr | `dict-proto-base` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-proto-best` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-proto-conservative` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Qwen | `dict-apple-speech-base` | apple-speech | 0 / 0 of 3 | 0 / 0 of 5 | “quinn” ×2, “chuan” ×1 |
| Qwen | `dict-apple-speech-dict` | apple-speech | 0 / 0 of 3 | 0 / 0 of 5 | “quinn” ×2, “chuan” ×1 |
| Qwen | `dict-apple-dictation-base` | apple-dictation | 0 / 0 of 3 | 0 / 0 of 5 | “quinn” ×2, “which 1” ×1 |
| Qwen | `dict-apple-dictation-dict` | apple-dictation | 0 / 0 of 3 | 1 / 1 of 5 | “quinn” ×2, “which 1” ×1 |
| Qwen | `dict-proto-base` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-proto-best` | oppi-cohere | 1 / 1 of 3 | 2 / 2 of 5 | “qian” ×1, “coin” ×1 |
| Qwen | `dict-proto-conservative` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Jev | `dict-apple-speech-base` | apple-speech | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-apple-speech-dict` | apple-speech | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-apple-dictation-base` | apple-dictation | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-apple-dictation-dict` | apple-dictation | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-proto-base` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-proto-best` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-proto-conservative` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |

## `dict-apple-speech-base` apple-speech: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Oppi | 7 | 0 | 0 | 0 / 0 | “opi” ×3, “appi” ×2, “abi” ×1, “opian” ×1 |
| Yuwp | 6 | 0 | 0 | 0 / 0 | “yoop” ×2, “(dropped)” ×1, “yup” ×1, “you” ×1, “yuk” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quinn” ×2, “chuan” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “oh mlx” ×2 |
| AuK | 2 | 0 | 0 | 0 / 0 | “ock” ×1, “lock” ×1 |
| DeepInfer | 2 | 0 | 0 | 0 / 0 | “deep and fur” ×1, “deep in fur” ×1 |
| Ghostty | 2 | 0 | 0 | 0 / 0 | “ghostie” ×1, “ghosty” ×1 |
| Grok | 2 | 0 | 0 | 0 / 0 | “go” ×1, “groc” ×1 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| OppiCore | 2 | 0 | 0 | 0 / 0 | “opicore” ×1, “opicor” ×1 |
| SQLite | 2 | 0 | 0 | 0 / 0 | “sq light” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua to” ×1, “yeah yeah 2” ×1 |
| kypu | 2 | 0 | 0 | 0 / 0 | “kaipu” ×1, “kai pu” ×1 |
| Pi | 3 | 2 | 2 | 0 / 0 | “pie” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Pi | 98 | 22 | 14 | 1 / 1 |
| Grok | 35 | 0 | 0 | 0 / 0 |
| Oppi | 11 | 1 | 0 | 0 / 0 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Opus | 31 | 26 | 18 | 2 / 2 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| UIKit | 28 | 24 | 21 | 0 / 1 |
| Rex | 19 | 17 | 17 | 0 / 0 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| SQLite | 2 | 0 | 0 | 0 / 0 |
| MLX | 21 | 20 | 20 | 2 / 2 |
| DeepSeek | 6 | 5 | 0 | 0 / 0 |
| clanker farm | 2 | 1 | 0 | 0 / 0 |
| mlx serve | 2 | 1 | 0 | 1 / 0 |
| Drama 3 | 1 | 0 | 0 | 0 / 0 |

Public clips with a miss or a false insertion (35):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-00 | Oppi → “appi” | – / – |
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-04 | Ghostty → “ghostie”; Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “quinn” | – / – |
| dict-pos-07 | Grok → “go” | – / – |
| dict-pos-08 | Oppi → “opi” | – / – |
| dict-pos-09 | AuK → “ock”; Jev → “jeff” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua to” | – / – |
| dict-pos-14 | SQLite → “sq light” | – / – |
| dict-pos-15 | OppiCore → “opicore” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-20 | kypu → “kaipu” | – / – |
| dict-pos-23 | Yuwp → “yup” | – / – |
| dict-pos-24 | Oppi → “abi” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-26 | Oppi → “appi” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai pu” | – / – |
| dict-pos-30 | Claude → “clot”; Oppi → “opian”; Yuwp → “yoop” | – / – |
| dict-pos-31 | Grok → “groc”; Qwen → “chuan” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-36 | Oppi → “opi” | – / – |
| dict-pos-37 | OppiCore → “opicor”; UIKit → “you ikit” | – / – |
| dict-pos-38 | SQLite → “sq light” | – / – |
| dict-pos-40 | Ghostty → “ghosty”; Yuwp → “yoop” | – / – |
| dict-pos-43 | DeepInfer → “deep in fur” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “yeah yeah 2” | – / – |
| dict-pos-46 | Pi → “pie” | – / – |
| dict-pos-47 | Oppi → “opi” | – / – |
| dict-pos-48 | AuK → “lock”; Qwen → “quinn” | – / – |
| dict-pos-49 | Yuwp → “yuk” | – / – |
| dict-neg-tts-14 | – | – / Astra |
| dict-neg-tts-23 | – | – / Rex |

## `dict-apple-speech-dict` apple-speech: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Oppi | 7 | 0 | 0 | 0 / 0 | “opi” ×3, “appi” ×2, “abi” ×1, “opian” ×1 |
| Yuwp | 6 | 0 | 0 | 0 / 0 | “yoop” ×2, “(dropped)” ×1, “yup” ×1, “you” ×1, “yuk” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quinn” ×2, “chuan” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “oh mlx” ×2 |
| AuK | 2 | 0 | 0 | 0 / 0 | “ock” ×1, “lock” ×1 |
| DeepInfer | 2 | 0 | 0 | 0 / 0 | “deep and fur” ×1, “deep in fur” ×1 |
| Ghostty | 2 | 0 | 0 | 0 / 0 | “ghostie” ×1, “ghosty” ×1 |
| Grok | 2 | 0 | 0 | 0 / 0 | “go” ×1, “groc” ×1 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| OppiCore | 2 | 0 | 0 | 0 / 0 | “opicore” ×1, “opicor” ×1 |
| SQLite | 2 | 0 | 0 | 0 / 0 | “sq light” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua to” ×1, “yeah yeah 2” ×1 |
| kypu | 2 | 0 | 0 | 0 / 0 | “kaipu” ×1, “kai pu” ×1 |
| Pi | 3 | 2 | 2 | 0 / 0 | “pie” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Pi | 98 | 22 | 14 | 1 / 1 |
| Grok | 35 | 0 | 0 | 0 / 0 |
| Oppi | 11 | 1 | 0 | 0 / 0 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Opus | 31 | 26 | 18 | 2 / 2 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| UIKit | 28 | 24 | 21 | 0 / 1 |
| Rex | 19 | 17 | 17 | 0 / 0 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| SQLite | 2 | 0 | 0 | 0 / 0 |
| MLX | 21 | 20 | 20 | 2 / 2 |
| DeepSeek | 6 | 5 | 0 | 0 / 0 |
| clanker farm | 2 | 1 | 0 | 0 / 0 |
| mlx serve | 2 | 1 | 0 | 1 / 0 |
| Drama 3 | 1 | 0 | 0 | 0 / 0 |

Public clips with a miss or a false insertion (35):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-00 | Oppi → “appi” | – / – |
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-04 | Ghostty → “ghostie”; Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “quinn” | – / – |
| dict-pos-07 | Grok → “go” | – / – |
| dict-pos-08 | Oppi → “opi” | – / – |
| dict-pos-09 | AuK → “ock”; Jev → “jeff” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua to” | – / – |
| dict-pos-14 | SQLite → “sq light” | – / – |
| dict-pos-15 | OppiCore → “opicore” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-20 | kypu → “kaipu” | – / – |
| dict-pos-23 | Yuwp → “yup” | – / – |
| dict-pos-24 | Oppi → “abi” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-26 | Oppi → “appi” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai pu” | – / – |
| dict-pos-30 | Claude → “clot”; Oppi → “opian”; Yuwp → “yoop” | – / – |
| dict-pos-31 | Grok → “groc”; Qwen → “chuan” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-36 | Oppi → “opi” | – / – |
| dict-pos-37 | OppiCore → “opicor”; UIKit → “you ikit” | – / – |
| dict-pos-38 | SQLite → “sq light” | – / – |
| dict-pos-40 | Ghostty → “ghosty”; Yuwp → “yoop” | – / – |
| dict-pos-43 | DeepInfer → “deep in fur” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “yeah yeah 2” | – / – |
| dict-pos-46 | Pi → “pie” | – / – |
| dict-pos-47 | Oppi → “opi” | – / – |
| dict-pos-48 | AuK → “lock”; Qwen → “quinn” | – / – |
| dict-pos-49 | Yuwp → “yuk” | – / – |
| dict-neg-tts-14 | – | – / Astra |
| dict-neg-tts-23 | – | – / Rex |

## `dict-apple-dictation-base` apple-dictation: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Oppi | 7 | 0 | 0 | 0 / 0 | “oppy” ×3, “hobby” ×1, “obby” ×1, “op” ×1, “opie” ×1 |
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×3, “you” ×3 |
| Pi | 3 | 0 | 0 | 0 / 0 | “pie” ×2, “pay” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quinn” ×2, “which 1” ×1 |
| Tailscale | 3 | 1 | 0 | 0 / 0 | “tile scale” ×1, “tell skill” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “mlx” ×1, “oh am alexis” ×1 |
| AuK | 2 | 0 | 0 | 0 / 0 | “(dropped)” ×1, “box” ×1 |
| DeepInfer | 2 | 0 | 0 | 0 / 0 | “deep and fur” ×1, “deep in fur” ×1 |
| Fable | 2 | 0 | 0 | 0 / 0 | “sable” ×1, “fabel” ×1 |
| Ghostty | 2 | 0 | 0 | 0 / 0 | “ghost” ×1, “ghosting” ×1 |
| Grok | 2 | 0 | 0 | 0 / 0 | “go” ×1, “groc” ×1 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “her” ×1, “her her” ×1 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| OpenCode Go | 2 | 0 | 0 | 0 / 0 | “code golf” ×1, “go” ×1 |
| OppiCore | 2 | 0 | 0 | 0 / 0 | “opc” ×1, “(dropped)” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Pi | 98 | 16 | 0 | 0 / 0 |
| Grok | 35 | 4 | 0 | 0 / 0 |
| UIKit | 28 | 8 | 0 | 0 / 0 |
| Oppi | 11 | 0 | 0 | 0 / 0 |
| Opus | 31 | 21 | 0 | 1 / 0 |
| Fable | 25 | 18 | 0 | 0 / 0 |
| MLX | 21 | 15 | 15 | 2 / 3 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Yuwp | 3 | 0 | 0 | 0 / 0 |
| Rex | 19 | 17 | 17 | 0 / 0 |
| Tailscale | 4 | 2 | 0 | 0 / 0 |
| SQLite | 2 | 0 | 0 | 0 / 0 |
| clanker farm | 2 | 0 | 0 | 0 / 0 |
| DeepSeek | 6 | 5 | 3 | 0 / 0 |

Public clips with a miss or a false insertion (44):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-00 | Oppi → “oppy” | – / – |
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “mlx” | MLX / MLX |
| dict-pos-03 | clanker farm → “kalanga farm” | – / – |
| dict-pos-04 | Ghostty → “ghost”; Herdr → “her” | – / – |
| dict-pos-06 | Qwen → “quinn” | – / – |
| dict-pos-07 | Grok → “go” | – / – |
| dict-pos-08 | Oppi → “oppy”; Pi → “pie” | – / – |
| dict-pos-09 | AuK → “”; Jev → “jeff” | – / – |
| dict-pos-11 | Drama 3 → “dama 3”; YuE2 → “ua to” | – / – |
| dict-pos-13 | devdoc → “dev dock”; wex → “wax” | – / – |
| dict-pos-14 | SQLite → “sq light” | – / – |
| dict-pos-15 | OppiCore → “opc” | – / – |
| dict-pos-16 | OpenCode Go → “code golf” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur”; clanker → “clanger” | – / – |
| dict-pos-18 | Fable → “sable” | – / – |
| dict-pos-20 | Tailscale → “tile scale”; kypu → “kai poo” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-24 | Oppi → “hobby” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-26 | Oppi → “obby” | – / – |
| dict-pos-27 | Herdr → “her her”; kypu → “kaipo” | – / – |
| dict-pos-28 | CohereKit → “coal here kip” | – / – |
| dict-pos-30 | Oppi → “op”; Yuwp → “you” | – / – |
| dict-pos-31 | Grok → “groc”; Qwen → “which 1” | – / – |
| dict-pos-33 | Pi → “pie” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-35 | – | – / Fish |
| dict-pos-36 | Oppi → “oppy”; clanker farm → “clinker farm”; ds4 → “s4” | – / – |
| dict-pos-37 | OppiCore → “”; UIKit → “not important you i could” | – / – |
| dict-pos-38 | Fable → “fabel”; SQLite → “sq light” | – / – |
| dict-pos-40 | Ghostty → “ghosting”; Yuwp → “” | – / – |
| dict-pos-41 | Draw Things → “drawing” | – / – |
| dict-pos-42 | devdoc → “dev duck”; wex → “wax” | – / – |
| dict-pos-43 | DeepInfer → “deep in fur”; OpenCode Go → “go” | – / – |
| dict-pos-44 | Tailscale → “tell skill”; oMLX → “oh am alexis” | – / – |
| dict-pos-45 | YuE2 → “yeah yeah 2” | – / – |
| dict-pos-46 | Pi → “pay” | – / – |
| dict-pos-47 | Oppi → “opie”; cohere-metal → “code here metal” | – / – |
| dict-pos-48 | AuK → “box”; Qwen → “quinn” | – / – |
| dict-pos-49 | Yuwp → “you” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-14 | – | – / Astra |
| dict-neg-tts-23 | – | – / Rex |

## `dict-apple-dictation-dict` apple-dictation: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 2 | 2 | 0 / 0 | “(dropped)” ×2, “you” ×2 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quinn” ×2, “which 1” ×1 |
| Pi | 3 | 1 | 1 | 0 / 0 | “pie” ×2 |
| oMLX | 3 | 1 | 1 | 0 / 0 | “mlx” ×1, “oh am alexis” ×1 |
| AuK | 2 | 0 | 0 | 0 / 0 | “(dropped)” ×1, “box” ×1 |
| DeepInfer | 2 | 0 | 0 | 0 / 0 | “deep and fur” ×1, “deep in fur” ×1 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| SQLite | 2 | 0 | 0 | 0 / 0 | “sq light” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua to” ×1, “yeah yeah 2” ×1 |
| Oppi | 7 | 6 | 6 | 0 / 0 | “hobby” ×1 |
| Tailscale | 3 | 2 | 2 | 0 / 1 | “tell skill” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “dama 3” ×1 |
| Grok | 2 | 1 | 1 | 0 / 0 | “go” ×1 |
| Herdr | 2 | 1 | 1 | 1 / 1 | “her her” ×1 |
| MLX | 2 | 1 | 1 | 1 / 1 | “me” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Pi | 98 | 18 | 2 | 0 / 1 |
| Grok | 35 | 13 | 12 | 0 / 0 |
| UIKit | 28 | 10 | 4 | 0 / 0 |
| Oppi | 11 | 1 | 1 | 0 / 0 |
| Opus | 31 | 27 | 24 | 2 / 2 |
| MLX | 21 | 17 | 17 | 1 / 1 |
| Qwen | 5 | 1 | 1 | 8 / 8 |
| Yuwp | 3 | 0 | 0 | 0 / 0 |
| Fable | 25 | 23 | 23 | 0 / 0 |
| SQLite | 2 | 0 | 0 | 0 / 0 |
| DeepSeek | 6 | 5 | 4 | 0 / 0 |
| Herdr | 6 | 5 | 5 | 2 / 2 |
| clanker farm | 2 | 1 | 1 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| kypu | 1 | 0 | 0 | 0 / 0 |

Public clips with a miss or a false insertion (30):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “mlx” | MLX / MLX |
| dict-pos-06 | Qwen → “quinn” | – / – |
| dict-pos-07 | Grok → “go” | – / – |
| dict-pos-09 | AuK → “”; Jev → “jeff” | – / – |
| dict-pos-11 | Drama 3 → “dama 3”; YuE2 → “ua to” | – / – |
| dict-pos-14 | SQLite → “sq light” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur”; clanker → “clanger” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-24 | Oppi → “hobby” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-27 | Herdr → “her her” | – / – |
| dict-pos-29 | MLX → “me” | – / – |
| dict-pos-31 | Qwen → “which 1” | – / – |
| dict-pos-33 | Pi → “pie” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-37 | OppiCore → “”; UIKit → “not important you i could” | – / – |
| dict-pos-38 | SQLite → “sq light” | – / – |
| dict-pos-43 | DeepInfer → “deep in fur”; OpenCode Go → “go” | – / – |
| dict-pos-44 | Tailscale → “tell skill”; oMLX → “oh am alexis” | – / – |
| dict-pos-45 | YuE2 → “yeah yeah 2” | – / – |
| dict-pos-46 | Pi → “pie” | – / – |
| dict-pos-48 | AuK → “box”; Qwen → “quinn” | – / – |
| dict-pos-49 | Yuwp → “you” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-04 | – | – / Fable, Opus |
| dict-neg-tts-06 | – | Herdr / Herdr |
| dict-neg-tts-14 | – | – / Astra |
| dict-neg-tts-20 | – | – / Tailscale |
| dict-neg-tts-23 | – | – / Rex |

## `dict-proto-base` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Oppi | 7 | 0 | 0 | 0 / 0 | “opi” ×4, “obi” ×1, “oppie” ×1, “oppy” ×1 |
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quen” ×1, “qian” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “oh mlx” ×2 |
| AuK | 2 | 0 | 0 | 0 / 0 | “awk” ×1, “ock” ×1 |
| Ghostty | 2 | 0 | 0 | 0 / 0 | “ghosty” ×2 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| OppiCore | 2 | 0 | 0 | 0 / 0 | “opicore” ×1, “opticore” ×1 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua2” ×1, “you yeah 2” ×1 |
| kypu | 2 | 0 | 0 | 0 / 0 | “kaipu” ×1, “kai poo” ×1 |
| cohere-metal | 4 | 3 | 0 | 0 / 0 | “co hear metal” ×1 |
| CohereKit | 3 | 2 | 0 | 0 / 0 | “co hear kit” ×1 |
| Astra | 2 | 1 | 1 | 0 / 0 | “estra” ×1 |
| DeepInfer | 2 | 1 | 0 | 0 / 0 | “deep and fur” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Oppi | 11 | 1 | 0 | 0 / 0 |
| Pi | 98 | 90 | 87 | 9 / 10 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| MLX | 21 | 20 | 20 | 0 / 2 |
| clanker farm | 2 | 1 | 0 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| kypu | 1 | 0 | 0 | 0 / 0 |
| tailnet | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 9 | 0 / 0 |
| Fable | 25 | 25 | 23 | 0 / 0 |

Public clips with a miss or a false insertion (34):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-00 | Oppi → “opi” | – / – |
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-03 | CohereKit → “co hear kit”; clanker farm → “klanker farm” | – / – |
| dict-pos-04 | Ghostty → “ghosty”; Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “quen” | – / – |
| dict-pos-07 | Grok → “gog”; Opus → “elpis” | – / – |
| dict-pos-08 | Oppi → “opi” | – / – |
| dict-pos-09 | AuK → “awk”; Jev → “jeff” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua2” | – / – |
| dict-pos-15 | OppiCore → “opicore” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-18 | Fable → “thable” | – / – |
| dict-pos-20 | kypu → “kaipu” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-24 | Oppi → “obi” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-26 | Oppi → “opi” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai poo” | – / – |
| dict-pos-29 | MLX → “memlex”; mlx serve → “memlex serve” | – / – |
| dict-pos-30 | Oppi → “oppie”; Yuwp → “yoop” | – / – |
| dict-pos-31 | Qwen → “qian” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-36 | Oppi → “opi” | – / – |
| dict-pos-37 | OppiCore → “opticore”; UIKit → “uicad” | – / – |
| dict-pos-40 | Ghostty → “ghosty”; Yuwp → “upe” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “you yeah 2” | – / – |
| dict-pos-47 | Oppi → “oppy”; cohere-metal → “co hear metal” | – / – |
| dict-pos-48 | AuK → “ock”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-23 | – | – / Rex |

## `dict-proto-best` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 1 | 1 | 0 / 0 | “(dropped)” ×2, “you” ×1, “upe” ×1, “yuki” ×1 |
| Qwen | 3 | 1 | 1 | 0 / 0 | “qian” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 1 | 0 / 0 | “oh mlx” ×2 |
| AuK | 2 | 0 | 0 | 0 / 0 | “awk” ×1, “ock” ×1 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua2” ×1, “you yeah 2” ×1 |
| Oppi | 7 | 6 | 6 | 0 / 0 | “obi” ×1 |
| cohere-metal | 4 | 3 | 3 | 0 / 0 | “co hear metal” ×1 |
| CohereKit | 3 | 2 | 2 | 0 / 0 | “co hear kit” ×1 |
| DeepInfer | 2 | 1 | 1 | 0 / 0 | “deep and fur” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “dumb 3” ×1 |
| Fable | 2 | 1 | 1 | 0 / 0 | “thable” ×1 |
| Grok | 2 | 1 | 1 | 0 / 0 | “gog” ×1 |
| MLX | 2 | 1 | 1 | 2 / 2 | “memlex” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| MLX | 21 | 14 | 14 | 0 / 0 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Oppi | 11 | 6 | 5 | 5 / 5 |
| Pi | 98 | 95 | 92 | 9 / 10 |
| Qwen | 5 | 2 | 2 | 0 / 0 |
| Yuwp | 3 | 1 | 1 | 1 / 2 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| clanker farm | 2 | 1 | 1 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 28 | 0 / 2 |
| Fable | 25 | 25 | 23 | 0 / 0 |
| Rex | 19 | 19 | 19 | 1 / 1 |
| Claude | 8 | 8 | 7 | 1 / 1 |

Public clips with a miss or a false insertion (27):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-03 | CohereKit → “co hear kit” | – / – |
| dict-pos-04 | Herdr → “herder” | – / – |
| dict-pos-07 | Grok → “gog”; Opus → “elpis” | – / – |
| dict-pos-09 | AuK → “awk”; Jev → “jeff” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua2” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-18 | Fable → “thable” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-24 | Oppi → “obi” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai poo” | – / – |
| dict-pos-29 | MLX → “memlex” | – / – |
| dict-pos-31 | Qwen → “qian” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-40 | Yuwp → “upe” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “you yeah 2” | – / – |
| dict-pos-47 | cohere-metal → “co hear metal” | – / – |
| dict-pos-48 | AuK → “ock”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-11 | – | clanker / clanker |
| dict-neg-tts-16 | – | – / TestFlight |
| dict-neg-tts-20 | – | – / Tailscale |
| dict-neg-tts-23 | – | – / Rex |

## `dict-proto-conservative` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quen” ×1, “qian” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 1 | 0 / 0 | “oh mlx” ×2 |
| AuK | 2 | 0 | 0 | 0 / 0 | “awk” ×1, “ock” ×1 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua2” ×1, “you yeah 2” ×1 |
| Oppi | 7 | 6 | 6 | 0 / 0 | “obi” ×1 |
| cohere-metal | 4 | 3 | 3 | 0 / 0 | “co hear metal” ×1 |
| CohereKit | 3 | 2 | 2 | 0 / 0 | “co hear kit” ×1 |
| Astra | 2 | 1 | 1 | 0 / 0 | “estra” ×1 |
| DeepInfer | 2 | 1 | 1 | 0 / 0 | “deep and fur” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “dumb 3” ×1 |
| Fable | 2 | 1 | 1 | 0 / 0 | “thable” ×1 |
| Grok | 2 | 1 | 1 | 0 / 0 | “gog” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| MLX | 21 | 14 | 14 | 0 / 0 |
| Pi | 98 | 92 | 89 | 9 / 10 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Oppi | 11 | 6 | 5 | 4 / 4 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Yuwp | 3 | 1 | 1 | 0 / 1 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| clanker farm | 2 | 1 | 1 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 28 | 0 / 2 |
| Fable | 25 | 25 | 23 | 0 / 0 |
| Rex | 19 | 19 | 19 | 1 / 1 |
| Claude | 8 | 8 | 7 | 1 / 1 |

Public clips with a miss or a false insertion (30):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-03 | CohereKit → “co hear kit” | – / – |
| dict-pos-04 | Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “quen” | – / – |
| dict-pos-07 | Grok → “gog”; Opus → “elpis” | – / – |
| dict-pos-09 | AuK → “awk”; Jev → “jeff” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua2” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-18 | Fable → “thable” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-24 | Oppi → “obi” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai poo” | – / – |
| dict-pos-29 | MLX → “memlex” | – / – |
| dict-pos-30 | Yuwp → “yoop” | – / – |
| dict-pos-31 | Qwen → “qian” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-37 | UIKit → “uicad” | – / – |
| dict-pos-40 | Yuwp → “upe” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “you yeah 2” | – / – |
| dict-pos-47 | cohere-metal → “co hear metal” | – / – |
| dict-pos-48 | AuK → “ock”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-16 | – | – / TestFlight |
| dict-neg-tts-20 | – | – / Tailscale |
| dict-neg-tts-23 | – | – / Rex |

