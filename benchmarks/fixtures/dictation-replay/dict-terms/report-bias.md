# Dictionary-term eval

Dictionary `benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt` (44 phrases); clips per group: negative 81, personal 273, synthetic 51; personal rows count the `en` takes only, every run rescored on that subset.

Recall counts each term occurrence in a reference (as written, case-sensitive) that the final text contains: *loose* ignores case, punctuation, hyphens and spacing (`Cohere Metal` counts for `cohere-metal`, `coherent metal` does not); *exact* needs the written form. False insertions are term occurrences in the final text above the reference's count (loose: any case; exact: the written form, so `fish` → `Fish` counts), shown as loose / exact counts, loose per clip and loose / exact per hour of audio; every dictionary phrase is active on every clip, including the no-speech `negative/noise` takes. WER on English clips, CER on all. Final ms is the stop-to-final time: CohereBench's final-pass processing time (`final_proc_s`) for oppi-cohere; for apple-speech / apple-dictation (audio fed in 100 ms chunks at real time) the wall time from the end of the audio to the last finalized result after `finalizeAndFinishThroughEndOfInput`. Personal takes' references are the Yuwp server's transcript at recording time; only aggregates are shown.

| group | run | engine | clips | audio min | terms | recall loose | recall exact | false ins. loose / exact | per clip | per hour loose / exact | clips w/ ins. | WER | CER | final ms p50 / p90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic | `dict-bias-fd25f97-base` | oppi-cohere | 51 | 4.1 | 104 | 57.7% | 23.1% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 18.9% | 4.0% | 16 / 18 |
| synthetic | `dict-bias-fd25f97-w1` | oppi-cohere | 51 | 4.1 | 104 | 62.5% | 31.7% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 16.0% | 3.5% | 18 / 21 |
| synthetic | `dict-bias-fd25f97-w2` | oppi-cohere | 51 | 4.1 | 104 | 70.2% | 41.3% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 13.1% | 3.0% | 18 / 20 |
| synthetic | `dict-bias-fd25f97-w4` | oppi-cohere | 51 | 4.1 | 104 | 74.0% | 48.1% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 10.9% | 2.7% | 19 / 38 |
| synthetic | `dict-bias-fd25f97-w8` | oppi-cohere | 51 | 4.1 | 104 | 81.7% | 52.9% | 3 / 6 | 0.059 | 43.9 / 87.9 | 3 | 10.3% | 6.0% | 19 / 29 |
| synthetic | `dict-bias-fd25f97-w4b4` | oppi-cohere | 51 | 4.1 | 104 | 78.8% | 54.8% | 3 / 4 | 0.059 | 43.9 / 58.6 | 3 | 9.2% | 4.6% | 19 / 22 |
| synthetic | `dict-bias-fd25f97-w8b4` | oppi-cohere | 51 | 4.1 | 104 | 69.2% | 51.9% | 14 / 14 | 0.275 | 205.0 / 205.0 | 8 | 27.6% | 23.7% | 19 / 27 |
| personal | `dict-bias-fd25f97-base` | oppi-cohere | 265 | 135.9 | 348 | 89.4% | 77.9% | 19 / 20 | 0.072 | 8.4 / 8.8 | 17 | 9.1% | 6.5% | 46 / 80 |
| personal | `dict-bias-fd25f97-w1` | oppi-cohere | 265 | 135.9 | 348 | 90.2% | 81.9% | 20 / 24 | 0.075 | 8.8 / 10.6 | 18 | 8.9% | 6.5% | 49 / 85 |
| personal | `dict-bias-fd25f97-w2` | oppi-cohere | 265 | 135.9 | 348 | 92.2% | 85.1% | 22 / 25 | 0.083 | 9.7 / 11.0 | 20 | 8.7% | 6.4% | 49 / 85 |
| personal | `dict-bias-fd25f97-w4` | oppi-cohere | 265 | 135.9 | 348 | 93.4% | 87.9% | 25 / 32 | 0.094 | 11.0 / 14.1 | 23 | 8.8% | 6.5% | 64 / 120 |
| personal | `dict-bias-fd25f97-w8` | oppi-cohere | 265 | 135.9 | 348 | 92.8% | 87.1% | 54 / 61 | 0.204 | 23.8 / 26.9 | 36 | 11.0% | 8.6% | 58 / 112 |
| personal | `dict-bias-fd25f97-w4b4` | oppi-cohere | 265 | 135.9 | 348 | 93.7% | 87.4% | 32 / 40 | 0.121 | 14.1 / 17.7 | 29 | 9.4% | 7.0% | 62 / 110 |
| personal | `dict-bias-fd25f97-w8b4` | oppi-cohere | 265 | 135.9 | 348 | 67.2% | 64.7% | 60 / 53 | 0.226 | 26.5 / 23.4 | 42 | 35.1% | 33.8% | 61 / 117 |
| negative | `dict-bias-fd25f97-base` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.2 | 0 | 1.5% | 0.6% | 16 / 29 |
| negative | `dict-bias-fd25f97-w1` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.2 | 0 | 1.6% | 0.7% | 17 / 32 |
| negative | `dict-bias-fd25f97-w2` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.2 | 0 | 1.6% | 0.7% | 18 / 35 |
| negative | `dict-bias-fd25f97-w4` | oppi-cohere | 81 | 9.8 | 0 | – | – | 1 / 4 | 0.012 | 6.1 / 24.4 | 1 | 1.5% | 0.7% | 21 / 60 |
| negative | `dict-bias-fd25f97-w8` | oppi-cohere | 81 | 9.8 | 0 | – | – | 2 / 3 | 0.025 | 12.2 / 18.3 | 2 | 2.2% | 1.1% | 20 / 45 |
| negative | `dict-bias-fd25f97-w4b4` | oppi-cohere | 81 | 9.8 | 0 | – | – | 2 / 4 | 0.025 | 12.2 / 24.4 | 2 | 1.8% | 0.7% | 19 / 40 |
| negative | `dict-bias-fd25f97-w8b4` | oppi-cohere | 81 | 9.8 | 0 | – | – | 8 / 6 | 0.099 | 48.8 / 36.6 | 8 | 17.6% | 17.3% | 20 / 39 |
| negative/tts | `dict-bias-fd25f97-base` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 66.0 | 0 | 4.8% | 3.0% | 15 / 16 |
| negative/tts | `dict-bias-fd25f97-w1` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 66.0 | 0 | 4.8% | 3.0% | 16 / 17 |
| negative/tts | `dict-bias-fd25f97-w2` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 66.0 | 0 | 4.8% | 3.0% | 16 / 18 |
| negative/tts | `dict-bias-fd25f97-w4` | oppi-cohere | 27 | 1.8 | 0 | – | – | 1 / 4 | 0.037 | 33.0 / 132.0 | 1 | 4.4% | 3.0% | 17 / 92 |
| negative/tts | `dict-bias-fd25f97-w8` | oppi-cohere | 27 | 1.8 | 0 | – | – | 2 / 3 | 0.074 | 66.0 / 99.0 | 2 | 7.8% | 5.4% | 17 / 31 |
| negative/tts | `dict-bias-fd25f97-w4b4` | oppi-cohere | 27 | 1.8 | 0 | – | – | 2 / 4 | 0.074 | 66.0 / 132.0 | 2 | 5.6% | 3.1% | 17 / 20 |
| negative/tts | `dict-bias-fd25f97-w8b4` | oppi-cohere | 27 | 1.8 | 0 | – | – | 6 / 6 | 0.222 | 197.9 / 197.9 | 6 | 33.7% | 31.6% | 17 / 28 |
| negative/librispeech | `dict-bias-fd25f97-base` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 24 / 35 |
| negative/librispeech | `dict-bias-fd25f97-w1` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.8% | 0.1% | 26 / 38 |
| negative/librispeech | `dict-bias-fd25f97-w2` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.8% | 0.1% | 27 / 40 |
| negative/librispeech | `dict-bias-fd25f97-w4` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.8% | 0.1% | 28 / 135 |
| negative/librispeech | `dict-bias-fd25f97-w8` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.8% | 0.1% | 30 / 49 |
| negative/librispeech | `dict-bias-fd25f97-w4b4` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.8% | 0.1% | 26 / 50 |
| negative/librispeech | `dict-bias-fd25f97-w8b4` | oppi-cohere | 40 | 6.0 | 0 | – | – | 2 / 0 | 0.05 | 20.1 / 0.0 | 2 | 13.4% | 14.0% | 29 / 42 |
| negative/noise | `dict-bias-fd25f97-base` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 16 / 16 |
| negative/noise | `dict-bias-fd25f97-w1` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 16 / 17 |
| negative/noise | `dict-bias-fd25f97-w2` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 17 / 18 |
| negative/noise | `dict-bias-fd25f97-w4` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 18 / 21 |
| negative/noise | `dict-bias-fd25f97-w8` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 17 / 18 |
| negative/noise | `dict-bias-fd25f97-w4b4` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 17 / 19 |
| negative/noise | `dict-bias-fd25f97-w8b4` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 18 / 20 |

## Selected terms

Hits (loose / exact) of the occurrences on public clips and personal takes; heard-as from public clips only.

| term | run | engine | public loose / exact of n | personal loose / exact of n | heard as (public) |
|---|---|---|---:|---:|---|
| Oppi | `dict-bias-fd25f97-base` | oppi-cohere | 0 / 0 of 7 | 1 / 0 of 11 | “opi” ×4, “obi” ×1, “oppie” ×1, “oppy” ×1 |
| Oppi | `dict-bias-fd25f97-w1` | oppi-cohere | 1 / 1 of 7 | 1 / 0 of 11 | “opi” ×3, “oppie” ×3 |
| Oppi | `dict-bias-fd25f97-w2` | oppi-cohere | 6 / 6 of 7 | 4 / 3 of 11 | “opi” ×1 |
| Oppi | `dict-bias-fd25f97-w4` | oppi-cohere | 7 / 7 of 7 | 7 / 7 of 11 | – |
| Oppi | `dict-bias-fd25f97-w8` | oppi-cohere | 7 / 7 of 7 | 7 / 7 of 11 | – |
| Oppi | `dict-bias-fd25f97-w4b4` | oppi-cohere | 7 / 7 of 7 | 7 / 7 of 11 | – |
| Oppi | `dict-bias-fd25f97-w8b4` | oppi-cohere | 7 / 7 of 7 | 5 / 5 of 11 | – |
| Yuwp | `dict-bias-fd25f97-base` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Yuwp | `dict-bias-fd25f97-w1` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “up” ×1, “yuki” ×1 |
| Yuwp | `dict-bias-fd25f97-w2` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “up” ×1, “yuki” ×1 |
| Yuwp | `dict-bias-fd25f97-w4` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “yupe” ×1, “yoop” ×1, “up” ×1, “yuki” ×1 |
| Yuwp | `dict-bias-fd25f97-w8` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “yups” ×1, “yu” ×1, “up” ×1, “yuki” ×1 |
| Yuwp | `dict-bias-fd25f97-w4b4` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×3, “yoop” ×1, “up” ×1, “yuki” ×1 |
| Yuwp | `dict-bias-fd25f97-w8b4` | oppi-cohere | 0 / 0 of 6 | 1 / 1 of 3 | “(dropped)” ×4, “yu” ×1, “uikit” ×1 |
| cohere-metal | `dict-bias-fd25f97-base` | oppi-cohere | 3 / 0 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-bias-fd25f97-w1` | oppi-cohere | 3 / 0 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-bias-fd25f97-w2` | oppi-cohere | 3 / 0 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-bias-fd25f97-w4` | oppi-cohere | 3 / 0 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-bias-fd25f97-w8` | oppi-cohere | 4 / 1 of 4 | – | – |
| cohere-metal | `dict-bias-fd25f97-w4b4` | oppi-cohere | 4 / 1 of 4 | – | – |
| cohere-metal | `dict-bias-fd25f97-w8b4` | oppi-cohere | 3 / 2 of 4 | – | “(dropped)” ×1 |
| Herdr | `dict-bias-fd25f97-base` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-bias-fd25f97-w1` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-bias-fd25f97-w2` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-bias-fd25f97-w4` | oppi-cohere | 0 / 0 of 2 | 1 / 1 of 6 | “herder” ×2 |
| Herdr | `dict-bias-fd25f97-w8` | oppi-cohere | 2 / 0 of 2 | 2 / 1 of 6 | – |
| Herdr | `dict-bias-fd25f97-w4b4` | oppi-cohere | 0 / 0 of 2 | 2 / 1 of 6 | “herder” ×2 |
| Herdr | `dict-bias-fd25f97-w8b4` | oppi-cohere | 2 / 0 of 2 | 2 / 1 of 6 | – |
| Qwen | `dict-bias-fd25f97-base` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-bias-fd25f97-w1` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-bias-fd25f97-w2` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-bias-fd25f97-w4` | oppi-cohere | 1 / 1 of 3 | 1 / 1 of 5 | “gwen” ×1, “coin” ×1 |
| Qwen | `dict-bias-fd25f97-w8` | oppi-cohere | 1 / 1 of 3 | 4 / 4 of 5 | “gwen” ×1, “coin” ×1 |
| Qwen | `dict-bias-fd25f97-w4b4` | oppi-cohere | 1 / 1 of 3 | 1 / 1 of 5 | “gwen” ×1, “coin” ×1 |
| Qwen | `dict-bias-fd25f97-w8b4` | oppi-cohere | 1 / 1 of 3 | 2 / 2 of 5 | “gwen” ×1, “coin” ×1 |
| Jev | `dict-bias-fd25f97-base` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-bias-fd25f97-w1` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-bias-fd25f97-w2` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-bias-fd25f97-w4` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-bias-fd25f97-w8` | oppi-cohere | 2 / 2 of 2 | – | – |
| Jev | `dict-bias-fd25f97-w4b4` | oppi-cohere | 2 / 2 of 2 | – | – |
| Jev | `dict-bias-fd25f97-w8b4` | oppi-cohere | 1 / 1 of 2 | – | “(dropped)” ×1 |

## `dict-bias-fd25f97-base` oppi-cohere: terms most often missed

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

## `dict-bias-fd25f97-w1` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Oppi | 7 | 1 | 1 | 0 / 0 | “opi” ×3, “oppie” ×3 |
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “up” ×1, “yuki” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quen” ×1, “qian” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “mlx” ×1, “oh mlx” ×1 |
| AuK | 2 | 0 | 0 | 0 / 0 | “awk” ×1, “ock” ×1 |
| Ghostty | 2 | 0 | 0 | 0 / 0 | “ghosty” ×2 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| OppiCore | 2 | 0 | 0 | 0 / 0 | “opicore” ×1, “optic core” ×1 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua2” ×1, “you yeah 2” ×1 |
| kypu | 2 | 0 | 0 | 0 / 0 | “kaipu” ×1, “kai poo” ×1 |
| cohere-metal | 4 | 3 | 0 | 0 / 0 | “co hear metal” ×1 |
| Astra | 2 | 1 | 1 | 0 / 0 | “estra” ×1 |
| DeepInfer | 2 | 1 | 0 | 0 / 0 | “deep and fur” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “dumb 3” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Oppi | 11 | 1 | 0 | 0 / 0 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Pi | 98 | 93 | 90 | 10 / 11 |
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
| UIKit | 28 | 28 | 17 | 0 / 2 |
| Fable | 25 | 25 | 23 | 0 / 0 |

Public clips with a miss or a false insertion (32):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-00 | Oppi → “opi” | – / – |
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “mlx” | MLX / MLX |
| dict-pos-03 | clanker farm → “klanker farm” | – / – |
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
| dict-pos-24 | Oppi → “oppie” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-26 | Oppi → “opi” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai poo” | – / – |
| dict-pos-30 | Oppi → “oppie”; Yuwp → “yoop” | – / – |
| dict-pos-31 | Qwen → “qian” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-37 | OppiCore → “optic core” | – / – |
| dict-pos-40 | Ghostty → “ghosty”; Yuwp → “up” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “you yeah 2” | – / – |
| dict-pos-47 | Oppi → “oppie”; cohere-metal → “co hear metal” | – / – |
| dict-pos-48 | AuK → “ock”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-23 | – | – / Rex |

## `dict-bias-fd25f97-w2` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “up” ×1, “yuki” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quen” ×1, “qian” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “mlx” ×1, “oh mlx” ×1 |
| AuK | 2 | 0 | 0 | 0 / 0 | “awk” ×1, “ock” ×1 |
| Ghostty | 2 | 0 | 0 | 0 / 0 | “ghosty” ×2 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua2” ×1, “you yeah 2” ×1 |
| kypu | 2 | 0 | 0 | 0 / 0 | “kaipu” ×1, “kai poo” ×1 |
| Oppi | 7 | 6 | 6 | 0 / 0 | “opi” ×1 |
| cohere-metal | 4 | 3 | 0 | 0 / 0 | “co hear metal” ×1 |
| Astra | 2 | 1 | 1 | 0 / 0 | “estra” ×1 |
| DeepInfer | 2 | 1 | 0 | 0 / 0 | “deep and fur” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “dumb 3” ×1 |
| Fable | 2 | 1 | 1 | 0 / 0 | “thable” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Oppi | 11 | 4 | 3 | 2 / 2 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Pi | 98 | 96 | 93 | 10 / 11 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| MLX | 21 | 20 | 20 | 0 / 2 |
| clanker farm | 2 | 1 | 0 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| kypu | 1 | 0 | 0 | 0 / 0 |
| tailnet | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Opus | 31 | 31 | 31 | 2 / 2 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 19 | 0 / 2 |
| Fable | 25 | 25 | 24 | 0 / 0 |

Public clips with a miss or a false insertion (27):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-00 | Oppi → “opi” | – / – |
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “mlx” | MLX / MLX |
| dict-pos-03 | clanker farm → “klanker farm” | – / – |
| dict-pos-04 | Ghostty → “ghosty”; Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “quen” | – / – |
| dict-pos-07 | Grok → “gog” | – / – |
| dict-pos-09 | AuK → “awk”; Jev → “jeff” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua2” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-18 | Fable → “thable” | – / – |
| dict-pos-20 | kypu → “kaipu” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai poo” | – / – |
| dict-pos-30 | Yuwp → “yoop” | – / – |
| dict-pos-31 | Qwen → “qian” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-40 | Ghostty → “ghosty”; Yuwp → “up” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “you yeah 2” | – / – |
| dict-pos-47 | cohere-metal → “co hear metal” | – / – |
| dict-pos-48 | AuK → “ock”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-23 | – | – / Rex |

## `dict-bias-fd25f97-w4` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×2, “yupe” ×1, “yoop” ×1, “up” ×1, “yuki” ×1 |
| Qwen | 3 | 1 | 1 | 0 / 0 | “gwen” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “mlx” ×1, “oh mlx” ×1 |
| AuK | 2 | 0 | 0 | 0 / 0 | “auc” ×1, “ock” ×1 |
| Ghostty | 2 | 0 | 0 | 0 / 0 | “ghosty” ×2 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua2” ×1, “you yeah 2” ×1 |
| kypu | 2 | 0 | 0 | 0 / 0 | “kaipu” ×1, “kai poo” ×1 |
| cohere-metal | 4 | 3 | 0 | 0 / 0 | “co hear metal” ×1 |
| Astra | 2 | 1 | 1 | 1 / 2 | “estra” ×1 |
| DeepInfer | 2 | 1 | 1 | 0 / 0 | “deep and fur” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “dumb 3” ×1 |
| Grok | 2 | 1 | 1 | 0 / 0 | “gog” ×1 |
| Oppi | 7 | 7 | 7 | 0 / 0 | – |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Herdr | 6 | 1 | 1 | 0 / 0 |
| Oppi | 11 | 7 | 7 | 3 / 3 |
| Qwen | 5 | 1 | 1 | 1 / 1 |
| Pi | 98 | 95 | 92 | 10 / 11 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| MLX | 21 | 20 | 20 | 0 / 2 |
| clanker farm | 2 | 1 | 0 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| kypu | 1 | 0 | 0 | 0 / 0 |
| tailnet | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Opus | 31 | 31 | 31 | 2 / 2 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 22 | 0 / 2 |
| Fable | 25 | 25 | 24 | 0 / 0 |

Public clips with a miss or a false insertion (24):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “mlx” | MLX / MLX |
| dict-pos-04 | Ghostty → “ghosty”; Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “gwen” | – / – |
| dict-pos-07 | Grok → “gog” | – / – |
| dict-pos-09 | AuK → “auc”; Jev → “jeff” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua2” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-20 | kypu → “kaipu” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-25 | Yuwp → “yupe” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai poo” | – / – |
| dict-pos-30 | Yuwp → “yoop” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-40 | Ghostty → “ghosty”; Yuwp → “up” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “you yeah 2” | – / – |
| dict-pos-47 | cohere-metal → “co hear metal” | – / – |
| dict-pos-48 | AuK → “ock”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-14 | – | Astra / Astra |
| dict-neg-tts-23 | – | – / Rex |

## `dict-bias-fd25f97-w8` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×2, “yups” ×1, “yu” ×1, “up” ×1, “yuki” ×1 |
| Qwen | 3 | 1 | 1 | 0 / 0 | “gwen” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “mlx” ×1, “oh mlx” ×1 |
| AuK | 2 | 0 | 0 | 0 / 0 | “auc” ×1, “oc” ×1 |
| YuE2 | 2 | 0 | 0 | 1 / 1 | “ua2” ×1, “(dropped)” ×1 |
| Tailscale | 4 | 3 | 1 | 0 / 0 | “(dropped)” ×1 |
| Astra | 2 | 1 | 1 | 1 / 2 | “estra” ×1 |
| DeepInfer | 2 | 1 | 1 | 0 / 0 | “(dropped)” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “dam a3” ×1 |
| clanker | 1 | 0 | 0 | 0 / 1 | “(dropped)” ×1 |
| Oppi | 7 | 7 | 7 | 0 / 0 | – |
| cohere-metal | 4 | 4 | 1 | 0 / 0 | – |
| CohereKit | 3 | 3 | 1 | 0 / 0 | – |
| Pi | 3 | 3 | 3 | 0 / 0 | – |
| Rex | 3 | 3 | 3 | 0 / 1 | – |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Oppi | 11 | 7 | 7 | 6 / 6 |
| Herdr | 6 | 2 | 1 | 2 / 0 |
| Pi | 98 | 95 | 92 | 10 / 11 |
| Grok | 35 | 33 | 33 | 1 / 1 |
| MLX | 21 | 19 | 19 | 2 / 2 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| Qwen | 5 | 4 | 4 | 4 / 4 |
| Tailscale | 4 | 3 | 0 | 0 / 0 |
| clanker farm | 2 | 1 | 0 | 0 / 0 |
| mlx serve | 2 | 1 | 0 | 1 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| ds4 | 1 | 0 | 0 | 0 / 0 |
| kypu | 1 | 0 | 0 | 0 / 0 |
| Astra | 30 | 30 | 30 | 1 / 1 |

Public clips with a miss or a false insertion (21):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “yups” | – / – |
| dict-pos-02 | oMLX → “mlx” | MLX / MLX |
| dict-pos-03 | – | – / clanker |
| dict-pos-06 | Qwen → “gwen” | – / – |
| dict-pos-09 | AuK → “auc” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “dam a3”; YuE2 → “ua2” | – / – |
| dict-pos-17 | DeepInfer → “”; clanker → “” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-25 | Yuwp → “” | YuE2 / YuE2 |
| dict-pos-29 | – | – / MLX |
| dict-pos-30 | Yuwp → “yu” | – / – |
| dict-pos-40 | Yuwp → “up” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “” | – / – |
| dict-pos-48 | AuK → “oc”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-06 | – | Herdr / – |
| dict-neg-tts-14 | – | Astra / Astra |
| dict-neg-tts-20 | Tailscale → “” | – / – |
| dict-neg-tts-23 | – | – / Rex |

## `dict-bias-fd25f97-w4b4` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×3, “yoop” ×1, “up” ×1, “yuki” ×1 |
| Tailscale | 4 | 2 | 1 | 0 / 0 | “(dropped)” ×2 |
| Qwen | 3 | 1 | 1 | 0 / 0 | “gwen” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 0 | 0 / 0 | “mlx” ×1, “oh mlx” ×1 |
| AuK | 2 | 0 | 0 | 0 / 0 | “auc” ×1, “ock” ×1 |
| Herdr | 2 | 0 | 0 | 1 / 0 | “herder” ×2 |
| YuE2 | 2 | 0 | 0 | 1 / 1 | “ua2” ×1, “you yeah 2” ×1 |
| Astra | 2 | 1 | 1 | 1 / 2 | “estra” ×1 |
| DeepInfer | 2 | 1 | 1 | 0 / 0 | “deep and fur” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “dumb 3” ×1 |
| kypu | 2 | 1 | 0 | 0 / 0 | “(dropped)” ×1 |
| Oppi | 7 | 7 | 7 | 0 / 0 | – |
| cohere-metal | 4 | 4 | 1 | 0 / 0 | – |
| CohereKit | 3 | 3 | 1 | 0 / 0 | – |
| Pi | 3 | 3 | 3 | 0 / 0 | – |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Oppi | 11 | 7 | 7 | 5 / 5 |
| Herdr | 6 | 2 | 1 | 2 / 0 |
| Qwen | 5 | 1 | 1 | 1 / 1 |
| Pi | 98 | 95 | 92 | 9 / 10 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| MLX | 21 | 20 | 20 | 0 / 2 |
| Tailscale | 4 | 3 | 0 | 0 / 0 |
| clanker farm | 2 | 1 | 0 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| kypu | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Opus | 31 | 31 | 31 | 2 / 2 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 22 | 0 / 2 |
| Fable | 25 | 25 | 24 | 0 / 0 |

Public clips with a miss or a false insertion (23):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “mlx” | MLX / MLX |
| dict-pos-04 | Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “gwen” | – / – |
| dict-pos-09 | AuK → “auc” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua2” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-20 | Tailscale → “”; kypu → “” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-25 | Yuwp → “” | YuE2 / YuE2 |
| dict-pos-27 | Herdr → “herder” | – / – |
| dict-pos-30 | Yuwp → “yoop” | – / – |
| dict-pos-40 | Yuwp → “up” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “you yeah 2” | – / – |
| dict-pos-48 | AuK → “ock”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-06 | – | Herdr / – |
| dict-neg-tts-14 | – | Astra / Astra |
| dict-neg-tts-20 | Tailscale → “” | – / – |
| dict-neg-tts-23 | – | – / Rex |

## `dict-bias-fd25f97-w8b4` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×4, “yu” ×1, “uikit” ×1 |
| Tailscale | 4 | 1 | 0 | 0 / 0 | “(dropped)” ×3 |
| oMLX | 3 | 0 | 0 | 0 / 0 | “(dropped)” ×2, “mlx” ×1 |
| Qwen | 3 | 1 | 1 | 0 / 0 | “gwen” ×1, “coin” ×1 |
| AuK | 2 | 0 | 0 | 0 / 0 | “(dropped)” ×1, “oppi” ×1 |
| OppiCore | 2 | 0 | 0 | 0 / 0 | “oppiclaude” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “(dropped)” ×2 |
| clanker farm | 2 | 0 | 0 | 0 / 0 | “clanker fish” ×1, “clanker fish fish” ×1 |
| cohere-metal | 4 | 3 | 2 | 1 / 1 | “(dropped)” ×1 |
| Astra | 2 | 1 | 1 | 1 / 2 | “estra” ×1 |
| Catalyst | 2 | 1 | 1 | 1 / 1 | “(dropped)” ×1 |
| Drama 3 | 2 | 1 | 1 | 0 / 0 | “draw things 3” ×1 |
| Fish Audio | 2 | 1 | 1 | 0 / 0 | “auc” ×1 |
| Jev | 2 | 1 | 1 | 0 / 0 | “(dropped)” ×1 |
| TestFlight | 2 | 1 | 0 | 0 / 0 | “(dropped)” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Pi | 98 | 75 | 72 | 5 / 5 |
| UIKit | 28 | 14 | 14 | 0 / 1 |
| MLX | 21 | 7 | 7 | 1 / 0 |
| Grok | 35 | 26 | 26 | 2 / 2 |
| Rex | 19 | 10 | 10 | 1 / 0 |
| Opus | 31 | 25 | 25 | 1 / 1 |
| Oppi | 11 | 5 | 5 | 10 / 10 |
| Astra | 30 | 26 | 26 | 2 / 2 |
| Fable | 25 | 21 | 21 | 2 / 2 |
| Herdr | 6 | 2 | 1 | 2 / 0 |
| Tailscale | 4 | 0 | 0 | 0 / 0 |
| Qwen | 5 | 2 | 2 | 2 / 2 |
| Claude | 8 | 6 | 5 | 5 / 5 |
| SwiftUI | 5 | 3 | 3 | 0 / 1 |
| Yuwp | 3 | 1 | 1 | 0 / 1 |

Public clips with a miss or a false insertion (34):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “mlx” | MLX / MLX |
| dict-pos-03 | clanker farm → “clanker fish” | Fish, Rex, clanker / Fish, Rex, clanker |
| dict-pos-04 | ds4 → “” | – / – |
| dict-pos-06 | Qwen → “gwen” | – / – |
| dict-pos-09 | AuK → “”; Fish Audio → “auc” | – / – |
| dict-pos-10 | Astra → “estra” | – / – |
| dict-pos-11 | Drama 3 → “draw things 3”; YuE2 → “” | Draw Things / Draw Things |
| dict-pos-15 | OppiCore → “oppiclaude” | – / – |
| dict-pos-20 | Tailscale → “”; kypu → “” | – / – |
| dict-pos-22 | – | Claude / Claude |
| dict-pos-23 | Yuwp → “”; cohere-metal → “” | – / – |
| dict-pos-25 | Yuwp → “”; oMLX → “” | – / – |
| dict-pos-29 | – | Catalyst, Claude / Catalyst, Claude, MLX |
| dict-pos-30 | Yuwp → “yu” | – / – |
| dict-pos-34 | Jev → “”; TestFlight → “” | – / – |
| dict-pos-36 | clanker farm → “clanker fish fish” | Fish, clanker / Fish |
| dict-pos-37 | OppiCore → “oppiclaude” | – / – |
| dict-pos-40 | Yuwp → “uikit” | UIKit / UIKit |
| dict-pos-42 | Catalyst → “”; devdoc → “” | – / – |
| dict-pos-44 | Tailscale → “”; oMLX → “” | – / – |
| dict-pos-45 | YuE2 → “” | – / – |
| dict-pos-48 | AuK → “oppi”; Qwen → “coin” | Oppi / Oppi |
| dict-pos-49 | Yuwp → “” | – / – |
| dict-neg-tts-06 | – | Herdr / – |
| dict-neg-tts-09 | – | DeepSeek / – |
| dict-neg-tts-14 | – | Astra / Astra |
| dict-neg-tts-17 | – | Draw Things / Draw Things |
| dict-neg-tts-18 | – | Oppi / Oppi |
| dict-neg-tts-19 | – | cohere-metal / cohere-metal |
| dict-neg-tts-20 | Tailscale → “” | – / – |
| dict-neg-tts-23 | – | – / Rex |
| dict-neg-libri-260-123440-0010 | – | Fish / – |
| dict-neg-libri-5142-36377-0004 | – | Ghostty / – |

