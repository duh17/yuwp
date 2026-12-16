# Dictionary-term eval

Dictionary `benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt` (44 phrases); clips per group: negative 81, personal 273, synthetic 51; personal rows count the `en` takes only, every run rescored on that subset.

Recall counts each term occurrence in a reference (as written, case-sensitive) that the final text contains: *loose* ignores case, punctuation, hyphens and spacing (`Cohere Metal` counts for `cohere-metal`, `coherent metal` does not); *exact* needs the written form. False insertions are term occurrences in the final text above the reference's count (loose: any case; exact: the written form, so `fish` → `Fish` counts), shown as loose / exact counts, loose per clip and loose / exact per hour of audio; every dictionary phrase is active on every clip, including the no-speech `negative/noise` takes. WER on English clips, CER on all. Final ms is the stop-to-final time: CohereBench's final-pass processing time (`final_proc_s`) for oppi-cohere; for apple-speech / apple-dictation (audio fed in 100 ms chunks at real time) the wall time from the end of the audio to the last finalized result after `finalizeAndFinishThroughEndOfInput`. Personal takes' references are the Yuwp server's transcript at recording time; only aggregates are shown.

| group | run | engine | clips | audio min | terms | recall loose | recall exact | false ins. loose / exact | per clip | per hour loose / exact | clips w/ ins. | WER | CER | final ms p50 / p90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic | `dict-phase2-base` | oppi-cohere | 51 | 4.1 | 104 | 57.7% | 23.1% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 18.9% | 4.0% | 16 / 18 |
| synthetic | `dict-phase2-dict` | oppi-cohere | 51 | 4.1 | 104 | 70.2% | 68.3% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 8.6% | 3.3% | 28 / 33 |
| synthetic | `dict-phase2b-base` | oppi-cohere | 51 | 4.1 | 104 | 57.7% | 23.1% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 18.9% | 4.0% | 17 / 18 |
| synthetic | `dict-phase2b-dict` | oppi-cohere | 51 | 4.1 | 104 | 70.2% | 68.3% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 8.6% | 3.3% | 23 / 28 |
| synthetic | `dict-phase2b-dict-cliplang` | oppi-cohere | 51 | 4.1 | 104 | 70.2% | 68.3% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 8.6% | 3.3% | 24 / 52 |
| synthetic | `dict-phase2b-base-auto` | oppi-cohere | 51 | 4.1 | 104 | 57.7% | 23.1% | 2 / 3 | 0.039 | 29.3 / 43.9 | 2 | 18.9% | 4.0% | 17 / 20 |
| personal | `dict-phase2-base` | oppi-cohere | 265 | 135.9 | 348 | 89.4% | 77.9% | 19 / 20 | 0.072 | 8.4 / 8.8 | 17 | 9.1% | 6.5% | 51 / 87 |
| personal | `dict-phase2-dict` | oppi-cohere | 265 | 135.9 | 348 | 92.0% | 89.1% | 23 / 41 | 0.087 | 10.2 / 18.1 | 21 | 8.7% | 6.5% | 70 / 118 |
| personal | `dict-phase2b-base` | oppi-cohere | 265 | 135.9 | 348 | 89.4% | 77.9% | 19 / 20 | 0.072 | 8.4 / 8.8 | 17 | 9.1% | 6.5% | 48 / 86 |
| personal | `dict-phase2b-dict` | oppi-cohere | 265 | 135.9 | 348 | 92.0% | 89.1% | 23 / 41 | 0.087 | 10.2 / 18.1 | 21 | 8.7% | 6.5% | 57 / 96 |
| personal | `dict-phase2b-dict-cliplang` | oppi-cohere | 265 | 135.9 | 348 | 92.0% | 89.1% | 23 / 41 | 0.087 | 10.2 / 18.1 | 21 | 8.7% | 6.5% | 54 / 92 |
| personal | `dict-phase2b-base-auto` | oppi-cohere | 265 | 135.9 | 348 | 89.4% | 77.9% | 19 / 20 | 0.072 | 8.4 / 8.8 | 17 | 9.1% | 6.5% | 62 / 111 |
| negative | `dict-phase2-base` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.2 | 0 | 1.5% | 0.6% | 16 / 33 |
| negative | `dict-phase2-dict` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 3 | 0.0 | 0.0 / 18.3 | 0 | 1.7% | 0.6% | 29 / 59 |
| negative | `dict-phase2b-base` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.2 | 0 | 1.5% | 0.6% | 16 / 29 |
| negative | `dict-phase2b-dict` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 3 | 0.0 | 0.0 / 18.3 | 0 | 1.7% | 0.6% | 20 / 37 |
| negative | `dict-phase2b-dict-cliplang` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 3 | 0.0 | 0.0 / 18.3 | 0 | 1.7% | 0.6% | 27 / 62 |
| negative | `dict-phase2b-base-auto` | oppi-cohere | 81 | 9.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.2 | 0 | 1.5% | 0.6% | 16 / 29 |
| negative/tts | `dict-phase2-base` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 66.0 | 0 | 4.8% | 3.0% | 15 / 16 |
| negative/tts | `dict-phase2-dict` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 3 | 0.0 | 0.0 / 99.0 | 0 | 5.6% | 3.0% | 25 / 30 |
| negative/tts | `dict-phase2b-base` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 66.0 | 0 | 4.8% | 3.0% | 15 / 16 |
| negative/tts | `dict-phase2b-dict` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 3 | 0.0 | 0.0 / 99.0 | 0 | 5.6% | 3.0% | 19 / 20 |
| negative/tts | `dict-phase2b-dict-cliplang` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 3 | 0.0 | 0.0 / 99.0 | 0 | 5.6% | 3.0% | 20 / 39 |
| negative/tts | `dict-phase2b-base-auto` | oppi-cohere | 27 | 1.8 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 66.0 | 0 | 4.8% | 3.0% | 15 / 17 |
| negative/librispeech | `dict-phase2-base` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 26 / 60 |
| negative/librispeech | `dict-phase2-dict` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 43 / 70 |
| negative/librispeech | `dict-phase2b-base` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 24 / 35 |
| negative/librispeech | `dict-phase2b-dict` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 30 / 44 |
| negative/librispeech | `dict-phase2b-dict-cliplang` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 35 / 77 |
| negative/librispeech | `dict-phase2b-base-auto` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 25 / 35 |
| negative/noise | `dict-phase2-base` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 16 / 16 |
| negative/noise | `dict-phase2-dict` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 22 / 26 |
| negative/noise | `dict-phase2b-base` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 16 / 16 |
| negative/noise | `dict-phase2b-dict` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 16 / 17 |
| negative/noise | `dict-phase2b-dict-cliplang` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 18 / 41 |
| negative/noise | `dict-phase2b-base-auto` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 16 / 16 |

## Selected terms

Hits (loose / exact) of the occurrences on public clips and personal takes; heard-as from public clips only.

| term | run | engine | public loose / exact of n | personal loose / exact of n | heard as (public) |
|---|---|---|---:|---:|---|
| Oppi | `dict-phase2-base` | oppi-cohere | 0 / 0 of 7 | 1 / 0 of 11 | “opi” ×4, “obi” ×1, “oppie” ×1, “oppy” ×1 |
| Oppi | `dict-phase2-dict` | oppi-cohere | 6 / 6 of 7 | 6 / 5 of 11 | “obi” ×1 |
| Oppi | `dict-phase2b-base` | oppi-cohere | 0 / 0 of 7 | 1 / 0 of 11 | “opi” ×4, “obi” ×1, “oppie” ×1, “oppy” ×1 |
| Oppi | `dict-phase2b-dict` | oppi-cohere | 6 / 6 of 7 | 6 / 5 of 11 | “obi” ×1 |
| Oppi | `dict-phase2b-dict-cliplang` | oppi-cohere | 6 / 6 of 7 | 6 / 5 of 11 | “obi” ×1 |
| Oppi | `dict-phase2b-base-auto` | oppi-cohere | 0 / 0 of 7 | 1 / 0 of 11 | “opi” ×4, “obi” ×1, “oppie” ×1, “oppy” ×1 |
| Yuwp | `dict-phase2-base` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Yuwp | `dict-phase2-dict` | oppi-cohere | 0 / 0 of 6 | 1 / 1 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Yuwp | `dict-phase2b-base` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Yuwp | `dict-phase2b-dict` | oppi-cohere | 0 / 0 of 6 | 1 / 1 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Yuwp | `dict-phase2b-dict-cliplang` | oppi-cohere | 0 / 0 of 6 | 1 / 1 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Yuwp | `dict-phase2b-base-auto` | oppi-cohere | 0 / 0 of 6 | 1 / 0 of 3 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| cohere-metal | `dict-phase2-base` | oppi-cohere | 3 / 0 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-phase2-dict` | oppi-cohere | 3 / 3 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-phase2b-base` | oppi-cohere | 3 / 0 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-phase2b-dict` | oppi-cohere | 3 / 3 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-phase2b-dict-cliplang` | oppi-cohere | 3 / 3 of 4 | – | “co hear metal” ×1 |
| cohere-metal | `dict-phase2b-base-auto` | oppi-cohere | 3 / 0 of 4 | – | “co hear metal” ×1 |
| Herdr | `dict-phase2-base` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-phase2-dict` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-phase2b-base` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-phase2b-dict` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-phase2b-dict-cliplang` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Herdr | `dict-phase2b-base-auto` | oppi-cohere | 0 / 0 of 2 | 0 / 0 of 6 | “herder” ×2 |
| Qwen | `dict-phase2-base` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-phase2-dict` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-phase2b-base` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-phase2b-dict` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-phase2b-dict-cliplang` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Qwen | `dict-phase2b-base-auto` | oppi-cohere | 0 / 0 of 3 | 0 / 0 of 5 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Jev | `dict-phase2-base` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-phase2-dict` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-phase2b-base` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-phase2b-dict` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-phase2b-dict-cliplang` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |
| Jev | `dict-phase2b-base-auto` | oppi-cohere | 0 / 0 of 2 | – | “jeff” ×2 |

## `dict-phase2-base` oppi-cohere: terms most often missed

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

## `dict-phase2-dict` oppi-cohere: terms most often missed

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
| Pi | 98 | 92 | 89 | 9 / 10 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Oppi | 11 | 6 | 5 | 4 / 4 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Yuwp | 3 | 1 | 1 | 0 / 1 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| MLX | 21 | 20 | 20 | 0 / 2 |
| clanker farm | 2 | 1 | 1 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 28 | 0 / 2 |
| Fable | 25 | 25 | 23 | 0 / 0 |
| Rex | 19 | 19 | 19 | 1 / 1 |
| Claude | 8 | 8 | 7 | 1 / 1 |

Public clips with a miss or a false insertion (29):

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
| dict-neg-tts-23 | – | – / Rex |

## `dict-phase2b-base` oppi-cohere: terms most often missed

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

## `dict-phase2b-dict` oppi-cohere: terms most often missed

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
| Pi | 98 | 92 | 89 | 9 / 10 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Oppi | 11 | 6 | 5 | 4 / 4 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Yuwp | 3 | 1 | 1 | 0 / 1 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| MLX | 21 | 20 | 20 | 0 / 2 |
| clanker farm | 2 | 1 | 1 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 28 | 0 / 2 |
| Fable | 25 | 25 | 23 | 0 / 0 |
| Rex | 19 | 19 | 19 | 1 / 1 |
| Claude | 8 | 8 | 7 | 1 / 1 |

Public clips with a miss or a false insertion (29):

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
| dict-neg-tts-23 | – | – / Rex |

## `dict-phase2b-dict-cliplang` oppi-cohere: terms most often missed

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
| Pi | 98 | 92 | 89 | 9 / 10 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Oppi | 11 | 6 | 5 | 4 / 4 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Yuwp | 3 | 1 | 1 | 0 / 1 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| MLX | 21 | 20 | 20 | 0 / 2 |
| clanker farm | 2 | 1 | 1 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 28 | 0 / 2 |
| Fable | 25 | 25 | 23 | 0 / 0 |
| Rex | 19 | 19 | 19 | 1 / 1 |
| Claude | 8 | 8 | 7 | 1 / 1 |

Public clips with a miss or a false insertion (29):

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
| dict-neg-tts-23 | – | – / Rex |

## `dict-phase2b-base-auto` oppi-cohere: terms most often missed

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

