# Dictionary-term eval

Dictionary `benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt` (44 phrases); clips per group: negative 82, personal 273, synthetic 50.

Recall counts each term occurrence in a reference (as written, case-sensitive) that the final text contains: *loose* ignores case, punctuation, hyphens and spacing (`Cohere Metal` counts for `cohere-metal`, `coherent metal` does not); *exact* needs the written form. False insertions are term occurrences in the final text above the reference's count (loose: any case; exact: the written form, so `fish` → `Fish` counts), shown as loose / exact counts, loose per clip and loose / exact per hour of audio; every dictionary phrase is active on every clip, including the no-speech `negative/noise` takes. WER on English clips, CER on all. Final ms is CohereBench's stop-to-final processing time (`final_proc_s`). Personal takes' references are the Yuwp server's transcript at recording time; only aggregates are shown.

| group | run | engine | clips | audio min | terms | recall loose | recall exact | false ins. loose / exact | per clip | per hour loose / exact | clips w/ ins. | WER | CER | final ms p50 / p90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic | `dict-proto-base` | oppi-cohere | 50 | 4.0 | 103 | 57.3% | 23.3% | 2 / 3 | 0.04 | 29.7 / 44.5 | 2 | 18.8% | 4.0% | 28 / 48 |
| synthetic | `dict-proto-text` | oppi-cohere | 50 | 4.0 | 103 | 69.9% | 68.9% | 2 / 2 | 0.04 | 29.7 / 29.7 | 2 | 9.3% | 3.5% | 28 / 36 |
| synthetic | `dict-proto-ctcall` | oppi-cohere | 50 | 4.0 | 103 | 68.0% | 67.0% | 2 / 2 | 0.04 | 29.7 / 29.7 | 2 | 9.3% | 3.5% | 31 / 50 |
| synthetic | `dict-proto-ctctau` | oppi-cohere | 50 | 4.0 | 103 | 58.2% | 24.3% | 2 / 3 | 0.04 | 29.7 / 44.5 | 2 | 18.6% | 4.0% | 24 / 29 |
| synthetic | `dict-proto-best` | oppi-cohere | 50 | 4.0 | 103 | 73.8% | 72.8% | 2 / 2 | 0.04 | 29.7 / 29.7 | 2 | 8.9% | 3.5% | 30 / 41 |
| synthetic | `dict-proto-conservative` | oppi-cohere | 50 | 4.0 | 103 | 69.9% | 68.9% | 2 / 2 | 0.04 | 29.7 / 29.7 | 2 | 9.1% | 3.5% | 30 / 50 |
| personal | `dict-proto-base` | oppi-cohere | 273 | 141.2 | 356 | 89.3% | 78.1% | 19 / 20 | 0.07 | 8.1 / 8.5 | 17 | 9.1% | 6.9% | 73 / 127 |
| personal | `dict-proto-text` | oppi-cohere | 273 | 141.2 | 356 | 90.2% | 87.9% | 24 / 46 | 0.088 | 10.2 / 19.5 | 22 | 8.8% | 6.9% | 83 / 139 |
| personal | `dict-proto-ctcall` | oppi-cohere | 273 | 141.2 | 356 | 89.6% | 87.4% | 22 / 44 | 0.081 | 9.3 / 18.7 | 20 | 8.7% | 6.9% | 72 / 114 |
| personal | `dict-proto-ctctau` | oppi-cohere | 273 | 141.2 | 356 | 89.3% | 78.4% | 19 / 21 | 0.07 | 8.1 / 8.9 | 17 | 9.1% | 6.9% | 72 / 112 |
| personal | `dict-proto-best` | oppi-cohere | 273 | 141.2 | 356 | 91.6% | 89.3% | 25 / 47 | 0.092 | 10.6 / 20.0 | 23 | 8.8% | 7.0% | 87 / 145 |
| personal | `dict-proto-conservative` | oppi-cohere | 273 | 141.2 | 356 | 90.2% | 87.9% | 23 / 45 | 0.084 | 9.8 / 19.1 | 21 | 8.7% | 6.9% | 84 / 157 |
| negative | `dict-proto-base` | oppi-cohere | 82 | 9.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.1 | 0 | 1.5% | 0.6% | 28 / 52 |
| negative | `dict-proto-text` | oppi-cohere | 82 | 9.9 | 0 | – | – | 1 / 5 | 0.012 | 6.1 / 30.3 | 1 | 1.8% | 0.6% | 29 / 57 |
| negative | `dict-proto-ctcall` | oppi-cohere | 82 | 9.9 | 0 | – | – | 2 / 6 | 0.024 | 12.1 / 36.4 | 2 | 2.1% | 0.7% | 30 / 56 |
| negative | `dict-proto-ctctau` | oppi-cohere | 82 | 9.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.1 | 0 | 1.5% | 0.6% | 25 / 42 |
| negative | `dict-proto-best` | oppi-cohere | 82 | 9.9 | 0 | – | – | 1 / 5 | 0.012 | 6.1 / 30.3 | 1 | 1.8% | 0.6% | 31 / 58 |
| negative | `dict-proto-conservative` | oppi-cohere | 82 | 9.9 | 0 | – | – | 0 / 4 | 0.0 | 0.0 / 24.3 | 0 | 1.8% | 0.6% | 31 / 64 |
| negative/tts | `dict-proto-base` | oppi-cohere | 28 | 1.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 64.2 | 0 | 4.7% | 2.9% | 23 / 28 |
| negative/tts | `dict-proto-text` | oppi-cohere | 28 | 1.9 | 0 | – | – | 1 / 5 | 0.036 | 32.1 / 160.4 | 1 | 6.1% | 2.9% | 24 / 32 |
| negative/tts | `dict-proto-ctcall` | oppi-cohere | 28 | 1.9 | 0 | – | – | 1 / 5 | 0.036 | 32.1 / 160.4 | 1 | 6.8% | 3.1% | 25 / 37 |
| negative/tts | `dict-proto-ctctau` | oppi-cohere | 28 | 1.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 64.2 | 0 | 4.7% | 2.9% | 22 / 31 |
| negative/tts | `dict-proto-best` | oppi-cohere | 28 | 1.9 | 0 | – | – | 1 / 5 | 0.036 | 32.1 / 160.4 | 1 | 6.1% | 2.9% | 27 / 41 |
| negative/tts | `dict-proto-conservative` | oppi-cohere | 28 | 1.9 | 0 | – | – | 0 / 4 | 0.0 | 0.0 / 128.3 | 0 | 6.1% | 2.9% | 25 / 44 |
| negative/librispeech | `dict-proto-base` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 40 / 59 |
| negative/librispeech | `dict-proto-text` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 47 / 70 |
| negative/librispeech | `dict-proto-ctcall` | oppi-cohere | 40 | 6.0 | 0 | – | – | 1 / 1 | 0.025 | 10.0 / 10.0 | 1 | 0.8% | 0.1% | 47 / 69 |
| negative/librispeech | `dict-proto-ctctau` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 34 / 50 |
| negative/librispeech | `dict-proto-best` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 46 / 71 |
| negative/librispeech | `dict-proto-conservative` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 45 / 77 |
| negative/noise | `dict-proto-base` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 25 / 29 |
| negative/noise | `dict-proto-text` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 22 / 31 |
| negative/noise | `dict-proto-ctcall` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 21 / 28 |
| negative/noise | `dict-proto-ctctau` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 22 / 27 |
| negative/noise | `dict-proto-best` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 23 / 30 |
| negative/noise | `dict-proto-conservative` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 25 / 57 |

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
| MLX | 28 | 26 | 26 | 0 / 2 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| Opus | 31 | 30 | 30 | 2 / 2 |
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

## `dict-proto-text` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 1 | 1 | 0 / 0 | “(dropped)” ×2, “you” ×1, “upe” ×1, “yuki” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quen” ×1, “qian” ×1, “coin” ×1 |
| oMLX | 3 | 1 | 1 | 0 / 0 | “oh mlx” ×2 |
| AuK | 2 | 0 | 0 | 0 / 0 | “awk” ×1, “ock” ×1 |
| Ghostty | 2 | 0 | 0 | 0 / 0 | “ghosty” ×2 |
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

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| MLX | 28 | 20 | 20 | 0 / 0 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Pi | 98 | 93 | 90 | 9 / 10 |
| Oppi | 11 | 6 | 5 | 4 / 4 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Yuwp | 3 | 1 | 1 | 1 / 2 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| clanker farm | 2 | 1 | 1 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| tailnet | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 28 | 0 / 2 |
| Fable | 25 | 25 | 23 | 0 / 0 |
| Rex | 19 | 19 | 19 | 1 / 1 |

Public clips with a miss or a false insertion (29):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-03 | CohereKit → “co hear kit” | – / – |
| dict-pos-04 | Ghostty → “ghosty”; Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “quen” | – / – |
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
| dict-pos-37 | UIKit → “uicad” | – / – |
| dict-pos-40 | Ghostty → “ghosty”; Yuwp → “upe” | – / – |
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

## `dict-proto-ctcall` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Yuwp | 6 | 0 | 0 | 0 / 0 | “(dropped)” ×2, “you” ×1, “yoop” ×1, “upe” ×1, “yuki” ×1 |
| Qwen | 3 | 0 | 0 | 0 / 0 | “quen” ×1, “qian” ×1, “coin” ×1 |
| Oppi | 7 | 5 | 5 | 0 / 0 | “obi” ×1, “oppy” ×1 |
| oMLX | 3 | 1 | 1 | 0 / 0 | “oh mlx” ×2 |
| AuK | 2 | 0 | 0 | 0 / 0 | “awk” ×1, “ock” ×1 |
| Herdr | 2 | 0 | 0 | 0 / 0 | “herder” ×2 |
| Jev | 2 | 0 | 0 | 0 / 0 | “jeff” ×2 |
| YuE2 | 2 | 0 | 0 | 0 / 0 | “ua2” ×1, “you yeah 2” ×1 |
| kypu | 2 | 0 | 0 | 0 / 0 | “kaipu” ×1, “kai poo” ×1 |
| cohere-metal | 4 | 3 | 3 | 0 / 0 | “co hear metal” ×1 |
| CohereKit | 3 | 2 | 2 | 0 / 0 | “co hear kit” ×1 |
| DeepInfer | 2 | 1 | 1 | 0 / 0 | “deep and fur” ×1 |
| Drama 3 | 2 | 1 | 1 | 1 / 1 | “dumb 3” ×1 |
| Fable | 2 | 1 | 1 | 0 / 0 | “thable” ×1 |
| Grok | 2 | 1 | 1 | 0 / 0 | “gog” ×1 |

Personal takes (counts only):

| term | occurrences | loose hits | exact hits | false ins. loose / exact |
|---|---:|---:|---:|---:|
| Oppi | 11 | 2 | 1 | 3 / 3 |
| MLX | 28 | 20 | 20 | 0 / 0 |
| Herdr | 6 | 0 | 0 | 0 / 0 |
| Qwen | 5 | 0 | 0 | 0 / 0 |
| Pi | 98 | 95 | 92 | 9 / 10 |
| Yuwp | 3 | 1 | 1 | 0 / 1 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| clanker farm | 2 | 1 | 1 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| kypu | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 28 | 0 / 2 |
| Fable | 25 | 25 | 23 | 0 / 0 |
| Rex | 19 | 19 | 19 | 1 / 1 |

Public clips with a miss or a false insertion (32):

| clip | missed → heard | inserted (loose / exact) |
|---|---|---|
| dict-pos-01 | Yuwp → “” | – / – |
| dict-pos-02 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-03 | CohereKit → “co hear kit” | – / – |
| dict-pos-04 | Herdr → “herder” | – / – |
| dict-pos-06 | Qwen → “quen” | – / – |
| dict-pos-07 | Grok → “gog”; Opus → “elpis” | – / – |
| dict-pos-09 | AuK → “awk”; Jev → “jeff” | – / – |
| dict-pos-11 | Drama 3 → “dumb 3”; YuE2 → “ua2” | – / – |
| dict-pos-17 | DeepInfer → “deep and fur” | – / – |
| dict-pos-18 | Fable → “thable” | – / – |
| dict-pos-20 | kypu → “kaipu” | – / – |
| dict-pos-23 | Yuwp → “” | – / – |
| dict-pos-24 | Oppi → “obi” | – / – |
| dict-pos-25 | Yuwp → “you” | – / – |
| dict-pos-27 | Herdr → “herder”; kypu → “kai poo” | – / – |
| dict-pos-29 | MLX → “memlex” | – / – |
| dict-pos-30 | Yuwp → “yoop” | – / – |
| dict-pos-31 | Qwen → “qian” | – / – |
| dict-pos-34 | Jev → “jeff” | – / – |
| dict-pos-37 | OppiCore → “opticore”; UIKit → “uicad” | – / – |
| dict-pos-40 | Yuwp → “upe” | – / – |
| dict-pos-44 | oMLX → “oh mlx” | MLX / MLX |
| dict-pos-45 | YuE2 → “you yeah 2” | – / – |
| dict-pos-47 | Oppi → “oppy”; cohere-metal → “co hear metal” | – / – |
| dict-pos-48 | AuK → “ock”; Qwen → “coin” | – / – |
| dict-pos-49 | Yuwp → “yuki” | – / – |
| dict-neg-tts-02 | – | – / Rex |
| dict-neg-tts-09 | – | DeepSeek / DeepSeek |
| dict-neg-tts-16 | – | – / TestFlight |
| dict-neg-tts-20 | – | – / Tailscale |
| dict-neg-tts-23 | – | – / Rex |
| dict-neg-libri-7176-92135-0044 | – | Drama 3 / Drama 3 |

## `dict-proto-ctctau` oppi-cohere: terms most often missed

Public clips (synthetic + negative), with what the final text had in their place:

| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |
|---|---:|---:|---:|---:|---|
| Oppi | 7 | 1 | 1 | 0 / 0 | “opi” ×4, “obi” ×1, “oppy” ×1 |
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
| MLX | 28 | 26 | 26 | 0 / 2 |
| Yuwp | 3 | 1 | 0 | 0 / 0 |
| Opus | 31 | 30 | 30 | 2 / 2 |
| clanker farm | 2 | 1 | 0 | 0 / 0 |
| clanker | 1 | 0 | 0 | 0 / 0 |
| kypu | 1 | 0 | 0 | 0 / 0 |
| tailnet | 1 | 0 | 0 | 0 / 0 |
| Grok | 35 | 35 | 35 | 1 / 1 |
| Astra | 30 | 30 | 30 | 1 / 1 |
| UIKit | 28 | 28 | 10 | 0 / 1 |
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
| dict-pos-30 | Yuwp → “yoop” | – / – |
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
| MLX | 28 | 20 | 20 | 0 / 0 |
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
| Claude | 9 | 9 | 8 | 1 / 1 |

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
| MLX | 28 | 20 | 20 | 0 / 0 |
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
| Claude | 9 | 9 | 8 | 1 / 1 |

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

