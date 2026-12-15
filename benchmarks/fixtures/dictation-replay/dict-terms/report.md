# Dictionary-term eval

Dictionary `benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt` (44 phrases); clips per group: negative 82, personal 273, synthetic 50.

Recall counts each term occurrence in a reference (as written, case-sensitive) that the final text contains: *loose* ignores case, punctuation, hyphens and spacing (`Cohere Metal` counts for `cohere-metal`, `coherent metal` does not); *exact* needs the written form. False insertions are term occurrences in the final text above the reference's count (loose: any case; exact: the written form, so `fish` → `Fish` counts), shown as loose / exact counts, loose per clip and loose / exact per hour of audio; every dictionary phrase is active on every clip, including the no-speech `negative/noise` takes. WER on English clips, CER on all. Final ms is CohereBench's stop-to-final processing time (`final_proc_s`). Personal takes' references are the Yuwp server's transcript at recording time; only aggregates are shown.

| group | run | engine | clips | audio min | terms | recall loose | recall exact | false ins. loose / exact | per clip | per hour loose / exact | clips w/ ins. | WER | CER | final ms p50 / p90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic | `dict-main-5dd2e3a5e` | oppi-cohere | 50 | 4.0 | 103 | 57.3% | 23.3% | 2 / 3 | 0.04 | 29.7 / 44.5 | 2 | 18.8% | 4.0% | 28 / 32 |
| personal | `dict-main-5dd2e3a5e` | oppi-cohere | 273 | 141.2 | 356 | 89.3% | 78.1% | 19 / 20 | 0.07 | 8.1 / 8.5 | 17 | 9.1% | 6.9% | 82 / 137 |
| negative | `dict-main-5dd2e3a5e` | oppi-cohere | 82 | 9.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 12.1 | 0 | 1.5% | 0.6% | 28 / 55 |
| negative/tts | `dict-main-5dd2e3a5e` | oppi-cohere | 28 | 1.9 | 0 | – | – | 0 / 2 | 0.0 | 0.0 / 64.2 | 0 | 4.7% | 2.9% | 25 / 30 |
| negative/librispeech | `dict-main-5dd2e3a5e` | oppi-cohere | 40 | 6.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | 0.7% | 0.1% | 42 / 61 |
| negative/noise | `dict-main-5dd2e3a5e` | oppi-cohere | 14 | 2.0 | 0 | – | – | 0 / 0 | 0.0 | 0.0 / 0.0 | 0 | – | – | 24 / 28 |

## `dict-main-5dd2e3a5e` oppi-cohere: terms most often missed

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

