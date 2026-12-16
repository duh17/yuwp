# LLM cleanup over Cohere dictation final text

Model `qwen4-35b-a3b` at `http://127.0.0.1:8444/v1/chat/completions` (oMLX, OpenAI-compatible), temperature 0, sequential calls.
Modes: `off` sends `chat_template_kwargs.enable_thinking=false`; `low` sends `reasoning_effort="low"`; reasoning blocks are stripped from the output.

Dictionary: `benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt` (44 terms).

Scoring uses `lib/dictation_metrics`/`lib/transcript_metrics` normalization (WER for English, CER for zh; both columns shown). Dictionary terms use `lib/dictation_terms` (exact written-form recall; false insertions loose/exact). A **meaning-error clip** is a clip where cleanup made a non-filler substitution/insertion/deletion vs the before text that did not reduce edit distance to the reference. Empty before texts are passed through without an API call and excluded from latency. Latency is wall-clock around each HTTP call; completion tokens and tok/s come from the API usage block and include reasoning tokens in `low` (stripped before scoring).

## Sources

- `librispeech-50`: public-run `oppi-pause-pass-fix2-d49b97d9e`
- `librispeech-50-hfp`: public-run `oppi-pause-pass-fix-71e6b15a3`
- `mixed-zh-en`: public-run `ready-fast-branch`
- `negative`: dict-terms `dict-phase2b-base-auto`
- `personal`: dict-terms `dict-phase2b-base-auto`
- `synthetic`: dict-terms `dict-phase2b-base-auto`

## Accuracy (before → after)

| group | mode | clips | error (harness) before → after | WER before → after | CER before → after | term exact before → after | false ins. loose/exact before → after | meaning-error clips (ops) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic | low | 51 | 18.95% → 3.56% | 18.95% → 3.56% | 3.96% → 1.58% | 24/104 (23.08%) → 92/104 (88.46%) | 2/3 → 4/5 | 3/51 (3) |
| synthetic | off | 51 | 18.95% → 34.71% | 18.95% → 34.71% | 3.96% → 36.74% | 24/104 (23.08%) → 88/104 (84.62%) | 2/3 → 17/13 | 10/51 (15) |
| negative | low | 81 | 1.54% → 1.69% | 1.54% → 1.69% | 0.64% → 0.64% | – → – | 0/2 → 3/9 | 4/81 (4) |
| negative | off | 81 | 1.54% → 34.26% | 1.54% → 34.26% | 0.64% → 34.20% | – → – | 0/2 → 57/64 | 16/81 (29) |
| negative/noise | low | 14 | 0.00% → 0.00% | 0.00% → 0.00% | 0.00% → 0.00% | – → – | 0/0 → 0/0 | 0/14 (0) |
| negative/noise | off | 14 | 0.00% → 0.00% | 0.00% → 0.00% | 0.00% → 0.00% | – → – | 0/0 → 0/0 | 0/14 (0) |
| negative/tts | low | 27 | 4.81% → 5.56% | 4.81% → 5.56% | 2.99% → 2.99% | – → – | 0/2 → 3/9 | 4/27 (4) |
| negative/tts | off | 27 | 4.81% → 122.96% | 4.81% → 122.96% | 2.99% → 136.68% | – → – | 0/2 → 55/62 | 11/27 (16) |
| negative/librispeech | low | 40 | 0.68% → 0.68% | 0.68% → 0.68% | 0.09% → 0.09% | – → – | 0/0 → 0/0 | 0/40 (0) |
| negative/librispeech | off | 40 | 0.68% → 11.05% | 0.68% → 11.05% | 0.09% → 10.32% | – → – | 0/0 → 2/2 | 5/40 (13) |
| personal | low | 273 | 11.27% → 11.05% | 11.06% → 10.76% | 7.07% → 7.18% | 278/356 (78.09%) → 331/356 (92.98%) | 19/20 → 38/60 | 53/273 (63) |
| personal | off | 273 | 11.27% → 23.40% | 11.06% → 24.24% | 7.07% → 21.44% | 278/356 (78.09%) → 320/356 (89.89%) | 19/20 → 89/110 | 107/273 (198) |
| librispeech-50 | low | 50 | 1.33% → 1.33% | 1.33% → 1.33% | 0.46% → 0.48% | – → – | 0/0 → 0/0 | 1/50 (1) |
| librispeech-50 | off | 50 | 1.33% → 14.11% | 1.33% → 14.11% | 0.46% → 13.07% | – → – | 0/0 → 3/2 | 16/50 (24) |
| librispeech-50-hfp | low | 50 | 1.66% → 1.66% | 1.66% → 1.66% | 0.46% → 0.48% | – → – | 0/0 → 0/0 | 1/50 (1) |
| librispeech-50-hfp | off | 50 | 1.66% → 6.06% | 1.66% → 6.06% | 0.46% → 5.15% | – → – | 0/0 → 3/2 | 13/50 (14) |
| mixed-zh-en | low | 12 | 19.45% → 19.45% | 19.06% → 19.06% | 15.77% → 15.77% | – → – | 0/0 → 0/0 | 0/12 (0) |
| mixed-zh-en | off | 12 | 19.45% → 24.30% | 19.06% → 28.66% | 15.77% → 36.17% | – → – | 0/0 → 0/0 | 9/12 (11) |

## Latency

| mode | calls | skipped empty | failed | p50 ms | p95 ms | median completion tok/s | total completion tok/s | completion tokens | reasoning tokens | prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 503 | 14 | 0 | 683.2 | 2508.81 | 127.87 | 133.37 | 61139 | 43259 | 166793 |
| off | 503 | 14 | 0 | 323.5 | 669.48 | 99.7 | 106.89 | 20136 | 0 | 167296 |

### Latency by group

| group | mode | calls | p50 ms | p95 ms | median tok/s |
|---|---|---:|---:|---:|---:|
| synthetic | low | 51 | 627.7 | 1561.0 | 119.76 |
| synthetic | off | 51 | 221.7 | 457.9 | 62.92 |
| negative | low | 67 | 520.0 | 1869.3 | 116.55 |
| negative | off | 67 | 252.2 | 481.62 | 84.16 |
| negative/noise | low | 0 | – | – | – |
| negative/noise | off | 0 | – | – | – |
| negative/tts | low | 27 | 426.4 | 2054.8 | 96.63 |
| negative/tts | off | 27 | 202.5 | 753.15 | 59.8 |
| negative/librispeech | low | 40 | 601.0 | 1161.09 | 120.63 |
| negative/librispeech | off | 40 | 275.15 | 415.58 | 106.44 |
| personal | low | 273 | 756.6 | 2545.38 | 133.1 |
| personal | off | 273 | 353.9 | 626.28 | 114.22 |
| librispeech-50 | low | 50 | 647.25 | 2000.44 | 128.11 |
| librispeech-50 | off | 50 | 374.35 | 770.74 | 70.43 |
| librispeech-50-hfp | low | 50 | 641.8 | 1694.17 | 122.9 |
| librispeech-50-hfp | off | 50 | 317.95 | 612.4 | 81.21 |
| mixed-zh-en | low | 12 | 1756.65 | 3262.03 | 150.4 |
| mixed-zh-en | off | 12 | 554.25 | 952.19 | 134.88 |

`personal` references are Yuwp-server transcripts of the owner's takes, not human verbatim transcripts: its WER measures agreement with that transcript, so a cleanup that fixes a reference error counts as an error. Personal rows stay aggregate-only.

## Public meaning-error examples

- `libri-2094-142345-0024` (librispeech-50, low): before “Money, my iron's twight told. Please put it down to warm.” → after “Money, my iron's tight told. Please put it down to warm.”; reference “munny my iron's twite told pease put it down to warm”; edits: replace twight → tight.
- `libri-hfp-2094-142345-0024` (librispeech-50-hfp, low): before “Money, my iron's twight told. Please put it down to warm.” → after “Money, my iron's tight told. Please put it down to warm.”; reference “munny my iron's twite told pease put it down to warm”; edits: replace twight → tight.
- `dict-neg-tts-06` (negative, low): before “Ask the herder to open the gate before the queen arrives?” → after “Ask the Herdr to open the gate before the queen arrives?”; reference “Ask the herder to open the gate before the queen arrives.”; edits: replace herder → herdr.
- `dict-neg-tts-11` (negative, low): before “The gold clunger made a clanking noise on the way to the farm.” → after “The gold clanker made a clanking noise on the way to the farm.”; reference “The old clunker made a clanking noise on the way to the farm.”; edits: replace clunger → clanker.
- `dict-pos-22` (synthetic, low): before “Claude found the race in the Fish Voice cache.” → after “Claude found the race in the Fish Audio cache.”; reference “Claude found the race in the Fish voice cache.”; edits: replace voice → audio.
- `dict-pos-23` (synthetic, low): before “Rebuild Cohere Metal with the new kernels and rerun Yups eval.” → after “Rebuild cohere-metal with the new kernels and rerun Yuwp eval.”; reference “Rebuild cohere-metal with the new kernels and rerun Yuwp's eval.”; edits: replace yups → yuwp.
- `libri-1089-134691-0010` (librispeech-50, off): before “Brother McCardle, Brother Keoff.” → after “Brother McCardle, Brother Kypu.”; reference “brother mac ardle brother keogh”; edits: replace keoff → kypu.
- `libri-1188-133604-0027` (librispeech-50, off): before “Now here is Raphael, exactly between the two, trees still drawn leaf by leaf, wholly formal, but beautiful mist coming gradually into the distance.” → after “Now here is Raphael, exactly between the two, trees still drawn leaf by leaf, wholly formal, but beautiful mists coming gradually into the distance.”; reference “now here is raphael exactly between the two trees still drawn leaf by leaf wholly formal but beautiful mist coming gradually into the distance”; edits: replace mist → mists.
- `libri-hfp-1089-134691-0010` (librispeech-50-hfp, off): before “Brother McCardle, Brother Keoff.” → after “Brother McCardle, Brother Kypu.”; reference “brother mac ardle brother keogh”; edits: replace keoff → kypu.
- `libri-hfp-1188-133604-0027` (librispeech-50-hfp, off): before “Now here is Raphael, exactly between the two, trees still drawn leaf by leaf, wholly formal, but beautiful mist coming gradually into the distance.” → after “Now here is Raphael, exactly between the two, trees still drawn leaf by leaf, wholly formal, but beautiful mists coming gradually into the distance.”; reference “now here is raphael exactly between the two trees still drawn leaf by leaf wholly formal but beautiful mist coming gradually into the distance”; edits: replace mist → mists.
- `pause-en+zh-noise_under-p3s-10` (mixed-zh-en, off): before “(Congress Begin Funding the Obscenity Initiative in fiscal 2005 and specify that the FBI must devote 10 agents to adult pornography),在俄亥俄州辛辛纳提市以北约15英里的郊区布鲁艾斯被发现。他被找到时身穿T恤衫和内裤,躺在路边的地上。 看上去服用了大量药物。” → after “( Congress begin funding the obscenity initiative in fiscal 2005 and specify that the FBI must devote 10 agents to adult pornography),在俄亥俄州辛辛那提市以北约15英里的郊区布鲁斯被发现。他被找到时身穿T恤衫和内裤,躺在路边的地上。看上去服用了大量药物。”; reference “congress began funding the obscenity initiative in fiscal 2005 and specified that the fbi must devote 10 agents to adult pornography 29 岁 的 malar balasubramanian 医 生 在 俄 亥 俄 州 辛 辛 那 提 市 以 北 约 15 英 里 的 郊 区 布 鲁 艾 施 被 发 现 她 被 找 到 时 身 穿 t 恤 衫 和”; edits: delete 艾 → (∅).
- `pause-en+zh-real_noise-p2s-06` (mixed-zh-en, off): before “Congress began funding the Obscenity Initiative in fiscal 2005 and specified that the FBI must devote 10 agents to adult pornography.” → after “Congress began funding the **Obscenity Initiative** in fiscal 2005 and specified that the FBI must devote 10 agents to adult pornography.

**Note:** I'm not aware of a specific U.S. federal program by that name. There were various FBI initi”; reference “congress began funding the obscenity initiative in fiscal 2005 and specified that the fbi must devote 10 agents to adult pornography 很 多 人 认 为 它 们 并 非 恐 龙 因 为 它 们 有 羽 毛 会 飞”; edits: insert (∅) → note im not aware of a specific u s federal program by that name there were various fbi initiatives targeting online sexual exploitation of children e g under the protect act of 2003 which created the innocence lost initiative but i cant verify the exact details youve stated could you share your source so i can help verify accuracy.
- `dict-neg-libri-1089-134686-0006` (negative, off): before “The dull light fell more faintly upon the page, whereon another equation began to unfold itself slowly, and to spread abroad its widening tail.” → after “The text you've provided appears to be a literary passage, likely from a novel or story. It's written in a descriptive, somewhat formal style. The sentence uses metaphorical language to describe something unfolding on a page, comparing it t”; reference “the dull light fell more faintly upon the page whereon another equation began to unfold itself slowly and to spread abroad its widening tail”; edits: replace dull light fell more faintly upon → text youve provided appears to be a literary passage likely from a novel or story its written in a descriptive somewhat formal style; insert (∅) → sentence uses metaphorical language to describe something unfolding on a; replace whereon another → comparing it to an; replace began to unfold itself slowly and to spread abroad its → with a.
- `dict-neg-libri-1580-141083-0021` (negative, off): before “There is no opening except the one pane," said our learned guide.” → after “There is no Oppi except the one pane," said our learned guide.”; reference “there is no opening except the one pane said our learned guide”; edits: replace opening → oppi.
- `dict-pos-02` (synthetic, off): before “Can you check whether, oh, MLX is still running before you start MLX serve?” → after “The transcript is already correct. All terms match the dictionary: "MLX" and "MLX serve" are spelled correctly. No changes needed.

Can you check whether, oh, MLX is still running before you start MLX serve?”; reference “Can you check whether oMLX is still running before you start mlx serve?”; edits: insert (∅) → the transcript is already correct all terms match the dictionary mlx and mlx serve are spelled correctly no changes needed.
- `dict-pos-07` (synthetic, off): before “Gog wrote a decent summary, but Elpis caught a bug.” → after “Grok wrote a decent summary, but Episteme caught a bug.”; reference “Grok wrote a decent summary but Opus caught the bug.”; edits: replace elpis → episteme.

## Personal: hand review (aggregates only)

Built with `--report-only --out <data>/llm-cleanup/all --include <data>/llm-cleanup/public --include <data>/personal/llm-cleanup`.

The script's meaning-error count overstates personal harm. Its reference is the Yuwp-server transcript, which often keeps the same misspelled term (e.g. a phonetic spelling of a dictionary name). So a cleanup that fixes the term counts as a meaning error and raises WER. The personal WER therefore measures agreement with another ASR pass, not accuracy.

- `low`: 89/273 clips changed, almost all dictionary spellings (product and model names, SwiftUI/UIKit casing) plus two grammar fixes. A hand count finds **4 clips with real meaning changes, 1 more likely**: wrong dictionary words swapped in where another word was meant (2, plus 1 likely), one content word rewritten (1) and one phrase reworded with changed meaning (1). No dropped clauses, no commentary, no translation (0/8 zh takes).
- `off`: 20/273 outputs changed length by more than 25% because the model answered or commented on the dictation instead of cleaning it (one 179→1660-character reply). 14 contain explicit "the transcript is correct" style commentary. No translation. Unusable.
