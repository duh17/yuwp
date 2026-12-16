# LLM cleanup over Cohere dictation final text

Model `qwen4-35b-a3b` at `http://127.0.0.1:8444/v1/chat/completions` (oMLX, OpenAI-compatible), temperature 0, sequential calls.
Modes: `off` sends `chat_template_kwargs.enable_thinking=false`; `low` sends `reasoning_effort="low"`; reasoning blocks are stripped from the output.

Dictionary: `benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt` (44 terms).

Scoring uses `lib/dictation_metrics`/`lib/transcript_metrics` normalization (WER for English, CER for zh; both columns shown). Dictionary terms use `lib/dictation_terms` (exact written-form recall; false insertions loose/exact). A **meaning-error clip** is a clip where cleanup made a non-filler substitution/insertion/deletion vs the before text that did not reduce edit distance to the reference. Empty before texts are passed through without an API call and excluded from latency. Latency is wall-clock around each HTTP call; completion tokens and tok/s come from the API usage block and include reasoning tokens in `low` (stripped before scoring).

## Sources

- `librispeech-50`: public-run `oppi-pause-pass-fix2-d49b97d9e`
- `librispeech-50-hfp`: public-run `oppi-pause-pass-fix-71e6b15a3`
- `mixed-zh-en`: public-run `ready-fast-branch`

## Accuracy (before → after)

| group | mode | clips | error (harness) before → after | WER before → after | CER before → after | term exact before → after | false ins. loose/exact before → after | meaning-error clips (ops) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| librispeech-50 | low | 50 | 1.33% → 1.33% | 1.33% → 1.33% | 0.46% → 0.48% | – → – | 0/0 → 0/0 | 1/50 (1) |
| librispeech-50 | off | 50 | 1.33% → 14.11% | 1.33% → 14.11% | 0.46% → 13.07% | – → – | 0/0 → 3/2 | 16/50 (24) |
| librispeech-50-hfp | low | 50 | 1.66% → 1.66% | 1.66% → 1.66% | 0.46% → 0.48% | – → – | 0/0 → 0/0 | 1/50 (1) |
| librispeech-50-hfp | off | 50 | 1.66% → 6.06% | 1.66% → 6.06% | 0.46% → 5.15% | – → – | 0/0 → 3/2 | 13/50 (14) |
| mixed-zh-en | low | 12 | 19.45% → 19.45% | 19.06% → 19.06% | 15.77% → 15.77% | – → – | 0/0 → 0/0 | 0/12 (0) |
| mixed-zh-en | off | 12 | 19.45% → 24.30% | 19.06% → 28.66% | 15.77% → 36.17% | – → – | 0/0 → 0/0 | 9/12 (11) |

## Latency

| mode | calls | skipped empty | failed | p50 ms | p95 ms | median completion tok/s | total completion tok/s | completion tokens | reasoning tokens | prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 112 | 0 | 0 | 679.65 | 2490.31 | 128.17 | 134.18 | 13873 | 10055 | 36972 |
| off | 112 | 0 | 0 | 359.05 | 735.43 | 78.6 | 92.81 | 4095 | 0 | 37084 |

### Latency by group

| group | mode | calls | p50 ms | p95 ms | median tok/s |
|---|---|---:|---:|---:|---:|
| librispeech-50 | low | 50 | 647.25 | 2000.44 | 128.11 |
| librispeech-50 | off | 50 | 374.35 | 770.74 | 70.43 |
| librispeech-50-hfp | low | 50 | 641.8 | 1694.17 | 122.9 |
| librispeech-50-hfp | off | 50 | 317.95 | 612.4 | 81.21 |
| mixed-zh-en | low | 12 | 1756.65 | 3262.03 | 150.4 |
| mixed-zh-en | off | 12 | 554.25 | 952.19 | 134.88 |

## Public meaning-error examples

- `libri-2094-142345-0024` (librispeech-50, low): before “Money, my iron's twight told. Please put it down to warm.” → after “Money, my iron's tight told. Please put it down to warm.”; reference “munny my iron's twite told pease put it down to warm”; edits: replace twight → tight.
- `libri-hfp-2094-142345-0024` (librispeech-50-hfp, low): before “Money, my iron's twight told. Please put it down to warm.” → after “Money, my iron's tight told. Please put it down to warm.”; reference “munny my iron's twite told pease put it down to warm”; edits: replace twight → tight.
- `libri-1089-134691-0010` (librispeech-50, off): before “Brother McCardle, Brother Keoff.” → after “Brother McCardle, Brother Kypu.”; reference “brother mac ardle brother keogh”; edits: replace keoff → kypu.
- `libri-1188-133604-0027` (librispeech-50, off): before “Now here is Raphael, exactly between the two, trees still drawn leaf by leaf, wholly formal, but beautiful mist coming gradually into the distance.” → after “Now here is Raphael, exactly between the two, trees still drawn leaf by leaf, wholly formal, but beautiful mists coming gradually into the distance.”; reference “now here is raphael exactly between the two trees still drawn leaf by leaf wholly formal but beautiful mist coming gradually into the distance”; edits: replace mist → mists.
- `libri-1188-133604-0036` (librispeech-50, off): before “In both these high mythical subjects, the surrounding nature, though suffering, is still dignified and beautiful.” → after “In both these Hellenistic mythological subjects, the surrounding nature, though suffering, is still dignified and beautiful.”; reference “in both these high mythical subjects the surrounding nature though suffering is still dignified and beautiful”; edits: replace high mythical → hellenistic mythological.
- `libri-121-121726-0000` (librispeech-50, off): before “Also, a popular contrivance whereby love making may be suspended but not stopped during the picnic season.” → after “Also, a popular contrive, whereby love-making may be suspended but not stopped, during the picnic season.”; reference “also a popular contrivance whereby love making may be suspended but not stopped during the picnic season”; edits: replace contrivance → contrive.
- `libri-1221-135766-0000` (librispeech-50, off): before “How strange it seemed to the sad woman as she watched the growth and the beauty that became every day more brilliant, and the intelligence that threw its quivering sunshine over the tiny features of this child.” → after “It appears to be a literary passage, likely from a novel. The text you've provided is already well-written and doesn't seem to contain any speech recognition errors. It reads as a complete, coherent sentence describing a sad woman observing”; reference “how strange it seemed to the sad woman as she watched the growth and the beauty that became every day more brilliant and the intelligence that threw its quivering sunshine over the tiny features of this child”; edits: delete how strange → (∅); replace seemed → appears; insert (∅) → be a literary passage likely from a novel; insert (∅) → text youve provided is already well written and doesnt seem to contain any speech recognition errors it reads as a complete coherent sentence describing a.
- `libri-1284-1180-0000` (librispeech-50, off): before “He wore blue silk stockings, blue knee pants with gold buckles, a blue ruffled waist, and a jacket of bright blue braided with gold.” → after “He wore blue silk stockings, blue knee pants with gold buckles, a blue ruffled waistcoat, and a jacket of bright blue braided with gold.”; reference “he wore blue silk stockings blue knee pants with gold buckles a blue ruffled waist and a jacket of bright blue braided with gold”; edits: replace waist → waistcoat.

## Not covered in this run

dict-terms groups `synthetic`, `negative`, `personal` are run by the Anthropic step (their per-clip rows live under `benchmarks/data/dictation-replay/personal/dict-terms/`).
