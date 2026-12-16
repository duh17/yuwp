# Dictation replay artifacts

Small, committed artifacts of `benchmarks/cli.py dictation`. Audio, downloads,
scratch builds and raw per-step timelines stay in the git-ignored
`benchmarks/data/dictation-replay/`.

| Path | What it holds |
| --- | --- |
| `plan.json` | Pinned public sources (URL, size, SHA-256, licence), the LibriSpeech-50 / FLEURS-28 ids, the pause recipe, set definitions |
| `fleurs-samples.json` | The 28 FLEURS clips' per-file SHA-256 and reference text (from the Cohere snapshot's `tests/samples.json`) |
| `clips.jsonl` | The committed clip manifest: every clip's set, language, reference text, reference unit times, speech onset, source ids, mix recipe, active-speech and noise/pause level in dBFS, and the SHA-256 of its rendered 16 kHz WAV. `zh-conversation` reference text is AliMeeting (CC BY-SA 4.0, Alibaba Group); its audio is downloaded locally and stays git-ignored |
| `runs/<label>.json` | One run: host load, engine settings, model conversion time, per-set metrics, determinism check |
| `report.md` | `dictation report --before <label> --after <label>` output |

Metric definitions: `benchmarks/lib/dictation_metrics.py`.

A run's `inputs` say which clips it replayed: `clip_count`, `sets` and `fast`, true
for `dictation run --fast` (a fixed, stratified fifth of every set; its per-set
metrics are over fewer clips than a full run's). An oppi-cohere run's `metadata`
records `build_cache` (`hit` when the products came from the build cache, with
`build_s` near zero) and the `build_key` that cache entry is under. A run that was
one setting of a sweep (`--variant`) carries `variant` and `sweep` (the settings
swept, and the wall time they shared); its `params.run_seconds` is its share of that
time, so a sweep's artifacts add up to the time it took. It is otherwise the artifact
a run of that setting alone would have written, under the label `<label>-<variant>`.

## Baseline labels

- `yuwp-master`: this checkout's release `yuwp-asr serve`, replayed through its
  own HTTP stream dictation route. `yuwp-stream/r2t2` is R2T2 8-bit live with the
  Cohere 2B stop pass; `yuwp-stream/cohere-nano` was the then-experimental Cohere live
  role on Yuwp's former MLX engine (`YUWP_EXPERIMENTAL_LIVE_COHERE=1`, both since replaced by
  CohereKit) with the same stop pass.
- `coherekit2-b-installed`, `coherekit2-n1-r2t2`, `coherekit2-n2-nano`, `coherekit2-n3-2b-rerun`
  (and their `personal-` twins; personal N1 is `personal-coherekit2-n1-r2t2-rerun`, personal N3
  `personal-coherekit2-n3-2b`): the CohereKit switch after its review fixes. N3 ran on the tip
  with CohereKit `4daf72e3d`, the others before that bump. B is the installed Yuwp.app 0.4.0
  (`--binary /Applications/Yuwp.app/Contents/MacOS/yuwp-asr`: R2T2 8-bit live, Cohere 2B stop
  pass on the old MLX engine); N1-N3 are the branch with Cohere on CohereKit: R2T2 live, Cohere
  Nano live and Cohere 2B live, all with the CohereKit 2B stop pass. `fleurs-28`, `pause-36`,
  `zh-conversation` and `noise-only`, `--repeat 2`.
- `kit011-b`, `kit011-n1`: the published YuwpKit 0.1.1 bump (tag `v0.1.1` →
  `91937eb`, `Package.resolved` committed) with `CohereEngine.refreshResidency()` on
  each audio feed of a session whose stop pass runs on a separate Cohere model. B is the
  installed Yuwp.app 0.4.0 (`--binary /Applications/Yuwp.app/Contents/MacOS/yuwp-asr`:
  R2T2 8-bit live, Cohere 2B stop pass on the old MLX engine); N1 is the branch tip
  (R2T2 8-bit live, CohereKit 2B stop pass). `fleurs-28`, `pause-36`, `zh-conversation`
  and `noise-only`, `--repeat 2`. `personal-kit011-b` and `personal-kit011-n1` are the same
  two binaries on the 299 personal takes (`--personal --repeat 2`, aggregates only).
- `oppi-main-404be4c71`: Oppi's phone pipeline (CohereBench `live`, clean mode,
  default speech gate) at oppi `main`.
- `oppi-live-smooth-ecf484e1b`: the unlanded `cohere-live-smooth` candidate
  (voice detector + one-word anchor). A candidate, not a baseline; that ref's
  CohereBench has no `--preferred` flag and no language-split final pass.

All four engine runs produced identical step timelines on `--repeat 2`
(one LibriSpeech clip, one noise-only take, one pause take, one FLEURS clip).

`oppi-main-ba855795b-studio` and `oppi-main-ba855795b-shared` are the same
quick subset at oppi `main` after the CohereKit move: 20 clips per set where a
set has that many (`librispeech-50`, `pause-36`), all of `zh-conversation`,
`noise-only` and `noise-lead-in` (75 clips, no veto arguments — main has no
veto flags). The first ran on the Studio alone; the second split one lane per
Mac with `--remote mac-mini`. Live and final text, every step's committed and
active text and all quality metrics are identical; only `step_ms`, stop time
and the other machine timings differ. Each clip row records the `host` that
ran it, and each run records its per-lane wall time.

`zh-conversation` is 15 Mandarin conversational takes (20–60 s) packed from
AliMeeting's near-field headset recordings and sentence TextGrids — spontaneous
meeting talk with fillers and self-repairs, three of them with an English word
inside the Mandarin (`logo`, `AAB`). That is the on-device Cohere case the owner
reported. Its audio stays in the git-ignored data root like every other set;
its short reference excerpts are committed with the CC BY-SA attribution above.

`ja-pekopeko-podcast` is included to measure the reported live
`StablePrefixCommitter` loop. On this route it did not reproduce: feeding the
first 60 s at 200 ms and at 100 ms chunks, and with Silero VAD disabled, peaked
at 363 committed characters (393 live and final characters). The clip's live
and final error rates are in the `yuwp-master` summary.
