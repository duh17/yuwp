# Dictation replay: `oppi-main-404be4c71` → `oppi-live-smooth-ecf484e1b`

**17 regression flag(s)** across 1 shared engine config(s) (11 clip sets, 237 clips).

- ⚠ `oppi-cohere` / `librispeech-50` / live WER: 3.24% → 4.56%
- ⚠ `oppi-cohere` / `librispeech-50` / flicker tentative / committed (per ref unit): 293 / 0 (24.32% / 0.00%) → 426 / 19 (35.35% / 1.58%)
- ⚠ `oppi-cohere` / `librispeech-50-hfp` / flicker tentative / committed (per ref unit): 287 / 0 (23.82% / 0.00%) → 389 / 0 (32.28% / 0.00%)
- ⚠ `oppi-cohere` / `fleurs-28` / time to first word p50: 0.78 s → 0.81 s
- ⚠ `oppi-cohere` / `fleurs-28` / flicker tentative / committed (per ref unit): 510 / 20 (52.80% / 2.07%) → 743 / 9 (76.92% / 0.93%)
- ⚠ `oppi-cohere` / `fleurs-28-hfp` / flicker tentative / committed (per ref unit): 250 / 1 (25.88% / 0.10%) → 710 / 41 (73.50% / 4.24%)
- ⚠ `oppi-cohere` / `noise-under-20db` / flicker tentative / committed (per ref unit): 64 / 0 (29.22% / 0.00%) → 78 / 0 (35.62% / 0.00%)
- ⚠ `oppi-cohere` / `noise-under-10db` / live WER: 5.02% → 5.48%
- ⚠ `oppi-cohere` / `noise-under-10db` / time to first word p50: 0.21 s → 0.34 s
- ⚠ `oppi-cohere` / `noise-under-10db` / flicker tentative / committed (per ref unit): 72 / 0 (32.88% / 0.00%) → 91 / 0 (41.55% / 0.00%)
- ⚠ `oppi-cohere` / `noise-under-5db` / live WER: 9.59% → 10.96%
- ⚠ `oppi-cohere` / `noise-under-5db` / time to first word p50: 0.21 s → 0.34 s
- ⚠ `oppi-cohere` / `noise-under-5db` / flicker tentative / committed (per ref unit): 82 / 0 (37.44% / 0.00%) → 103 / 0 (47.03% / 0.00%)
- ⚠ `oppi-cohere` / `noise-lead-in` / flicker tentative / committed (per ref unit): 52 / 0 (23.74% / 0.00%) → 73 / 0 (33.33% / 0.00%)
- ⚠ `oppi-cohere` / `noise-only` / phantom words displayed / committed: 47 / 28 → 111 / 42
- ⚠ `oppi-cohere` / `pause-36` / flicker committed (per ref unit): 2 (0.08%) → 155 (6.27%)
- ⚠ `oppi-cohere` / `ja-pekopeko-podcast` / flicker tentative / committed (per ref unit): 9 / 0 (2.59% / 0.00%) → 18 / 0 (5.19% / 0.00%)

## What ran

- `oppi-cohere`, before, oppi-main-404be4c71, oppi `404be4c71`, ref `404be4c71`, 160 ms chunks, preferred en,zh,ja, language auto, model conversion 1 s, determinism repeat 2: identical timelines, other GPU work: oMLX, omlx-server, python, yuwp-asr
- `oppi-cohere`, after, oppi-live-smooth-ecf484e1b, oppi `ecf484e1b`, ref `cohere-live-smooth`, 160 ms chunks, no --preferred at this ref (language auto, session language only), model conversion 1 s, determinism repeat 2: identical timelines, other GPU work: oMLX, omlx-server, python, yuwp-asr

## Metric definitions

All latencies are **audio time**: the audio position of the step that first showed or committed a word, not wall time, so they do not depend on GPU speed (`step_ms` is kept as a side metric only). Units are Yuwp-normalized words for spaced scripts and characters inside CJK tokens. A set's error rate is WER for spaced scripts, CER for zh/ja; FLEURS mixes both per clip. Live = text at stop before the final pass; final = the stop-pass text.

- **TTFW**: reference speech onset → first displayed word.
- **Commit latency**: reference word end → the audio time the word became committed (p50/p90 over reference units).
- **Flicker**: displayed units later changed or removed, per reference unit, separately for tentative (never committed) and committed text.
- **Burst rate**: share of newly committed units arriving in a step that commits ≥ 3 units or that the engine flags as a window-cap/forced commit.
- **Regression flag thresholds**: error +0.10 pt, latency +20 ms, flicker rate +0.20 pp, any increase in phantoms or missing-before-pause, or a new runaway clip.

## Engine `oppi-cohere`

### `librispeech-50`

50 clips, 1205 reference units (metric: wer).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live WER | 3.24% | 4.56% | ⚠ |
| final WER | 1.33% | 1.33% | |
| time to first word p50 | 0.32 s | 0.21 s | |
| commit latency p50 / p90 | 0.40 s / 0.72 s | 0.32 s / 0.64 s | |
| flicker tentative / committed (per ref unit) | 293 / 0 (24.32% / 0.00%) | 426 / 19 (35.35% / 1.58%) | ⚠ |
| burst rate | 22.23% | 17.59% | |
| runaway clips | 0 | 0 | |

### `librispeech-50-hfp`

50 clips, 1205 reference units (metric: wer).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live WER | 4.40% | 3.15% | |
| final WER | 1.66% | 1.66% | |
| time to first word p50 | 0.48 s | 0.43 s | |
| commit latency p50 / p90 | 0.40 s / 0.77 s | 0.38 s / 0.64 s | |
| flicker tentative / committed (per ref unit) | 287 / 0 (23.82% / 0.00%) | 389 / 0 (32.28% / 0.00%) | ⚠ |
| burst rate | 23.16% | 18.02% | |
| runaway clips | 0 | 0 | |

### `fleurs-28`

28 clips, 966 reference units (metric: mixed).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live WER/CER | 25.16% | 24.43% | |
| final WER/CER | 12.32% | 12.11% | |
| time to first word p50 | 0.78 s | 0.81 s | ⚠ |
| commit latency p50 / p90 | 0.40 s / 1.12 s | 0.40 s / 0.96 s | |
| flicker tentative / committed (per ref unit) | 510 / 20 (52.80% / 2.07%) | 743 / 9 (76.92% / 0.93%) | ⚠ |
| burst rate | 33.58% | 34.45% | |
| runaway clips | 0 | 0 | |

### `fleurs-28-hfp`

28 clips, 966 reference units (metric: mixed).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live WER/CER | 57.14% | 43.27% | |
| final WER/CER | 12.73% | 12.73% | |
| time to first word p50 | 1.59 s | 1.44 s | |
| commit latency p50 / p90 | 0.40 s / 1.12 s | 0.40 s / 1.44 s | |
| flicker tentative / committed (per ref unit) | 250 / 1 (25.88% / 0.10%) | 710 / 41 (73.50% / 4.24%) | ⚠ |
| burst rate | 34.49% | 48.64% | |
| runaway clips | 0 | 0 | |

### `noise-under-20db`

8 clips, 219 reference units (metric: wer).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live WER | 3.65% | 3.65% | |
| final WER | 1.83% | 1.83% | |
| time to first word p50 | 0.21 s | 0.21 s | |
| commit latency p50 / p90 | 0.36 s / 0.73 s | 0.32 s / 0.64 s | |
| flicker tentative / committed (per ref unit) | 64 / 0 (29.22% / 0.00%) | 78 / 0 (35.62% / 0.00%) | ⚠ |
| burst rate | 24.64% | 18.96% | |
| runaway clips | 0 | 0 | |

### `noise-under-10db`

8 clips, 219 reference units (metric: wer).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live WER | 5.02% | 5.48% | ⚠ |
| final WER | 1.83% | 1.83% | |
| time to first word p50 | 0.21 s | 0.34 s | ⚠ |
| commit latency p50 / p90 | 0.40 s / 0.80 s | 0.38 s / 0.64 s | |
| flicker tentative / committed (per ref unit) | 72 / 0 (32.88% / 0.00%) | 91 / 0 (41.55% / 0.00%) | ⚠ |
| burst rate | 26.07% | 24.06% | |
| runaway clips | 0 | 0 | |

### `noise-under-5db`

8 clips, 219 reference units (metric: wer).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live WER | 9.59% | 10.96% | ⚠ |
| final WER | 2.28% | 2.28% | |
| time to first word p50 | 0.21 s | 0.34 s | ⚠ |
| commit latency p50 / p90 | 0.40 s / 0.85 s | 0.40 s / 0.64 s | |
| flicker tentative / committed (per ref unit) | 82 / 0 (37.44% / 0.00%) | 103 / 0 (47.03% / 0.00%) | ⚠ |
| burst rate | 31.60% | 31.43% | |
| runaway clips | 0 | 0 | |

### `noise-lead-in`

8 clips, 219 reference units (metric: wer).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live WER | 6.39% | 4.57% | |
| final WER | 1.83% | 1.83% | |
| time to first word p50 | -2.68 s | 0.49 s | |
| commit latency p50 / p90 | 0.36 s / 0.84 s | 0.36 s / 0.68 s | |
| flicker tentative / committed (per ref unit) | 52 / 0 (23.74% / 0.00%) | 73 / 0 (33.33% / 0.00%) | ⚠ |
| burst rate | 22.38% | 20.48% | |
| runaway clips | 0 | 0 | |

### `noise-only`

12 clips, 0 reference units (metric: none).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| phantom words displayed / committed | 47 / 28 | 111 / 42 | ⚠ |
| survive to stop / final | 36 / 10 | 42 / 0 | |
| runaway clips | 0 | 0 | |

### `pause-36`

36 clips, 2473 reference units (metric: mixed). Pause takes mix A/B languages, so accuracy is scored on the other sets.

| metric | before | after | Δ |
| --- | --- | --- | --- |
| time to first word p50 | 1.28 s | 0.61 s | |
| commit latency p50 / p90 | 0.40 s / 0.96 s | 0.40 s / 1.10 s | |
| flicker committed (per ref unit) | 2 (0.08%) | 155 (6.27%) | ⚠ |
| burst rate | 43.10% | 45.96% | |
| pause phantom tentative / committed | 0 / 0 | 0 / 0 | |
| pause survive stop / final | 0 / 0 | 0 / 0 | |
| missing before pause / vanished in pause | 375 / 18 | 135 / 6 | |
| decodes in pause | 369 | 144 | |
| runaway clips | 0 | 0 | |

### `ja-pekopeko-podcast`

1 clips, 347 reference units (metric: cer).

| metric | before | after | Δ |
| --- | --- | --- | --- |
| live CER | 12.68% | 10.38% | |
| final WER/CER | 8.93% | 8.93% | |
| time to first word p50 | 0.46 s | 0.30 s | |
| commit latency p50 / p90 | — / — | — / — | |
| flicker tentative / committed (per ref unit) | 9 / 0 (2.59% / 0.00%) | 18 / 0 (5.19% / 0.00%) | ⚠ |
| burst rate | 72.78% | 64.10% | |
| runaway clips | 0 | 0 | |


## Determinism

- before `oppi-cohere` `oppi-main-404be4c71`: identical timelines on 4 clips (libri-1089-134686-0000, noise-only-cafeteria-demand-35dbfs, pause-en+ja-noise_under-p2s-09, fleurs-ar_eg-1672__row_000408).
- after `oppi-cohere` `oppi-live-smooth-ecf484e1b`: identical timelines on 4 clips (libri-1089-134686-0000, noise-only-cafeteria-demand-35dbfs, pause-en+ja-noise_under-p2s-09, fleurs-ar_eg-1672__row_000408).

