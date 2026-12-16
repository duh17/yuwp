# Third-Party Notices

This document separates third-party material into three buckets:

1. Bundled in the repository and/or packaged app
2. Downloaded at runtime, but not redistributed in the repository or DMG
3. Acknowledged implementation references that informed Yuwp but are not bundled

The packaged macOS app also ships these notices plus the vendored license files under
`Contents/Resources/OpenSource/`.

## Bundled In The Repo Or App

### Sparkle

- Upstream: <https://github.com/sparkle-project/Sparkle>
- What Yuwp ships: `Sparkle.framework` inside the packaged app bundle
- License: MIT, plus Sparkle's bundled third-party license notices
- Vendored license text: `third_party/licenses/Sparkle-LICENSE.txt`

### MLX Swift / MLX Runtime Support

- Upstream: <https://github.com/ml-explore/mlx-swift>
- What Yuwp ships:
  - Swift code linked into the app and server binaries via SwiftPM
  - The C++ code mlx-swift bundles under `Source/Cmlx` and compiles into the same binaries:
    MLX core, mlx-c, nlohmann/json 3.11.3, and the header-only {fmt} 12.1.0 and metal-cpp
  - MLX's bundled PocketFFT header, compiled into MLX's CPU FFT
  - `mlx.metallib`, compiled from the checked-out MLX Metal kernels by `scripts/build_mlx_metallib.sh`
- License: MIT for mlx-swift, mlx-c and MLX core; MIT for nlohmann/json; Apache License 2.0
  for metal-cpp; BSD 3-Clause for PocketFFT. {fmt} is MIT with an optional exception that
  embedded object code carries no notice requirement.
- Vendored license text:
  - `third_party/licenses/mlx-swift-LICENSE.txt` (mlx-swift and mlx-c)
  - `third_party/licenses/mlx-LICENSE.txt` (MLX core)
  - `third_party/licenses/nlohmann-json-LICENSE.txt`
  - `third_party/licenses/metal-cpp-LICENSE.txt`
  - `third_party/licenses/pocketfft-LICENSE.txt`
  - `third_party/licenses/Apache-2.0.txt`

### MLX Swift LM

- Upstream: <https://github.com/ml-explore/mlx-swift-lm>
- What Yuwp ships: Swift helper code linked into the native TTS test/tooling path via SwiftPM
- License: MIT
- Vendored license text: `third_party/licenses/mlx-swift-lm-LICENSE.txt`

### Tencent AuK (AuK-Flash and AuK Base native MLX port)

- Upstream: <https://github.com/Tencent-Hunyuan/AuK>
- Reference revision: `feat/mlx-apple-silicon` at `6943a1e967409e8c73139a7a345f2a611cfb3dd6`
- What Yuwp ships: a native Swift/MLX inference port of the official AuK-Flash and AuK Base MLX backend in `Sources/NativeTTS` (`AuK*.swift`), plus a one-time PyTorch→MLX converter invoked as `yuwp-tts convert-auk`. Runtime inference does not bundle or call Python.
- License: MIT
- Vendored license text: `third_party/licenses/auk-LICENSE.txt`
- Credit: Tencent / Hunyuan for AuK training and inference code, including the official MLX Apple Silicon backend

### MLX Audio Swift Qwen3-TTS Port

- Upstream: <https://github.com/Blaizzy/mlx-audio-swift>
- What Yuwp ships: selected Swift source files ported into `Sources/NativeTTS` as the initial Qwen3-TTS implementation reference
- License: MIT
- Vendored license text: `third_party/licenses/mlx-audio-swift-LICENSE.txt`

### mlx-audio and mlx-lm (Nemotron 3.5 Transcribe native port)

- Upstreams:
  - <https://github.com/Blaizzy/mlx-audio> (reference commit `92decb7577878ef8e9274c1a7e33084760be03aa`)
  - <https://github.com/ml-explore/mlx-lm> (Nemotron-H and SSM code, as vendored by mlx-audio)
- What Yuwp ships: a Swift/MLX port in `Sources/NemotronTranscribe` of mlx-audio's
  `nemotron_transcribe` and `nemotron_diarization` models (NeMo mel front end, feature-stacking
  Transformer encoder, Sortformer speaker cache, parallel expert fusion) and mlx-lm's Nemotron-H
  decoder and Mamba-2 Metal kernels
- License: MIT
- Vendored license text:
  - `third_party/licenses/mlx-audio-LICENSE.txt`
  - `third_party/licenses/mlx-lm-LICENSE.txt`
- mlx-audio's parallel expert encoder is adapted from NVIDIA NeMo Speech
  (<https://github.com/NVIDIA-NeMo/Speech>, Apache License 2.0; `third_party/licenses/Apache-2.0.txt`).
  The generation-loop guardrail follows the Nemotron model card, which adapts Qwen3-ASR's
  repetition fix (Apache License 2.0).

### Cohere Transcribe 2 (CohereKit)

- Upstream model card: <https://huggingface.co/CohereLabs/cohere-transcribe-2.0>
- What Yuwp ships: CohereKit, the Metal 4 engine for the model from the YuwpKit package
  (<https://github.com/duh17/yuwp-kit>, MIT; its own notices, which cover everything below that
  comes from CohereKit, are YuwpKit's `THIRD_PARTY_NOTICES.md`). It ports
  the model's reference implementation (`modeling_cohere_asr_v2.py`, `feature_extraction_cohere_asr.py`):
  log-mel front end, FastConformer encoder, Transformer decoder, the transcription prompt and the word
  timing heads
- License: Apache License 2.0
- Vendored license text: `third_party/licenses/Apache-2.0.txt`

### cohere-metal (Cohere Transcribe Metal kernels)

- Upstream: <https://github.com/BradleyFarquharson/cohere-metal>
- Reference revisions: `4b6b50d237301bcd5d165d38efe1979c4361ec5a` and `03ee5b8c0597c8bd414875944ddacbac96985d58`
- What Yuwp ships: CohereKit's Metal kernels and weight store adapted from cohere-metal (the
  decoder's matvec, single-token step and prompt prefill, per-row symmetric int8 quantization and the
  encoder's int8 GEMM, the memory-mapped weight loading), in YuwpKit's prebuilt Cohere metallib
  (`YuwpKit_CohereKit.bundle`) and the app and server binaries
- License: MIT
- Copyright: Bradley Farquharson
- Vendored license text: `third_party/licenses/cohere-metal-LICENSE.txt`

### MLX Metal math routines (CohereKit)

- Upstream: <https://github.com/ml-explore/mlx>
- What Yuwp ships: two small routines CohereKit adapts from MLX's Metal kernels, compiled into
  YuwpKit's prebuilt Cohere metallib: `cohere_head_erf` (`CohereAlignmentHeads.metal`, from MLX's `erf` in
  `mlx/backend/metal/kernels/erf.h`, itself based on njuffa's `erff`) and the bfloat sigmoids
  `cohere_sigmoid_bf` / `dec_sigmoid_bf` (`CohereEncoder.metal`, `CohereDecoder.metal`, from MLX's
  `Sigmoid` in `mlx/backend/metal/kernels/unary_ops.h`)
- License: MIT
- Copyright: © 2023 Apple Inc.
- Vendored license text: `third_party/licenses/mlx-LICENSE.txt`

### Swift Transformers / Hugging Face Swift

- Upstreams:
  - <https://github.com/huggingface/swift-transformers>
  - <https://github.com/huggingface/swift-huggingface>
- What Yuwp ships: tokenizer / Hugging Face support code linked through SwiftPM for NativeTTS
- License: Apache License 2.0
- Vendored license text:
  - `third_party/licenses/swift-transformers-LICENSE.txt`
  - `third_party/licenses/swift-huggingface-LICENSE.txt`
  - `third_party/licenses/Apache-2.0.txt`

### Swift Numerics

- Upstream: <https://github.com/apple/swift-numerics>
- What Yuwp ships: transitive SwiftPM dependency used through the MLX Swift stack
- License: Apache License 2.0
- Vendored license text:
  - `third_party/licenses/swift-numerics-LICENSE.txt`
  - `third_party/licenses/Apache-2.0.txt`

### EventSource

- Upstream: <https://github.com/mattt/EventSource>
- What Yuwp ships: `EventSource` linked through swift-huggingface for server-sent events in HTTP responses
- License: MIT
- Vendored license text: `third_party/licenses/EventSource-LICENSE.txt`

### Swift Jinja

- Upstream: <https://github.com/huggingface/swift-jinja>
- What Yuwp ships: `Jinja` linked through swift-transformers to render model chat templates
- License: Apache License 2.0
- Vendored license text:
  - `third_party/licenses/swift-jinja-LICENSE.txt`
  - `third_party/licenses/Apache-2.0.txt`

### Swift Collections

- Upstream: <https://github.com/apple/swift-collections>
- What Yuwp ships: `OrderedCollections` and `InternalCollectionsUtilities` linked through swift-transformers and swift-jinja
- License: Apache License 2.0 with the Swift runtime library exception
- Vendored license text: `third_party/licenses/swift-collections-LICENSE.txt`

### Swift Crypto

- Upstream: <https://github.com/apple/swift-crypto>
- What Yuwp ships: `Crypto` linked through swift-transformers and swift-huggingface for SHA-256 file verification and OAuth PKCE
- License: Apache License 2.0
- Vendored license text:
  - `third_party/licenses/swift-crypto-LICENSE.txt`
  - `third_party/licenses/swift-crypto-NOTICE.txt`
  - `third_party/licenses/Apache-2.0.txt`

### yyjson

- Upstream: <https://github.com/ibireme/yyjson>
- What Yuwp ships: C JSON parser linked through swift-transformers for tokenizer and model config parsing
- License: MIT
- Vendored license text: `third_party/licenses/yyjson-LICENSE.txt`

### Silero VAD CoreML Artifact

Yuwp bundles a compiled CoreML VAD model at:

- `Sources/NativeASR/Resources/silero_vad.mlmodelc`

Yuwp loads that model through:

- `Sources/NativeASR/SileroVAD.swift`

The app also ships YuwpKit's copy of the same artifact in `YuwpKit_CohereKit.bundle`, which
Cohere's live session loads through CohereKit's `CohereSileroVAD`.

Provenance:

1. Original model: `snakers4/silero-vad`
   - Upstream: <https://github.com/snakers4/silero-vad>
   - License: MIT
   - Copyright: Silero Team
2. Apple-platform CoreML conversion used for the bundled artifact:
   - Upstream: <https://huggingface.co/FluidInference/silero-vad-coreml>
   - Model card attribution: "Developed by: Silero Team (original), converted by FluidAudio"
   - License: MIT
   - Credit: FluidInference / FluidAudio for the CoreML conversion that Yuwp packages

The bundled repository artifact is the compiled CoreML form of that converted model, not the
original PyTorch release.

Vendored notice files:

- `third_party/licenses/silero-vad-LICENSE.txt`
- `third_party/licenses/silero-vad-coreml-NOTICE.txt`

### Smart Turn v3.2 CoreML Artifact

Yuwp bundles a compiled CoreML end-of-turn classifier at:

- `Sources/NativeASR/Resources/smart_turn_v3_2.mlmodelc`

Yuwp loads that model through:

- `Sources/NativeASR/SmartTurn.swift`

Provenance:

1. Original model: Pipecat Smart Turn v3.2 (Whisper-tiny encoder + classifier head)
   - Upstream: <https://github.com/pipecat-ai/smart-turn>
   - Weights: <https://huggingface.co/pipecat-ai/smart-turn-v3> (`smart-turn-v3.2-gpu.onnx`, fp32)
   - License: BSD 2-Clause
   - Copyright: Daily
2. CoreML conversion: done by Yuwp with `scripts/smart_turn_convert.py`, which loads the fp32
   ONNX weights into PyTorch and converts them with coremltools at fp16 precision. The Whisper
   log-mel front end is reimplemented in Swift (`SmartTurn.swift`) to match the upstream
   `inference.py` preprocessing.

The Whisper-tiny encoder architecture and initialization come from OpenAI Whisper
(<https://github.com/openai/whisper>, MIT, Copyright (c) 2022 OpenAI); Smart Turn's published
weights are fine-tuned from it.

Vendored license text:

- `third_party/licenses/smart-turn-LICENSE.txt`
- `third_party/licenses/whisper-LICENSE.txt`

## Runtime-Downloaded Models (Not Bundled In The Repo Or DMG)

Yuwp can download or use locally cached ASR / aligner models at runtime. Those model weights are
not redistributed in this repository or the packaged macOS app, but they are first-class third
party dependencies of the product.

### Qwen3-ASR

- Upstream model card: <https://huggingface.co/Qwen/Qwen3-ASR-1.7B>
- Typical Yuwp defaults also include MLX-community converted variants such as
  `mlx-community/Qwen3-ASR-0.6B-4bit`
- License: Apache License 2.0
- Vendored Apache 2.0 text: `third_party/licenses/Apache-2.0.txt`
- Credit: Qwen team for the underlying ASR model family

### AuK-Flash, AuK Base, And Qwen2.5-Omni-3B

- Upstream model cards / repositories:
  - <https://github.com/Tencent-Hunyuan/AuK>
  - <https://huggingface.co/tencent/AuK>
  - <https://huggingface.co/tencent/AuK-Flash>
  - <https://huggingface.co/Qwen/Qwen2.5-Omni-3B>
- Role in Yuwp: runtime-downloaded weights for native AuK-Flash / AuK Base TTS and audio editing (`yuwp-tts`). The Thinker encoder is Qwen2.5-Omni-3B; AuK DiT + VAE weights are converted locally to MLX safetensors.
- License: MIT (AuK weights/code as published by Tencent); Apache License 2.0 (Qwen2.5-Omni)
- Vendored license text:
  - `third_party/licenses/auk-LICENSE.txt`
  - `third_party/licenses/Apache-2.0.txt`

### Confucius4-R2T2

- Upstream repository: <https://github.com/netease-youdao/Confucius4-R2T2>
- MLX-community conversions Yuwp can download:
  - <https://huggingface.co/mlx-community/Confucius4-R2T2-8bit>
  - <https://huggingface.co/mlx-community/Confucius4-R2T2-bf16>
- Role in Yuwp: optional runtime-downloaded streaming ASR weights. Same Qwen3-ASR graph; Yuwp selects the 160 ms longest-stable-prefix loop when the model card's `base_model` is `netease-youdao/Confucius4-R2T2`.
- License: NetEase Youdao Model Use License (personal / small commercial use as published with the weights). Not Apache 2.0.
- Weights are not bundled in the DMG; users download them from Hugging Face.

### Cohere Transcribe 2

- Upstream model card: <https://huggingface.co/CohereLabs/cohere-transcribe-2.0>
- Role in Yuwp: optional batch-role ASR weights (`--batch-model`, `yuwp-asr transcribe --model`)
- License: Apache License 2.0
- Weights are not bundled in the repository or DMG; users download them from Hugging Face.

### NVIDIA Nemotron 3.5 Transcribe

- Upstream model card: <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B>
- MLX export Yuwp loads: <https://huggingface.co/nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit>
- Role in Yuwp: optional batch-role ASR weights (`--batch-model`, `yuwp-asr transcribe --model`)
- License: OpenMDW-1.1 for NVIDIA's release; the early-access export carries NVIDIA's model license
  terms as published with the weights. Check them before use beyond evaluation.
- Weights are not bundled in the repository or DMG; users download them from Hugging Face.

### Qwen3 Forced Aligner

- Official upstream model: <https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B>
- Default Yuwp aligner path today points at the MLX-community conversion:
  <https://huggingface.co/mlx-community/Qwen3-ForcedAligner-0.6B-8bit>
- License: Apache License 2.0
- Vendored Apache 2.0 text: `third_party/licenses/Apache-2.0.txt`
- Credit:
  - Qwen team for the original forced aligner model
  - MLX Community for the MLX conversion / quantized release Yuwp uses by default

## Acknowledgments / Implementation References

The following projects informed the implementation, evaluation, or streaming design, but Yuwp does
not bundle their source code unless separately noted above.

### qwen-asr

- Upstream: <https://github.com/antirez/qwen-asr>
- Role in Yuwp: streaming / rollback / reference-implementation ideas during native ASR work
- License: MIT
- Redistribution status: acknowledged reference, not bundled as a shipped library in Yuwp

### Qwen Official Tooling And Model Cards

- Upstream: <https://huggingface.co/Qwen/Qwen3-ASR-1.7B>
- Role in Yuwp: upstream model architecture, tokenizer/config expectations, and model-level docs
- Redistribution status: runtime-downloaded models only, not packaged in the app bundle
