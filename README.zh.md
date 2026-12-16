# Yuwp

[English](README.md)

Yuwp 是一款免费开源（MIT）的 Apple Silicon Mac 听写应用。按下快捷键说话，文字会边说边出现在当前应用中；停止后不到一秒即得到最终文字（[基准测试](#基准测试)）。

Qwen3-ASR 或 Confucius4-R2T2 以 Swift 和 MLX 移植版在 Mac 本地运行。无需账号、无需订阅，没有云端回退，也没有遥测；Yuwp 只在下载模型和检查更新时主动联网（[隐私](#隐私)）。Yuwp 通过辅助功能 API 输入文字，在终端中使用键盘事件；如果这些方式失败，则回退到剪贴板。

同一引擎也是供脚本和智能体使用的本地 OpenAI 兼容语音 API：带说话结束检测的实时转写、文件转写与字幕，以及文字转语音。

## 系统要求

macOS 14+、Apple Silicon、Swift 6.4 / Xcode 27+。Cohere Transcribe 2 和 Nano 需要 macOS 26 或更高版本（Metal 4）。

## 安装

下载经过公证的版本：https://github.com/duh17/yuwp/releases/latest

从源码运行：

```bash
git clone https://github.com/duh17/yuwp.git
cd yuwp
xcodebuild -downloadComponent MetalToolchain   # once, on a fresh machine
scripts/run.sh
```

新机器只需执行一次上面的 Metal 工具链下载命令。`scripts/run.sh` 会为应用签名并启动 `/Applications/Yuwp.app`。

## 首次启动

1. 从菜单栏打开 Yuwp。
2. 点击 **Grant Accessibility Permission**，在「隐私与安全性」中允许 Yuwp 使用辅助功能。
3. 按一次快捷键，触发 macOS 的**麦克风**权限提示。
4. 本机没有所需模型时，Yuwp 会打开 **Settings… → Transcription**。点击模型旁的 **Download**，或在 Model 弹出菜单中选择其他模型；本机没有的模型会先下载。

## 使用

默认快捷键是 **Ctrl+`**。按一次开始听写，再按一次停止。听写时按 **Esc** 取消，不插入任何文字。在 Settings → General 打开 **Hold to talk** 后，可以按住快捷键说话、松开结束；快速轻按仍然是开始和停止。双击修饰键的快捷键只支持轻按。

Settings 分三个面板：

- **General**：快捷键、按住说话、麦克风、开始与结束提示音、麦克风面板动画、实验性的直接输入。
- **Transcription**：模型（所选模型不在本机时显示 Download 按钮；并标出一个 **Recommended for this Mac**：[基准测试](#基准测试)选出的 Qwen3-ASR 1.7B bf16，内存不到 16 GB 时为 Qwen3-ASR 0.6B 4-bit，给其他应用留出内存）、最终准确度校正及其 **Final pass model**（“Same as live model”，或本机另一个模型，例如 Cohere Transcribe 2：它会在每次停止听写后重新转写整段，并常驻内存）、语言、词汇提示、词级时间戳。
- **Advanced**：转写服务器（关闭、仅本机、局域网）及其连接方式与端口、保存录音、诊断日志与 **Show Logs**、本地服务器的只读状态（听写、:7937 语音、:7938 Drama 3），以及 Yuwp 会用到网络的场合。

:7936 的 HTTP API（Live Voice、realtime、其他应用、词级时间戳）需要在 Advanced 中选择 **Connection: Network (HTTP)**；**Private pipe (Standard I/O)** 不开放端口。词级时间戳只在 HTTP 下使用。

### 词典

Yuwp 词典列出语音模型应当识别的人名和术语：它们是识别提示，不是替换规则。用 `yuwp-asr dict` 编辑；Settings → Transcription → Vocabulary 只读显示合并后的列表，并给出要运行的命令。

```bash
YUWP_ASR=/Applications/Yuwp.app/Contents/MacOS/yuwp-asr
$YUWP_ASR dict add "Fable" "clanker farm"   # 已存在（不区分大小写）→ unchanged，退出码 0
$YUWP_ASR dict remove "clanker farm"         # 不存在 → unchanged，退出码 0
$YUWP_ASR dict list --json                   # {path, phrases, added, removed, unchanged}
$YUWP_ASR dict path
```

- 文件是 `~/Library/Application Support/Yuwp/dictionary.json`（`{"phrases": [...]}`），首次添加时创建，原子写入。`YUWP_DICTIONARY_PATH` 可让命令行和服务器改用其他文件。
- 限制与 `contextual_strings` 相同：最多 100 个短语，每个最多 256 个 UTF-8 字节，总计最多 8192 字节；不接受空短语或控制字符。重复按不区分大小写判断，保留最先的写法。
- 退出码：0 成功（包括没有变化），1 文件无法读写（损坏的文件不会被覆盖），2 用法错误或短语无效，3 添加后会超出限制。带 `--json` 时，错误输出 `{error: {code, message}}`。
- Yuwp 会在自己的词典之后合并 Oppi 保存的听写词典（`~/.config/oppi/settings/dictation-dictionary.json`，或 `OPPI_DATA_DIR` 下的同名文件）。合并结果遵守同样的限制，Yuwp 的短语优先。
- `yuwp-asr serve` 在文件变化时重新读取，修改对下一次听写生效，无需重启。

## 命令行工具与服务器

构建 ASR 和 TTS 工具：

```bash
swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG --product yuwp-asr
swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG --product yuwp-tts
```

DMG 和应用包均包含这两个工具：

```
/Applications/Yuwp.app/Contents/MacOS/yuwp-asr
/Applications/Yuwp.app/Contents/MacOS/yuwp-tts
```

转写文件：

```bash
.build/out/Products/Release/yuwp-asr transcribe Tests/fixtures/jfk.wav
/Applications/Yuwp.app/Contents/MacOS/yuwp-asr transcribe Tests/fixtures/jfk.wav
```

启动 ASR HTTP 服务器（默认传输方式是 stdio，使用 HTTP 时需传入 `--transport http`）：

```bash
.build/out/Products/Release/yuwp-asr serve --model <asr-model-dir> --transport http --host 127.0.0.1 --port 7936
curl -sf http://127.0.0.1:7936/v1/info | jq .
```

`POST /v1/audio/transcriptions/stream` 创建会话，允许请求体为空。兼容的客户端可以发送 `{model, stream_config:{contextual_strings:[...]}}`。没有提示词时，必须省略 `stream_config`。

- 响应为 `{session_id, context_applied}`。只有使用了非空提示词，`context_applied` 才为 true。
- 实时模型不接受提示词（`context_hints: false`，如 Cohere Transcribe 2）时会忽略提示词：会话照常创建，返回 `context_applied: false`。
- 限制：最多 100 个短语，每个短语最多 256 个 UTF-8 字节，总计最多 8192 字节。
- 不接受空字符串、仅含空白的字符串或含控制字符的字符串。
- 客户端不能设置 `system_prompt`；Yuwp 自行生成简短的词汇提示头。
- 服务器会在客户端短语之后加入[词典](#词典)，遵守同样的限制，所以词典非空时 `context_applied` 为 true。`stream_config.default_hints: false` 可以不加词典。没有 `prompt` 的 realtime 条目以词典作为词汇提示；批量 `/v1/audio/transcriptions` 不接受提示。

`DELETE /v1/audio/transcriptions/stream/:id` 结束会话并返回最终文字。`DELETE …/:id?discard=true` 则直接丢弃会话：不做最终校正，也不保存录音，返回 `{session_id, discarded: true}`。

### 批量模型与 Nemotron 3.5 Transcribe

服务器有两个模型角色。`--model` 是实时模型，负责听写和 realtime 会话，必须支持流式（Qwen3-ASR、R2T2，或 macOS 26 及以上的 Cohere Transcribe 2 与 Nano）。`--batch-model`（默认与实时模型相同）负责 `/v1/audio/transcriptions`、字幕，以及听写结束时的最终校正。它与实时模型不同时，每次一秒以上且有语音的听写无论多长都做这次校正，并用它的文字替换实时文字；校正失败或没有返回文字时保留实时文字，说话过程中的校正仍用实时模型。`--batch-model` 无法加载或超出模型内存预算时会记入日志，由实时模型代替。它就是实时模型时，R2T2 只对 12 秒以内的听写做校正，且不会让实时文字变短。它可以是任何支持批量转写的模型族，包括 NVIDIA 的离线模型 [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)（30B-A4B 语音大模型：语音和 Sortformer 说话人两个专家编码器，Nemotron-H Mamba/注意力/MoE 解码器），由 Swift/MLX 原生运行。Yuwp 加载的是 MLX 4-bit 版本 [`nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit`](https://huggingface.co/nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit)（磁盘约 19 GB，峰值内存 20–23 GB）：

```bash
hf download nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit
yuwp-asr transcribe meeting.m4a --model nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit
yuwp-asr serve --transport http --port 7940 \
  --model <qwen3-asr-dir> --batch-model <nemotron-dir> --aligner-model <forced-aligner-dir>
```

Nemotron 使用 NVIDIA 推荐的逐字转写提示词，贪心解码，关闭 thinking，并应用模型卡中的生成循环防护。流式会话的 `contextual_strings` 和 realtime 的 `prompt` 会以 NVIDIA 的 “Context terms:” 提示词进入最终校正。未设置 `language` 时提示词为 “Language: as spoken”；请求带 `language`（`zh`、`Japanese` 等）时改为写明该语言。这能减少、但不能杜绝 4-bit 模型把部分普通话片段直接译成英文的情况，所以中文请传 `language`。

Nemotron 自己的词级时间戳来自它的 CTC 时间戳头，量化导出会丢掉这部分权重。可用 HTTP Range 只从 NVIDIA 的 BF16 检查点取回这个头（约 200 MB，哈希已固定），放在权重旁的 `ctc_timestamp/` 目录：

```bash
scripts/fetch_nemotron_timestamp_head.py --model-dir <nemotron-dir>
```

有了它，批量角色报告 `native_timestamps: true`，字幕和词级时间默认用这个头：复用生成转写的那次编码，把转写强制对齐到 40 ms 的 CTC 帧上；中文和日文按字计时，其他语言按词。对齐算法遵循 NeMo 的 `MultiSpeakerSOTWordTimestampAligner`（无说话人模式），结果逐词一致。请求字段 `timestamp_source=native|aligner` 选择计时方式（仅 json、verbose_json、srt、vtt）：`aligner` 需要 `--aligner-model`，`native` 需要上述目录，否则返回 400，`param` 为 `timestamp_source`。`GET /v1/info` 的 `timestamp_source` 报告默认值，`yuwp-asr transcribe` 对应 `--timestamp-source`（或 `--no-timestamps`，跳过词级时间和对齐器）。

批量请求还可以设置 `speaker_labels=true`（带 `<spk:N>` 标签的转写，编号仅在每个分块内有效）或 `translate_to=<语言>`，`response_format` 须为 `json` 或 `text`。批量模型不支持该能力时返回 400，`param` 字段指明对应参数。`GET /v1/info` 会在 `roles.live` 和 `roles.batch` 中报告各模型的模型族和能力。

[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 是可担任两个角色的模型族：2B FastConformer 编码器加 Transformer 解码器，转写 `ar de el en es fr it ja ko nl pl pt vi zh` 这 14 种语言，未指定语言时自动识别。实时模式下每一步重新解码一个有界窗口（`streaming: window_redecode`，见 [Cohere Transcribe 2 实时](#cohere-transcribe-2-实时)）。[Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)（`cohere-transcribe-2-nano`，450M：24 层、768 宽的编码器和 4 层解码器）属于同一模型族，语言、提示词、tokenizer 和计时头都相同；下文同样适用于它，Yuwp 从每个检查点的 `config.json` 读取其结构。超过 35 秒的音频在静音处切分，而不是截断。它没有提示词上下文、也没有说话人标签，因此 `speaker_labels` 和 `translate_to` 会返回 400。词级时间来自检查点自带的两个头，与转写共用同一次编码器计算（`nativeTimestamps`，字幕默认 `timestamp_source=native`）：编码器第 8 层上的 CTC 头把每个词放到 80 ms 帧上，第 24 层（Nano 为第 18 层，以 `alignment_head_config` 为准）和 log-mel 上的边界头再把每个起止点移到最佳的 10 ms 帧，与官方 `align_word_timestamps` 相同。中文和日文按解码器 token 计时。超过一个 35 秒分块的用户文本按各块长度比例切分。`timestamp_source=aligner` 仍可选用强制对齐器。实时和批量解码均为贪心解码，使用 CohereKit 的 `verbatim` 转写模式（保留口头赘词，与 Yuwp 以往的 Cohere 转写一致），不应用 `temperature`。

引擎：Yuwp 在 CohereKit 上运行 Cohere。CohereKit 是 Yuwp 与 Oppi 共用的 Metal 4 引擎，来自 [YuwpKit](https://github.com/duh17/yuwp-kit) 包（版本固定方式见[开发](#开发)），需要 macOS 26 或更高版本。低于此版本时 Yuwp 没有 Cohere 引擎：Settings 不提供 Cohere 模型，Cohere 的 `--batch-model` 会记录日志并由实时模型承担批量角色。

权重：Yuwp 只下载官方 CohereLabs 快照。Yuwp 可以在模型文件夹中为每个 Cohere 模型保留一份本地转换副本，在首次使用时从官方快照生成；官方权重保留不动。副本位于 `~/Library/Application Support/Yuwp/models/converted/<org--name>-nano8`，由 CohereKit 的 `CohereConverter` 写出（编码器块和解码器为逐行 int8）；CohereKit 的打包格式版本或快照变化时会重新生成。从不下载任何转换或量化后的副本。

### 词级时间戳

`response_format=verbose_json` 返回 OpenAI 的详细转写：`task`、`language`（与 `json` 相同，为 ISO 代码）、`duration`、`text`、`segments`（`id`、`start`、`end`、`text`，即字幕条目），发送 `timestamp_granularities[]=word` 时还有 `words`（`word`、`start`、`end`）。该字段可重复（`segment`、`word` 或两者；不带 `[]` 的名字也接受），不传时只有 segments。OpenAI 的解码统计（`seek`、`tokens`、`avg_logprob` 等）在这里没有对应值，因此省略。词级时间与字幕同源（模型自带的时间戳头或强制对齐器，遵循 `timestamp_source`），两者都没有时与 `srt` 一样返回 501。每个词是计时时的 token，保留标点；自身没有时长的 token 并入较近的词。Cohere 的中文和日文按 token 计时，所以一个词可能有多个字。

`response_format=vtt` 加 `timestamp_granularities[]=word` 输出卡拉 OK 式 WebVTT：条目与普通 VTT 相同，每个词（第一个除外）前带内联时间戳 `<hh:mm:ss.ttt>`。中文和日文逐字标时间：多字 token 的时长平均分给每个字，并在文件头后加一个 `NOTE` 块说明。其他格式带 `timestamp_granularities` 返回 400。

```bash
curl -sf http://127.0.0.1:7940/v1/audio/transcriptions -F file=@clip.wav -F model=cohere-transcribe-2 \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

### 选择模型

由客户端选择模型；服务器从不按语言替客户端挑选。

- `POST /v1/audio/transcriptions` 接受 `model`：下表中的 Yuwp 模型 id、对应的 Hugging Face 仓库 id，或已安装目录名。不带 `model` 时由批量角色处理。能力检查（`speaker_labels`、`translate_to`、`timestamp_source`）针对实际运行的模型。未安装的名字返回 404，`code: model_not_found`；不能转写文件、或仅权重就超出内存预算的模型返回 400，`code: model_not_supported`；加载失败的模型返回 500，`type: server_error`，`code: model_load_failed`。`/v1/info` 中 `model_id` 报告的 id 仍表示批量角色，即使某个已安装模型也叫这个名字。JSON 响应带 `model`，所有格式都带 `X-Yuwp-Model` 响应头，写明实际运行的模型。
- `GET /v1/models` 列出已配置的角色和所有已安装模型：`id`、`object`、`created`、`owned_by`、`family`、`roles`（它在本服务器担任的角色）、`capabilities`（`streaming`、`batch`、`context_hints`、`speaker_labels`、`translation`、`native_timestamps`、`approx_memory_gb`，以及 ISO 代码形式的 `languages`）、`loaded`、`keep_loaded`，以及 `default`（不带 `model` 的请求所用模型）。
- 会话可以指定结束时最终校正所用的模型：流式会话创建请求体的 `model`、realtime 会话的 `transcription.model`，或 stdio `create` 的 `model`。若是已安装且能转写文件的 Yuwp 模型 id，就由它做最终校正；实时文字和停顿时的校正仍用实时模型。其他值（例如仓库 id）保留已配置的模型，并只记录一次日志。与实时模型不同的最终校正模型（会话所选或已配置）给出的文字会替换实时文字，即使更短。HTTP 和 stdio 的结束响应用 `batch_model` 写明产出最终文字的模型；若保留的是实时文字（校正失败、没有返回文字，或 R2T2 自身的校正结果比实时文字短），则不带该字段。realtime 的 `completed` 事件不带 `batch_model`。若最终校正模型不接受提示词上下文（Cohere），会话的提示词和 realtime `prompt` 仍作用于实时模型，但不作用于最终文字，创建时返回 `context_applied: false`。
- `language` 为 `auto` 或空白时视为没有提示，与不传相同。

| Id | 仓库 | 听写 |
| :-- | :-- | :-: |
| `qwen3-asr-0.6b` | `mlx-community/Qwen3-ASR-0.6B-4bit` | 是 |
| `qwen3-asr-0.6b-bf16` | `mlx-community/Qwen3-ASR-0.6B-bf16` | 是 |
| `qwen3-asr-1.7b-4bit` | `mlx-community/Qwen3-ASR-1.7B-4bit` | 是 |
| `qwen3-asr-1.7b` | `mlx-community/Qwen3-ASR-1.7B-bf16` | 是 |
| `r2t2-8bit` | `mlx-community/Confucius4-R2T2-8bit` | 是 |
| `r2t2-bf16` | `mlx-community/Confucius4-R2T2-bf16` | 是 |
| `cohere-transcribe-2` | `CohereLabs/cohere-transcribe-2.0` | 是（macOS 26+） |
| `cohere-transcribe-2-nano` | `CohereLabs/cohere-transcribe-2.0-nano` | 是（macOS 26+） |
| `nemotron-3.5-transcribe` | `nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit` | 否 |

Yuwp 在 `~/Library/Application Support/Yuwp/models` 和 Hugging Face 缓存（`$HF_HOME/hub`、`$HUGGINGFACE_HUB_CACHE`、`~/.cache/huggingface/hub`，最后是 `~/Library/Caches/huggingface/hub`）中查找这些模型，新下载的模型在下一个请求时即可使用。

内存：实时模型和批量模型在启动时加载并常驻。每个 `--keep-loaded <路径或 id>`（可重复）在服务器就绪后于后台加载，听写可立即开始，加载后常驻；加载完成前 `/v1/models` 显示 `loaded: false`。找不到或加载失败的常驻模型会记录日志并跳过。请求或会话指定的其他模型在首次使用时加载；加载前，先按最近最少使用的顺序卸载空闲的按需模型，直到新权重能放进 `--model-memory-budget <GB>`（默认物理内存的 60%）。常驻模型计入预算，但超出预算也照常加载。请求仍在使用的模型不会被卸载，也不会重复加载，因此只有多个请求同时使用不同的按需模型时，权重才可能超出预算，日志会记录这一情况。`GET /v1/info` 新增 `roles.live.id` 和 `roles.batch.id`、`model_memory_budget_gb`、`keep_loaded`（id 列表），以及 `memory`（MLX 的 `active_bytes`、`cache_bytes`、`peak_bytes`、`cache_limit_bytes`）。

```bash
yuwp-asr serve --transport http --port 7940 --model <r2t2-dir> --batch-model <r2t2-dir> \
  --keep-loaded cohere-transcribe-2
curl -sf http://127.0.0.1:7940/v1/models | jq '.data[] | {id, loaded, keep_loaded}'
curl -sf http://127.0.0.1:7940/v1/audio/transcriptions -F file=@clip.wav -F model=cohere-transcribe-2
```

在应用中，Settings → Transcription → Models 列出本机上的模型。听写模型始终在内存中；勾选其他模型的“Keep in memory”，即可随服务器一起加载。Cohere Transcribe 2 和 Nano（macOS 26 及以上）可在此从官方 CohereLabs 仓库下载；下载不会改变听写模型，安装后听写模型选择器也会提供它们。仅支持批量的模型不会出现在听写模型选择器中。

批量转写会自动分块：短文件使用 VAD，超过 120 秒的文件按能量边界分块。`--batch-chunking automatic|vad|energy` 只影响批量转写，不影响实时流式转写。显式选择 `vad` 时，如果批量 VAD 无法加载，则回退到能量分块。旧的 `--disable-vad` 参数还会关闭流式 VAD。`GET /v1/info` 会报告请求的批量分块模式、实际采用的模式，以及批量 VAD 是否可用。

启动 TTS HTTP 服务器：

```bash
.build/out/Products/Release/yuwp-tts serve --transport http --model <qwen3-tts-model-dir> --host 127.0.0.1 --port 7937
curl -sf http://127.0.0.1:7937/v1/info | jq .
```

```bash
.build/out/Products/Release/yuwp-tts --model <qwen3-tts-model-dir> --text "Hello from Yuwp" --out /tmp/hello.wav
/Applications/Yuwp.app/Contents/MacOS/yuwp-tts --model <qwen3-tts-model-dir> --text "Hello from Yuwp" --out /tmp/hello.wav
```

`POST /v1/audio/speech` 返回 WAV。`POST /v1/audio/speech/stream` 返回 NDJSON 事件（`metadata`、`audio`、`done`、`error`），其中音频块采用 base64 编码的 `pcm_s16le` 格式。

所有 `serve` 后端也支持 OpenAI 兼容的流式协议：`POST /v1/audio/speech` 传 `{"input", "voice", "response_format": "pcm", "stream_format": "audio"}`，边生成边以 chunked 方式返回 24 kHz 单声道原始 PCM16（`audio/pcm`）；Drama 3 的 44.1 kHz 音频会重采样。输入和声音错误在任何音频之前以 4xx 返回 `{"error": {"message", "type", "param"}}`；音频开始后出错则不发送结束 chunk 直接断开。`GET /v1/audio/voices` 列出当前模型能用的已保存声音：`{"voices": [{"id", "name", "language"?, "description"?}]}`。

Qwen3-TTS 仍是日常低延迟默认。`yuwp-tts` 也可以加载原生 Swift/MLX 的 [AuK](https://github.com/Tencent-Hunyuan/AuK)：**AuK-Flash**（固定 4 步，关闭 CFG/sway）或 **AuK Base**（默认 `nfe=32`、`cfg=2.0`、`sway=-1.0`）。一个进程只加载一个模型目录；`GET /v1/info` 用 `backend`（`auk-flash` / `auk-base`）、`variant` 以及当前采样默认值报告。运行时不依赖 Python。

先把官方 PyTorch 权重转换一次。`--thinker-src` 可以是 Qwen2.5-Omni-3B，也可以是已转换的 mlx 目录（Base 可复用 Flash 的 thinker）：

```bash
.build/out/Products/Release/yuwp-tts convert-auk \
  --src "$HOME/Library/Application Support/Yuwp/models/AuK-Flash" \
  --thinker-src "$HOME/Library/Application Support/Yuwp/models/Qwen2.5-Omni-3B" \
  --out "$HOME/Library/Application Support/Yuwp/models/auk-flash-mlx"

.build/out/Products/Release/yuwp-tts convert-auk \
  --src "$HOME/Library/Application Support/Yuwp/models/AuK" \
  --thinker-src "$HOME/Library/Application Support/Yuwp/models/auk-flash-mlx" \
  --out "$HOME/Library/Application Support/Yuwp/models/auk-base-mlx"
```

Instruct TTS 需要 `--gen-seconds`。克隆或编辑已有音频时传 `--ref-audio`。Base 接受 `--nfe --cfg --sway`（Flash 忽略）。

`POST /v1/audio/speech/stream` 是诚实流式：多 chunk 的 TTS 会在后续 chunk 开始生成之前写出第一段可播放 PCM。短句仍可能是一次完整 latent/VAE 解码，不能当成逐步流式。NDJSON：先 `metadata`（`pcm_s16le`、`encoding=base64`、`backend`、`variant`），再按完成的 TTS chunk 发 `audio`（`chunk` / `samples` / `seconds` / `elapsed_seconds` / `audio`），最后 `done`（`first_audio_seconds`、`audio_duration_seconds`、`wall_seconds`、`chunks`）。错误为 `event=error`。

长文本自动切分**只用于 TTS**：保留句子边界，每段套同一套音色/风格前缀，并在 chunk 之间插入 200 ms 静音（`--chunk-pause-ms`）。触发条件：`task`/`mode` 为 `tts`；或 `input` 是待说文本、`instruction` 是音色/风格；或 instruction 匹配官方 zero-shot/instruct 模板因而只切目标文本。已有音频的编辑 / 增强 / 分离保持「一条 instruction + 源音频」，对这些任务请求 auto-chunk 会结构化 400（`code=auto_chunk_unsupported`）。

Cookbook 式编辑（内容替换、音高/音量/情感、增强、分离）都走同一条路径。**已验证**与**仅可表达**：有权重时，内容替换与至少一种非内容变换会用 ASR / 音分 / dB 检查；歌词编辑可表达但不声称已验证。

### Fish Audio Drama 3（多角色、可控情绪的 TTS）

`yuwp-tts` 内置 [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) 的原生 Swift/MLX 实现：35B-A3B Qwen3.5-MoE 主干、13 层 codebook tower、44.1 kHz Fish codec。官方权重转换一次即可。转换器会反量化 block-FP8 专家，不用 Python 也能读取 `codec.pth`，并可选 8/4 bit 量化：

```bash
hf download fishaudio/drama-3
.build/out/Products/Release/yuwp-tts convert-drama3 \
  --src ~/.cache/huggingface/hub/models--fishaudio--drama-3/snapshots/<rev> \
  --out "$HOME/Library/Application Support/Yuwp/models/drama3-mlx-8bit" --bits 8

.build/out/Products/Release/yuwp-tts \
  --model "$HOME/Library/Application Support/Yuwp/models/drama3-mlx-8bit" \
  --text "[sighs] Fine. If we miss it, it's on you. [laughs] Well, maybe that's fair." \
  --ref-audio ref.wav --ref-text "ref.wav 的文字稿" \
  --out /tmp/drama3.wav
```

`--ref-audio` / `--ref-text` 可选（声音克隆）。重复多组即可给场景分配角色：第 *i* 组对应 `<|speaker:i|>`，旁白加四个角色就是五组；不给参考音频时由模型自己挑声音。`[laughs]` 等行内标签和 `<|speaker:N|>`（0–15）直接写在 `--text` 里。采样默认值与上游一致：`--temperature 1.0 --top-p 0.9 --top-k 30`；`--max-tokens` 限制帧数（每秒音频 21.5 帧）。`--stream` 边生成边解码（约 4 帧后出第一段音频，之后按 `--streaming-interval`，默认 0.2 秒），与 Qwen3-TTS 共用 `StreamingWAVWriter`。`serve --transport http` 也可加载 Drama 3（建议单独端口，如 `--port 7938`）：声音取自共享声音库 `/v1/voices`，带参考音频和文本的声音即可使用（Qwen VoiceDesign 的预览会自动成为参考）；请求用 `voice` 或 `voices`，`voices` 第 *i* 个对应 `<|speaker:i|>`；超过 900 字符的脚本按句分段生成，每段沿用当前说话人标签。M3 Ultra 上 bf16（68 GB）约 21–29 帧/秒，8-bit（38 GB）约 35–37 帧/秒，4-bit（22 GB）约 54 帧/秒。权重使用 Fish Audio Research License，个人用途以外请先看许可证。

### YuE2 音乐生成（仅命令行）

`yuwp-music` 是 [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) 的原生 Swift/MLX 实现：输入风格标签和歌词，输出 48 kHz 立体声歌曲。YuE2 先写 ABC 谱（旋律，`full` 模式还带和弦），再据谱生成 25 Hz 语义码，用中点法 flow matching 求声学 latent，最后由 Oobleck VAE 解码。模型目录使用转换好的 [`vanch007/mlx-Yue2-3B`](https://huggingface.co/vanch007/mlx-Yue2-3B) 布局（`ar-bf16`、`ar-8bit`、`nar-bf16`、`qwen.tiktoken`、`vae/`），推理不用 Python。`--precision 8bit|4bit|bf16` 选择生成 token 的权重（默认 8-bit）；没有 `ar-4bit` 文件时，4-bit 会在加载时由 bf16 权重量化而来。flow matching 始终用 bf16。

```bash
hf download vanch007/mlx-Yue2-3B --local-dir ~/models/mlx-Yue2-3B
swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG --product yuwp-music

.build/out/Products/Release/yuwp-music generate --model ~/models/mlx-Yue2-3B \
  --style "Mandarin, 1990s Hong Kong TVB wuxia theme, male tenor lead vocal, erhu, guzheng, strings" \
  --lyrics-file lyrics.txt --out /tmp/song
```

歌词每段单独一行写段落标签（`[Verse]`、`[Chorus]` 等）。`--mode full|melody|off` 选择谱的规划方式；`--abc-file` 直接渲染你自己的谱。`--steps` 设定 flow matching 步数（默认 32；8 步时这一阶段约快 4 倍）。输出目录包含 `audio.wav`、`score.abc`、`prefix.npy`、`semantic.npy`、`noise.npy`、`latent.npy` 和 `result.json`。`yuwp-music render --from <目录>` 用其他步数重解已存歌曲，`decode` 只跑 VAE。歌曲长度由模型决定（最长 360 秒）。同一 seed 在 `yuwp-music` 内可复现，但不会复现 mlx-Yue 的音频：两边的 MLX 版本对同一 key 抽样结果不同。YuE2 权重为 CC BY-NC 4.0，仅限个人与研究用途。

Mac Studio M3 Ultra，一首 4.4 分钟纯音乐：三个引擎使用同样的风格、谱、seed 和 32 步，token 权重均为 8-bit。各引擎各自采样，歌曲长度略有不同（括号内为帧数）。

| 阶段 | mlx-Yue（Python MLX） | mlx-serve 26.10.2（Zig） | `yuwp-music` |
| --- | ---: | ---: | ---: |
| 语义 token | 98.8 tok/s | 136.5 tok/s | **180.9 tok/s** |
| Flow matching，32 步 | 139.6 秒（6683） | 123.4 秒（6607） | **121.1 秒**（6497） |
| VAE 解码 | 5.4 秒 | 7.8 秒 | **2.1 秒** |
| 端到端 | 212.8 秒 | 181.6 秒 | **160.0 秒** |

按长度折算后，mlx-serve 与 `yuwp-music` 的 flow matching 基本持平（都用 bf16 MLX 对整段做注意力；mlx-Yue 约慢 10%）。差距主要在生成 token：`yuwp-music` 在 GPU 上采样，并在读回当前 token 之前就排好下一步。mlx-serve 的端到端不含加载模型（模型已常驻），另外两个包含。方法与原始数据见 [`benchmarks/`](benchmarks/README.md#yue2-music) 和 [`yue2-tvb-m3u.json`](benchmarks/fixtures/yue2-tvb-m3u.json)。4-bit token 权重可达 261 tok/s。

## 开发

```bash
swift build
swift test
scripts/build.sh
scripts/run.sh
```

Cohere 运行在 [YuwpKit](https://github.com/duh17/yuwp-kit) 的 CohereKit 上，这是 Yuwp 与 Oppi 共用的包。`Package.swift` 用 `exact:` 固定一个标签，`Package.resolved` 记录它，固定的版本以这两个文件为准；CohereKit 的改动先在 yuwp-kit 合入并打标签，从不在这里修改。升级时把 `exact:` 改成新标签，再重新运行 `swift build`（会更新 `Package.resolved`）、`swift test`、`scripts/build.sh release`，并在临时的 `yuwp-asr serve` 上跑一次 Cohere 流式转写。

要试用尚未打标签的 YuwpKit 改动，用 `swift package edit yuwp-kit --path ~/workspace/yuwp-kit` 把依赖指向本地检出，用 `swift package unedit yuwp-kit` 恢复。`edit` 会先解析固定的标签，所以在该标签推送到 GitHub 之前，改用本地的 `.package(path: "~/workspace/yuwp-kit")`，且永远不要提交它。

SwiftPM 无法编译 CohereKit 的 Metal 4 着色器，所以 YuwpKit 把预编译的 metallib 和实时会话使用的 Silero VAD 放在它的资源包 `YuwpKit_CohereKit.bundle` 里。SwiftPM 把这个资源包写在 `yuwp-asr` 旁边（`.build/out/Products/{Debug,Release}`），所以只用 `swift build` 也能加载 Cohere 模型；`scripts/run.sh` 和 `scripts/release.sh` 把它复制到 `Yuwp.app/Contents/Resources`（`scripts/build.sh --copy-resources`）并签名。

如需在已安装的应用旁边调试 Settings，可用 `YUWP_SETTINGS_PREVIEW=1` 运行未打包的构建。它只打开 Settings，不启动 `yuwp-asr`、快捷键、事件监听、权限提示或首次引导，并读写 `Yuwp` 偏好设置域，而不是已安装应用的：

```bash
scripts/build.sh release
YUWP_SETTINGS_PREVIEW=1 YUWP_SETTINGS_INITIAL_SECTION=transcription .build/out/Products/Release/Yuwp
```

加上 `YUWP_SETTINGS_SNAPSHOT_PATH=/tmp/settings.png` 会把窗口保存为 PNG 后退出。

Swift 6.4 的 SwiftPM 使用 Swift Build，二进制文件输出到 `.build/out/Products/{Debug,Release}`。`swift build` 需要 Metal 工具链（见「安装」）来编译 mlx-swift 着色器。

## 基准测试

两台机器均为 macOS 27.0（26A428）。复现命令：`uv run benchmarks/cli.py asr headline`。数字：[`benchmarks/fixtures/public-jfk.json`](benchmarks/fixtures/public-jfk.json)。

听写使用 100 ms stdio 分片，音频为 [`jfk.wav`](Tests/fixtures/jfk.wav)（11 s）。首段文字：能量起点（开头 0.30 s 静音）到第一条非空 partial。停止 → 最终：发送 stop 到最终转写。转写是同一条音频上 `yuwp-asr transcribe` 的墙钟时间。

云端流式分数（例如 Meta Muse Voice Transcribe，[Artificial Analysis](https://artificialanalysis.ai) 在 2026-09-01 给出约 0.16 s 出最终结果）从**语音结束**开始计时。那一列对应停止 → 最终，不是说话过程中的首字延迟。80 ms 是音频分片间隔，不是首字延迟。

M3U 是 Mac Studio（M3 Ultra，512 GB）。M4P 是 Mac mini（M4 Pro，64 GB）。

| 模型 | 首段 M3U | 首段 M4P | 停止 M3U | 停止 M4P | 转写 M3U | 转写 M4P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B 4-bit | 620 ms | 1210 ms | 94 ms | 176 ms | 1.18 s | 0.71 s |
| 0.6B bf16 | 618 ms | 1247 ms | 132 ms | 247 ms | 1.25 s | 0.84 s |
| 1.7B 4-bit | 625 ms | 1274 ms | 150 ms | 323 ms | 1.23 s | 0.90 s |
| 1.7B bf16 | 644 ms | 1375 ms | 181 ms | 383 ms | 1.55 s | 1.33 s |

M3U 上 1.7B bf16 的混合语音 Silero 起点 canary，首段文字为 505 ms。

**语音合成**，Qwen3-TTS 1.7B CustomVoice（M3U）：生成 4.16 s 音频耗时 2.05 s。

### R2T2

可选模型。当前 8-bit 权重是 `mlx-community/Confucius4-R2T2-8bit`：语言模型 8-bit affine（group 64），音频编码器仍是 bf16，不是 FP8。Settings 里还有未量化的 bf16（4.08 GB）。

计时口径与上面的 Qwen 表相同。机器是 Mac Studio M3 Ultra，macOS 27.2（26B5091g）。尚未测 Mini。复现：`uv run benchmarks/cli.py asr headline --skip-batch --skip-tts --asr-model LABEL=PATH`。数字：[`benchmarks/fixtures/public-jfk-r2t2.json`](benchmarks/fixtures/public-jfk-r2t2.json)。

| 模型 | 首段 M3U | 停止 M3U | 转写 M3U |
| --- | ---: | ---: | ---: |
| R2T2 8-bit | 990 ms | 171 ms | 0.86 s |
| R2T2 bf16 | 939 ms | 206 ms | 1.03 s |

R2T2 每 160 ms 提交一次已确认文本，并扣住最后一个 token，所以这条 headline 的首字会晚于 Qwen 的 rollback/preview。提交之后能跟上分片：`jfk.wav` 上 Silero 语音起点到首字是 800 ms；有语音的 160 ms 分片中位数 47 ms，p99 60 ms。这段 11 秒音频的停止→最终是 171 ms，其中包含短会话的 stop-batch。`jfk.wav` 和 `asr_zh.wav` 上流式与 batch 的 WER 为 0。

官方 [Confucius4-R2T2](https://github.com/netease-youdao/Confucius4-R2T2) 公布了数据集 WER/CER，以及 CUDA vLLM / llama.cpp 上 200–600 ms 的平均流式延迟（retrospective chunk-wise mean fuzzy latency）。没有 Apple Silicon 数字。那条 Python 路径需要 NVIDIA CUDA，这台 Mac 跑不了。上表是 Yuwp 的 MLX Swift 移植，不是同一硬件上与 vLLM 的对比。

### Nemotron 3.5 Transcribe（批量）

M3U，`--batch-model` 加载 4-bit 版本。开发集共 27 段：12 段 LibriSpeech test-clean、9 段 AMI、6 段诊断音频。实时比为热启动 HTTP 请求的中位数。mlx-audio 是 Python 参考实现（commit `92decb7`），使用相同的逐字提示词。Qwen3 和 R2T2 行使用默认分块。

| 系统 | LibriSpeech WER | AMI WER | 耗时/音频时长 |
| --- | ---: | ---: | ---: |
| Nemotron，整段（`--batch-chunking energy`） | 3.05% | 5.46% | 0.045 |
| Nemotron，默认分块 | 2.15% | 6.40% | 0.051 |
| mlx-audio Nemotron，整段 | 2.69% | 5.65% | 0.043 |
| Qwen3-ASR 1.7B bf16 | 1.97% | 12.99% | 0.036 |
| R2T2 8-bit | 3.23% | 15.07% | 0.025 |

在输入完全相同的 log-mel、并使用 MLX 官方 `mlx.metallib` 的条件下，Swift 移植与 mlx-audio 的每个中间阶段和每个生成 token 都逐位一致，包括一段 180 秒、跨 5 个编码窗口并触发说话人缓存压缩的音频。Yuwp 用 SwiftPM 编译的 Metal kernel 与官方 metallib 有 bf16 末位级差异，因此 27 段整段转写中有 9 段在接近并列的词或标点上不同。权重已在页缓存中时，模型加载需 1.5–4.5 秒。

### Cohere Transcribe 2 与 Nano 对比 R2T2（批量）

测量于 Yuwp 之前的 MLX Cohere 引擎（已由 CohereKit 取代），未在 CohereKit 上重新测量。

M3U，macOS 27.3，release 构建；每次运行期间 1 分钟负载均值不超过 3.8。每段音频单独跑一次 `yuwp-asr transcribe --format json --timestamp-source none`，只加载批量模型。速度是音频时长 ÷ CLI 自己报告的 `processingTime`，只算模型本身（越大越快）。冷墙钟/音频是整个进程的墙钟除以音频时长，含启动、加载和解码（越小越快）。峰值内存取 `/usr/bin/time` 的峰值 footprint（含 MLX 的 GPU 缓冲）和最大 RSS。加载时间是 0.5 秒静音连跑两次中的第二次，权重已在页缓存中。复现：`scripts/cohere_asr_bench.py --corpus librispeech` 和 `--corpus samples`。

| 模型 | 50 段英文 WER | 14 种语言平均 | 速度 | 冷墙钟/音频 | 峰值 footprint / RSS | 加载 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2（2B），8-bit 解码器 | 1.64% | 12.0% | 96.4× | 0.064 | 5.0 / 2.4 GiB | 0.31 s |
| Cohere Transcribe 2 Nano，8-bit 解码器 | 1.93% | 13.2% | 182.1× | 0.030 | 1.9 / 0.6 GiB | 0.14 s |
| R2T2 8-bit | 2.03% | 17.9% | 34.1× | 0.089 | 5.3 / 2.4 GiB | 0.35 s |

英文是 LibriSpeech test-clean 的 50 段（38 位说话人，2–26 秒，CC BY 4.0），每个模型都统一转大写、去标点后评分。14 种语言是 Cohere 快照 `tests/` 自带的 28 段 FLEURS（CC BY 4.0）：每种语言 2 段，只能看方向，算不上测量，而且是 Cohere 挑的。每个模型收到它的 tokenizer 能读的语言提示：Cohere 是两字母代码，R2T2 是 Yuwp 语言设置会发送的英文名（`Chinese` 等）。中文和日文按字计错误率，其余按词计；平均是 14 个语言错误率的平均。这些片段上峰值 footprint 2B 为 5.0 GiB，Nano 为 1.9 GiB，R2T2 为 8.7 GiB（一段 25 秒希腊语）。

批量模式单独列出，因为它不是上面的逐进程方法：LibriSpeech test-clean 全部 2,620 段（5.4 小时）在一个已预热的进程里走 Cohere 的批量路径（之前的 `cohere-bench eval --mode pipeline`），用 Whisper 的英文文本规范化器评分。速度是音频总时长 ÷ 转写总耗时；中位数和 p95 按单段计；峰值取 `/usr/bin/time` 的峰值 footprint。

| 模型 | WER | 速度 | 单段中位数 / p95 | 峰值 footprint |
| --- | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2（2B），8-bit 解码器 | 1.51% | 130× | 51 / 100 ms | 5.2 GiB |
| Cohere Transcribe 2 Nano，8-bit 解码器 | 1.77% | 332× | 20 / 40 ms | 2.3 GiB |

| 语言（各 2 段） | 2B | Nano | R2T2 |
| --- | ---: | ---: | ---: |
| 阿拉伯语 | 7.4% | 7.4% | 11.1% |
| 中文 | 24.3% | 13.6% | 26.2% |
| 荷兰语 | 2.3% | 3.4% | 11.5% |
| 英语 | 7.9% | 7.9% | 7.9% |
| 法语 | 6.2% | 9.9% | 14.8% |
| 德语 | 10.6% | 4.3% | 8.5% |
| 希腊语 | 10.3% | 10.3% | 28.2% |
| 意大利语 | 0.0% | 3.2% | 4.8% |
| 日语 | 2.4% | 6.3% | 7.9% |
| 韩语 | 35.9% | 41.0% | 33.3% |
| 波兰语 | 3.2% | 12.7% | 20.6% |
| 葡萄牙语 | 52.4% | 52.4% | 57.1% |
| 西班牙语 | 2.8% | 2.8% | 4.2% |
| 越南语 | 3.0% | 9.0% | 14.9% |

### 词级时间准确度

词的起止时间对照 [`benchmarks/fixtures/word-timing`](benchmarks/fixtures/word-timing/README.md) 中的参考集（方法、覆盖率和局限都在那里）：LibriSpeech test-clean（200 段英文）和 FM44（100 段日文），均为 CC BY 4.0。参考边界只保留 HMM 对齐器（MFA）与 wav2vec2 CTC 对齐器相差不超过 20 ms 的那些，因此这里的误差是与两个一致的对齐器之间的距离，不是与人工标注的距离，而且留下的多是容易的边界。*参考文本*：系统对齐数据集自带的文本（`timing qwen3`，以及把它作为 `text` 发送的 `timing native --mode reference`）。*自身转写*：Cohere 一次完成转写和计时，只对识别正确的词评分（`--mode transcribe`）。覆盖率是被评分的参考边界比例。停顿旁的边界（100 ms 以上的停顿、标点或片段开头结尾）另列。Cohere 各行来自本构建；Qwen3 对齐器各行来自更早的构建，本构建没有改动对齐器。

英文，LibriSpeech，3,780 个词边界（281 个在停顿旁）：

| 系统 | 文本 | 中位数 | 平均 | ≤ 20 ms | ≤ 50 ms | 覆盖率 | 停顿旁：中位数 / ≤ 20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 强制对齐器 0.6B 8-bit | 参考 | 20 ms | 24 ms | 45% | 93% | 100% | 20 ms / 43% |
| Cohere 2B 原生 | 参考 | 10 ms | 8 ms | 90% | 99% | 100% | 10 ms / 95% |
| Nano 原生 | 参考 | 10 ms | 7 ms | 91% | 99% | 100% | 10 ms / 96% |
| Cohere 2B 原生 | 自身 | 10 ms | 8 ms | 91% | 99% | 98% | 10 ms / 96% |
| Nano 原生 | 自身 | 10 ms | 7 ms | 92% | 99% | 98% | 10 ms / 96% |

日文，FM44，按 UniDic token（804 个边界，78 个在停顿旁）和按字（1,130 个）：

| 系统 | 文本 | token 中位数 / 平均 | token ≤ 20 / ≤ 50 ms | 字 中位数 / 平均 | 字 ≤ 20 / ≤ 50 ms | 覆盖率 token / 字 | 停顿旁 token：中位数 / ≤ 20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 强制对齐器 0.6B 8-bit | 参考 | 20 / 22 ms | 40% / 97% | 20 / 25 ms | 39% / 95% | 100% / 100% | 25 ms / 33% |
| Cohere 2B 原生 | 参考 | 30 / 40 ms | 27% / 73% | 40 / 52 ms | 22% / 62% | 95% / 95% | 30 ms / 31% |
| Nano 原生 | 参考 | 30 / 51 ms | 25% / 68% | 40 / 63 ms | 21% / 57% | 95% / 95% | 30 ms / 27% |
| Cohere 2B 原生 | 自身 | 30 / 39 ms | 28% / 74% | 40 / 52 ms | 23% / 63% | 92% / 91% | 30 ms / 31% |
| Nano 原生 | 自身 | 30 / 50 ms | 25% / 68% | 40 / 63 ms | 21% / 57% | 91% / 90% | 30 ms / 27% |

英文上，Cohere 自带的计时头把约 90% 的边界放在参考的 20 ms 以内，Qwen3 对齐器为 45%，它的误差都落在整十毫秒上。日文正好相反：对齐器更准（token 边界 50 ms 以内 97%，Cohere 为 73%）。Cohere 的日文按解码器 token 计时，多字 token 内部的字边界没有自己的时间，不参与评分，所以即使给了参考文本覆盖率也停在 95%。现在给定文本的计时和 Cohere 自身转写一样好：两种语言里参考文本行和自身转写行相差都不到一个百分点。

对照 Cohere 官方的 `align_word_timestamps`（快照自带的 28 段及其公布的文本；测量于 Yuwp 之前的 MLX 移植版，CohereKit 沿用了其词计时器，未在 CohereKit 上重新测量），Yuwp 的原生词时间在 2B 上 1,884 个边界中有 1,871 个相差不超过 10 ms，Nano 上 1,906 个中有 1,905 个；2B 最弱的是日语（94.7%），Nano 唯一超出的一个在越南语。

### Cohere Transcribe 2 实时

Cohere Transcribe 2 和 Nano（macOS 26 及以上）可以作为实时模型：在应用的听写模型选择器中，或作为 `yuwp-asr --model`；此时 `/v1/info` 报告 `decode_mode: windowRedecode`，模型的 `streaming` 为 `window_redecode`。实时会话是 CohereKit 的 `CohereLiveSession`，使用其默认设置（RMS 语音门、Silero 停顿规则及停顿段批量重解码、整窗 CTC 空白否决、假名/谚文抑制）；机制见英文 README。一段听写的候选语言是流的 `language`，然后是本机的首选语言（`Locale.preferredLanguages`）：候选中没有日语时实时步骤不写假名，没有韩语时不写谚文。停止时批量角色转写整段，其文本替换实时文本，即使为空；只有这次校正失败时才保留实时文本。服务器 VAD 没有听到语音的一段直接以空文本结束，不做校正，与 Oppi 相同。实时模型为 Cohere 时的 realtime 条目（以及 `yuwp_live` 条目）不做 CohereKit 的停顿段重解码（它会改写之前的文字），因此只追加的 delta 不会中断。

M3U，release 构建，听写回放工具（`benchmarks/cli.py dictation run`，HTTP 流式接口，100 ms 分片，每行都用 Cohere 2B 做结束校正；结果见 `benchmarks/fixtures/dictation-replay/runs` 中的 `coherekit2-*` 和 `kit011-*`）。实时错误率是结束校正前的文本；首词是从语音起点到第一个显示的词的音频时间（中位数）；停止 → 最终是停止请求的耗时（中位数）。

| 实时模型 | FLEURS-28 实时 / 最终 | zh-conversation 实时 / 最终（CER） | 首词，zh-conversation | 12 段纯噪声里的幻觉词，显示 / 留在最终 | 停止 → 最终，FLEURS-28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R2T2 8-bit，安装版 Yuwp.app 0.4.0（`kit011-b`） | 23.6% / 11.5% | 9.8% / 20.2% | 0.70 s | 0 / 0 | 174 ms |
| R2T2 8-bit，YuwpKit 0.1.1（`kit011-n1`） | 23.6% / 11.5% | 9.8% / 20.2% | 0.70 s | 0 / 0 | 168 ms |
| Cohere Transcribe 2 Nano | 31.3% / 11.5% | 22.2% / 20.2% | 0.22 s | 26 / 0 | 143 ms |
| Cohere Transcribe 2（2B） | 40.3% / 11.5% | 16.0% / 20.2% | 0.22 s | 32 / 0 | 157 ms |
| R2T2 8-bit，安装版 Yuwp.app 0.4.0，个人语料（`personal-kit011-b`） | en 4.7% / 8.8% | 10.6% / 13.5% | 0.95 s | — | 170 ms（全部 299 段） |
| R2T2 8-bit，YuwpKit 0.1.1，个人语料（`personal-kit011-n1`） | en 4.7% / 6.1% | 10.6% / 11.9% | 0.95 s | — | 172 ms（全部 299 段） |

Cohere 实时出字更早、停止更快，但实时文本不如 R2T2 准确，并且说话过程中可能在噪声里显示词。两行个人语料回放的是作者保存的 299 段录音（英文 214 段，中文 85 段），只在本机运行，只提交汇总结果；这两行的列分别是英文和中文录音，而不是 FLEURS-28 和 zh-conversation，且没有纯噪声录音。在这些录音上，CohereKit 结束校正把最终错误率从 11.5% 降到 9.4%，实时文本和首词不变，也没有失控的最终文本（安装版有 2 段）。

### 长视频字幕：en、zh、ja

测量于 Yuwp 之前的 MLX Cohere 引擎（已由 CohereKit 取代），未在 CohereKit 上重新测量。

M3U，同一构建。测试集是十二段 CC BY YouTube 录音，每段 15–38 分钟（共 5.2 小时），每种语言四段：讲座、对话、播客、座谈。每段都对照上传者的人工字幕评分，数据集和评分规则见 [`benchmarks/fixtures/subtitle-multilingual`](benchmarks/fixtures/subtitle-multilingual/README.md)。所有系统都用默认字幕分块，且不带 `language` 提示：不超过 30 秒的 VAD 片段；原生计时的 Cohere 例外，它拿到最长 120 秒的窗口（见上文）。“命中”指匹配到的词或字里，起点落在人工字幕条 ±0.25 秒内的比例。人工字幕条本身粗糙且经过剪辑，请横向比较各行，不要把数字当成绝对准确率。耗时/音频是全部十二段合计；峰值是服务器最大的 footprint，Cohere 各行包含基准服务器同时加载的 Qwen3-ASR 0.6B 实时模型，对齐器各行包含 0.6B 强制对齐器。开始或结束时 1 分钟负载均值高于 4 的录音都重跑过。复现：`uv run benchmarks/cli.py asr multilingual-subtitles run --run-id <id>`，再 `score`。

| 系统 | en WER | zh CER | ja CER | 命中 en / zh / ja | 耗时/音频 | 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R2T2 8-bit + 对齐器 | 5.3% | 20.5% | 34.8% | 98.5 / 97.3 / 86.6% | 0.030 | 18.4 GiB |
| Cohere 2B + 原生计时 | 7.2% | 19.7% | 12.6% | 98.9 / 97.1 / 87.9% | 0.006 | 8.6 GiB |
| Cohere 2B + 对齐器 | 7.5% | 20.2% | 13.7% | 98.7 / 97.3 / 87.2% | 0.016 | 11.2 GiB |
| Nano + 原生计时 | 7.5% | 20.7% | 13.1% | 98.9 / 97.1 / 87.8% | 0.003 | 5.6 GiB |
| Nano + 对齐器 | 7.9% | 21.8% | 14.2% | 98.8 / 97.3 / 87.1% | 0.011 | 7.5 GiB |

原生计时在每种语言的命中率都与对齐器相当，只需一次模型计算而不是两次：耗时少 60%（2B）和 74%（Nano），内存少 2.6 GiB（2B）和 1.9 GiB（Nano）。它的 120 秒窗口也比对齐器路径的 30 秒片段给模型更多上下文，每种语言的错误率都更低。日文上它的字幕条起点更接近人工字幕（2B 中位数 0.30 秒，对齐器 0.48 秒）。Cohere 和 Nano 的中文、日文不会跑成别的语言：以拉丁字母为主的段落最多 0.7%，都是句中的人名和外来词。它们的英文不如 R2T2，因为保留了剪辑字幕会删掉的语气词；日文则遥遥领先。

更多场景见 [`benchmarks/`](benchmarks/README.md)。

## 隐私

音频在 Mac 本地处理。Yuwp 只在以下情况使用网络：你选择模型时从 Hugging Face 下载；向 GitHub 检查应用更新（Sparkle）；以及你把转写服务器设为局域网时接收局域网设备的音频。默认不录音，只有开启 **Save recordings** 才会保存。详细诊断日志默认关闭，可在 **Settings… → Advanced** 中打开；那里的 **Show Logs** 会在 Finder 中显示 `~/Library/Logs/yuwp-asr.log`。

## 致谢

- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- [Confucius4-R2T2](https://github.com/netease-youdao/Confucius4-R2T2)
- [NVIDIA Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)、[NeMo Speech](https://github.com/NVIDIA-NeMo/Speech)、[mlx-audio](https://github.com/Blaizzy/mlx-audio) 和 [mlx-lm](https://github.com/ml-explore/mlx-lm)（Nemotron Transcribe 推理参考）
- [MLX](https://github.com/ml-explore/mlx) 和 [mlx-swift](https://github.com/ml-explore/mlx-swift)
- [qwen-asr](https://github.com/antirez/qwen-asr)（流式处理的参考思路）
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) 与 [SGLang-Omni](https://github.com/sgl-project/sglang-omni)（Drama 3 推理参考）
- [YuE2](https://github.com/multimodal-art-projection/YuE)、[mlx-Yue](https://github.com/vanch007/mlx-Yue) 与 [mlx-serve](https://github.com/ddalcu/mlx-serve)（YuE2 推理参考）

## 许可证

- [MIT](LICENSE)
- [第三方声明](THIRD_PARTY_NOTICES.md)
- 应用包和发布的 DMG 均包含这些声明，以及 `OpenSource/` 目录下随包分发的上游许可证。
