# 语音球 Voice Orb

一个**完全本地运行**的桌面语音助手：点击/说唤醒词 → 说话提问 → 本地大模型思考 → 语音播报，全程离线，不依赖云端 API。

核心是一个 256×46 的透明小窗（「语音球」），悬浮在屏幕角落，随状态变色，支持拖动、托盘常驻。

---

## v1.0 特性

- **全链路本地语音对话**：唤醒 → 聆听 → 思考 → 播报，全程离线
- **语音打断（barge-in）**：播报时直接说话即可打断，回声消除 + 快速 VAD + 回声门三重判定
- **回声消除（WebRTC AEC3）**：扬声器外放时也能准确听清近端人声，误打断少
- **多轮持续对话**：回答结束自动回到聆听，无需重复唤醒
- **文本输入兜底**：可打字提问（走同一套 LLM 流式回答）
- **TTS 整句合成（伪流式）**：分句后逐句非流式合成、边播边预取下一句，句间 RMS 归一化响度一致，播放连贯无句界顿挫
- **in-context 声音克隆**：参考音色 + 其转写（`speaker_ref_text`）+ 参考编码器，音色稳定、贴近参考
- **首句快速响应**：首句约 7 字符处弱标点切分，显著降低首音频延迟
- **打断音频转储**：`VOICE_ORB_DUMP=1` 时把打断前后的麦克风/AEC 音频写成 WAV，用于排查识别问题
- **系统托盘 + 状态变色**：球与托盘图标随「睡眠/唤醒/聆听/思考/播报」状态变化

---

## 语音管线

```
麦克风 (48kHz)
  → 重采样 16kHz (rubato)
  → 回声消除 AEC3（参考 = 正在播放的 TTS 音频）
  → VAD（语音活动检测）+ KWS（唤醒词）
  → 唤醒（唤醒词「松鼠」/ 点击 / 托盘）
  → ASR 流式转写（中英双语 streaming zipformer）
  → LLM 流式生成（llama-server + Qwen3.5-4B，token 流）
  → 分句 → TTS 整句合成（llama-server + Qwen3-TTS，/tts 端点，非流式 + 预取流水线）
  → 扬声器播放 (rodio)

打断：播放中检测到近端人声 → 暂停播报 → 从人声起点回灌重识别 → 开启新一轮
```

状态机：`Sleep` → `Awake` → `Listening` → `Thinking` → `Speaking`，由 `pipeline` crate 编排。

---

## 架构（10 个 Rust crate）

| crate | 职责 |
|-------|------|
| `audio-core` | 麦克风采集（cpal）、扬声器播放（rodio）、重采样（rubato） |
| `echo-cancel` | WebRTC AEC3 回声消除封装 |
| `vad` | Silero VAD 语音活动检测（sherpa-onnx） |
| `wake-word` | 唤醒词检测 KWS（sherpa-onnx zipformer） |
| `asr` | 流式语音识别（中英双语 streaming zipformer） |
| `agent` | 本地 LLM 客户端 + llama-server 子进程管理 + 系统提示词 |
| `tts` | Qwen3-TTS 语音合成（llama-server `/tts`） |
| `pipeline` | 状态机编排 + 打断（barge-in）+ 回声门 |
| `orb` | 语音球控制信号定义（`OrbClick`） |
| `logging` | 文件日志 |

前端：`desktop/frontend`，WebGPU 渲染的语音球（TypeScript + Vite）。

---

## 模型

模型 **不随仓库分发**，通过 `scripts/download-models.ps1` 下载到 `models/`（含 VAD/KWS/ASR/sense-voice/LLM/Qwen3-TTS 主干+mmproj）。llama-server、参考音色 wav、参考编码器版 mmproj 需按下方「依赖准备」单独构建/提供。

| 用途 | 模型文件 | 说明 |
|------|---------|------|
| VAD | `models/vad/silero_vad_v6.onnx` | 语音活动检测 |
| 唤醒词 | `models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/` | 唤醒词「松鼠」 |
| ASR | `models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/` | 流式中英识别 |
| LLM | `models/llm/Qwen3.5-4B-Q4_K_M.gguf` | 本地大模型（llama-server `:8080`，Vulkan） |
| TTS 主干 | `models/qwen3-tts/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf` | 语音合成（llama-server `:8081`） |
| TTS 声码器+参考编码器 | `models/qwen3-tts/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` | token → 音频（含 in-context 声音克隆参考编码器） |
| TTS 音色 | `models/qwen3-tts/female_best_1.wav` | 参考音色（声音克隆） |

推理引擎：`tools/llama-server/`（llama.cpp，含全部 DLL），LLM 与 TTS 各起一个实例。

---

## 目录结构

```
voice_orb/
├─ crates/               # Rust 工作区（10 个 crate）
├─ desktop/
│  ├─ src-tauri/         # Tauri 2 桌面应用（托盘 + 透明窗口 + 语音管线接入）
│  └─ frontend/          # WebGPU 前端（语音球渲染）
├─ scripts/              # download-models.ps1（下载模型）
├─ spec.md               # 打包规范
├─ Cargo.toml / Cargo.lock
└─ README.md
```

---

## 构建

前置：Rust 工具链、Node.js/npm、tar。模型与 llama-server 需先下载。

```powershell
# 1. 下载模型与 llama-server
powershell -ExecutionPolicy Bypass -File scripts/download-models.ps1

# 2. 构建前端（tsc + vite）
npm ci --prefix desktop/frontend
npm run build --prefix desktop/frontend

# 3. 构建桌面应用（debug）
cargo build --manifest-path desktop/src-tauri/Cargo.toml
# release
cargo build --release --manifest-path desktop/src-tauri/Cargo.toml
```

产物：`desktop/src-tauri/target/{debug,release}/voice-orb-desktop.exe`

---

## 依赖准备

模型由 `scripts/download-models.ps1` 下载。以下两项需单独准备：

### llama-server（含 Qwen3-TTS mtmd 支持）

从 llama.cpp 源码编译（前置：MSVC Build Tools 2022 + CMake + Vulkan SDK）：

```powershell
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j
# 拷贝 llama-server.exe 与全部 DLL（ggml*.dll / llama*.dll / mtmd.dll）到 tools/llama-server/
```

### 参考编码器版 mmproj（可选，用于 in-context 声音克隆）

官方 GGUF 的 mmproj 不含参考编码器（446MB）。需要 ICL 声音克隆时，下载原始权重后重转（约 632MB）：

```powershell
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir models/qwen3-tts-hf
pip install -e llama.cpp/gguf-py
python llama.cpp/convert_hf_to_gguf.py models/qwen3-tts-hf --mmproj --outfile models/qwen3-tts/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf --outtype q8_0
```

参考音色 `models/qwen3-tts/female_best_1.wav` 及其中文转写见 `desktop/src-tauri/src/voice.rs` 的 `SPEAKER_REF_TEXT`。

---

## 使用

- **唤醒**：说唤醒词「松鼠」，或点击屏幕左下角的语音球 / 托盘图标
- **打断**：播报中直接说话即可打断并重新提问
- **文本输入**：前端聊天框输入（走同一套 LLM 流式回答）
- **退出**：托盘右键「退出」

---

## 配置

| 项 | 说明 |
|----|------|
| `VOICE_ORB_DUMP=1` | 打断音频转储到 `logs/dumps/<时间戳>/`（默认关闭） |
| 端口 `8080` | LLM llama-server |
| 端口 `8081` | TTS llama-server |
| 端口 `8787` | 单实例锁（防双开抢麦自激） |
| 日志文件 | 运行目录下 `voice_orb.log` |

> 模型路径：开发期自动定位到仓库根的 `models/`、`tools/`；打包后定位到 exe 旁的 `resources/`。也可用环境变量 `VOICE_ORB_HOME` 指定根目录。
