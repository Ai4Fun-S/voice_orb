# 语音球 打包规范（spec）

本文件记录语音球（Tauri 桌面应用 + 本地大模型）的打包方法与硬性约束。

## 硬性约束（必须满足）

1. **打包路径不能出现中文**
   - 打包涉及的所有路径（源码目录、staging 暂存目录、模型目录、输出目录）必须是纯英文/ASCII 路径。
   - 中文路径会导致打包工具异常：NSIS 报 `error mmapping datablock`、7-Zip SFX 报「此应用无法在你电脑上运行」、Inno Setup 编译可能失败。
   - 建议把项目放到纯英文路径，例如 `D:\voice-orb\`，再执行打包。

2. **安装包不能包含测试**
   - 安装包只包含运行时必需文件，**不得**包含：
     - 测试代码（`crates/*/tests/`、`#[cfg(test)]` 模块、`tests/integration.rs` 等）
     - 分析/审查文档（`analysis.md`、`analysis2.md` 等）
     - 源码、`.git`、`target` 编译中间产物、`node_modules`
     - 独立示例组件（`voice-orb-component/`）
     - 测试音频、临时文件（`*.wav` 测试样本、`logs/dumps/` 等）
   - 只打包生效的模型，不含未使用的模型（如 `llm/Qwen3.5-0.8B`、`llm/Qwen3.5-2B`、`qwen3-tts/speaker_ref.wav`）。

## 打包方案

### 主方案：Inno Setup 7（64 位安装程序）

真正的 Windows 安装程序，含中文向导、快捷方式、卸载程序。用 `DiskSpanning` 突破 2GB/4GB 限制。

- 下载 Inno Setup 7：https://github.com/jrsoftware/issrc/releases/download/is-7_1_1/innosetup-7.1.1-x64.exe
- 编译器：`C:\Program Files\Inno Setup 7\ISCC.exe`

### 备选方案：7-Zip `.7z` 压缩包（便携解压）

单文件压缩包，右键「7-Zip → 解压到当前文件夹」即用。无大小限制，但需要目标机器装 7-Zip。

## 具体步骤

### 1. 构建产物（纯英文路径）

```powershell
cd D:\voice-orb
npm run build --prefix desktop/frontend          # 前端：tsc + vite，生成 dist
cargo build --release --manifest-path desktop/src-tauri/Cargo.toml   # release exe（嵌入 dist）
```

产物：`desktop/src-tauri/target/release/voice-orb-desktop.exe`

### 2. 准备 staging 目录（只放运行时文件）

在纯英文路径下建 `stage\voice-orb\`，复制以下内容（**不含测试/文档/源码**）：

```
voice-orb\
├─ voice-orb-desktop.exe
├─ models\
│  ├─ vad\                                        （silero_vad_v6.onnx）
│  ├─ sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01\
│  ├─ sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20\
│  ├─ llm\Qwen3.5-4B-Q4_K_M.gguf
│  └─ qwen3-tts\
│     ├─ Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf
│     ├─ mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf
│     └─ female_best_1.wav
└─ tools\
   └─ llama-server\                               （llama-server.exe + 全部 DLL）
```

> 模型目录 `models/` 按类型分子目录，未来可整体替换本地模型（替换同名 `.gguf`/`.onnx` 即可）。

### 3. 写 Inno Setup 脚本（`voice-orb.iss`）

关键参数：

```ini
[Setup]
AppName=语音球
DefaultDirName={autopf}\语音球
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible      ; 64 位安装到 Program Files
Compression=lzma2/fast
SolidCompression=no
DiskSpanning=yes                                  ; 数据 >4GB 时拆分
DiskSliceSize=max                                 ; 单个 .bin，不再切片
PrivilegesRequired=admin
WizardStyle=modern

[Files]
Source: "voice-orb\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\语音球"; Filename: "{app}\voice-orb-desktop.exe"
Name: "{group}\卸载语音球"; Filename: "{uninstallexe}"
Name: "{autodesktop}\语音球"; Filename: "{app}\voice-orb-desktop.exe"; Tasks: desktopicon
```

完整脚本见项目内 `voice-orb.iss`（或按上面的 `[Files]`/`[Icons]` 结构补全）。

### 4. 编译

```powershell
cd D:\voice-orb\stage
& "C:\Program Files\Inno Setup 7\ISCC.exe" voice-orb.iss
```

输出（放同一目录分发）：

- `语音球_0.2.0_x64_setup.exe`（约 2MB，安装器主程序）
- `语音球_0.2.0_x64_setup-1.bin`（约 4.4GB，安装数据）

## 备选：打 .7z

```powershell
& "C:\Program Files\7-Zip\7z.exe" a -mx=1 voice-orb.7z voice-orb\
```

## 已知限制

| 方案 | 限制 |
| --- | --- |
| Tauri NSIS | 总量 2GB 上限，装不下模型 |
| 7-Zip 自解压 SFX | 32 位 stub，>4GB 可执行文件 Windows 无法加载 |
| Inno Setup 7 | 单 Setup.exe ≤4GB，超 4GB 用 `DiskSpanning` 拆 `.bin` |

## 调研来源

- [Inno Setup 6 Revision History](https://jrsoftware.org/files/is6.5-whatsnew.htm)
- [Large Inno Setup installer with compressed data outside the installer binary](https://stackoverflow.com/questions/77517870/large-inno-setup-installer-with-compressed-data-outside-the-installer-binary)
- [Mastering Installers: A Guide to Inno Setup Disk Spanning](https://www.xahertz.com/blog/inno-setup-disk-spanning/)
