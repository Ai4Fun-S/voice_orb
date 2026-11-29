# 语音球 模型与依赖下载（幂等：已存在且体积达标则跳过）
#
# 可自动下载：VAD / KWS / ASR / sense-voice / LLM / Qwen3-TTS 主干 + mmproj
#
# 需人工提供（不随仓库分发，也不在标准下载源）：
#   1. tools/llama-server/         llama.cpp 自编译二进制（含 Qwen3-TTS mtmd 支持），
#                                  见 README「构建 llama-server」
#   2. 参考编码器版 mmproj（可选）   官方 GGUF 的 mmproj 不含参考编码器（446MB），
#                                  in-context 声音克隆需重新转换出 632MB 版，
#                                  见 README「重新转换 mmproj（参考编码器）」
#   3. models/qwen3-tts/female_best_1.wav   参考音色（个人资产，自行准备）

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root 'models'
New-Item -ItemType Directory -Force -Path $models | Out-Null

# 国内可设 HF_ENDPOINT=https://hf-mirror.com 加速 HuggingFace 下载
$hf = if ($env:HF_ENDPOINT) { $env:HF_ENDPOINT } else { 'https://huggingface.co' }

# $minBytes：文件需达到的最小体积（避免半截下载被误判为已完成）
function Download([string]$url, [string]$dest, [long]$minBytes = 1000) {
    if (Test-Path $dest) {
        $sz = (Get-Item $dest).Length
        if ($sz -ge $minBytes) { Write-Output "skip (exists, $sz bytes): $dest"; return }
        Write-Output "re-download (incomplete $sz bytes): $dest"
    } else {
        Write-Output "download: $dest"
    }
    $tmp = "$dest.part"
    curl.exe -L --fail --retry 3 --retry-delay 5 -o $tmp $url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $url" }
    Move-Item -Force $tmp $dest
}

# 1. VAD (Silero v6)
$vadDir = Join-Path $models 'vad'
New-Item -ItemType Directory -Force -Path $vadDir | Out-Null
Download 'https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx' (Join-Path $vadDir 'silero_vad_v6.onnx')

# 2. KWS（唤醒词「松鼠」）
$kws = Join-Path $models 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2'
Download 'https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2' $kws

# 3. ASR（流式中英 zipformer）
$asr = Join-Path $models 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2'
Download 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2' $asr

# 4. sense-voice（打断后整句复核 / 英文长句 ASR）
$englishDir = Join-Path $models 'sherpa-onnx-sense-voice-2024-07-17'
New-Item -ItemType Directory -Force -Path $englishDir | Out-Null
$englishSource = 'https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07'
foreach ($asset in @(
    @('model.int8.onnx', 'model.int8.onnx', 'C71F0CE00BEC95B07744E116345E33D8CBBE08CEF896382CF907BF4B51A2CD51'),
    @('tokens.txt', 'sensevoice-tokens.txt', 'F449EB28DC567533D7FA59BE34E2ABCA8784F771850C78A47FB731A31429A1DC')
)) {
    $dest = Join-Path $englishDir $asset[1]
    if ((Test-Path -LiteralPath $dest) -and (Get-FileHash -LiteralPath $dest).Hash -eq $asset[2]) { continue }
    $part = "$dest.part"
    curl.exe -fsSL --retry 3 -o $part "$englishSource/$($asset[0])"
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $part).Hash -ne $asset[2]) { throw "Invalid model download: $dest" }
    Move-Item -Force -LiteralPath $part -Destination $dest
}
Download "$englishSource/LICENSE" (Join-Path $englishDir 'LICENSE')

# 5. LLM（Qwen3.5-4B，约 2.7GB）
$llmDir = Join-Path $models 'llm'
New-Item -ItemType Directory -Force -Path $llmDir | Out-Null
Download "$hf/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf" (Join-Path $llmDir 'Qwen3.5-4B-Q4_K_M.gguf') 2560000000

# 6. Qwen3-TTS 主干 + mmproj（声码器）
$ttsDir = Join-Path $models 'qwen3-tts'
New-Item -ItemType Directory -Force -Path $ttsDir | Out-Null
Download "$hf/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf" (Join-Path $ttsDir 'Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf') 900000000
# 官方 mmproj（446MB，不含参考编码器）。in-context 声音克隆需换成重转换的 632MB 版，见 README。
Download "$hf/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/main/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf" (Join-Path $ttsDir 'mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf') 400000000

# 解压 tar.bz2（KWS / ASR；Windows bsdtar 支持 bzip2）
foreach ($f in @($kws, $asr)) {
    $base = [System.IO.Path]::GetFileNameWithoutExtension([System.IO.Path]::GetFileNameWithoutExtension($f))
    $dir = Join-Path $models $base
    if (Test-Path $dir) {
        $count = @(Get-ChildItem -Recurse -File $dir -ErrorAction SilentlyContinue).Count
        if ($count -gt 2) { Write-Output "skip extract (exists): $dir"; continue }
    }
    Write-Output "extract: $f"
    tar -xjf $f -C $models
    if ($LASTEXITCODE -ne 0) { throw "extract failed: $f" }
}

Write-Output ""
Write-Output "=== MODELS DONE ==="
Write-Output "（tools/llama-server/、参考音色 wav、参考编码器版 mmproj 需按 README 单独准备）"
Get-ChildItem -Recurse -File $models | Measure-Object -Property Length -Sum | ForEach-Object { Write-Output ("Total: {0:N1} MB" -f ($_.Sum/1MB)) }
