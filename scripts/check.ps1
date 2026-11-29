# 桌面语音球 · 环境/模块自检（M0 交付物 + 全模块验证入口）
# 用法：  powershell -ExecutionPolicy Bypass -File scripts/check.ps1
# 退出码：0 = 全部通过；非 0 = 有缺失/失败
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root 'models'
$fail = @()

function Check([string]$name, [bool]$ok, [string]$detail) {
    if ($ok) { Write-Host "[OK]   $name" -ForegroundColor Green }
    else     { Write-Host "[MISS] $name  ->  $detail" -ForegroundColor Red; $script:fail += $name }
}

Write-Host "`n=== 1. 软件前置 ===" -ForegroundColor Cyan

# Rust 工具链（含 PATH 检查）
$cargo = Get-Command cargo -ErrorAction SilentlyContinue
$rustc = Get-Command rustc -ErrorAction SilentlyContinue
if ($cargo -and $rustc) {
    Check "cargo/rustc" $true "cargo $(& cargo --version 2>$null)"
} else {
    Check "cargo/rustc" $false "未找到 cargo/rustc。请把 `"$env:USERPROFILE\.cargo\bin`" 加入 PATH，或重开终端"
}

Check "Node.js / npm" ([bool](Get-Command node -ErrorAction SilentlyContinue) -and [bool](Get-Command npm.cmd -ErrorAction SilentlyContinue)) "前端构建需要 Node.js 与 npm"
Check "llama-server" (Test-Path (Join-Path $root 'tools/llama-server/llama-server.exe') -PathType Leaf) "缺少桌面本地推理服务"

$tar = Get-Command tar -ErrorAction SilentlyContinue
Check "tar" ($null -ne $tar) "解压 .tar.bz2 用"

Write-Host "`n=== 2. sherpa-onnx 模型文件 ===" -ForegroundColor Cyan

$modelChecks = @(
    @{ name = 'VAD  (silero)';      path = 'vad/silero_vad_v6.onnx' },
    @{ name = 'KWS  (encoder)'; path = 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/encoder-epoch-99-avg-1-chunk-16-left-64.onnx' },
    @{ name = 'KWS  (decoder)'; path = 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/decoder-epoch-99-avg-1-chunk-16-left-64.onnx' },
    @{ name = 'KWS  (joiner)';  path = 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/joiner-epoch-99-avg-1-chunk-16-left-64.onnx' },
    @{ name = 'KWS  (keywords.txt)'; path = 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/keywords.txt' },
    @{ name = 'ASR  (encoder)';   path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/encoder-epoch-99-avg-1.onnx' },
    @{ name = 'ASR  (decoder)';   path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/decoder-epoch-99-avg-1.onnx' },
    @{ name = 'ASR  (joiner)';    path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/joiner-epoch-99-avg-1.onnx' },
    @{ name = 'ASR  (bpe.vocab)'; path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/bpe.vocab' },
    @{ name = 'KWS tokens'; path = 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/tokens.txt' },
    @{ name = 'ASR tokens'; path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tokens.txt' },
    @{ name = 'LLM (Qwen3.5)'; path = 'llm/Qwen3.5-4B-Q4_K_M.gguf' },
    @{ name = 'TTS (Qwen3)'; path = 'qwen3-tts/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf' },
    @{ name = 'TTS mmproj'; path = 'qwen3-tts/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf' },
    @{ name = 'TTS speaker'; path = 'qwen3-tts/female_best_1.wav' }
)
foreach ($m in $modelChecks) {
    $p = Join-Path $models $m.path
    if (Test-Path $p) {
        $sz = (Get-Item $p).Length
        Check $m.name ($sz -gt 0) "size=$sz"
    } else {
        Check $m.name $false "缺少文件: $m.path"
    }
}

Write-Host ""
if ($fail.Count -eq 0) {
    Write-Host "=== 全部通过 ===" -ForegroundColor Green
    exit 0
} else {
    Write-Host "=== 缺失/失败项 ($($fail.Count)) ===" -ForegroundColor Red
    $fail | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}
