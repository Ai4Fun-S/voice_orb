# Download sherpa-onnx offline models into ./models (idempotent: skip existing)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root 'models'
New-Item -ItemType Directory -Force -Path $models | Out-Null

function Download([string]$url, [string]$dest) {
    if (Test-Path $dest) {
        $sz = (Get-Item $dest).Length
        if ($sz -gt 1000) { Write-Output "skip (exists, $sz bytes): $dest"; return }
    }
    Write-Output "download: $dest"
    curl.exe -L --fail --retry 3 --retry-delay 5 -o $dest $url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $url" }
}

# 1. VAD (Silero v6)
$vadDir = Join-Path $models 'vad'
New-Item -ItemType Directory -Force -Path $vadDir | Out-Null
Download 'https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx' (Join-Path $vadDir 'silero_vad_v6.onnx')

# 2. KWS (wake word)
$kws = Join-Path $models 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2'
Download 'https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2' $kws

# 3. ASR (streaming zipformer zh-en)
$asr = Join-Path $models 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2'
Download 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2' $asr

# English final-pass ASR. Verify before replacing any local asset.
$englishDir = Join-Path $models 'sherpa-onnx-sense-voice-2024-07-17'
New-Item -ItemType Directory -Force $englishDir | Out-Null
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

# 4. TTS (Kokoro multi-lang v1.0)
$tts = Join-Path $models 'kokoro-multi-lang-v1_0.tar.bz2'
Download 'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2' $tts

# Extract tar.bz2 (Windows bsdtar supports bzip2)
foreach ($f in @($kws, $asr, $tts)) {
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
Get-ChildItem -Recurse -File $models | Measure-Object -Property Length -Sum | ForEach-Object { Write-Output ("Total: {0:N1} MB" -f ($_.Sum/1MB)) }
