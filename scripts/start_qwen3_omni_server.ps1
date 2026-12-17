# Start llama-server with Qwen3-Omni-30B-A3B-Instruct (Thinker-only, Q4_K_M)
# and the Q8_0 audio mmproj on port 11435. Logs go to logs\llama-server-omni.log.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_qwen3_omni_server.ps1
#
# Before starting, unload Ollama models so Qwen3-Omni fits in the 32 GB host RAM:
#   ollama ps
#   ollama stop <model>
param(
    [string]$ModelDir = "D:\models\qwen3-omni",
    [int]$Port = 11435,
    [string]$LlamaServer = ""
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $repo "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logPath = Join-Path $logDir "llama-server-omni.log"

if (-not $LlamaServer) {
    $candidates = @(
        "D:\models\llama\llama-server.exe",
        (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\llama-server.exe")
    )
    $cmd = Get-Command llama-server -ErrorAction SilentlyContinue
    if ($cmd) { $candidates = @($cmd.Source) + $candidates }
    $LlamaServer = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $LlamaServer) {
    throw "llama-server.exe not found. Put it in D:\models\llama or on PATH."
}

$model = Join-Path $ModelDir "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf"
$mmproj = Join-Path $ModelDir "mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf"
foreach ($file in @($model, $mmproj)) {
    if (-not (Test-Path $file)) { throw "Missing model file: $file" }
}

# Already serving?
try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
    if ($health.status -eq "ok") {
        Write-Host "llama-server is already serving on port $Port."
        exit 0
    }
} catch { }

$arguments = @(
    "-m", $model,
    "--mmproj", $mmproj,
    "--host", "0.0.0.0",
    "--port", "$Port",
    "--ctx-size", "65536",
    "--cache-type-k", "q8_0",
    "--cache-type-v", "q8_0",
    "--flash-attn", "on",
    "--threads", "12",
    "--threads-batch", "12",
    "--jinja",
    "--no-warmup",
    # D: is a hard disk: mmap re-reads weights from disk on every token.
    # Load the weights into RAM once (load-mode none) and keep one slot.
    "--load-mode", "none",
    "--parallel", "1"
)
Write-Host "Starting llama-server on port $Port ..."
$proc = Start-Process -FilePath $LlamaServer -ArgumentList $arguments `
    -RedirectStandardOutput $logPath -RedirectStandardError "$logPath.err" `
    -WindowStyle Hidden -PassThru
Write-Host "PID $($proc.Id); log: $logPath"

$deadline = (Get-Date).AddSeconds(420)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 3
    if ($proc.HasExited) { throw "llama-server exited early; see $logPath.err" }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
        if ($health.status -eq "ok") {
            Write-Host "llama-server ready on http://127.0.0.1:$Port (PID $($proc.Id))."
            exit 0
        }
    } catch { }
}
throw "llama-server did not become ready within 420 s; see $logPath.err"
