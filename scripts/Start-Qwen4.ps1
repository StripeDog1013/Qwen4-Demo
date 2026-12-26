param(
    [string]$Device,
    [string]$ServerPath = "$env:LOCALAPPDATA\Programs\llama.cpp\b13368\llama-server.exe",
    [string]$ModelDir = "$HOME\Models\Qwen4-35B-A3B-GGUF"
)

$ErrorActionPreference = 'Stop'
$shards = 1..3 | ForEach-Object {
    Join-Path $ModelDir ("Qwen4-35B-A3B-Q4_K_M-{0:D5}-of-00003.gguf" -f $_)
}
$projector = Join-Path $ModelDir 'mmproj-Qwen4-35B-A3B-Q8_0.gguf'
foreach ($file in @($ServerPath, $projector) + $shards) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Missing file: $file. See README.md for Windows setup."
    }
}

$serverArgs = @(
    '--model', $shards[0], '--mmproj', $projector,
    '--alias', 'qwen4', '--host', '127.0.0.1', '--port', '8080',
    '--cors-origins', 'localhost',
    '--jinja', '--ctx-size', '8192', '--parallel', '1',
    '--gpu-layers', 'auto', '--sleep-idle-seconds', '300'
)
if ($Device) {
    $serverArgs += @('--device', $Device)
}

& $ServerPath @serverArgs
if ($LASTEXITCODE -ne 0) {
    throw "llama-server exited with code $LASTEXITCODE"
}
