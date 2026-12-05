# Boot RE:HEAR on Windows (PowerShell): checks, sync deps, start uvicorn.
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$HostAddr = if ($env:HOST) { $env:HOST } else { "127.0.0.1" }
$Port = if ($env:PORT) { $env:PORT } else { "8001" }
$SkipSync = if ($env:SKIP_SYNC) { $env:SKIP_SYNC } else { "0" }

function Write-Red([string]$Msg) { Write-Host $Msg -ForegroundColor Red }
function Write-Yel([string]$Msg) { Write-Host $Msg -ForegroundColor Yellow }
function Write-Ok([string]$Msg) { Write-Host $Msg -ForegroundColor Green }

$fail = $false

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Red "Brak uv. Zainstaluj: powershell -ExecutionPolicy ByPass -c `"irm https://astral.sh/uv/install.ps1 | iex`""
    $fail = $true
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Red "Brak ffmpeg w PATH. Windows: winget install ffmpeg   albo   choco install ffmpeg"
    $fail = $true
}

if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
        Write-Yel "Utworzono .env z .env.example — wstaw swoj HF_TOKEN=hf_..."
    } else {
        Write-Red "Brak .env i .env.example"
        $fail = $true
    }
}

if (Test-Path ".env") {
    $envText = Get-Content ".env" -Raw
    if ($envText -notmatch '(?m)^HF_TOKEN=hf_') {
        Write-Yel "Uwaga: w .env nie wyglada na ustawiony HF_TOKEN (hf_...). Diarizacja padnie bez niego."
    }
}

if ($fail) {
    Write-Red "Popraw powyzsze i odpal ponownie: .\scripts\dev.ps1"
    exit 1
}

if ($SkipSync -ne "1") {
    Write-Ok "uv sync (pierwszy raz: torch ~0.5-1 GB, cierpliwosci)..."
    uv sync --python 3.10
} else {
    Write-Yel "SKIP_SYNC=1 — pomijam uv sync"
}

Write-Ok "UI: http://${HostAddr}:${Port}/"
Write-Ok "Health: curl http://${HostAddr}:${Port}/health"
uv run uvicorn app.main:app --host $HostAddr --port $Port --reload
