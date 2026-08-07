param(
    [switch]$SkipDeps,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

function Write-Step([string]$msg) {
    Write-Host "[start_gui] $msg" -ForegroundColor Cyan
}

function Stop-Port5000Server {
    $conn = Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue
    if (-not $conn) { return }

    try {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$($conn.OwningProcess)"
        $cmd = $proc.CommandLine
    } catch {
        $cmd = ""
    }

    if ($cmd -match "gui\.py" -or $cmd -match "gui_fixed\.py") {
        Write-Step "Zatrzymuje stary serwer GUI na porcie 5000 (PID $($conn.OwningProcess))"
        Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 400
    }
}

function Ensure-Venv {
    if (Test-Path ".venv/Scripts/python.exe") { return }

    Write-Step "Tworze lokalne srodowisko .venv"
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        python -m venv .venv
    } else {
        throw "Nie znaleziono polecenia py ani python. Zainstaluj Python 3.11+ i uruchom ponownie."
    }
}

function Ensure-Deps {
    if ($SkipDeps) { return }

    $py = ".venv/Scripts/python.exe"
    $ok = $false
    try {
        & $py -c "import flask, faster_whisper" *> $null
        $ok = $true
    } catch {
        $ok = $false
    }

    if (-not $ok) {
        Write-Step "Instaluje wymagane pakiety (flask, faster-whisper)"
        & $py -m pip install --upgrade pip
        & $py -m pip install flask faster-whisper
    }
}

Ensure-Venv
Ensure-Deps
Stop-Port5000Server

$pythonExe = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:5000/" | Out-Null
}

Write-Step "Uruchamiam GUI z aktualnego pliku gui.py"
& $pythonExe "$PSScriptRoot/gui.py"
