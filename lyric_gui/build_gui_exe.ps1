param(
    [string]$IconPath = ""
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$sourceScript = Join-Path $PSScriptRoot "start_gui.ps1"
$outExe = Join-Path $PSScriptRoot "LyricGUI.exe"

if (-not (Test-Path $sourceScript)) {
    throw "Brak start_gui.ps1"
}

if (-not (Get-Module -ListAvailable -Name ps2exe)) {
    Write-Host "[build_gui_exe] Instaluje modul ps2exe (CurrentUser)..." -ForegroundColor Cyan
    Install-Module -Name ps2exe -Scope CurrentUser -Force -AllowClobber
}

Import-Module ps2exe -Force

$params = @{
    inputFile = $sourceScript
    outputFile = $outExe
    noConsole = $false
    title = "Lyric GUI"
    product = "Lyric GUI"
    company = "Local"
    version = "1.0.0"
}

if ($IconPath -and (Test-Path $IconPath)) {
    $params["iconFile"] = (Resolve-Path $IconPath).Path
}

Write-Host "[build_gui_exe] Buduje plik EXE..." -ForegroundColor Cyan
Invoke-ps2exe @params
Write-Host "[build_gui_exe] Gotowe: $outExe" -ForegroundColor Green
