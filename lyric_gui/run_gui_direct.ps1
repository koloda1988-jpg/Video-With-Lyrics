$ErrorActionPreference = "Stop"

$exePath = [System.Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
$exeDir = [System.IO.Path]::GetDirectoryName($exePath)

$candidates = @(
    $PSScriptRoot,
    $exeDir,
    (Join-Path $exeDir "lyric_gui")
)

$baseDir = $null
foreach ($cand in $candidates) {
    if ($cand -and (Test-Path (Join-Path $cand "gui.py"))) {
        $baseDir = $cand
        break
    }
}

if (-not $baseDir) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        "Nie znaleziono katalogu aplikacji z plikiem gui.py.`nSprawdzone lokalizacje:`n$($candidates -join "`n")",
        "Lyric GUI Launcher",
        [System.Windows.MessageBoxButton]::OK,
        [System.Windows.MessageBoxImage]::Error
    ) | Out-Null
    exit 1
}

Set-Location $baseDir

$python = Join-Path $baseDir ".venv\Scripts\python.exe"
$gui = Join-Path $baseDir "gui.py"
if (-not (Test-Path $gui)) {
    $gui = Join-Path $baseDir "gui_fixed.py"
}

$logPath = Join-Path $baseDir "launcher_error.log"

if (-not (Test-Path $python)) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        "Brak interpretera Python w .venv:`n$python`n`nUruchom najpierw start_gui.ps1, aby utworzyc srodowisko.",
        "Lyric GUI Launcher",
        [System.Windows.MessageBoxButton]::OK,
        [System.Windows.MessageBoxImage]::Error
    ) | Out-Null
    exit 1
}
if (-not (Test-Path $gui)) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        "Brak pliku GUI (gui.py lub gui_fixed.py) w:`n$baseDir",
        "Lyric GUI Launcher",
        [System.Windows.MessageBoxButton]::OK,
        [System.Windows.MessageBoxImage]::Error
    ) | Out-Null
    exit 1
}

try {
    $p = Start-Process -FilePath $python -ArgumentList @($gui) -WorkingDirectory $baseDir -PassThru -WindowStyle Normal
    $exitedEarly = $false
    try {
        Wait-Process -Id $p.Id -Timeout 2 -ErrorAction Stop
        $exitedEarly = $true
    } catch {
        $exitedEarly = $false
    }

    if ($exitedEarly) {
        "[$(Get-Date -Format s)] GUI process exited early. baseDir=$baseDir gui=$gui" | Out-File -FilePath $logPath -Encoding utf8 -Append
        Add-Type -AssemblyName PresentationFramework
        [System.Windows.MessageBox]::Show(
            "Aplikacja zamknela sie zaraz po starcie.`nSprawdz log: $logPath`nNajczesciej pomaga uruchomienie start_gui.ps1 (instalacja zaleznosci).",
            "Lyric GUI Launcher",
            [System.Windows.MessageBoxButton]::OK,
            [System.Windows.MessageBoxImage]::Warning
        ) | Out-Null
        exit 1
    }
}
catch {
    $_.Exception.Message | Out-File -FilePath $logPath -Encoding utf8 -Append
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        "Nie udalo sie uruchomic GUI.`nSzczegoly zapisano w: $logPath",
        "Lyric GUI Launcher",
        [System.Windows.MessageBoxButton]::OK,
        [System.Windows.MessageBoxImage]::Error
    ) | Out-Null
    exit 1
}
