$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$sourceScript = Join-Path $PSScriptRoot "run_gui_direct.ps1"
$outExe = Join-Path $PSScriptRoot "LyricGUI_Launcher.exe"
$iconPath = Join-Path $PSScriptRoot "LyricGUI.ico"

if (-not (Test-Path $sourceScript)) {
    throw "Brak pliku launchera: $sourceScript"
}

# Tworzy prosta ikone .ico, jesli jeszcze nie istnieje.
if (-not (Test-Path $iconPath)) {
    Add-Type -AssemblyName System.Drawing
    $bmp = New-Object System.Drawing.Bitmap 256, 256
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
    $g.Clear([System.Drawing.Color]::FromArgb(22, 18, 35))

    $brush1 = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 255, 200, 87))
    $brush2 = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 94, 230, 200))
    $fontBig = New-Object System.Drawing.Font("Segoe UI", 120, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
    $fontSmall = New-Object System.Drawing.Font("Segoe UI", 28, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)

    $sfCenter = New-Object System.Drawing.StringFormat
    $sfCenter.Alignment = [System.Drawing.StringAlignment]::Center
    $sfCenter.LineAlignment = [System.Drawing.StringAlignment]::Center

    $g.DrawString("L", $fontBig, $brush1, [System.Drawing.RectangleF]::new(0, -10, 256, 180), $sfCenter)
    $g.DrawString("GUI", $fontSmall, $brush2, [System.Drawing.RectangleF]::new(0, 160, 256, 80), $sfCenter)

    $icon = [System.Drawing.Icon]::FromHandle($bmp.GetHicon())
    $fs = [System.IO.File]::Open($iconPath, [System.IO.FileMode]::Create)
    $icon.Save($fs)
    $fs.Close()

    $g.Dispose()
    $bmp.Dispose()
    $fontBig.Dispose()
    $fontSmall.Dispose()
    $brush1.Dispose()
    $brush2.Dispose()
}

if (-not (Get-Module -ListAvailable -Name ps2exe)) {
    Install-Module -Name ps2exe -Scope CurrentUser -Force -AllowClobber
}
Import-Module ps2exe -Force

Invoke-ps2exe -inputFile $sourceScript -outputFile $outExe -iconFile $iconPath -title "Lyric GUI Launcher" -product "Lyric GUI" -company "Local" -version "1.0.0"

Write-Host "Gotowe: $outExe" -ForegroundColor Green
