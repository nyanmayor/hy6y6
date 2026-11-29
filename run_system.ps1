# CardioGuard CDSS PowerShell Launcher
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Starting CardioGuard CDSS Clinical Web Server..." -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$pythonExe = "C:\temp\pyembed\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
}

Set-Location $PSScriptRoot
Start-Process "http://localhost:8080/"
& $pythonExe "$PSScriptRoot\clinical_api_server.py" 8080

