param(
    [switch]$NoBrowser,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found at $Python. Create it with: python -m venv .venv"
}

Write-Host "Starting Music Decode local studio at http://127.0.0.1:$Port ..." -ForegroundColor Cyan
$argsList = @("launch.py", "--port", "$Port")
if ($NoBrowser) {
    $argsList += "--no-browser"
}
& $Python @argsList
