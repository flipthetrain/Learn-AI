# Start the Learn-AI interactive curriculum (Windows PowerShell / PowerShell 7).
#   .\learn.ps1            continue where you left off
#   .\learn.ps1 --list     any learn.py option works (see --help)
# If scripts are blocked, run:  powershell -ExecutionPolicy Bypass -File .\learn.ps1
Set-Location -Path $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$check = "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
$candidates = @(
    @{ Exe = (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"); Args = @() },
    @{ Exe = "py"; Args = @("-3") },
    @{ Exe = "python"; Args = @() },
    @{ Exe = "python3"; Args = @() }
)

$py = $null
foreach ($c in $candidates) {
    if (-not (Get-Command $c.Exe -ErrorAction SilentlyContinue)) { continue }
    & $c.Exe @($c.Args + @("-c", $check)) *> $null
    if ($LASTEXITCODE -eq 0) { $py = $c; break }
}

if (-not $py) {
    Write-Host "Learn-AI needs Python 3.11 or newer."
    Write-Host "Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and run .\learn.ps1 again."
    exit 1
}

& $py.Exe @($py.Args + @("learn.py") + $args)
exit $LASTEXITCODE
