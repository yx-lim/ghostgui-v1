param(
    # Claude/Gemini Motion Assistant and command bar
    [switch]$WithAI,
    # ghostgui-mcp server
    [switch]$WithAgent
)

$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

if (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonExe = "py"
    $PythonArgs = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonExe = "python"
    $PythonArgs = @()
} else {
    Write-Error "Python was not found. Install Python 3.10 or newer and re-run this script."
}

if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv..."
    & $PythonExe @PythonArgs -m venv .venv
} else {
    Write-Host "Reusing existing .venv."
}

. ".\.venv\Scripts\Activate.ps1"

python -m pip install --upgrade pip setuptools wheel
$Extras = @()
if ($WithAI) { $Extras += "ai" }
if ($WithAgent) { $Extras += "agent" }
$PackageSpec = "."
if ($Extras.Count -gt 0) { $PackageSpec = ".[" + ($Extras -join ",") + "]" }
python -m pip install -e $PackageSpec

Write-Host ""
Write-Host "GhostGUI installed successfully."
Write-Host "Run it with:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  ghostgui"
Write-Host ""
Write-Host "Or use:"
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts/run_windows.ps1"
