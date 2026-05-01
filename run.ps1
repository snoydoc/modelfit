# run.ps1 -- Modelfit launcher for Windows
# Usage: .\run.ps1 [novice|expert|single|report|contribute]
# Example: .\run.ps1 single --model qwen3:4b --preset coding

param(
    [Parameter(Position=0)] [string]$Command  = "novice",
    [Parameter(Position=1)] [string]$Model    = "",
    [Parameter(Position=2)] [string]$Preset   = "quick",
    [Parameter(Position=3)] [int]   $Runs     = 3
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

# Check Python
$py = $null
foreach ($candidate in @("python", "python3", "py")) {
    try {
        $ver = & $candidate --version 2>&1
        if ($ver -match "Python 3\.1[1-9]|Python 3\.[2-9][0-9]") {
            $py = $candidate; break
        }
    } catch {}
}
if (-not $py) {
    Write-Host "ERROR: Python 3.11+ not found in PATH." -ForegroundColor Red
    Write-Host "Download from https://python.org" -ForegroundColor Yellow
    exit 1
}

# Check Ollama
try {
    $olVer = & ollama --version 2>&1
} catch {
    Write-Host "ERROR: Ollama not found in PATH." -ForegroundColor Red
    Write-Host "Download from https://ollama.com/download" -ForegroundColor Yellow
    exit 1
}

# Build args
$cliArgs = @($Command)
if ($Command -eq "single") {
    if (-not $Model) {
        Write-Host "ERROR: --model required for single mode." -ForegroundColor Red
        Write-Host "Example: .\run.ps1 single qwen3:4b" -ForegroundColor Yellow
        exit 1
    }
    $cliArgs += "--model", $Model, "--preset", $Preset, "--runs", $Runs
} elseif ($Command -eq "report") {
    $cliArgs += "--last"
}

Write-Host "Modelfit -- $Command" -ForegroundColor Cyan
Set-Location $Root
& $py cli.py @cliArgs
