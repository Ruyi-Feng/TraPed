[CmdletBinding()]
param(
    [ValidateSet("Screen", "Train", "Evaluate", "All")]
    [string]$Stage = "All",
    [string]$RunName = "baseline-rrb-adapted-wide-k2"
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = "1"
$python = if ($env:TRAPED_PYTHON) { $env:TRAPED_PYTHON } else { "C:\Users\User\.conda\envs\torch231\python.exe" }
& $python -u -m trapred.exp.run_rrb_adapted --stage $Stage --run-name $RunName
if ($LASTEXITCODE -ne 0) { throw "Adapted RRB failed with exit code $LASTEXITCODE" }
