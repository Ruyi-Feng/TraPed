[CmdletBinding()]
param(
    [ValidateSet("All", "Train", "Evaluate", "Summary")]
    [string]$Stage = "All",
    [int]$Epochs = 80,
    [int]$EarlyStoppingPatience = 20,
    [int]$BatchSize = 64,
    [int]$GradAccum = 1,
    [switch]$SkipTests,
    [switch]$Reevaluate
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$candidates = @($env:TRAPED_PYTHON, "C:\Users\User\.conda\envs\torch231\python.exe")
$python = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if (-not $python) { $python = (Get-Command python -ErrorAction Stop).Source }
$arguments = @(
    "-u", "-m", "trapred.exp.run_edgevtp_baseline", "--stage", $Stage,
    "--epochs", "$Epochs", "--patience", "$EarlyStoppingPatience",
    "--batch-size", "$BatchSize", "--grad-accum", "$GradAccum"
)
if ($SkipTests) { $arguments += "--skip-tests" }
if ($Reevaluate) { $arguments += "--reevaluate" }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "EdgeVTP baseline stopped (exit $LASTEXITCODE). See outputs\MultiSiteRenminluV4\edgevtp_baseline_logs. Repeat the same command to resume." }
