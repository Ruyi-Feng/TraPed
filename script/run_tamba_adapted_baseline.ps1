[CmdletBinding()]
param(
    [ValidateSet("Check", "All", "Train", "Evaluate", "Summary")]
    [string]$Stage = "Train",
    [int]$Epochs = 50,
    [int]$EarlyStoppingPatience = 20,
    [int]$BatchSize = 4,
    [int]$GradAccum = 8,
    [switch]$SkipTests,
    [switch]$Reevaluate,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$candidates = @($env:TRAPED_PYTHON, "C:\Users\User\.conda\envs\torch231\python.exe")
$python = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if (-not $python) { $python = (Get-Command python -ErrorAction Stop).Source }
$arguments = @(
    "-u", "-m", "trapred.exp.run_tamba_adapted_baseline", "--stage", $Stage,
    "--epochs", "$Epochs", "--patience", "$EarlyStoppingPatience",
    "--batch-size", "$BatchSize", "--grad-accum", "$GradAccum"
)
if ($SkipTests) { $arguments += "--skip-tests" }
if ($Reevaluate) { $arguments += "--reevaluate" }
if ($DryRun) { $arguments += "--dry-run" }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Tamba-Adapted baseline stopped (exit $LASTEXITCODE). See outputs\MultiSiteRenminluV4\tamba_adapted_baseline_logs. Repeat the same command to resume." }
