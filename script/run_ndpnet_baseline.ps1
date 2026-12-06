[CmdletBinding()]
param(
    [ValidateSet("All", "Train", "Evaluate", "Summary", "Benchmark")]
    [string]$Stage = "All",
    [int]$Epochs = 64,
    [int]$EarlyStoppingPatience = 20,
    [int]$BatchSize = 8,
    [int]$GradAccum = 4,
    [switch]$SkipTests,
    [switch]$Reevaluate
)

$ErrorActionPreference = "Stop"
$repo = (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $repo
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$candidates = @($env:TRAPED_PYTHON, "C:\Users\User\.conda\envs\torch231\python.exe")
$python = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if (-not $python) { $python = (Get-Command python -ErrorAction Stop).Source }
$arguments = @(
    "-u", "-m", "trapred.exp.run_ndpnet_baseline", "--stage", $Stage,
    "--epochs", "$Epochs", "--patience", "$EarlyStoppingPatience",
    "--batch-size", "$BatchSize", "--grad-accum", "$GradAccum"
)
if ($SkipTests) { $arguments += "--skip-tests" }
if ($Reevaluate) { $arguments += "--reevaluate" }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "NDPNet baseline stopped (exit $LASTEXITCODE). See outputs\MultiSiteRenminluV4\ndpnet_baseline_logs. Run the same command to resume." }
