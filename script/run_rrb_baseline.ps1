[CmdletBinding()]
param(
    [ValidateSet("Prepare", "Benchmark", "Train", "Evaluate", "Summary", "All")]
    [string]$Stage = "All",
    [string]$RunName = "baseline-rrb-8s6s-k2",
    [int]$BenchmarkSteps = 128,
    [switch]$SkipTests
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = "1"
$python = if ($env:TRAPED_PYTHON) { $env:TRAPED_PYTHON } else { "C:\Users\User\.conda\envs\torch231\python.exe" }
$arguments = @("-u", "-m", "trapred.exp.run_rrb_baseline", "--stage", $Stage,
               "--run-name", $RunName, "--benchmark-steps", "$BenchmarkSteps")
if ($SkipTests) { $arguments += "--skip-tests" }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "RRB baseline failed with exit code $LASTEXITCODE" }
