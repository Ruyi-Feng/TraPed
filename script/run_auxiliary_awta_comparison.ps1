[CmdletBinding()]
param(
    [ValidateSet("All", "Train", "Evaluate", "Summary")]
    [string]$Stage = "All",
    [ValidateSet("top3", "awta", "wta")]
    [string[]]$Methods = @("top3", "awta"),
    [ValidateSet(6, 15)] [int]$Modes = 6,
    [int[]]$Seeds = @(42),
    [int]$Epochs = 70,
    [double]$AuxWeight = 0.25,
    [double]$Temperature = 8.0,
    [double]$Decay = 0.834,
    [double]$MinTemperature = 0.001,
    [string]$Prefix = "auxcompare-v1",
    [ValidateSet("auto", "math")]
    [string]$AttentionBackend,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = $env:TRAPED_PYTHON
if (-not $python) { $python = "C:\Users\User\.conda\envs\torch231\python.exe" }
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python).Source }
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$invariant = [System.Globalization.CultureInfo]::InvariantCulture
$arguments = @(
    "-m", "trapred.exp.compare_auxiliary_supervision", "--stage", $Stage.ToLowerInvariant(),
    "--modes", "$Modes", "--epochs", "$Epochs", "--prefix", $Prefix,
    "--aux-weight", $AuxWeight.ToString($invariant),
    "--temperature", $Temperature.ToString($invariant),
    "--decay", $Decay.ToString($invariant),
    "--min-temperature", $MinTemperature.ToString($invariant),
    "--methods"
) + $Methods + @("--seeds") + @($Seeds | ForEach-Object { "$_" })
if ($DryRun) { $arguments += "--dry-run" }
if ($AttentionBackend) { $arguments += @("--attention-backend", $AttentionBackend) }
& $python -u @arguments
if ($LASTEXITCODE -ne 0) { throw "Auxiliary-supervision comparison failed with exit code $LASTEXITCODE" }
