[CmdletBinding()]
param(
    [ValidateSet("cumulative6")]
    [string[]]$ProposedVariants = @("cumulative6"),
    [ValidateSet("transformer", "lstm", "cvae", "lanegcn", "hivt", "cv", "qcnet")]
    [string[]]$Baselines = @("transformer", "lstm", "cvae", "lanegcn", "hivt", "cv"),
    [ValidateSet("event", "window")]
    [string]$SelectionUnit = "event",
    [int]$EventGapSteps = 80,
    [int]$BatchSize = 16,
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$utf8 = New-Object System.Text.UTF8Encoding $false
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$repo = (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $repo
$pythonCandidates = @(@(
    $env:TRAPED_PYTHON,
    "C:\Users\User\.conda\envs\torch231\python.exe"
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) })
$python = if ($pythonCandidates.Count -gt 0) {
    $pythonCandidates[0]
} else {
    (Get-Command python -ErrorAction Stop).Source
}

$config = Join-Path $repo "configs\multisite_renminlu_v4_joint_prior.yaml"
$outputRoot = Join-Path $repo "outputs\MultiSiteRenminluV4"
$cacheMeta = Join-Path $outputRoot "cache\meta.json"
$resultDir = if ($OutputDir) {
    [System.IO.Path]::GetFullPath($OutputDir)
} else {
    Join-Path $outputRoot "merge_only_test"
}

if (-not (Test-Path -LiteralPath $cacheMeta -PathType Leaf)) {
    throw "Missing four-site 8s->6s cache: $cacheMeta"
}
if ($BatchSize -le 0) { throw "BatchSize must be positive." }
if ($EventGapSteps -lt 0) { throw "EventGapSteps must be non-negative." }

$proposedSpecs = @{
    cumulative6 = @{
        Name = "Ours-Top3Loss-K6"
        Path = Join-Path $outputRoot "top3loss-full-cumulative6\best_mat_cvae.pt"
    }
}
$baselineSpecs = @{
    qcnet = @{
        Name = "QCNet"
        Path = Join-Path $outputRoot "baseline-qcnet-8s6s\best_qcnet.pt"
    }
    transformer = @{
        Name = "Transformer"
        Path = Join-Path $outputRoot "baseline-transformer-8s6s-v2\best_transformer.pt"
    }
    lstm = @{
        Name = "LSTM"
        Path = Join-Path $outputRoot "baseline-lstm-8s6s-v2\best_lstm.pt"
    }
    cvae = @{
        Name = "CVAE"
        Path = Join-Path $outputRoot "baseline-cvae-8s6s-v2\best_cvae.pt"
    }
    lanegcn = @{
        Name = "LaneGCN"
        Path = Join-Path $outputRoot "baseline-lanegcn-8s6s\best_lanegcn.pt"
    }
    hivt = @{
        Name = "HiVT"
        Path = Join-Path $outputRoot "baseline-hivt-8s6s\best_hivt.pt"
    }
}

$arguments = @(
    "-u", "-m", "trapred.eval.evaluate_merge_only",
    "--config", $config,
    "--split", "test",
    "--selection-unit", $SelectionUnit,
    "--event-gap-steps", "$EventGapSteps",
    "--batch-size", "$BatchSize",
    "--attention-backend", "math",
    "--device", $Device,
    "--output-dir", $resultDir
)
$missing = @()
foreach ($variant in $ProposedVariants) {
    $spec = $proposedSpecs[$variant]
    if (-not (Test-Path -LiteralPath $spec.Path -PathType Leaf)) {
        $missing += $spec.Path
    } else {
        $arguments += @("--model", "$($spec.Name)=$($spec.Path)")
    }
}
foreach ($baseline in $Baselines) {
    if ($baseline -eq "cv") {
        $arguments += "--include-cv"
        continue
    }
    $spec = $baselineSpecs[$baseline]
    if (-not (Test-Path -LiteralPath $spec.Path -PathType Leaf)) {
        $missing += $spec.Path
    } else {
        $arguments += @("--model", "$($spec.Name)=$($spec.Path)")
    }
}
if ($missing.Count -gt 0) {
    throw "Missing checkpoint(s):`n  $($missing -join "`n  ")"
}
if ($ProposedVariants.Count -eq 0 -and $Baselines.Count -eq 0) {
    throw "Select at least one proposed variant or baseline."
}

New-Item -ItemType Directory -Force -Path $resultDir | Out-Null
$logPath = Join-Path $resultDir "merge_only_evaluation.log"
[System.IO.File]::WriteAllText($logPath, "", $utf8)
Write-Host "Evaluating geometry-confirmed merge cases from the test split..." -ForegroundColor Cyan
Write-Host "Output: $resultDir" -ForegroundColor Cyan
$previousPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $python @arguments 2>&1 | ForEach-Object {
        $line = if ($_ -is [System.Management.Automation.ErrorRecord]) {
            $_.Exception.Message
        } else { "$_" }
        Write-Host $line
        [System.IO.File]::AppendAllText(
            $logPath, ($line + [Environment]::NewLine), $utf8
        )
    }
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $previousPreference
}
if ($exitCode -ne 0) {
    throw "Merge-only evaluation failed with exit code $exitCode. See $logPath"
}

Write-Host "`nSummary: $(Join-Path $resultDir 'merge_only_summary.csv')" -ForegroundColor Green
Write-Host "Case manifest: $(Join-Path $resultDir 'merge_cases.csv')" -ForegroundColor Green
