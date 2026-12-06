[CmdletBinding()]
param(
    [ValidateSet("transformer", "lstm", "cvae", "cv", "lanegcn", "hivt", "qcnet", "ndpnet", "rrb", "rrb_adapted")]
    [string[]]$Models = @("transformer", "lstm", "cvae", "cv", "lanegcn", "hivt", "qcnet"),
    [int]$Epochs = 0,
    [switch]$EvaluateOnly,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
if (($Models -contains "rrb" -or $Models -contains "rrb_adapted") -and $Epochs -gt 0 -and $Epochs -ne 50) {
    throw "RRB retains the paper's fixed 50-epoch schedule. Use -Epochs 50 or omit -Epochs."
}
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
if ($pythonCandidates.Count -gt 0) {
    $python = $pythonCandidates[0]
} else {
    $python = (Get-Command python -ErrorAction Stop).Source
}

$config = Join-Path $repo "configs\multisite_renminlu_v4_joint_prior.yaml"
$outputRoot = Join-Path $repo "outputs\MultiSiteRenminluV4"
$cacheMeta = Join-Path $outputRoot "cache\meta.json"
$logRoot = Join-Path $outputRoot "baseline_logs_8s6s"
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

function Invoke-PythonStep {
    param(
        [Parameter(Mandatory)] [string]$Name,
        [Parameter(Mandatory)] [string[]]$Arguments
    )
    $logPath = Join-Path $logRoot ($Name + ".log")
    Write-Host "`n[$Name] $python $($Arguments -join ' ')" -ForegroundColor Cyan
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $python -u @Arguments 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                $line = $_.Exception.Message
            } else {
                $line = "$_"
            }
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
        throw "$Name failed with exit code $exitCode. See $logPath"
    }
}

if (-not (Test-Path -LiteralPath $cacheMeta)) {
    throw "Missing 8s-6s four-site cache. Run .\script\run_renminlu_v4_joint_prior.ps1 -Stage Prepare first."
}

Invoke-PythonStep "00-cache-check" @(
    "-c",
    "import json; from pathlib import Path; p=Path(r'$cacheMeta'); m=json.loads(p.read_text(encoding='utf-8')); assert m.get('cache_version')==3, m.get('cache_version'); assert m.get('t_in')==80, m.get('t_in'); assert m.get('t_out')==60, m.get('t_out'); assert m.get('configured_sites')==['ExpresswayA','FreewayD','FreewayC','Renminlu'], m.get('configured_sites'); print('cache OK:', m['n'], 'windows,', m['t_in'], 'history steps,', m['t_out'], 'future steps')"
)

if (-not $SkipTests) {
    $testTemp = Join-Path $outputRoot "baseline_pytest_tmp"
    Invoke-PythonStep "01-baseline-tests" @(
        "-m", "pytest", "tests\test_baselines.py", "-q",
        "--basetemp", $testTemp, "-p", "no:cacheprovider"
    )
}

$specs = @{
    # The generic 8s->6s models use a lower learning rate, longer warmup and
    # effective batch 32.  The v2 run names deliberately cannot resume the
    # earlier lr=1e-3 optimizer state that collapsed to the CV anchor.
    transformer = @{ Run="baseline-transformer-8s6s-v2"; Batch=4; Accum=8; Epochs=40; Lr="0.0002"; Warmup=5; Clip="0.5"; StableLoss=$true }
    lstm        = @{ Run="baseline-lstm-8s6s-v2"; Batch=8; Accum=4; Epochs=35; Lr="0.0003"; Warmup=4; Clip="0.5"; StableLoss=$true }
    cvae        = @{ Run="baseline-cvae-8s6s-v2"; Batch=8; Accum=4; Epochs=40; Lr="0.0002"; Warmup=5; Clip="0.5"; StableLoss=$true }
    # LaneGCN and HiVT retain their native objectives and optimization recipes.
    lanegcn     = @{ Run="baseline-lanegcn-8s6s"; Batch=4; Accum=8; Epochs=36; Lr="0.001"; Warmup=0; Clip="1.0"; StableLoss=$false }
    hivt        = @{ Run="baseline-hivt-8s6s"; Batch=4; Accum=8; Epochs=64; Lr="0.0005"; Warmup=0; Clip="1.0"; StableLoss=$false }
}

foreach ($arch in $Models) {
    if ($arch -in @("qcnet", "ndpnet", "rrb", "rrb_adapted")) {
        continue
    }
    if ($arch -eq "cv") {
        continue
    }
    $spec = $specs[$arch]
    $checkpoint = Join-Path $outputRoot "$($spec.Run)\best_$arch.pt"
    if (-not $EvaluateOnly) {
        $modelEpochs = if ($Epochs -gt 0) { $Epochs } else { $spec.Epochs }
        $heads = if ($arch -eq "hivt") { "8" } else { "4" }
        $temporalLayers = if ($arch -eq "hivt") { "4" } else { "2" }
        $socialLayers = if ($arch -eq "hivt") { "3" } else { "2" }
        $trainArgs = @(
            "-m", "trapred.train", "--config", $config,
            "--arch", $arch, "--run-name", $spec.Run,
            "--epochs", "$modelEpochs", "--resume",
            "--batch-size", "$($spec.Batch)", "--grad-accum", "$($spec.Accum)",
            "--num-workers", "0", "--amp", "--amp-dtype", "auto",
            "--attention-backend", "auto",
            "--lr", $spec.Lr, "--warmup-epochs", "$($spec.Warmup)", "--grad-clip", $spec.Clip,
            "--early-stopping-patience", "8",
            "--d-model", "128", "--nhead", $heads,
            "--temporal-layers", $temporalLayers, "--social-layers", $socialLayers,
            "--decoder-layers", "1", "--map-layers", "2",
            "--n-modes", "6", "--latent-dim", "16", "--dropout", "0.10",
            "--no-structured-intent",
            "--physics-weight", "0.0", "--map-constraint-weight", "0.0",
            "--intent-weight", "0.0", "--style-weight", "0.0",
            "--hypothesis-weight", "0.0", "--structured-diversity-weight", "0.0",
            "--checkpoint-metric", "reliable"
        )
        if ($spec.StableLoss) {
            $trainArgs += @(
                "--endpoint-weight", "2.0", "--regression-weight", "1.0",
                "--winner-fde-weight", "0.5",
                "--diversity-weight", "0.05", "--lateral-diversity-weight", "0.01",
                "--soft-cls-temp", "1.0", "--cls-weight", "0.5",
                "--confidence-regret-weight", "0.10"
            )
        }
        if ($arch -eq "cvae") {
            $trainArgs += @(
                "--kl-weight", "0.01", "--kl-free-bits", "0.02",
                "--kl-warmup-epochs", "5"
            )
        } else {
            $trainArgs += @("--kl-weight", "0.0", "--kl-free-bits", "0.0")
        }
        Invoke-PythonStep "10-train-$arch" $trainArgs
    }
    if (-not (Test-Path -LiteralPath $checkpoint)) {
        throw "Missing checkpoint for $arch`: $checkpoint"
    }
    foreach ($split in @("val", "test")) {
        Invoke-PythonStep "20-$arch-$split" @(
            "-m", "trapred.evaluate", "--config", $config,
            "--arch", $arch, "--run-name", $spec.Run,
            "--split", $split, "--batch-size", "$($spec.Batch)",
            "--attention-backend", "math"
        )
    }
}

if ($Models -contains "cv") {
    foreach ($split in @("val", "test")) {
        $cvOutput = Join-Path $outputRoot "metrics_$($split)_cv.json"
        Invoke-PythonStep "20-cv-$split" @(
            "-m", "trapred.eval.evaluate_cv", "--config", $config,
            "--split", $split, "--batch-size", "64", "--output", $cvOutput
        )
    }
}

if ($Models -contains "ndpnet") {
    $ndpnetArgs = @("-m", "trapred.exp.run_ndpnet_baseline")
    if ($EvaluateOnly) { $ndpnetArgs += @("--stage", "Evaluate") }
    if ($Epochs -gt 0) { $ndpnetArgs += @("--epochs", "$Epochs") }
    if ($SkipTests) { $ndpnetArgs += "--skip-tests" }
    Invoke-PythonStep "10-ndpnet-three-scenarios" $ndpnetArgs
}

if ($Models -contains "qcnet") {
    $qcnetArgs = @("-m", "trapred.exp.run_qcnet_baseline")
    if ($EvaluateOnly) { $qcnetArgs += @("--stage", "Evaluate") }
    if ($Epochs -gt 0) { $qcnetArgs += @("--epochs", "$Epochs") }
    if ($SkipTests) { $qcnetArgs += "--skip-tests" }
    Invoke-PythonStep "10-qcnet-three-scenarios" $qcnetArgs
}

if ($Models -contains "rrb") {
    $rrbArgs = @("-m", "trapred.exp.run_rrb_baseline")
    if ($EvaluateOnly) { $rrbArgs += @("--stage", "Evaluate") }
    if ($SkipTests) { $rrbArgs += "--skip-tests" }
    Invoke-PythonStep "10-rrb-three-scenarios" $rrbArgs
}

if ($Models -contains "rrb_adapted") {
    $adaptedArgs = @("-m", "trapred.exp.run_rrb_adapted")
    if ($EvaluateOnly) { $adaptedArgs += @("--stage", "Evaluate") }
    Invoke-PythonStep "10-rrb-adapted-three-scenarios" $adaptedArgs
}

Invoke-PythonStep "30-summary" @(
    "-m", "trapred.eval.summarize_8s6s_baselines", "--root", $outputRoot
)
Write-Host "`nBaseline results: $outputRoot\baseline_8s6s_summary.csv" -ForegroundColor Green
Write-Host "Per-site results: $outputRoot\baseline_8s6s_by_site.csv" -ForegroundColor Green
