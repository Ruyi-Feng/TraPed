[CmdletBinding()]
param(
    [ValidateSet("All", "Train", "Evaluate", "Summary")]
    [string]$Stage = "All",
    [ValidateSet(
        "no_map", "no_social_context", "no_cv_anchor",
        "no_cumulative_residual", "simple_scorer",
        "all_candidates", "no_oracle_top3"
    )]
    [string[]]$Variants = @(
        "no_map", "no_social_context", "no_cv_anchor",
        "no_cumulative_residual", "simple_scorer",
        "all_candidates", "no_oracle_top3"
    ),
    [int]$Epochs = 70,
    [int]$EarlyStoppingPatience = 20,
    [switch]$ForceFresh,
    [switch]$SkipTests,
    [switch]$Reevaluate
)

$ErrorActionPreference = "Stop"
$utf8 = New-Object System.Text.UTF8Encoding $false
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$repo = Split-Path -Parent $PSScriptRoot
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
$referenceRun = "top3loss-full-cumulative6"
$referenceSignature = "simplified-cumulative-oracle-top3-v2|modes=6|top3=0.25|seed=42"
$experimentId = "formal-k6-cumulative-no-latent-v1"
$prefix = "k6-formal-ablation"
$logRoot = Join-Path $outputRoot "k6_formal_ablation_logs"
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
        throw "$Name failed with exit code $exitCode. See $logPath"
    }
}

function Test-ValidJsonFile {
    param([Parameter(Mandatory)] [string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try {
        $content = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
        return (
            $null -ne $content.minADE -and $null -ne $content.minFDE -and
            $null -ne $content.mlADE -and $null -ne $content.mlFDE
        )
    } catch {
        return $false
    }
}

function Invoke-EvaluationStep {
    param(
        [Parameter(Mandatory)] [string]$Name,
        [Parameter(Mandatory)] [string]$RunName,
        [Parameter(Mandatory)] [ValidateSet("val", "test")] [string]$Split
    )
    $attempts = @(
        @{ Batch = 4; DisableFastPath = $false },
        @{ Batch = 2; DisableFastPath = $true },
        @{ Batch = 1; DisableFastPath = $true }
    )
    for ($attempt = 0; $attempt -lt $attempts.Count; $attempt++) {
        $setting = $attempts[$attempt]
        $arguments = @(
            "-m", "trapred.evaluate", "--config", $config,
            "--arch", "mat_cvae", "--run-name", $RunName,
            "--split", $Split, "--batch-size", "$($setting.Batch)",
            "--attention-backend", "math"
        )
        if ($setting.DisableFastPath) {
            $arguments += "--disable-mha-fastpath"
        }
        try {
            Invoke-PythonStep $Name $arguments
            return
        } catch {
            if ($attempt -ge $attempts.Count - 1) {
                throw
            }
            $next = $attempts[$attempt + 1]
            Write-Host (
                "[retry] $Name crashed; retrying in a fresh process with " +
                "batch=$($next.Batch), disable_mha_fastpath=$($next.DisableFastPath)"
            ) -ForegroundColor Yellow
            Start-Sleep -Seconds 5
        }
    }
}

function Initialize-ExperimentRun {
    param(
        [Parameter(Mandatory)] [string]$RunDir,
        [Parameter(Mandatory)] [string]$Signature
    )
    $rootFull = [System.IO.Path]::GetFullPath($outputRoot).TrimEnd('\')
    $runFull = [System.IO.Path]::GetFullPath($RunDir).TrimEnd('\')
    $parentFull = [System.IO.Path]::GetDirectoryName($runFull).TrimEnd('\')
    if (-not [System.StringComparer]::OrdinalIgnoreCase.Equals($parentFull, $rootFull)) {
        throw "Refusing to reset a run outside the expected output root: $runFull"
    }

    $signaturePath = Join-Path $runFull ".experiment_signature"
    $signatureMatches = $false
    if (Test-Path -LiteralPath $signaturePath) {
        $saved = (Get-Content -LiteralPath $signaturePath -Raw -Encoding UTF8).Trim()
        $signatureMatches = $saved -eq $Signature
    }

    if ($Stage -in @("All", "Train")) {
        if ($ForceFresh -or -not $signatureMatches) {
            if (Test-Path -LiteralPath $runFull) {
                Write-Host "[reset] replacing incompatible run: $runFull" -ForegroundColor Yellow
                Remove-Item -LiteralPath $runFull -Recurse -Force
            }
            New-Item -ItemType Directory -Force -Path $runFull | Out-Null
            [System.IO.File]::WriteAllText(
                $signaturePath, ($Signature + [Environment]::NewLine), $utf8
            )
        }
    } elseif (-not $signatureMatches) {
        throw "Run $runFull does not match the formal K6 ablation configuration."
    }
}

if (-not (Test-Path -LiteralPath $cacheMeta)) {
    throw "Missing four-site cache. Run .\script\run_renminlu_v4_joint_prior.ps1 -Stage Prepare first."
}
Invoke-PythonStep "00-cache-check" @(
    "-c",
    "import json; from pathlib import Path; m=json.loads(Path(r'$cacheMeta').read_text(encoding='utf-8')); assert m.get('t_in')==80; assert m.get('t_out')==60; assert m.get('configured_sites')==['ExpresswayA','FreewayD','FreewayC','Renminlu']; print('cache OK:',m['n'],'windows')"
)

if (-not $SkipTests -and $Stage -in @("All", "Train")) {
    Invoke-PythonStep "01-tests" @(
        "-m", "pytest", "tests\test_baselines.py", "-q",
        "--basetemp", (Join-Path $outputRoot "k6_ablation_pytest_tmp"),
        "-p", "no:cacheprovider"
    )
}

# Every variant is trained from scratch and differs from the final K=6 model
# in exactly one retained component.  The reference has no latent prior, no
# selected-mode correction, and no pairwise ranking.
$specs = [ordered]@{
    no_map = @{ Ablation="no_map"; Enhanced=$true; TopK=3; All="0.25" }
    no_social_context = @{ Ablation="no_social_context"; Enhanced=$true; TopK=3; All="0.25" }
    no_cv_anchor = @{ Ablation="no_cv_anchor"; Enhanced=$true; TopK=3; All="0.25" }
    no_cumulative_residual = @{ Ablation="no_cumulative_residual"; Enhanced=$true; TopK=3; All="0.25" }
    simple_scorer = @{ Ablation="full"; Enhanced=$false; TopK=3; All="0.25" }
    all_candidates = @{ Ablation="full"; Enhanced=$true; TopK=0; All="0.25" }
    no_oracle_top3 = @{ Ablation="full"; Enhanced=$true; TopK=3; All="0.0" }
}

if ($Stage -in @("All", "Evaluate")) {
    $referenceDir = Join-Path $outputRoot $referenceRun
    $referenceCheckpoint = Join-Path $referenceDir "best_mat_cvae.pt"
    if (-not (Test-Path -LiteralPath $referenceCheckpoint)) {
        throw "Missing proposed K=6 checkpoint: $referenceCheckpoint"
    }
    $referenceSignaturePath = Join-Path $referenceDir ".experiment_signature"
    if (-not (Test-Path -LiteralPath $referenceSignaturePath)) {
        throw "Missing final-model signature: $referenceSignaturePath"
    }
    $savedReferenceSignature = (
        Get-Content -LiteralPath $referenceSignaturePath -Raw -Encoding UTF8
    ).Trim()
    if ($savedReferenceSignature -ne $referenceSignature) {
        throw "The K6 reference checkpoint is not the approved formal model."
    }
    foreach ($split in @("val", "test")) {
        $metrics = Join-Path $referenceDir "metrics_${split}_mat_cvae.json"
        if ($Reevaluate -or -not (Test-ValidJsonFile $metrics)) {
            Invoke-EvaluationStep `
                -Name "05-reference-$split" `
                -RunName $referenceRun `
                -Split $split
        } else {
            Write-Host "[skip] valid reference $split metrics already exist" -ForegroundColor DarkGray
        }
    }
}

foreach ($variant in $Variants) {
    $spec = $specs[$variant]
    $runName = "$prefix-$($variant.Replace('_', '-'))"
    $runDir = Join-Path $outputRoot $runName
    $signature = "$experimentId|variant=$variant|seed=42|epochs=$Epochs"
    Initialize-ExperimentRun -RunDir $runDir -Signature $signature
    $checkpoint = Join-Path $runDir "best_mat_cvae.pt"
    $lastCheckpoint = Join-Path $runDir "last.pt"
    $completeMarker = Join-Path $runDir ".train_complete"

    if ($Stage -in @("All", "Train")) {
        $trainingComplete = $false
        if (Test-Path -LiteralPath $completeMarker) {
            try {
                $marker = Get-Content -LiteralPath $completeMarker -Raw -Encoding UTF8 | ConvertFrom-Json
                $trainingComplete = (
                    (Test-Path -LiteralPath $checkpoint) -and
                    [int]$marker.epochs -ge $Epochs
                )
            } catch {
                $trainingComplete = $false
            }
        }
        if ($trainingComplete) {
            Write-Host "[skip] $variant training already completed" -ForegroundColor DarkGray
        } else {
            if ((Test-Path -LiteralPath $checkpoint) -and -not (Test-Path -LiteralPath $lastCheckpoint)) {
                throw "Found $checkpoint without last.pt; refusing to overwrite an ambiguous run."
            }
            $trainArgs = @(
                "-m", "trapred.train", "--config", $config,
                "--arch", "mat_cvae", "--run-name", $runName,
                "--ablation", $spec.Ablation,
                "--epochs", "$Epochs", "--batch-size", "4", "--grad-accum", "8",
                "--num-workers", "0", "--amp", "--amp-dtype", "auto",
                "--attention-backend", "auto",
                "--lr", "0.0001", "--weight-decay", "0.0001",
                "--warmup-epochs", "4", "--grad-clip", "0.5",
                "--early-stopping-patience", "$EarlyStoppingPatience",
                "--d-model", "128", "--nhead", "4",
                "--temporal-layers", "2", "--social-layers", "2",
                "--decoder-layers", "1", "--map-layers", "1",
                "--n-modes", "6", "--latent-dim", "16", "--dropout", "0.1",
                "--no-latent-prior", "--no-structured-intent",
                "--interaction-refinement-scale", "0.0",
                "--selector-feature-profile", "trajectory_only",
                "--endpoint-weight", "2.0", "--regression-weight", "1.0",
                "--winner-fde-weight", "0.5",
                "--diversity-weight", "0.05", "--lateral-diversity-weight", "0.01",
                "--soft-cls-temp", "1.0", "--cls-weight", "0.5",
                "--confidence-regret-weight", "0.1",
                "--all-mode-regression-weight", $spec.All,
                "--all-mode-temperature", "1.0", "--all-mode-uniform-floor", "0.05",
                "--selected-mode-regression-weight", "0.0",
                "--selected-mode-temperature", "0.75",
                "--pairwise-ranking-weight", "0.0",
                "--pairwise-ranking-temperature", "0.75",
                "--candidate-loss-topk", "$($spec.TopK)",
                "--kl-weight", "0.0", "--kl-free-bits", "0.0",
                "--intent-weight", "0.0", "--style-weight", "0.0",
                "--hypothesis-weight", "0.0", "--structured-diversity-weight", "0.0",
                "--physics-weight", "0.0", "--map-constraint-weight", "0.0",
                "--checkpoint-metric", "reliable"
            )
            $trainArgs += $(if ($spec.Enhanced) { "--enhanced-scorer" } else { "--simple-scorer" })
            if (Test-Path -LiteralPath $lastCheckpoint) {
                $trainArgs += "--resume"
                Write-Host "[resume] $variant from $lastCheckpoint" -ForegroundColor Yellow
            }
            Invoke-PythonStep "10-train-$variant" $trainArgs
            Invoke-PythonStep "11-check-$variant" @(
                "-c",
                "import json,math; from pathlib import Path; d=Path(r'$runDir'); h=json.loads((d/'history_mat_cvae.json').read_text(encoding='utf-8')); assert h, 'empty history'; r=h[-1]; assert all(math.isfinite(float(r[k])) for k in ('train_loss','minADE','minFDE','mlADE','mlFDE','checkpoint_score')), 'non-finite final epoch'; assert (d/'best_mat_cvae.pt').exists(), 'missing best checkpoint'; print('training complete: epoch',r['epoch'],'best checkpoint OK')"
            )
            $markerContent = [ordered]@{
                experiment = $experimentId
                variant = $variant
                modes = 6
                epochs = $Epochs
                early_stopping_patience = $EarlyStoppingPatience
                completed_at = Get-Date -Format o
            } | ConvertTo-Json
            [System.IO.File]::WriteAllText(
                $completeMarker,
                ($markerContent + [Environment]::NewLine),
                $utf8
            )
        }
    }

    if ($Stage -in @("All", "Evaluate")) {
        if (-not (Test-Path -LiteralPath $checkpoint)) {
            throw "Missing checkpoint for ${variant}: $checkpoint"
        }
        foreach ($split in @("val", "test")) {
            $metrics = Join-Path $runDir "metrics_${split}_mat_cvae.json"
            if ($Reevaluate -or -not (Test-ValidJsonFile $metrics)) {
                Invoke-EvaluationStep `
                    -Name "20-$variant-$split" `
                    -RunName $runName `
                    -Split $split
            } else {
                Write-Host "[skip] $variant $split metrics already exist" -ForegroundColor DarkGray
            }
        }
    }
}

if ($Stage -in @("All", "Evaluate", "Summary")) {
    $summaryArgs = @(
        "-m", "trapred.eval.summarize_k6_ablation",
        "--root", $outputRoot, "--prefix", $prefix,
        "--reference-run", $referenceRun, "--split", "test",
        "--output-stem", "k6_formal_ablation", "--variants"
    ) + $Variants
    Invoke-PythonStep "30-summary" $summaryArgs
}

Write-Host "`nFormal K=6 ablation suite complete." -ForegroundColor Green
