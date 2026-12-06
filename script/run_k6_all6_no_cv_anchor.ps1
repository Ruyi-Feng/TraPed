# Train the existing All-6 supervision setup with only the CV anchor disabled.
# Fresh run:
#   .\script\run_k6_all6_no_cv_anchor.ps1
# Resume an interrupted run:
#   .\script\run_k6_all6_no_cv_anchor.ps1 -Resume
# Preview the command without creating files or launching Python:
#   .\script\run_k6_all6_no_cv_anchor.ps1 -PrintCommand
[CmdletBinding()]
param(
    [ValidateRange(1, 10000)]
    [int]$Epochs = 70,
    [ValidateRange(0, 10000)]
    [int]$EarlyStoppingPatience = 20,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')]
    [string]$RunName = "k6-all6-no-cv-anchor",
    [switch]$Resume,
    [switch]$PrintCommand
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$config = Join-Path $repo "configs\multisite_renminlu_v4_joint_prior.yaml"
$outputRoot = Join-Path $repo "outputs\MultiSiteRenminluV4"
$runDir = Join-Path $outputRoot $RunName
$cacheMeta = Join-Path $outputRoot "cache\meta.json"
$lastCheckpoint = Join-Path $runDir "last.pt"
$signaturePath = Join-Path $runDir ".experiment_signature"

$pythonCandidates = @(@(
    $env:TRAPED_PYTHON,
    "C:\Users\User\.conda\envs\torch231\python.exe"
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) })
$python = if ($pythonCandidates.Count -gt 0) {
    $pythonCandidates[0]
} else {
    (Get-Command python -ErrorAction Stop).Source
}

# Match run_k6_ablation.ps1 / all_candidates. The only model change is
# --ablation no_cv_anchor. candidate-loss-topk=0 includes all six candidates
# in the auxiliary responsibility-weighted regression (weight 0.25).
# Winner regression/NLL, classification, diversity and other losses stay intact.
$trainArgs = @(
    "-m", "trapred.train", "--config", $config,
    "--arch", "mat_cvae", "--run-name", $RunName,
    "--ablation", "no_cv_anchor",
    "--epochs", "$Epochs", "--batch-size", "4", "--grad-accum", "8",
    "--seed", "42", "--num-workers", "0", "--amp", "--amp-dtype", "auto",
    "--attention-backend", "auto",
    "--lr", "0.0001", "--weight-decay", "0.0001",
    "--warmup-epochs", "4", "--grad-clip", "0.5",
    "--early-stopping-patience", "$EarlyStoppingPatience",
    "--d-model", "128", "--nhead", "4",
    "--temporal-layers", "2", "--social-layers", "2",
    "--decoder-layers", "1", "--map-layers", "1",
    "--n-modes", "6", "--latent-dim", "16", "--dropout", "0.1",
    "--no-latent-prior", "--enhanced-scorer", "--no-structured-intent",
    "--interaction-refinement-scale", "0.0",
    "--selector-feature-profile", "trajectory_only",
    "--endpoint-weight", "2.0", "--regression-weight", "1.0",
    "--winner-fde-weight", "0.5",
    "--diversity-weight", "0.05", "--lateral-diversity-weight", "0.01",
    "--soft-cls-temp", "1.0", "--cls-weight", "0.5",
    "--confidence-regret-weight", "0.1",
    "--all-mode-regression-weight", "0.25",
    "--all-mode-temperature", "1.0", "--all-mode-uniform-floor", "0.05",
    "--selected-mode-regression-weight", "0.0",
    "--selected-mode-temperature", "0.75",
    "--pairwise-ranking-weight", "0.0",
    "--pairwise-ranking-temperature", "0.75",
    "--candidate-loss-topk", "0",
    "--kl-weight", "0.0", "--kl-free-bits", "0.0",
    "--intent-weight", "0.0", "--style-weight", "0.0",
    "--hypothesis-weight", "0.0", "--structured-diversity-weight", "0.0",
    "--physics-weight", "0.0", "--map-constraint-weight", "0.0",
    "--checkpoint-metric", "reliable"
)
if ($Resume) { $trainArgs += "--resume" }

if ($PrintCommand) {
    Write-Host "Run from: $repo"
    Write-Host "Output: $runDir"
    $displayArgs = $trainArgs | ForEach-Object { '"' + $_ + '"' }
    Write-Host ('& "' + $python + '" -u ' + ($displayArgs -join ' '))
    return
}

if (-not (Test-Path -LiteralPath $cacheMeta)) {
    throw "Missing four-site cache: $cacheMeta"
}
$meta = Get-Content -LiteralPath $cacheMeta -Raw -Encoding UTF8 | ConvertFrom-Json
if ($meta.t_in -ne 80 -or $meta.t_out -ne 60 -or $meta.fps -ne 10 -or
    ($meta.configured_sites -join ',') -ne 'ExpresswayA,FreewayD,FreewayC,Renminlu') {
    throw "The cache must use the existing four sites with 8 s history / 6 s future at 10 Hz."
}
$configHash = (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()
$signature = "k6-all6-no-cv-anchor-v1|seed=42|epochs=$Epochs|patience=$EarlyStoppingPatience|config=$configHash"
if ($Resume) {
    if (-not (Test-Path -LiteralPath $lastCheckpoint) -or
        -not (Test-Path -LiteralPath $signaturePath)) {
        throw "Resume requires last.pt and .experiment_signature in $runDir"
    }
    $savedSignature = (Get-Content -LiteralPath $signaturePath -Raw -Encoding UTF8).Trim()
    if ($savedSignature -ne $signature) {
        throw "Resume settings differ from the existing run. Use the original settings or a new -RunName."
    }
} elseif ((Test-Path -LiteralPath $runDir) -and
    @(Get-ChildItem -LiteralPath $runDir -Force).Count -gt 0) {
    throw "Run directory already contains files. Use -Resume or choose a new -RunName: $runDir"
}

$utf8 = New-Object System.Text.UTF8Encoding $false
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
if (-not $Resume) {
    [System.IO.File]::WriteAllText($signaturePath, ($signature + [Environment]::NewLine), $utf8)
}
$logPath = Join-Path $runDir "training.log"
[System.IO.File]::AppendAllText(
    $logPath, ((Get-Date -Format o) + " resume=$Resume" + [Environment]::NewLine), $utf8
)
Write-Host "Training All-6 supervision without CV anchor. Output: $runDir" -ForegroundColor Cyan
Push-Location -LiteralPath $repo
try {
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $python -u @trainArgs 2>&1 | ForEach-Object {
            $line = if ($_ -is [System.Management.Automation.ErrorRecord]) {
                $_.Exception.Message
            } else { "$_" }
            Write-Host $line
            [System.IO.File]::AppendAllText($logPath, ($line + [Environment]::NewLine), $utf8)
        }
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousPreference
    }
    if ($exitCode -ne 0) { throw "Training failed with exit code $exitCode. See $logPath" }
} finally {
    Pop-Location
}
Write-Host "Training finished. Best checkpoint: $runDir\best_mat_cvae.pt" -ForegroundColor Green
