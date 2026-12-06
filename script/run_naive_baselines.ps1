# Train position-only, direct-coordinate Transformer-Naive / LSTM-Naive.
# Both models, sequentially: .\script\run_naive_baselines.ps1
# One model: .\script\run_naive_baselines.ps1 -Models transformer
# Resume: .\script\run_naive_baselines.ps1 -Models transformer -Resume
# Preview without launching Python: .\script\run_naive_baselines.ps1 -PrintCommand
[CmdletBinding()]
param(
    [ValidateSet("transformer", "lstm")]
    [string[]]$Models = @("transformer", "lstm"),
    [ValidateRange(1, 10000)]
    [int]$Epochs = 70,
    [ValidateRange(0, 10000)]
    [int]$EarlyStoppingPatience = 20,
    [switch]$Resume,
    [switch]$PrintCommand
)

$ErrorActionPreference = "Stop"
$repo = (Split-Path -Parent $PSScriptRoot)
$config = Join-Path $repo "configs\naive_baselines_8s6s.yaml"
$outputRoot = Join-Path $repo "outputs\MultiSiteRenminluV4"
$pythonCandidates = @(@(
    $env:TRAPED_PYTHON,
    "C:\Users\User\.conda\envs\torch231\python.exe"
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) })
$python = if ($pythonCandidates.Count -gt 0) {
    $pythonCandidates[0]
} else {
    (Get-Command python -ErrorAction Stop).Source
}
$configHash = (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()
$jobs = @()
foreach ($model in @($Models | Select-Object -Unique)) {
    $arch = "${model}_naive"
    $runName = "baseline-$model-naive-8s6s"
    $runDir = Join-Path $outputRoot $runName
    $arguments = @(
        "-m", "trapred.train", "--config", $config,
        "--arch", $arch, "--run-name", $runName,
        "--epochs", "$Epochs", "--early-stopping-patience", "$EarlyStoppingPatience",
        "--seed", "42", "--amp-dtype", "auto", "--attention-backend", "auto"
    )
    if ($Resume) { $arguments += "--resume" }
    $jobs += [pscustomobject]@{
        Model = $model
        RunDir = $runDir
        Arguments = $arguments
        SignaturePath = Join-Path $runDir ".experiment_signature"
        Signature = "naive-position-direct-v1|arch=$arch|epochs=$Epochs|patience=$EarlyStoppingPatience|config=$configHash"
    }
}

if ($PrintCommand) {
    Write-Host "Run from: $repo"
    foreach ($job in $jobs) {
        Write-Host "Output: $($job.RunDir)"
        $displayArgs = $job.Arguments | ForEach-Object { '"' + $_ + '"' }
        Write-Host ('& "' + $python + '" -u ' + ($displayArgs -join ' '))
    }
    return
}

# Check every selected run before launching any training. Never reset old runs.
$cacheMeta = Join-Path $outputRoot "cache\meta.json"
if (-not (Test-Path -LiteralPath $cacheMeta)) { throw "Missing shared cache: $cacheMeta" }
$meta = Get-Content -LiteralPath $cacheMeta -Raw -Encoding UTF8 | ConvertFrom-Json
if ($meta.t_in -ne 80 -or $meta.t_out -ne 60 -or $meta.fps -ne 10 -or
    ($meta.configured_sites -join ',') -ne 'ExpresswayA,FreewayD,FreewayC,Renminlu') {
    throw "Expected the existing four-site cache with 8 s history / 6 s future at 10 Hz."
}
foreach ($job in $jobs) {
    if ($Resume) {
        if (-not (Test-Path -LiteralPath (Join-Path $job.RunDir "last.pt")) -or
            -not (Test-Path -LiteralPath $job.SignaturePath)) {
            throw "Resume requires last.pt and .experiment_signature in $($job.RunDir)"
        }
        $saved = (Get-Content -LiteralPath $job.SignaturePath -Raw -Encoding UTF8).Trim()
        if ($saved -ne $job.Signature) { throw "Resume settings differ from the saved run: $($job.RunDir)" }
    } elseif ((Test-Path -LiteralPath $job.RunDir) -and
        @(Get-ChildItem -LiteralPath $job.RunDir -Force).Count -gt 0) {
        throw "Run already contains files. Select that model with -Resume: $($job.RunDir)"
    }
}

$utf8 = New-Object System.Text.UTF8Encoding $false
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
Push-Location -LiteralPath $repo
try {
    foreach ($job in $jobs) {
        New-Item -ItemType Directory -Force -Path $job.RunDir | Out-Null
        if (-not $Resume) {
            [System.IO.File]::WriteAllText($job.SignaturePath, ($job.Signature + [Environment]::NewLine), $utf8)
        }
        $logPath = Join-Path $job.RunDir "training.log"
        [System.IO.File]::AppendAllText($logPath, ((Get-Date -Format o) + " resume=$Resume" + [Environment]::NewLine), $utf8)
        Write-Host "Training $($job.Model)-Naive. Output: $($job.RunDir)" -ForegroundColor Cyan
        $arguments = $job.Arguments
        $previousPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & $python -u @arguments 2>&1 | ForEach-Object {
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
    }
} finally {
    Pop-Location
}
Write-Host "Selected Naive baseline training finished." -ForegroundColor Green
