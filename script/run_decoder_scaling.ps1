[CmdletBinding()]
param(
    [ValidateSet('All', 'Plan', 'Train', 'Evaluate', 'Benchmark', 'MAE', 'Scenarios')]
    [string]$Stage = 'All',
    [string]$Python = $env:TRAPED_PYTHON
)

$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $torchPython = Join-Path $env:USERPROFILE '.conda\envs\torch231\python.exe'
    $Python = if (Test-Path -LiteralPath $torchPython -PathType Leaf) {
        $torchPython
    } else {
        (Get-Command python -CommandType Application).Source
    }
}
$Python = (Get-Command $Python -CommandType Application).Source

$repo = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repo
try {
    $decoderArgs = @('-u', '-m', 'trapred.exp.decoder_scaling', '--stage', $Stage.ToLowerInvariant())
    if ($Stage -eq 'Plan') {
        & $Python @decoderArgs
        $exitCode = $LASTEXITCODE
    } else {
        $logDir = Join-Path $repo 'outputs\MultiSiteRenminluV4\decoder_scaling\logs'
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
        $log = Join-Path $logDir ('{0:yyyyMMdd-HHmmss-fff}-{1}.log' -f (Get-Date), $Stage.ToLowerInvariant())
        Write-Host "Log: $log"
        $ErrorActionPreference = 'Continue'
        & $Python @decoderArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
        $exitCode = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
    }
    if ($exitCode -ne 0) {
        throw "Decoder scaling stage $Stage failed (exit code $exitCode)."
    }
} finally {
    Pop-Location
}
