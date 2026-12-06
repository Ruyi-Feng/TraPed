[CmdletBinding()]
param(
    [ValidateSet("Audit", "Prepare")]
    [string]$Stage = "Audit",
    [switch]$ForceCache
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
$pythonCandidates = @(
    @(
        $env:TRAPED_PYTHON,
        "C:\Users\User\.conda\envs\torch231\python.exe"
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
)
if ($pythonCandidates.Count -gt 0) {
    $python = $pythonCandidates[0]
} else {
    $python = (Get-Command python -ErrorAction Stop).Source
}

$config = Join-Path $repo "configs\multisite_renminlu_v4_joint_prior.yaml"
$sourceRoot = (& $python -c "from trapred.config import load_config; c=load_config(r'$config'); print(next(s.data_dir for s in c.site_configs if s.name == 'Renminlu'))").Trim()
if ($LASTEXITCODE -ne 0 -or -not $sourceRoot) {
    throw "Unable to read the Renminlu source path from $config"
}
$csvDir = Join-Path $sourceRoot "renminlu_eastbound_0572_0604\post\tracks_ozone"
$lineNpy = Join-Path $sourceRoot "line_pos.npy"
$background = Join-Path $sourceRoot "1.jpg"
$laneOutput = Join-Path $repo "outputs\renminlu_lane_preprocess"
$datasetOutput = Join-Path $repo "outputs\MultiSiteRenminluV4"
$auditReport = Join-Path $datasetOutput "ozone_csv_audit.json"

function Invoke-Python {
    param([Parameter(Mandatory)] [string[]]$Arguments)
    Write-Host "$python $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $python -u @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE"
    }
}

function Invoke-OzoneAudit {
    New-Item -ItemType Directory -Force -Path $datasetOutput | Out-Null
    Invoke-Python @(
        "-m", "trapred.audit_ozone",
        "--csv-dir", $csvDir,
        "--pattern", "*_stable_ozone.csv",
        "--expected-lanes", "9",
        "--pixel-per-meter", "17.070062466340634",
        "--report", $auditReport
    )
}

if ($Stage -eq "Audit") {
    Invoke-OzoneAudit
    Write-Host "Audit complete: $auditReport" -ForegroundColor Green
    exit 0
}

if ($Stage -eq "Prepare") {
    Invoke-Python @(
        "-m", "trapred.prepare_lane_polygons",
        "--line-npy", $lineNpy,
        "--background", $background,
        "--output-dir", $laneOutput
    )
    Invoke-OzoneAudit
    $cacheArgs = @("-m", "trapred.prepare_cache", "--config", $config)
    if ($ForceCache) { $cacheArgs += "--force" }
    Invoke-Python $cacheArgs
    Write-Host "Combined four-site cache is ready under $datasetOutput\cache" -ForegroundColor Green
    exit 0
}
