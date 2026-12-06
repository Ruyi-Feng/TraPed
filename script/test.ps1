[CmdletBinding()]
param(
    [string]$Python = $env:TRAPED_PYTHON,
    [string[]]$PytestArgs = @()
)

$ErrorActionPreference = "Stop"
if (-not $Python) {
    $torchPython = Join-Path $env:USERPROFILE ".conda\envs\torch231\python.exe"
    $Python = if (Test-Path -LiteralPath $torchPython -PathType Leaf) {
        $torchPython
    } else {
        (Get-Command python -CommandType Application).Source
    }
}
$Python = (Get-Command $Python -CommandType Application).Source

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    & $Python -m pytest -q @PytestArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
