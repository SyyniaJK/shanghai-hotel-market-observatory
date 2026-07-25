param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$')]
    [string]$SnapshotLabel,
    [switch]$Finalize,
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "未找到虚拟环境：$python。请先按 docs/API从零入门教程.md 安装。"
}

Push-Location $ProjectRoot
try {
    & $python -m shanghai_hotel_data collect-prices --snapshot-label $SnapshotLabel
    if ($LASTEXITCODE -ne 0) { throw "collect-prices 失败，退出码 $LASTEXITCODE" }

    if ($Finalize) {
        & $python -m shanghai_hotel_data clean
        if ($LASTEXITCODE -ne 0) { throw "clean 失败，退出码 $LASTEXITCODE" }

        & $python -m shanghai_hotel_data load-db
        if ($LASTEXITCODE -ne 0) { throw "load-db 失败，退出码 $LASTEXITCODE" }

        & $python -m shanghai_hotel_data quality-report
        if ($LASTEXITCODE -ne 0) { throw "quality-report 失败，退出码 $LASTEXITCODE" }
    }
}
finally {
    Pop-Location
}
