# Runs every ICBPS test suite with the existing M1/M2 virtual environment.
# The full output and a totals table are saved to evidence\all_tests_latest.txt.
# Exit code: 0 when every suite passes, otherwise 1.

$root = $PSScriptRoot
$python = Join-Path $root 'icbps-backend-m1-m2\.venv\Scripts\python.exe'
$outFile = Join-Path $root 'evidence\all_tests_latest.txt'
if (-not (Test-Path $python)) { Write-Host "Python not found: $python"; exit 1 }

$suites = [ordered]@{
    'M1/M2'    = 'icbps-backend-m1-m2'
    'M3'       = 'backend-m3-yolo'
    'M4'       = 'backend-m4-density'
    'M5'       = 'backend-m5-flow'
    'M6'       = 'backend-m6-abnormal'
    'M7'       = 'backend-m7-features'
    'M8'       = 'backend-m8-convlstm'
    'M9'       = 'backend-m9-risk'
    'M10'      = 'backend-m10-alerts'
    'Pipeline' = 'backend-pipeline'
}

# Reads a number such as "25 passed" from pytest's last summary line.
function Get-Count([string]$line, [string]$word) {
    if ($line -match "(\d+) $word") { return [int]$Matches[1] }
    return 0
}

$log = New-Object System.Collections.Generic.List[string]
$log.Add("ICBPS full test run, $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') (machine clock)")
$rows = @()
$allOk = $true

foreach ($name in $suites.Keys) {
    Write-Host "Running $name ..."
    Push-Location (Join-Path $root $suites[$name])
    try {
        $output = & $python -m pytest -v -p no:cacheprovider
        $code = $LASTEXITCODE
    }
    finally { Pop-Location }

    $log.Add('')
    $log.Add("===== $name ($($suites[$name])) =====")
    foreach ($line in $output) { $log.Add([string]$line) }
    $log.Add("exit code: $code")

    $summary = [string]($output | Where-Object { $_ -match '^=+ .* in [\d.]+s.*=+$' } | Select-Object -Last 1)
    if ($code -ne 0) { $allOk = $false }
    $rows += [pscustomobject]@{
        Suite   = $name
        Passed  = Get-Count $summary 'passed'
        Failed  = Get-Count $summary 'failed'
        Errors  = Get-Count $summary 'error'
        Skipped = Get-Count $summary 'skipped'
        Result  = $(if ($code -eq 0) { 'OK' } else { 'FAILED' })
    }
}

$total = [pscustomobject]@{
    Suite   = 'TOTAL'
    Passed  = ($rows | Measure-Object Passed -Sum).Sum
    Failed  = ($rows | Measure-Object Failed -Sum).Sum
    Errors  = ($rows | Measure-Object Errors -Sum).Sum
    Skipped = ($rows | Measure-Object Skipped -Sum).Sum
    Result  = $(if ($allOk) { 'OK' } else { 'FAILED' })
}
$table = (@($rows) + $total | Format-Table -AutoSize | Out-String).TrimEnd()

$log.Add('')
$log.Add('===== TOTALS =====')
$log.Add($table)
New-Item -ItemType Directory -Force (Split-Path $outFile) | Out-Null
$log | Set-Content -Path $outFile -Encoding utf8

Write-Host $table
Write-Host "Saved: $outFile"
if ($allOk) { exit 0 } else { exit 1 }
