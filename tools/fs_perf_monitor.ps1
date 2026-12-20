# FullScreen 效能量測（唯讀）：每 N 秒記錄 CPU／記憶體／GPU，不對模擬器送任何輸入。
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\fs_perf_monitor.ps1 -Minutes 65 -Out patrol_data\state\perf_xxx.csv
param([int]$Minutes = 65, [int]$Interval = 30, [string]$Out = "")
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Out) { $Out = Join-Path $root ("patrol_data\state\perf_" + (Get-Date -Format "yyyyMMdd-HHmm") + ".csv") }
$cores = [Environment]::ProcessorCount
"time,python_cpu_pct,python_ws_mb,mumu_cpu_pct,mumu_ws_mb,total_cpu_pct,free_mem_mb,gpu_util_pct,gpu_mem_mb" | Out-File -Encoding utf8 $Out
function Get-Group($pattern) {
    $p = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -match $pattern }
    $cpu = ($p | Measure-Object -Property CPU -Sum).Sum
    $ws = ($p | Measure-Object -Property WorkingSet64 -Sum).Sum
    return @([double]$cpu, [double]$ws)
}
$prevPy = Get-Group '^python$'; $prevMu = Get-Group '^MuMu'; $prevT = Get-Date
$end = (Get-Date).AddMinutes($Minutes)
while ((Get-Date) -lt $end) {
    Start-Sleep -Seconds $Interval
    $now = Get-Date; $dt = ($now - $prevT).TotalSeconds
    $py = Get-Group '^python$'; $mu = Get-Group '^MuMu'
    $pyPct = [math]::Round(100 * ($py[0] - $prevPy[0]) / $dt / $cores, 1)
    $muPct = [math]::Round(100 * ($mu[0] - $prevMu[0]) / $dt / $cores, 1)
    $tot = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
    $free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    $gpu = (& nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null) -split ','
    "{0},{1},{2},{3},{4},{5},{6},{7},{8}" -f $now.ToString("s"), $pyPct, [math]::Round($py[1]/1MB), $muPct,
        [math]::Round($mu[1]/1MB), $tot, $free, ($gpu[0]).Trim(), ($gpu[1]).Trim() | Out-File -Append -Encoding utf8 $Out
    $prevPy = $py; $prevMu = $mu; $prevT = $now
}
