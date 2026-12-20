# Pokémon Sleep AutoHarvest（全螢幕版）詳細資訊視窗
# 由控制台選 D 另開。只讀取狀態檔，不送任何操作、不寫入任何檔案。
# 每 3 秒自動更新；按 Q 或 Esc 關閉，按 R 立即更新。
param([int]$RefreshSeconds = 3, [switch]$Once)
$ErrorActionPreference = 'Continue'
$scripts = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $scripts
$data = Join-Path $root 'patrol_data'
$control = Join-Path $data 'control'
$heartbeatPath = Join-Path $data 'state\supervisor_heartbeat.json'
$supervisorPath = Join-Path $data 'state\supervisor.json'
$runtimePath = Join-Path $data 'state\runtime.json'
$protectedWaitPath = Join-Path $data 'state\protected_wait.json'
$consoleLog = Join-Path $data 'state\background_console.log'
try { $Host.UI.RawUI.WindowTitle = 'Pokémon Sleep AutoHarvest 詳細資訊（全螢幕版）' } catch {}

. (Join-Path $scripts 'console_status.ps1')

function Show-DetailsScreen {
    try { Clear-Host } catch {}
    Write-Host '============================================================' -ForegroundColor Cyan
    Write-Host '        Pokémon Sleep AutoHarvest 詳細資訊（全螢幕版）' -ForegroundColor Cyan
    Write-Host '============================================================' -ForegroundColor Cyan
    try { Show-StatusDetails } catch { Write-Host ("讀取狀態時發生錯誤：{0}" -f $_.Exception.Message) -ForegroundColor Red }
    $devices = Read-JsonSafe (Join-Path $data 'config\devices.json')
    if ($devices -and $devices.profiles) {
        $profileProp = @($devices.profiles.PSObject.Properties) | Select-Object -First 1
        if ($profileProp) {
            $p = $profileProp.Value
            Write-Host ("裝置設定：{0}  ｜  型號 {1}  ｜  ADB {2}" -f $profileProp.Name, $(if ($p.model) { $p.model } else { '-' }), $(if ($p.adb_serial) { $p.adb_serial } else { '-' })) -ForegroundColor Gray
        }
    } else {
        Write-Host '裝置設定：尚未完成首次設定（在控制台選 S）' -ForegroundColor Yellow
    }
    Write-Host '------------------------------------------------------------'
    Write-Host ("{0}  每 {1} 秒自動更新  ｜  R 立即更新  ｜  Q 或 Esc 關閉此視窗" -f (Get-Date -Format 'HH:mm:ss'), $RefreshSeconds) -ForegroundColor DarkGray
}

if ($Once) { Show-DetailsScreen; return }
while ($true) {
    Show-DetailsScreen
    $until = (Get-Date).AddSeconds([Math]::Max(1, $RefreshSeconds))
    $refresh = $false
    while ((Get-Date) -lt $until -and -not $refresh) {
        try {
            if ([Console]::KeyAvailable) {
                $key = [Console]::ReadKey($true)
                if ($key.Key -eq 'Escape' -or $key.KeyChar -eq 'q' -or $key.KeyChar -eq 'Q') { return }
                if ($key.KeyChar -eq 'r' -or $key.KeyChar -eq 'R') { $refresh = $true }
            }
        } catch {}
        Start-Sleep -Milliseconds 150
    }
}
