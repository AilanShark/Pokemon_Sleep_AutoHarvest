# Pokémon Sleep 控制台（2026-11-28）
# 開啟方式：雙擊專案資料夾裡的「控制台.cmd」。
# 只呼叫既有的背景啟動／STOP／PAUSE 機制，不改任何電源或模擬器設定。
$ErrorActionPreference = 'Continue'
$scripts = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $scripts
$data = Join-Path $root 'patrol_data'
$control = Join-Path $data 'control'
$heartbeatPath = Join-Path $data 'state\supervisor_heartbeat.json'
$consoleLog = Join-Path $data 'state\background_console.log'
try { $Host.UI.RawUI.WindowTitle = 'Pokémon Sleep 控制台' } catch {}

function Get-Running {
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'sleep_supervisor\.py|sleep_cmd\.py' -and $_.Name -eq 'python.exe' }
}

function Show-Status {
    Clear-Host
    Write-Host '==============================================' -ForegroundColor Cyan
    Write-Host '          Pokémon Sleep 自動巡場 控制台' -ForegroundColor Cyan
    Write-Host '==============================================' -ForegroundColor Cyan
    $running = @(Get-Running)
    $child = $running | Where-Object { $_.CommandLine -match 'sleep_cmd\.py' } | Select-Object -First 1
    $sup = $running | Where-Object { $_.CommandLine -match 'sleep_supervisor\.py' } | Select-Object -First 1
    if ($child) {
        Write-Host ("狀態：執行中（巡場 PID {0}，監督 PID {1}）" -f $child.ProcessId, $(if ($sup) { $sup.ProcessId } else { '-' })) -ForegroundColor Green
    } elseif ($sup) {
        Write-Host ("狀態：監督程序執行中（PID {0}），巡場程序重新啟動中" -f $sup.ProcessId) -ForegroundColor Yellow
    } else {
        Write-Host '狀態：未執行' -ForegroundColor DarkGray
    }
    if (Test-Path -LiteralPath $heartbeatPath) {
        try {
            $hb = Get-Content -LiteralPath $heartbeatPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $states = @{ running = '巡場中'; manual_wait = '人工操作等待（120 秒）'; auto_wait = '暫時阻礙，等待後續作';
                         external_wait = '其他 App 在前景，等待中'; user_paused = '已暫停（PAUSE）'; abnormal_paused = '異常暫停';
                         safety_stop = '安全停止'; stopped = '已停止'; starting = '啟動中'; reset_requested = '等待 Reset 重新啟動' }
            $label = $states[[string]$hb.state]; if (-not $label) { $label = $hb.state }
            Write-Host ("最後狀態：{0}（{1}）  版本 {2}" -f $label, $hb.updated_at, $hb.program)
            if ($hb.reason) { Write-Host ("原因：{0}" -f ([string]$hb.reason).Substring(0, [Math]::Min(120, ([string]$hb.reason).Length))) -ForegroundColor Yellow }
        } catch { Write-Host '最後狀態：無法讀取' }
    }
    if (Test-Path -LiteralPath (Join-Path $control 'PAUSE')) { Write-Host '目前有 PAUSE 檔：程式已暫停，按 3 可繼續' -ForegroundColor Yellow }
    if (Test-Path -LiteralPath (Join-Path $control 'STOP')) { Write-Host '目前有 STOP 檔：程式會停止；按 1 或 2 啟動時會自動移除' -ForegroundColor Yellow }
    Write-Host '----------------------------------------------'
    Write-Host ' 1  背景啟動（從新循環開始）'
    Write-Host ' 2  背景啟動（接續上次的循環）'
    Write-Host ' 3  暫停／繼續'
    Write-Host ' 4  正常停止'
    Write-Host ' 5  查看最近紀錄（最後 25 行）'
    Write-Host ' L  即時紀錄（畫面自動跟著更新，按 Q 返回）'
    Write-Host ' 6  開啟今日巡場紀錄資料夾'
    Write-Host ' 7  開啟彈窗與異常截圖資料夾'
    Write-Host ' 8  開啟使用說明'
    Write-Host ' 9  唯讀診斷（不送任何操作；程式執行中時不建議）'
    Write-Host ' R  重新整理狀態      0  離開控制台（不影響背景程式）'
    Write-Host '----------------------------------------------'
}

function Start-Background([string[]]$extra) {
    $target = Join-Path $scripts 'start_background.ps1'
    if ($extra -and $extra.Count -gt 0) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $target -ExtraArgs $extra
    } else {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $target
    }
}

function Watch-Log {
    # v2 (2026-11-28): follow the console log live; Q or Esc returns to the menu.
    Clear-Host
    Write-Host '即時紀錄（每秒更新）— 按 Q 或 Esc 返回選單' -ForegroundColor Cyan
    if (-not (Test-Path -LiteralPath $consoleLog)) { Write-Host '尚無紀錄'; Start-Sleep -Seconds 2; return }
    $stream = [System.IO.File]::Open($consoleLog, 'Open', 'Read', 'ReadWrite')
    try {
        $reader = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8)
        $lines = Get-Content -LiteralPath $consoleLog -Encoding UTF8 -Tail 20
        $lines | ForEach-Object { Write-Host $_ }
        $null = $stream.Seek(0, 'End')
        while ($true) {
            $line = $reader.ReadLine()
            while ($line -ne $null) {
                $color = if ($line -match '停在|錯誤|失敗|人工操作|暫停') { 'Yellow' } elseif ($line -match '幫忙氣泡|已點取|已觸發') { 'Green' } else { 'Gray' }
                Write-Host $line -ForegroundColor $color
                $line = $reader.ReadLine()
            }
            $until = (Get-Date).AddSeconds(1)
            while ((Get-Date) -lt $until) {
                if ([Console]::KeyAvailable) {
                    $key = [Console]::ReadKey($true)
                    if ($key.Key -eq 'Escape' -or $key.KeyChar -eq 'q' -or $key.KeyChar -eq 'Q') { return }
                }
                Start-Sleep -Milliseconds 100
            }
        }
    } finally { $stream.Dispose() }
}

while ($true) {
    Show-Status
    $choice = (Read-Host '請輸入選項').Trim().ToUpper()
    switch ($choice) {
        '1' { Start-Background @() ; Start-Sleep -Seconds 3 }
        '2' { Start-Background @('--resume') ; Start-Sleep -Seconds 3 }
        '3' { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scripts 'control_background.ps1') -Action pause; Start-Sleep -Seconds 2 }
        '4' { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scripts 'control_background.ps1') -Action stop; Start-Sleep -Seconds 2 }
        '5' {
            if (Test-Path -LiteralPath $consoleLog) { Get-Content -LiteralPath $consoleLog -Encoding UTF8 -Tail 25 } else { Write-Host '尚無紀錄' }
            Read-Host '按 Enter 返回' | Out-Null
        }
        '6' {
            $today = Join-Path $data ('runs\' + (Get-Date -Format 'yyyy-MM-dd'))
            if (Test-Path -LiteralPath $today) { Start-Process explorer.exe $today } else { Start-Process explorer.exe (Join-Path $data 'runs') }
        }
        '7' { Start-Process explorer.exe (Join-Path $data 'datasets\popups_and_events') }
        '8' { Start-Process notepad.exe (Join-Path $root 'CMD使用說明.txt') }
        '9' {
            Push-Location $root
            $env:PYTHONUTF8 = '1'
            & py.exe -3.12 -u (Join-Path $root 'tools\sleep_cmd.py') --diagnose
            Pop-Location
            Read-Host '按 Enter 返回' | Out-Null
        }
        'L' { Watch-Log }
        'R' { }
        '0' { break }
        default { }
    }
    if ($choice -eq '0') { break }
}
