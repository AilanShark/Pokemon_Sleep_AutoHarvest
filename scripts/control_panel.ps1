# Pokémon Sleep AutoHarvest（全螢幕版）控制台
# 開啟方式：雙擊專案資料夾裡的「開啟控制台.lnk」（由 scripts\make_shortcuts.ps1 建立），或
#   powershell -NoProfile -ExecutionPolicy Bypass -File "專案資料夾\控制台.ps1"
#   Windows 11 右鍵「用 PowerShell 執行」不略過執行原則，預設原則下會一閃就關閉。
# 主畫面只顯示目前狀態與簡短說明；完整資訊在「D 詳細資訊」另開的視窗。
# 只呼叫既有的背景啟動／STOP／PAUSE 機制，不改任何電源或模擬器設定。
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
$setupMarker = Join-Path $data 'config\setup_complete.json'
$devicesPath = Join-Path $data 'config\devices.json'
try { $Host.UI.RawUI.WindowTitle = 'Pokémon Sleep AutoHarvest 控制台（全螢幕版）' } catch {}

. (Join-Path $scripts 'console_status.ps1')
. (Join-Path $scripts 'console_start.ps1')
$script:exitAfterStart = $false

function Test-SetupComplete {
    (Test-Path -LiteralPath $setupMarker) -and (Test-Path -LiteralPath $devicesPath) -and (Test-Path -LiteralPath $runtimePath)
}

function Show-SetupRequired {
    Write-Host ''
    Write-Host '尚未完成首次設定，沒有啟動任何程式。' -ForegroundColor Yellow
    Write-Host '請先選 S 執行首次設定精靈，選擇要操作的模擬器裝置。' -ForegroundColor Yellow
    Read-Host '按 Enter 返回' | Out-Null
}

function Show-Status {
    try { Clear-Host } catch {}
    Write-Host '============================================================' -ForegroundColor Cyan
    Write-Host '      Pokémon Sleep AutoHarvest 控制台（全螢幕橫向版）' -ForegroundColor Cyan
    Write-Host '============================================================' -ForegroundColor Cyan
    $setup = Test-SetupComplete
    $summary = Get-StatusSummary -Running @(Get-Running) -Heartbeat (Read-JsonSafe $heartbeatPath) -Setup $setup
    Write-Host ''
    Write-Host ("  {0}（{1}）" -f $summary.State, $summary.Note) -ForegroundColor $summary.Color
    Write-Host ''
    Write-Host '------------------------------------------------------------'
    Write-Host ' 1  背景啟動（核實並解除原 STOP，從 0/4 全新循環開始，保留帳本與人工暫停）'
    Write-Host ' 2  背景啟動（無 STOP 時，以 --resume 接續上次未完成的循環）'
    Write-Host ' 3  暫停／繼續（切換人工 PAUSE）'
    Write-Host ' 4  正常停止（建立 STOP 安全結束巡場與監督程序）'
    Write-Host ' 5  查看最近紀錄（最後 25 行）'
    Write-Host ' L  即時紀錄（彩色分級每秒自動更新，按 Q 或 Esc 返回選單）'
    Write-Host ' 6  開啟今日巡場紀錄資料夾'
    Write-Host ' 7  開啟彈窗與異常截圖資料夾'
    Write-Host ' 8  開啟使用指南（docs\使用指南.md）'
    Write-Host ' 9  唯讀診斷（不送任何操作；背景程式執行中時不建議）'
    Write-Host ' D  詳細資訊（另開視窗：PID、裝置、版本、巡場進度、出售、社群研究等）'
    Write-Host ' S  首次設定／重新設定（選擇裝置與 ADB；背景程式執行中時不能使用）'
    Write-Host ' R  重新整理狀態      0  離開控制台（不影響背景程式）'
    Write-Host '------------------------------------------------------------'
}

function Start-Background([string[]]$extra) {
    $target = Join-Path $scripts 'start_background.ps1'
    if ($extra -and $extra.Count -gt 0) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $target -ExtraArgs $extra
    } else {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $target
    }
}

function Open-Details {
    $target = Join-Path $scripts 'control_details.ps1'
    Start-Process -FilePath powershell.exe -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$target`"") | Out-Null
}

function Invoke-Setup {
    if (@(Get-Running).Count -gt 0) {
        Write-Host '背景程式執行中，不能重新設定。請先選 4 正常停止，確認狀態為「已停止」後再選 S。' -ForegroundColor Yellow
        Read-Host '按 Enter 返回' | Out-Null
        return
    }
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'setup.ps1')
}

function Open-Folder([string]$path, [string]$label) {
    if (Test-Path -LiteralPath $path) { Start-Process explorer.exe $path; return }
    Write-Host ("{0}尚未建立（程式執行後才會產生）。" -f $label) -ForegroundColor DarkGray
    Start-Sleep -Seconds 2
}

function Watch-Log {
    # Follow the console log live; Q or Esc returns to the menu.
    try { Clear-Host } catch {}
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
                $color = if ($line -match '安全停止|異常暫停|無法恢復|CRITICAL|ERROR') { 'Red' }
                         elseif ($line -match '停在|錯誤|失敗|人工操作|暫停|取消出售|未核實|STALE_FRAME|等待幫手技能') { 'Yellow' }
                         elseif ($line -match 'COMPLETED|已完成四圈|已核對出售|已核實成交|已提交出售|社群研究 .* 已完成|好友研究結果已確認') { 'Cyan' }
                         elseif ($line -match '幫忙氣泡|糖果氣泡|已點取|已觸發|主技能已獲得|已回營地') { 'Green' }
                         else { 'Gray' }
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
    $answer = Read-Host '請輸入選項'
    $selectedAt = [DateTime]::UtcNow.ToFileTimeUtc()
    if ($null -eq $answer) { break }   # 輸入已關閉（EOF）：離開，不重複報錯
    $choice = ([string]$answer).Trim().ToUpper()
    switch ($choice) {
        '1' {
            if (-not (Test-SetupComplete)) { Show-SetupRequired }
            else { Start-ConsoleFresh $selectedAt ; if (!$script:exitAfterStart) { Start-Sleep -Seconds 3 } }
        }
        '2' {
            if (-not (Test-SetupComplete)) { Show-SetupRequired }
            else { Start-Background @('--resume') ; Start-Sleep -Seconds 3 }
        }
        '3' { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scripts 'control_background.ps1') -Action pause; Start-Sleep -Seconds 2 }
        '4' { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scripts 'control_background.ps1') -Action stop; Start-Sleep -Seconds 2 }
        '5' {
            if (Test-Path -LiteralPath $consoleLog) { Get-Content -LiteralPath $consoleLog -Encoding UTF8 -Tail 25 } else { Write-Host '尚無紀錄' }
            Read-Host '按 Enter 返回' | Out-Null
        }
        '6' {
            $today = Join-Path $data ('runs\' + (Get-Date -Format 'yyyy-MM-dd'))
            if (Test-Path -LiteralPath $today) { Start-Process explorer.exe $today } else { Open-Folder (Join-Path $data 'runs') '巡場紀錄資料夾' }
        }
        '7' { Open-Folder (Join-Path $data 'datasets\popups_and_events') '彈窗與異常截圖資料夾' }
        '8' {
            $guide = Join-Path $root 'docs\使用指南.md'
            if (Test-Path -LiteralPath $guide) { Start-Process notepad.exe "`"$guide`"" } else { Write-Host '找不到 docs\使用指南.md'; Start-Sleep -Seconds 2 }
        }
        '9' {
            if (-not (Test-SetupComplete)) { Show-SetupRequired }
            else {
                Push-Location $root
                $env:PYTHONUTF8 = '1'
                & py.exe -3.12 -u (Join-Path $root 'tools\sleep_cmd.py') --diagnose
                Pop-Location
                Read-Host '按 Enter 返回' | Out-Null
            }
        }
        'D' { Open-Details }
        'S' { Invoke-Setup }
        'L' { Watch-Log }
        'R' { }
        '0' { break }
        default { }
    }
    if ($script:exitAfterStart -or $choice -eq '0') { break }
}
