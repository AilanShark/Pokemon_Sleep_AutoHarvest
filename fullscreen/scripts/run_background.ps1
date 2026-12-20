# FullScreen v27 (v31: host protection events back off and resume). A single hidden runner owns the service session, including cooldown.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$log = Join-Path $root 'patrol_data\state\background_console.log'
$stopFile = Join-Path $root 'patrol_data\control\STOP'
$pauseFile = Join-Path $root 'patrol_data\control\PAUSE'
$userPauseFile = Join-Path $root 'patrol_data\control\USER_P'
$utf8 = New-Object System.Text.UTF8Encoding($false)
try { [Console]::OutputEncoding = $utf8 } catch {}
function Write-Log([string]$text) {
    try { [IO.File]::AppendAllText($log, $text + "`r`n", $utf8) }
    catch { try { [Console]::Error.WriteLine($_.Exception.Message) } catch {} }
}
function Other-Controller {
    # Failure to enumerate is not evidence that the previous controller is gone.
    try {
        $active = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='py.exe' OR Name='pythonw.exe'" -ErrorAction Stop |
            Where-Object { $_.CommandLine -match 'sleep_cmd\.py|sleep_supervisor\.py' })
        return ($active.Count -gt 0)
    } catch { Write-Log "無法核對控制程序 $_"; return $true }
}
$env:PYTHONUTF8 = '1'
$env:PMS_BACKGROUND = '1'
$env:PMS_BACKGROUND_SESSION = [guid]::NewGuid().ToString('N')
$runArgs = @($args)
if ($runArgs.Count -and $runArgs[0] -cmatch '^--console-q=(absent|[0-9a-f]{64})$') {
    $env:PMS_CONSOLE_Q = $Matches[1]
    $runArgs = @($runArgs | Select-Object -Skip 1)
}
function Test-ConsoleQ {
    if (!$env:PMS_CONSOLE_Q) { return $false }
    $q = Join-Path $root 'patrol_data\control\USER_Q'
    try {
        $sha = [Security.Cryptography.SHA256]::Create()
        $hash = if (Test-Path -LiteralPath $q) { [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($q))).Replace('-','').ToLowerInvariant() } else { 'absent' }
        return ($hash -ne $env:PMS_CONSOLE_Q)
    } catch { throw "無法核實 Q 事件，暫不啟動。$_" }
    finally { if ($sha) { $sha.Dispose() } }
}
function Get-HostProtectionEvent([datetime]$attemptStart, [datetime]$ended) {
    # The local Application provider records a command line but does not specify
    # whether enforcement killed the process. Preserve the event for review.
    $from = $ended.AddMinutes(-2)
    if ($attemptStart -gt $from) { $from = $attemptStart }
    try {
        $records = @(Get-WinEvent -FilterHashtable @{ LogName='Application'; Id=4662; StartTime=$from; EndTime=$ended.AddMinutes(2) } -ErrorAction Stop)
    } catch {
        if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*') { return }
        throw
    }
    $roots = @($root)
    if ($env:USERPROFILE -and $root.StartsWith($env:USERPROFILE + '\', [StringComparison]::OrdinalIgnoreCase)) {
        $roots += Join-Path (Split-Path -Parent $env:USERPROFILE) ('[username]' + $root.Substring($env:USERPROFILE.Length))
    }
    foreach ($record in $records) {
        if ($record.ProviderName -ne 'avp') { continue }
        $entry = [string]($record.Properties.Value -join ' ')
        if ($entry -notmatch '(?im)^ProcessCommandLine: ([^\r\n]+)') { continue }
        $command = $Matches[1]
        foreach ($folder in $roots) {
            $pattern = [regex]::Escape($folder) + '\\(?:tools\\sleep_supervisor\.py|patrol_data\\code_snapshots\\[^\\]+\\tools\\sleep_cmd\.py)(?:["\s]|$)'
            if ($command -match $pattern) {
                return @{ provider=$record.ProviderName; id=$record.Id; record=$record.RecordId; at=$record.TimeCreated.ToString('o') }
            }
        }
    }
}
function Record-Exit([string]$reason, [int]$code, $detail) {
    $entry = [ordered]@{ at=[DateTimeOffset]::Now.ToString('o'); session=$env:PMS_BACKGROUND_SESSION;
        attempt=$env:PMS_BACKGROUND_ATTEMPT; source=$reason; exit_code=$code; detail=$detail }
    $audit = Join-Path (Split-Path -Parent $log) 'background_exits.jsonl'
    try { [IO.File]::AppendAllText($audit, ($entry | ConvertTo-Json -Compress -Depth 4) + [Environment]::NewLine, $utf8) }
    catch { Write-Log "退出事件無法寫入 $_" }
    Write-Log "背景退出分類 $reason（代碼 $code）"
}
# Open-source edition: same default as the original background service
# (--pokemon-reload-auto on). setup.ps1 may record "pokemon_reload_auto": false.
$reloadAuto = $true
$settingsPath = Join-Path $root 'patrol_data\config\user_settings.json'
if (Test-Path -LiteralPath $settingsPath -PathType Leaf) {
    try {
        $userSettings = [IO.File]::ReadAllText($settingsPath, $utf8) | ConvertFrom-Json
        if ($null -ne $userSettings.pokemon_reload_auto -and $userSettings.pokemon_reload_auto -eq $false) { $reloadAuto = $false }
    } catch { Write-Log "無法讀取 user_settings.json，沿用預設（自動經寶可夢頁重載營地：開啟）。$_" }
}
if ($reloadAuto -and $runArgs -notcontains '--pokemon-reload-auto') { $runArgs += '--pokemon-reload-auto' }
$oneShot = @($runArgs | Where-Object { $_ -cin '--diagnose','--cycles','--verify-menu-return','--verify-pokemon-return' -or $_ -clike '--cycles=*' }).Count -gt 0
$failure = 0
$lease = $null
$wait = 0
$pendingExit = $null
function Get-RetrySeconds([int]$count) {
    if ($env:PMS_RESTART_WAIT_SECONDS -match '^[1-9][0-9]?$' -and !(Test-Path -LiteralPath (Join-Path $root 'AGENTS.md'))) {
        return [int]$env:PMS_RESTART_WAIT_SECONDS  # isolated wrapper fixture only
    }
    return 60 * [Math]::Min(3,$count)
}
try {
    while ($true) {
        try {
            if (Test-Path -LiteralPath $stopFile) {
                Record-Exit 'STOP_FILE' 0 ([IO.File]::ReadAllText($stopFile))
                exit 0
            }
            if (Test-ConsoleQ) { Record-Exit 'USER_Q_CHANGED' 0 $null; exit 0 }
            if (!$lease) {
                $lockDir = Join-Path $root 'patrol_data\locks'
                New-Item -ItemType Directory -Force $lockDir | Out-Null
                New-Item -ItemType Directory -Force (Split-Path -Parent $log) | Out-Null
                try { $lease = [IO.File]::Open((Join-Path $lockDir 'background.lock'),'OpenOrCreate','ReadWrite','None') }
                catch [IO.IOException] {
                    if (($_.Exception.HResult -band 65535) -in @(32,33)) { Write-Log '已有背景工作，略過重複啟動'; exit 0 }
                    throw
                }
            }
            if ($wait -gt 0 -or (Test-Path -LiteralPath $pauseFile) -or (Test-Path -LiteralPath $userPauseFile)) {
                Start-Sleep -Seconds 1
                if ($wait -gt 0) { $wait-- }
                continue
            }
            if ($pendingExit) {
                try { $security = Get-HostProtectionEvent $pendingExit.start $pendingExit.ended }
                catch {
                    if (!$pendingExit.queryFailed) {
                        Record-Exit 'HOST_EVENT_QUERY_FAILED' $pendingExit.code ([string]$_)
                        Write-Log '暫無法查核主機事件，保留原工作，冷卻後重新查詢。'
                    }
                    $pendingExit.queryFailed = $true
                    $wait = Get-RetrySeconds 1
                    continue
                }
                if ($security -and !$pendingExit.protectionRecorded) {
                    # v31 (F.38): the event names who logged, not who ended the service.
                    # Keep the record for review and resume after the normal F.28 backoff.
                    Write-Log "主機防護記錄本程式，事件 $($security.record)。保留紀錄供核對本機安全產品報告，依退避規則以 --resume 續作。"
                    Record-Exit 'HOST_PROTECTION_EVENT' $pendingExit.code $security
                    $pendingExit.protectionRecorded = $true
                    if ($oneShot) { exit 6 }
                }
                if ($oneShot) {
                    Record-Exit 'FINITE_INCOMPLETE' $pendingExit.code $null
                    if ($pendingExit.code -eq 0) { exit 7 }
                    exit $pendingExit.code
                }
                if (!$pendingExit.reviewed) {
                    $reason = if ($pendingExit.protectionRecorded) { 'HOST_PROTECTION_BACKOFF' } elseif ($pendingExit.code -in 0,7) { 'UNEXPECTED_ZERO_OR_INTERRUPT' } else { 'SUPERVISOR_FAILURE' }
                    Record-Exit $reason $pendingExit.code $null
                    $pendingExit.reviewed = $true
                    $failure++
                    $wait = Get-RetrySeconds $failure
                    Write-Log "=== $(Get-Date -Format s) 背景異常累計 $failure 次，等待 $wait 秒後核對並自動重啟"
                    if ($runArgs -notcontains '--resume') { $runArgs += '--resume' }
                    continue
                }
                # Rechecked the original event window once more after cooldown.
                $pendingExit = $null
            }
            if (Other-Controller) {
                Write-Log "=== $(Get-Date -Format s) 舊控制程序待確認，維持單一控制權，30 秒後再查"
                $wait = 30
                continue
            }
            $py = (Get-Command py.exe -ErrorAction Stop).Source
            Write-Log "=== $(Get-Date -Format s) 背景啟動（PowerShell）：py -3.12 -u tools\sleep_supervisor.py $($runArgs -join ' ')"
            # Consume both output streams even if a log write fails. Windows PowerShell
            # maps native stderr to ErrorRecord; do not tear down the child pipeline.
            if (Test-Path -LiteralPath $stopFile) { Record-Exit 'STOP_FILE' 0 ([IO.File]::ReadAllText($stopFile)); exit 0 }
            if (Test-ConsoleQ) { Record-Exit 'USER_Q_CHANGED' 0 $null; exit 0 }
            if ((Test-Path -LiteralPath $pauseFile) -or (Test-Path -LiteralPath $userPauseFile)) { continue }
            $ErrorActionPreference = 'Continue'
            $attemptStart = Get-Date
            $env:PMS_BACKGROUND_ATTEMPT = [guid]::NewGuid().ToString('N')
            $global:LASTEXITCODE = -1
            $null | & $py -3.12 -u (Join-Path $root 'tools\sleep_supervisor.py') @runArgs 2>&1 | ForEach-Object { Write-Log ([string]$_) }
            $code = $global:LASTEXITCODE
            $ErrorActionPreference = 'Stop'
            Write-Log "=== $(Get-Date -Format s) 背景程式結束（結束代碼 $code）"
            if (Test-Path -LiteralPath $stopFile) {
                Record-Exit 'STOP_FILE' $code ([IO.File]::ReadAllText($stopFile))
                exit 0
            }
            if (Test-ConsoleQ) { Record-Exit 'USER_Q_CHANGED' $code $null; exit 0 }
            $pin = Join-Path (Split-Path -Parent $log) ("service-" + $env:PMS_BACKGROUND_SESSION + ".json")
            $record = $null
            if (Test-Path -LiteralPath $pin) {
                try { $record = [IO.File]::ReadAllText($pin) | ConvertFrom-Json } catch { Write-Log "無法核實工作結束紀錄 $_" }
            }
            if ($record -and $record.job -eq $env:PMS_BACKGROUND_SESSION -and $record.attempt -eq $env:PMS_BACKGROUND_ATTEMPT -and
                $record.status -eq 'ended' -and $record.exit_code -eq $code -and $record.exit_reason) {
                Record-Exit $record.exit_reason $code $null
                exit $code
            }
            $pendingExit = @{ start=$attemptStart; ended=(Get-Date); code=$code; reviewed=$false; queryFailed=$false; protectionRecorded=$false }
            continue
        } catch {
            $ErrorActionPreference = 'Stop'
            Write-Log "=== $(Get-Date -Format s) 背景核對失敗 $_"
        }
        $failure++
        $wait = Get-RetrySeconds $failure
        Write-Log "=== $(Get-Date -Format s) 背景異常累計 $failure 次，等待 $wait 秒後核對並自動重啟"
        if ($runArgs -notcontains '--resume') { $runArgs += '--resume' }
    }
} finally { if ($lease) { $lease.Dispose() } }
