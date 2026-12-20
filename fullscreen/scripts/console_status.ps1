# Pokémon Sleep AutoHarvest（全螢幕版）控制台共用的唯讀狀態函式。
# 由 control_panel.ps1（主畫面）與 control_details.ps1（詳細資訊視窗）dot-source。
# 只讀取心跳、監督紀錄、runtime.json 與控制檔，不寫入任何檔案、不送任何操作。
# 呼叫端須先定義：$root $data $control $heartbeatPath $supervisorPath $runtimePath $protectedWaitPath $consoleLog

$script:IngredientNames = @{
    beansausage        = '豆製肉'
    fancyapple         = '特選蘋果'
    fancyegg           = '特選蛋'
    fieryherb          = '火辣香草'
    glossyavocado      = '嫩亮酪梨'
    greengrasscorn     = '萌綠玉米'
    greengrasssoybeans = '萌綠大豆'
    honey              = '甜甜蜜'
    largeleek          = '粗枝大蔥'
    moomoomilk         = '哞哞鮮奶'
    plumppumpkin       = '沉甸甸南瓜'
    pureoil            = '純粹油'
    rousingcoffee      = '醒腦咖啡豆'
    slowpoketail       = '美味尾巴'
    snackablenuts      = '一口堅果'
    snoozytomato       = '好眠番茄'
    softpotato         = '窩心洋芋'
    soothingcacao      = '放鬆可可'
    tastymushroom      = '品鮮蘑菇'
    warmingginger      = '暖暖薑'
}

function Read-JsonSafe([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    try {
        # Copy one complete file generation. Even a delete-sharing reader
        # can delay os.replace while Windows PowerShell converts large JSON.
        $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
        $sr = $null
        $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, $share)
        try {
            $sr = [System.IO.StreamReader]::new($fs, [System.Text.Encoding]::UTF8, $true)
            $raw = $sr.ReadToEnd()
        } finally {
            if ($null -ne $sr) { $sr.Dispose() }
            else { $fs.Dispose() }
        }
        if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
        return ($raw | ConvertFrom-Json -ErrorAction Stop)
    } catch {
        return $null
    }
}

function Format-IngredientName([string]$key) {
    if ([string]::IsNullOrWhiteSpace($key)) { return '未指定' }
    if ($script:IngredientNames.ContainsKey($key)) {
        return ("{0}（{1}）" -f $script:IngredientNames[$key], $key)
    }
    return $key
}

function Get-Running {
    # Display only: processes started from THIS folder (the launchers pass absolute
    # script paths). Starting is still refused while any controller runs on the PC
    # (start_background.ps1), so two copies never drive the same device.
    $mine = [regex]::Escape(($root.TrimEnd('\') + '\'))
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Name -eq 'python.exe' -and $_.CommandLine -match 'sleep_supervisor\.py|sleep_cmd\.py' -and
            ($_.CommandLine -imatch $mine -or $_.CommandLine -notmatch '[A-Za-z]:\\[^"]*sleep_(supervisor|cmd)\.py')
        }
}

function Get-OtherControllers {
    # Controllers of another folder on this PC (for example a second copy).
    $mine = [regex]::Escape(($root.TrimEnd('\') + '\'))
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Name -eq 'python.exe' -and $_.CommandLine -match '[A-Za-z]:\\[^"]*sleep_(supervisor|cmd)\.py' -and
            $_.CommandLine -inotmatch $mine
        }
}

function Read-InstalledPatrolVersion {
    # Same order and NUL-delimited bytes as patrol_guard.code_fingerprint.
    $dir = Join-Path $root 'tools'
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        [string[]]$names = @([IO.Directory]::EnumerateFiles($dir) | Where-Object {
            [IO.Path]::GetExtension($_) -in '.py','.ps1'
        } | ForEach-Object { [IO.Path]::GetFileName($_) })
        [Array]::Sort($names,[StringComparer]::Ordinal)
        $version = $null
        foreach ($name in $names) {
            $prefix = [Text.Encoding]::UTF8.GetBytes($name + [char]0)
            $body = [IO.File]::ReadAllBytes((Join-Path $dir $name))
            if ($name -eq 'sleep_cmd.py' -and [Text.Encoding]::UTF8.GetString($body) -cmatch '(?m)^PROGRAM_VERSION\s*=\s*"([^"]+)"') {
                $version = $Matches[1]
            }
            [void]$sha.TransformBlock($prefix,0,$prefix.Length,$null,0)
            [void]$sha.TransformBlock($body,0,$body.Length,$null,0)
            [void]$sha.TransformBlock([byte[]]@(0),0,1,$null,0)
        }
        [void]$sha.TransformFinalBlock([byte[]]@(),0,0)
        if ($version) {
            return [pscustomobject]@{ program=$version; code=[BitConverter]::ToString($sha.Hash).Replace('-','').Substring(0,12).ToLowerInvariant() }
        }
    } catch { return $null }
    finally { $sha.Dispose() }
}

function Format-ProtectionNotice($record,[bool]$stopped) {
    # Read only. Monotonic expiry and reboot recovery belong to the worker.
    # manual_wait is exactly 120 s; auto_wait is 120 s (manual-related) or the fixed 30 s program-error wait.
    if (!$record -or $record.kind -notin 'manual_wait','auto_wait' -or
            $record.started -isnot [ValueType] -or $record.until -isnot [ValueType]) {
        return '禁觸保護檔尚未核實，請保留原檔。'
    }
    $span = [double]$record.until - [double]$record.started
    $seconds = @(120) + @(if ($record.kind -eq 'auto_wait') { 30 }) |
        Where-Object { [Math]::Abs($span - $_) -le 0.001 } | Select-Object -First 1
    if ($null -eq $seconds) { return '禁觸保護檔尚未核實，請保留原檔。' }
    if ($stopped) { return "保留 $seconds 秒禁觸紀錄。程式已停止，啟動後由巡場程序核對剩餘時間。" }
    return "已有 $seconds 秒禁觸紀錄，由巡場程序核對剩餘時間與畫面。"
}

function Get-SalePanelRows($account) {
    # A completed capacity check may have no submission. Do not infer a sale
    # from last_sale_resolved, array order, the selected item or a budget.
    $events = $account.bag_events
    if (-not $events) { return }
    $recent = $account.last_sale_resolved
    $selected = $null
    $when = [datetimeoffset]::MinValue
    foreach ($property in $events.PSObject.Properties) {
        $row = $property.Value
        if (-not $row -or $row.event_id -cne $property.Name) { continue }
        if ($row.sale_submission_status -ne 'CONFIRMED' -or $row.resolution_status -ne 'RESOLVED') { continue }
        if ($recent.event_id -ceq $property.Name -and $recent.status -eq 'SPACE_VERIFIED') { continue }
        $stamp = [datetimeoffset]::MinValue
        if (-not [datetimeoffset]::TryParse([string]$row.resolved_at, [ref]$stamp) -or $stamp -le $when) { continue }
        $selected = $row
        $when = $stamp
    }
    if ($selected) {
        $entries = @()
        if ($selected.transactions) { $entries = @($selected.transactions) }
        $parts = @()
        $sum = 0
        $valid = $true
        if ($entries.Count -gt 0) {
            foreach ($tx in $entries) {
                if ([string]::IsNullOrWhiteSpace([string]$tx.item) -or [string]$tx.quantity -cne '11') {
                    $valid = $false
                    break
                }
                $sum += [int]$tx.quantity
                $parts += ("{0}×{1}" -f (Format-IngredientName ([string]$tx.item)), $tx.quantity)
            }
        } else {
            # Older confirmed rows have explicit quantity and item but no transaction list.
            $valid = [string]$selected.sale_quantity -ceq '11' -and -not [string]::IsNullOrWhiteSpace([string]$selected.sale_item)
            if ($valid) { $sum = [int]$selected.sale_quantity }
        }
        if ($null -ne $selected.total_sold_quantity -and [string]$sum -cne [string]$selected.total_sold_quantity) { $valid = $false }
        if ($null -ne $selected.completed_sales_count -and [string]$selected.completed_sales_count -cne [string][Math]::Max(1, $entries.Count)) { $valid = $false }
        if ($valid) {
            $item = if ($entries.Count -gt 1) {
                ($parts -join '、') + ("（共 {0} 筆 {1} 個）" -f $entries.Count, $sum)
            } else {
                $name = if ($entries.Count) { $entries[0].item } else { $selected.sale_item }
                "{0} ×{1} 個" -f (Format-IngredientName ([string]$name)), $sum
            }
            $space = $selected.available_space
            $detail = if ($null -ne $space.used -and $null -ne $space.total) { "售後 $($space.used)/$($space.total)" } else { '已確認回執' }
            [pscustomobject]@{ Tone = 'Green'; Line = ("最近出售：{0}  ｜  {1}（{2}，{3}）" -f $item, $detail, $selected.resolved_at, $selected.event_id) }
        } else {
            [pscustomobject]@{ Tone = 'Yellow'; Line = ("最近出售資料待核對（{0}）" -f $selected.event_id) }
        }
    }
    if ($recent.status -ne 'SPACE_VERIFIED' -or -not $recent.event_id) { return }
    $entry = $events.PSObject.Properties[[string]$recent.event_id]
    if (-not $entry) { return }
    $check = $entry.Value
    if ($check.event_id -cne $recent.event_id -or $check.resolution_status -ne 'RESOLVED' -or
            $check.sale_submission_status -ne 'NOT_SUBMITTED' -or $check.transactions -or
            [string]$recent.transactions_count -cne '0' -or [string]$recent.total_sold_quantity -cne '0' -or
            ($null -ne $check.total_sold_quantity -and [string]$check.total_sold_quantity -cne '0')) { return }
    $space = $check.available_space
    if ($null -eq $space.used -or $null -eq $space.total -or
            $space.used -ne $recent.available_space.used -or $space.total -ne $recent.available_space.total -or
            [string]$space.used -notmatch '^\d{1,6}$' -or [string]$space.total -notmatch '^[1-9]\d{0,5}$' -or
            [int]$space.used -ge [int]$space.total) { return }
    [pscustomobject]@{ Tone = 'Gray'; Line = ("最近查包：{0}/{1}  ｜  有空間，未出售（{2}，{3}）" -f $space.used, $space.total, $check.resolved_at, $check.event_id) }
}

# Reasons that mean the configured device itself cannot be reached.
$script:DeviceOfflinePattern = 'DEVICE_UNAVAILABLE|DEVICE_DISCONNECTED|ADB_NOT_CONNECTED|ADB_SERVER_FAILED|MUMU_PORT_NOT_READY|ANDROID_BOOTING|EMULATOR_GRAPHICS_UNAVAILABLE|device offline|unauthorized|no devices'

function Get-StatusSummary {
    # One short state for the main screen, derived only from the program's own
    # records (process chain, heartbeat state and reason, control markers).
    # Priority: processes absent -> stopped / error / device offline; then the
    # heartbeat state of the running patrol child; markers refine the note.
    param($Running, $Heartbeat, [bool]$Setup = $true, $Others = $null)
    $running = @($Running)
    $child = $running | Where-Object { $_.CommandLine -match 'sleep_cmd\.py' } | Select-Object -First 1
    $sup = $running | Where-Object { $_.CommandLine -match 'sleep_supervisor\.py' } | Select-Object -First 1
    $hb = $Heartbeat
    $state = if ($hb) { [string]$hb.state } else { '' }
    $reason = if ($hb -and $hb.reason) { [string]$hb.reason } else { '' }
    $short = if ($reason) { $reason.Substring(0, [Math]::Min(60, $reason.Length)) } else { '' }
    $paused = (Test-Path -LiteralPath (Join-Path $control 'PAUSE')) -or (Test-Path -LiteralPath (Join-Path $control 'USER_P'))
    $stopMarker = Test-Path -LiteralPath (Join-Path $control 'STOP')
    $protected = Test-Path -LiteralPath $protectedWaitPath
    $offline = $reason -match $script:DeviceOfflinePattern
    function New-Status([string]$s,[string]$n,[string]$c) { [pscustomobject]@{ State=$s; Note=$n; Color=$c } }

    if (-not $child -and -not $sup) {
        if (-not $Setup) { return New-Status '已停止' '尚未完成首次設定，請選 S' 'DarkGray' }
        if ($null -eq $Others) { $Others = @(Get-OtherControllers) }
        if (@($Others).Count -gt 0) { return New-Status '已停止' '本機另一個資料夾的自動化程式正在執行，本版不會啟動' 'DarkGray' }
        if ($stopMarker) { return New-Status '已停止' '已建立 STOP，選 1 可重新啟動' 'DarkGray' }
        if ($offline -and $state -in 'safety_stop','abnormal_paused','reset_requested','rule_stop') { return New-Status '裝置離線' '無法與指定裝置連線，請確認模擬器已開啟' 'Red' }
        if ($state -in 'safety_stop','abnormal_paused','rule_stop') { return New-Status '錯誤中' ("最後停止原因：{0}" -f $(if ($short) { $short } else { $state })) 'Red' }
        return New-Status '已停止' '巡場程序目前未執行' 'DarkGray'
    }
    if (-not $child) {
        if ($state -eq 'reset_requested' -or $state -eq 'auto_wait') { return New-Status '自動復原中' '監督程序將依既有機制重新啟動巡場' 'Yellow' }
        if ($state -eq 'manual_wait') { return New-Status '保護等待中' '疑似人工操作，固定 120 秒不觸控' 'Yellow' }
        if ($offline) { return New-Status '裝置離線' '監督程序正在等待指定裝置恢復連線' 'Red' }
        return New-Status '啟動中' '監督程序正在啟動巡場程序' 'Yellow'
    }
    if (-not $hb -or $hb.pid -ne $child.ProcessId) { return New-Status '啟動中' '巡場程序正在初始化、連接裝置或檢查運行環境' 'Yellow' }
    switch ($state) {
        'starting'        { if ($offline) { return New-Status '裝置離線' '正在等待指定裝置恢復連線' 'Red' }
                            return New-Status '啟動中' '正在初始化、連接裝置或檢查運行環境' 'Yellow' }
        'running'         { if ($paused) { return New-Status '人工等待中' '已建立暫停標記，程式會停在安全點，選 3 繼續' 'Yellow' }
                            if ($protected) { return New-Status '保護等待中' '禁觸保護計時中，結束後自動核對畫面' 'Yellow' }
                            return New-Status '運行中' '正在執行巡場、收穫或其他例行作業' 'Green' }
        'manual_wait'     { return New-Status '保護等待中' '疑似人工操作，固定 120 秒不觸控' 'Yellow' }
        'external_wait'   { return New-Status '保護等待中' '其他 App 在前景，等待遊戲回到前景' 'Yellow' }
        'user_paused'     { return New-Status '人工等待中' '已人工暫停，不會自動恢復，選 3 繼續' 'Yellow' }
        'auto_wait'       { if ($offline) { return New-Status '裝置離線' '暫時無法與指定裝置連線，等待後自動重試' 'Red' }
                            return New-Status '自動復原中' '遇到暫時阻礙，等待後依既有機制自動續作' 'Yellow' }
        'reset_requested' { if ($offline) { return New-Status '裝置離線' '無法與指定裝置連線，監督程序將重試' 'Red' }
                            return New-Status '自動復原中' '等待監督程序重新啟動巡場' 'Yellow' }
        'abnormal_paused' { return New-Status '錯誤中' ("異常暫停，需要人工處理：{0}" -f $short) 'Red' }
        'safety_stop'     { if ($offline) { return New-Status '裝置離線' '無法與指定裝置連線' 'Red' }
                            return New-Status '錯誤中' ("安全停止：{0}" -f $short) 'Red' }
        'rule_stop'       { return New-Status '錯誤中' ("依規則停止：{0}" -f $short) 'Red' }
        'stopped'         { return New-Status '已停止' '巡場程序正在結束' 'DarkGray' }
        'finite_end'      { return New-Status '已停止' '已完成指定的循環數' 'DarkGray' }
        default           { return New-Status '啟動中' ("狀態 {0}" -f $state) 'Yellow' }
    }
}

function Show-StatusDetails {
    # The original console's full status block, unchanged in content.
    $running = @(Get-Running)
    $child = $running | Where-Object { $_.CommandLine -match 'sleep_cmd\.py' } | Select-Object -First 1
    $sup = $running | Where-Object { $_.CommandLine -match 'sleep_supervisor\.py' } | Select-Object -First 1
    $hb = Read-JsonSafe $heartbeatPath
    $supState = Read-JsonSafe $supervisorPath
    $serialText = if ($hb -and $hb.serial) { $hb.serial } elseif ($supState -and $supState.serial) { $supState.serial } else { '（尚未記錄）' }
    $summary = Get-StatusSummary -Running $running -Heartbeat $hb -Setup ((Test-Path -LiteralPath (Join-Path $data 'config\setup_complete.json')) -and (Test-Path -LiteralPath (Join-Path $data 'config\devices.json')) -and (Test-Path -LiteralPath $runtimePath))
    Write-Host ("目前狀態：{0}（{1}）" -f $summary.State, $summary.Note) -ForegroundColor $summary.Color

    if ($child) {
        Write-Host ("巡場程序 PID {0}  ｜  監督程序 PID {1}  ｜  連線裝置 {2}" -f $child.ProcessId, $(if ($sup) { $sup.ProcessId } else { '-' }), $serialText) -ForegroundColor Green
    } elseif ($sup) {
        Write-Host ("巡場程序 PID -（重新啟動中）  ｜  監督程序 PID {0}  ｜  連線裝置 {1}" -f $sup.ProcessId, $serialText) -ForegroundColor Yellow
    } else {
        Write-Host ("巡場程序 PID -  ｜  監督程序 PID -  ｜  目標裝置 {0}" -f $serialText) -ForegroundColor DarkGray
    }

    if (-not $child) {
        $installed = Read-InstalledPatrolVersion
        if ($installed) {
            Write-Host ("已安裝版本：{0}  ｜  程式指紋：{1}" -f $installed.program,$installed.code) -ForegroundColor Cyan
        } else { Write-Host '已安裝版本：無法核實' -ForegroundColor Yellow }
    }
    if ($hb -or $supState) {
        $verText = if ($hb -and $hb.program) { $hb.program } elseif ($supState -and $supState.version) { $supState.version } else { '-' }
        $codeText = if ($hb -and $hb.code) { $hb.code } elseif ($supState -and $supState.code) { $supState.code } else { '-' }
        $resetsText = if ($supState -and $null -ne $supState.consecutive_resets) { $supState.consecutive_resets } else { 0 }
        $versionLabel = if ($child -and $hb -and $hb.pid -eq $child.ProcessId) { '運行版本' } elseif ($hb -and $hb.program) { '上次心跳版本' } else { '監督紀錄版本' }
        Write-Host ("{0}：{1}  ｜  程式指紋：{2}  ｜  連續 Reset：{3} 次" -f $versionLabel, $verText, $codeText, $resetsText) -ForegroundColor Gray
    }

    if ($hb) {
        $states = @{ running = '巡場中'; manual_wait = '人工操作等待（120 秒）'; auto_wait = '暫時阻礙，等待後續作';
                     external_wait = '其他 App 在前景，等待中'; user_paused = '已暫停（PAUSE）'; abnormal_paused = '異常暫停';
                     safety_stop = '安全停止'; stopped = '已停止'; starting = '啟動中'; reset_requested = '等待 Reset 重新啟動';
                     rule_stop = '依規則停止'; finite_end = '已完成指定循環' }
        $label = $states[[string]$hb.state]; if (-not $label) { $label = $hb.state }
        $stepInfo = if ($null -ne $hb.steps -and $null -ne $hb.inputs) { "  ｜  累計 $($hb.steps) 步 ／ $($hb.inputs) 次輸入" } else { '' }
        Write-Host ("最後狀態：{0}（更新時間 {1}）{2}" -f $label, $hb.updated_at, $stepInfo)
        if ($hb.reason) { Write-Host ("原因：{0}" -f ([string]$hb.reason).Substring(0, [Math]::Min(160, ([string]$hb.reason).Length))) -ForegroundColor Yellow }
    } elseif (Test-Path -LiteralPath $heartbeatPath) {
        Write-Host '最後狀態：無法讀取'
    } else {
        Write-Host '最後狀態：尚無心跳紀錄（程式尚未執行過）' -ForegroundColor DarkGray
    }

    $rt = Read-JsonSafe $runtimePath
    if ($rt) {
        try {
            if ($rt.runs) {
                $runProps = @($rt.runs.PSObject.Properties)
                if ($runProps.Count -gt 0) {
                    $lastRun = $runProps[$runProps.Count - 1].Value
                    $cycNum = if ($null -ne $lastRun.trigger_count) { $lastRun.trigger_count } else { '-' }
                    $doneLaps = if ($null -ne $lastRun.completed_laps) { $lastRun.completed_laps } else { 0 }
                    $goalLaps = if ($lastRun.parameters -and $null -ne $lastRun.parameters.laps) { $lastRun.parameters.laps } else { 4 }
                    $dirCount = if ($lastRun.direction_stages) { @($lastRun.direction_stages).Count } else { 0 }
                    $runStatus = if ($lastRun.status) { $lastRun.status } else { '-' }
                    Write-Host ("巡場進度：第 {0} 循環  ｜  已完成 {1}/{2} 圈（已核實方向階段 {3}/{4}，狀態 {5}）" -f $cycNum, $doneLaps, $goalLaps, $dirCount, ($goalLaps * 2), $runStatus) -ForegroundColor Cyan
                }
            }
            if ($rt.accounts) {
                $accProp = @($rt.accounts.PSObject.Properties) | Select-Object -First 1
                if ($accProp) {
                    $acc = $accProp.Value
                    $activeSaleId = if ($acc.active_bag_event_id) { $acc.active_bag_event_id } elseif ($acc.cmd_ingredient_blocked) { $acc.cmd_ingredient_blocked } else { $null }
                    if ($activeSaleId -and $acc.bag_events) {
                        $aeProp = $acc.bag_events.PSObject.Properties[$activeSaleId]
                        if ($aeProp -and $aeProp.Value.sale_phase) {
                            $ae = $aeProp.Value
                            Write-Host ("進行中出售：{0}  ｜  階段 {1}  ｜  候選 {2}" -f $activeSaleId, $ae.sale_phase, (Format-IngredientName ([string]$ae.sale_item))) -ForegroundColor Yellow
                        }
                    }
                    foreach ($notice in (Get-SalePanelRows $acc)) {
                        Write-Host $notice.Line -ForegroundColor $notice.Tone
                    }
                    if ($acc.last_sale_failure -and $acc.last_sale_failure.reason) {
                        $lf = $acc.last_sale_failure
                        Write-Host ("最近取消出售：{0}（連續 {1} 次，{2}）" -f $lf.reason, $lf.consecutive_count, $lf.at) -ForegroundColor Yellow
                    }
                    if ($acc.social_schedule) {
                        $ss = $acc.social_schedule
                        $slotTxt = if ($ss.last_success_slot) { ([string]$ss.last_success_slot).Substring(0, [Math]::Min(16, ([string]$ss.last_success_slot).Length)) } else { '尚無紀錄' }
                        $resTxt = if ($ss.result) { $ss.result } else { '-' }
                        Write-Host ("社群研究：最近完成時段 {0}（{1}）" -f $slotTxt, $resTxt) -ForegroundColor Gray
                    }
                }
            }
        } catch {}
    }
    Write-Host '社群研究固定排程：臺灣時間（UTC+8）每日 00、04、08、12、16、20 時' -ForegroundColor Gray

    if (Test-Path -LiteralPath $protectedWaitPath) {
        Write-Host (Format-ProtectionNotice (Read-JsonSafe $protectedWaitPath) (-not ($sup -or $child))) -ForegroundColor Yellow
    }
    if ((Test-Path -LiteralPath (Join-Path $control 'PAUSE')) -or (Test-Path -LiteralPath (Join-Path $control 'USER_P'))) { Write-Host '目前有 PAUSE 暫停標記：程式已人工暫停（不會自動恢復），在控制台選 3 可繼續' -ForegroundColor Yellow }
    if (Test-Path -LiteralPath (Join-Path $control 'STOP')) { Write-Host '目前有 STOP 停止標記：在控制台選 1 可核實並歸檔此次選擇前的原 STOP 並啟動新循環（新 STOP 或 Q 優先）。' -ForegroundColor Yellow }
}
