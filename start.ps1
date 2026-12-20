# Pokémon Sleep AutoHarvest（全螢幕版）：前景啟動
#
# 用法（在專案資料夾開啟 Windows PowerShell）：
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1 [選項]
# 或雙擊 scripts\make_shortcuts.ps1 建立的「前景啟動巡場.lnk」（不帶選項）。
# 第一次使用前請先執行 setup.ps1 完成首次設定。
# Windows 11 右鍵「用 PowerShell 執行」不略過執行原則，預設原則下會一閃就關閉。
# 選項原樣交給 tools\sleep_supervisor.py，例如：
#   --cycles 1          完成一個四圈循環後停止
#   --diagnose          唯讀檢查模擬器、前景與營地辨識（不送任何操作）
#   --resume            接續上次未完成的循環
#   --pokemon-reload-auto  允許自動經「寶可夢」頁面重載營地（背景執行預設開啟，見 user_settings.json）
# 裝置由 setup.ps1 寫入 patrol_data\config\devices.json；不需要也不建議手動加 --serial。
# 視窗內：P = 暫停／繼續，Q 或 Ctrl+C = 停止。Reset 監督程序 tools\sleep_supervisor.py 不需要 AI。
# 背景（無視窗）執行請用 控制台.ps1 或 scripts\start_background.ps1。

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
try {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [Console]::OutputEncoding = $utf8
    [Console]::InputEncoding = $utf8
    $Host.UI.RawUI.WindowTitle = 'Pokemon Sleep - Harvest'
} catch {}

function Wait-BeforeClose {
    # 等同 start.cmd 的 pause：非 0 結束時保留視窗讓使用者看到原因（非互動模式則略過）。
    if ([Environment]::GetCommandLineArgs() -match '^-NonI') { return }
    try { Read-Host '按 Enter 關閉視窗' | Out-Null } catch {}
}

# 開源版：未完成首次設定（setup.ps1）前不操作任何裝置。
$config = Join-Path $root 'patrol_data\config'
if (-not (Test-Path -LiteralPath (Join-Path $config 'setup_complete.json') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $config 'devices.json') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $root 'patrol_data\state\runtime.json') -PathType Leaf)) {
    Write-Host '尚未完成首次設定，未啟動。請先執行 setup.ps1（或在控制台選 S）選擇要操作的裝置。' -ForegroundColor Yellow
    Wait-BeforeClose
    exit 2
}

$py = Get-Command py.exe -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host '找不到 py.exe（Python Launcher）。請先安裝 Python 3.12（安裝時勾選 py launcher），再執行 pip install -r requirements.txt。' -ForegroundColor Yellow
    Wait-BeforeClose
    exit 1
}

# 從 GitHub 下載的 ZIP 解壓後，檔案帶有「來自網際網路」標記。程式以 RemoteSigned 呼叫
# tools\sleep_ocr.ps1 讀取遊戲提示文字，該標記會讓 Windows 拒絕執行，所以只解除本專案這個腳本的標記。
$ocr = Join-Path $root 'tools\sleep_ocr.ps1'
if (Get-Item -LiteralPath $ocr -Stream Zone.Identifier -ErrorAction SilentlyContinue) {
    try { Unblock-File -LiteralPath $ocr; Write-Host '已解除 tools\sleep_ocr.ps1 的下載封鎖標記（遊戲提示 OCR 需要）。' }
    catch { Write-Host "無法解除 tools\sleep_ocr.ps1 的封鎖標記：$($_.Exception.Message)" -ForegroundColor Yellow }
}

$env:PYTHONUTF8 = '1'
Write-Host 'Pokémon Sleep AutoHarvest（全螢幕版）'
Write-Host '操作裝置：首次設定寫入的 patrol_data\config\devices.json（重新設定請執行 setup.ps1）'
Write-Host 'P = 暫停／繼續    Q 或 Ctrl+C = 停止'
Write-Host 'Reset 監督程序：tools\sleep_supervisor.py（不需要 AI）'

$code = 1
Push-Location -LiteralPath $root
try {
    & $py.Source -3.12 -u (Join-Path $root 'tools\sleep_supervisor.py') @args
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($code -ne 0) { Wait-BeforeClose }
exit $code
