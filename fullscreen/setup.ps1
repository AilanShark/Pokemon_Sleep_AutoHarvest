# Pokémon Sleep AutoHarvest（全螢幕版）首次設定精靈
#
# 用法（在專案資料夾開啟 Windows PowerShell）：
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1           互動設定
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 --check   只檢查，不寫入
# 或雙擊 scripts\make_shortcuts.ps1 建立的「首次設定.lnk」，也可以在控制台選 S。
# 精靈只做唯讀檢查並寫入 patrol_data\config\devices.json、user_settings.json、setup_complete.json，
# 第一次另建立 patrol_data\state\runtime.json（與 tools\patrol_guard.py init 相同），
# 不啟動遊戲、不點擊畫面、不修改模擬器、Android、電源或系統執行原則。
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
try {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [Console]::OutputEncoding = $utf8
    [Console]::InputEncoding = $utf8
    $Host.UI.RawUI.WindowTitle = 'Pokemon Sleep - Setup'
} catch {}

function Wait-BeforeClose {
    if ([Environment]::GetCommandLineArgs() -match '^-NonI') { return }
    try { Read-Host '按 Enter 關閉視窗' | Out-Null } catch {}
}

$py = Get-Command py.exe -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host '找不到 py.exe（Python Launcher）。請先安裝 Python 3.12（安裝時勾選「py launcher」與「Add python.exe to PATH」），再重新執行 setup.ps1。' -ForegroundColor Yellow
    Write-Host '下載：https://www.python.org/downloads/windows/'
    Wait-BeforeClose
    exit 1
}
& $py.Source -3.12 -c "import sys" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '找不到 Python 3.12。請安裝 Python 3.12（py -0p 可列出已安裝版本），再重新執行 setup.ps1。' -ForegroundColor Yellow
    Wait-BeforeClose
    exit 1
}

# GitHub ZIP 解壓後檔案帶有「來自網際網路」標記；程式以 RemoteSigned 呼叫 OCR 腳本，只解除本專案這個腳本的標記。
$ocr = Join-Path $root 'tools\sleep_ocr.ps1'
if (Get-Item -LiteralPath $ocr -Stream Zone.Identifier -ErrorAction SilentlyContinue) {
    try { Unblock-File -LiteralPath $ocr; Write-Host '已解除 tools\sleep_ocr.ps1 的下載封鎖標記（遊戲提示 OCR 需要）。' }
    catch { Write-Host "無法解除 tools\sleep_ocr.ps1 的封鎖標記：$($_.Exception.Message)" -ForegroundColor Yellow }
}

$env:PYTHONUTF8 = '1'
$code = 1
Push-Location -LiteralPath $root
try {
    & $py.Source -3.12 -B -u (Join-Path $root 'setup\setup_wizard.py') @args
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
Wait-BeforeClose
exit $code
