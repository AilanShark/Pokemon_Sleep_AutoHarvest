---
name: pokemon-sleep-autoharvest-fullscreen
description: 操作與維護 Pokémon Sleep AutoHarvest 全螢幕橫向版（Windows、MuMu 模擬器、ADB）。使用者要求安裝、首次設定、啟動、暫停、停止、查看狀態、診斷或排除這個程式的問題時使用。本程式自己完成營地巡場與收穫，代理只負責設定、啟停與查核，不用逐步點擊遊戲。
---

# Pokémon Sleep AutoHarvest 全螢幕橫向版：代理操作說明

[English](SKILL.en.md)

本資料夾是一套可以獨立長時間運行的自動化程式。正式運行時不需要 AI：巡場、辨識、點擊、驗證、出售、社群研究與異常復原都由程式自己完成。代理（AI 或其他自動化）的角色是協助使用者安裝、設定、啟動、停止、查看狀態與排除問題。

> 非官方工具。使用前請讓使用者了解自動化可能違反遊戲服務條款。

## 1. 何時使用

- 使用者說「安裝」「設定」「開始巡場」「暫停」「停止」「現在狀態如何」「為什麼停了」「幫我看紀錄」等，且對象是本資料夾的程式。
- 不適用：料理、換隊、每日好禮、睡眠相關操作（本程式沒有這些功能，見第 7 節）。

## 2. 先確認的事

1. 作業系統是 Windows 10／11，有 Windows PowerShell 5.1 與 Python 3.12（`py -3.12 --version`）。
2. 模擬器是 MuMu，已開啟 Root 與 ADB；遊戲為繁體中文介面。
3. 同一台電腦沒有其他自動化程式在控制同一台模擬器。可用下面的指令列出 Python 控制程序（只讀）：

   ```powershell
   Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'sleep_(cmd|supervisor)\.py' } | Select-Object ProcessId, CommandLine
   ```

   命令列路徑不在本資料夾的程序屬於別的安裝；不要停止或干擾它，也不要啟動本程式去控制同一台模擬器。
4. 已完成首次設定：`patrol_data\config\setup_complete.json`、`devices.json` 與 `patrol_data\state\runtime.json` 都存在。沒有就先做第 3 節。

## 3. 首次設定

在本資料夾執行（互動式，需要使用者回答）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

- 精靈會列出裝置並要求輸入編號。裝置必須由使用者親自選擇；代理不可替使用者猜一台。
- 只檢查不寫入：`setup.ps1 --check`，結束代碼 0 表示全部通過，1 表示有待處理項目（訊息會列出）。
- 首次設定讀取使用者選定的 MuMu 資訊並寫入本資料夾的設定與初始狀態；尚未連線時可經同意建立 ADB 連線。不會啟動遊戲或觸控；`--check` 只查環境和現有設定。

## 4. 啟動、暫停與停止

| 動作 | 指令（在本資料夾執行） |
|---|---|
| 開控制台（互動） | `powershell -NoProfile -ExecutionPolicy Bypass -File .\控制台.ps1` |
| 背景啟動新循環 | 控制台選 1 |
| 背景接續上次循環 | 控制台選 2，或 `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_background.ps1 -ExtraArgs --resume` |
| 暫停／繼續 | 控制台選 3，或 `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\control_background.ps1 -Action pause` |
| 正常停止 | 控制台選 4，或 `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\control_background.ps1 -Action stop` |
| 前景執行 | `powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1`（P 暫停、Q 停止） |
| 不觸控診斷 | 不觸控診斷：連線後做啟動核對並截圖辨識，不點擊或拖曳遊戲；啟動核對仍可能初始化遊戲顯示器或 Android 相容性設定。請在巡場停止時使用。 |

規則：

- 啟動前請使用者先開啟遊戲並停在營地。
- 使用者建立的 PAUSE 或按 P 的暫停，只能由使用者決定是否繼續；代理不要自行解除。
- 使用者建立的 STOP 不要刪除；控制台選 1 會依既有機制歸檔當下的 STOP 後再啟動。
- 不要用 `Stop-Process` 強制結束程序；一律用 STOP 正常停止，避免交易或社群研究中途中斷。
- 程式執行中不要修改 `AGENTS.md`（會觸發 RULES_CHANGED 停止），也不要手動操作模擬器（會被判為人工操作並等待 120 秒）。

## 5. 查看狀態（唯讀）

| 檔案 | 用途 |
|---|---|
| `patrol_data\state\supervisor_heartbeat.json` | `state`（starting、running、manual_wait、external_wait、user_paused、auto_wait、reset_requested、abnormal_paused、safety_stop、rule_stop、stopped、finite_end）、`reason`、`steps`、`inputs`、`updated_at`、`pid`、`program`、`code` |
| `patrol_data\state\supervisor.json` | 監督工作、連續 Reset 次數、目前子程序 PID、版本與指紋 |
| `patrol_data\state\runtime.json` | 循環進度、出售帳本（`accounts.<帳號>.bag_events`）、社群研究排程（`social_schedule`） |
| `patrol_data\state\background_console.log` | 背景執行的主控台輸出 |
| `patrol_data\runs\<日期>\` | 每個執行段的 `summary.txt`、事件與截圖 |

- 讀取 JSON 時用共用讀取（不要鎖住檔案），程式會持續原子替換這些檔案。
- 控制台選 D 會另開詳細資訊視窗，內容與上表一致。
- 心跳的 `state` 與控制台主畫面的對應：running→運行中；starting→啟動中；manual_wait、external_wait→保護等待中；auto_wait、reset_requested→自動復原中；user_paused→人工等待中；abnormal_paused、safety_stop、rule_stop→錯誤中（原因屬裝置連線類時顯示裝置離線）；stopped、finite_end 或沒有程序→已停止。

## 6. 排除問題的順序

1. 讀心跳的 `state` 與 `reason`，再看最新執行段的 `summary.txt` 最後幾行。
2. 依 `docs\使用指南.md` 第 10 節的錯誤代碼表處理。常見：`MUMU_PORT_NOT_READY`（模擬器未開）、`DEVICE_MISMATCH`（選錯實例，重新設定）、`Runtime absent; use init`（重新執行 setup.ps1）、`LANDSCAPE_UNVERIFIED`（遊戲顯示器不是 16:10 橫向）。
3. 一般程式異常或卡死由監督程序按 30 秒冷卻續作，疑似人工操作固定停手 120 秒，安全或指紋複查依 60／120／180 秒退避。單一階段重試仍有上限；使用者暫停與停止不會被自動解除。
4. 需要修改程式時，先停止程式，依 `AGENTS.md` 第 10 節的開發規則修改並執行離線測試（`docs\使用指南.md` 第 9 節）。

## 7. 功能對照：本程式有與沒有的部分

| 功能 | 狀態 | 說明 |
|---|---|---|
| 營地垂直巡場 | 已實作 | 中心 → 上緣 → 中心 → 下緣 → 中心；每循環 4 圈。依營地校正倍率，確認位置才計圈。 |
| 營地收成 | 已實作 | 辨識氣泡所屬幫手後點身體，不直接點氣泡；幫忙後以核對通過的座標做水平雙列補收，殘留掉落用新畫面逐一處理。主技能使畫面變動時先等待與重定位；糖果氣泡本身不觸發雙列連點。被介面遮住或無法可靠定位時延期，不盲點。 |
| 包包滿時出售食材 | 已實作 | 只在食材因滿額或超額而收不進去，或有主技能受阻的明確提示時出售。容量讀取 X/Y，不固定為 800；每筆 11 個，排除美味尾巴且核對待售數量及差額。交易不明就查帳，不重送。 |
| 好友（社群）研究 | 已實作 | 臺灣時間每日 00、04、08、12、16、20 時到期，安全時補最近一個時段。只領取已有的報酬，不管理好友；已記錄回執不重領。符合條件時可關閉已領取的食材券 S 清單，不會消耗食材券。 |
| 異常與錯誤視窗處理、監督重啟 | 已實作 | 見 `AGENTS.md` 第 8 節。 |
| 自動料理（三餐、自選料理、追加食材） | 未實作 | 未來可能的功能；目前請使用者自行操作。 |
| 自動組隊、換隊 | 未實作 | 未來可能的功能。 |
| 每日好禮（含免費項目） | 未實作 | 未來可能的功能。 |
| 以作業系統或代理平台排程定時喚起代理執行 | 未實作 | 本程式採常駐背景執行與內建時段排程，不需要建立 Windows 工作排程或代理排程。 |
| 直式 1080×1920 或其他模擬器 | 不支援 | 本版只支援 MuMu 的 16:10 橫向遊戲顯示器。 |

## 8. 不可以做的事

- 不替使用者選擇裝置、不切換到其他模擬器或實體手機。
- 不修改 MuMu 本體設定、Display 0、裝置時區、Windows 電源或防毒設定。
- 不清除 `patrol_data\state\` 的帳本或排程紀錄（會造成重複出售或重複領取）。
- 不把 `devices.json`、`user_settings.json`、`patrol_data\state\`、`patrol_data\runs\`、截圖與紀錄上傳或分享。
- 不聲稱本程式是官方工具。
