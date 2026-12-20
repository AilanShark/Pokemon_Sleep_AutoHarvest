# CHANGELOG

本檔記錄全螢幕橫向版（`fullscreen/`）開源版本的變更。格式參考 Keep a Changelog。
This file records changes to the open-source FullScreen landscape edition (`fullscreen/`).

## [1.0.0] - 2026-12-19

第一個開源版本。First open-source release.

### 來源 / Source

- 巡場程式 `tools\` 取自作者個人環境運行中的 `2026-12-19-fullscreen-v35e06`（程式指紋 `33eac9c0d9a3`），程式碼未修改，指紋相同。
  The patrol program in `tools\` comes from the author's running `2026-12-19-fullscreen-v35e06` (code fingerprint `33eac9c0d9a3`), unchanged, with the same fingerprint.

### 新增 / Added

- 首次設定精靈 `setup.ps1`（`setup\setup_wizard.py`）：檢查 Python、套件與 Windows OCR，尋找 adb.exe，讓使用者選擇 MuMu 裝置，產生 `devices.json`、`user_settings.json` 並建立狀態檔。
  First-run setup wizard: checks Python, packages and Windows OCR, finds adb.exe, lets the user choose the MuMu device, writes `devices.json` and `user_settings.json`, and creates the state file.
- 控制台改版：主畫面只顯示狀態與簡短說明；新增 `D` 詳細資訊視窗（`scripts\control_details.ps1`）與 `S` 首次設定。
  Console redesign: the main screen shows only the status and a short note; added `D` (separate details window) and `S` (setup).
- 設定範本 `patrol_data\config\devices.template.json`、`user_settings.template.json`。
  Settings templates.
- 繁中與英文文件：README、使用指南、SKILL.md、第三方聲明。MIT 授權。
  Documentation in Traditional Chinese and English; MIT License.
- 離線測試執行器 `tests\run_offline_tests.py`：在暫存副本中以固定的測試裝置設定逐一執行測試模組，禁止啟動 adb、模擬器工具與巡場程式；`tests\oss_excluded.json` 記錄不執行的測試與原因。另新增首次設定與控制台狀態的測試。
  Offline test runner: runs each test module in a temporary copy with a fixed test device profile and refuses to start adb, emulator tools or the patrol; `tests\oss_excluded.json` lists skipped tests with reasons. Added tests for the setup wizard and the console status.

### 變更 / Changed

- 啟動腳本在首次設定完成前拒絕啟動，不操作任何裝置。
  Launchers refuse to start before the first-run setup is complete.
- 背景啟動的 `--pokemon-reload-auto` 改由 `user_settings.json` 控制（預設開啟，與原版相同）。
  The background `--pokemon-reload-auto` flag now follows `user_settings.json` (on by default, as before).
- 控制台只顯示從本資料夾啟動的程序；啟動時仍拒絕與本機其他自動化程式同時控制模擬器。
  The console shows only processes started from this folder; starting is still refused while another automation program runs on the PC.
- 捷徑改為「首次設定」「開啟控制台」「前景啟動巡場」。
  Shortcuts are now setup, open console and foreground patrol.

### 移除 / Removed

- 作者個人環境的換版交接、維修安裝與歷史預先計算腳本，以及個人裝置設定、執行紀錄、狀態、截圖與開發紀錄。
  The author's release handover, maintenance installer and history precompute scripts, and personal device settings, run logs, state, screenshots and development records.
- 以大量實機畫面為素材的回放測試與其測試資料（為控制下載大小與保護隱私）。
  Replay tests built on many live game screens, and their test data (to keep the download small and protect privacy).

### 測試現況 / Test status

- 離線：151 個模組、1,070 項測試通過，0 失敗；另有 409 項列入排除清單（需私人錄影、舊版直向或會啟動背景服務）。在套件副本上載入全部執行期素材的冒煙測試通過。
  Offline: 151 modules, 1,070 tests passed, 0 failed; 409 tests are on the exclusion list (private recordings, legacy portrait, or background services). A smoke test that loads every runtime asset from a copy of the package passed.
- 本開源版尚未在其他電腦實機驗證；`tools\` 程式本身在作者環境完成 120 分鐘實機驗收（v35e06）。
  This open-source package has not been verified live on another PC yet; the `tools\` program itself passed a 120-minute live acceptance in the author's environment (v35e06).
