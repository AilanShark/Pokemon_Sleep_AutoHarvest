# 單步操作輔助器

`patrol_guard.py` 0.2.0 是由代理逐張看圖後呼叫的 Windows 輔助器，採 AGENTS v0.3；不是自動遊戲辨識器，也不建立排程。固定裝置為當次指定的 POCO F6 `<裝置序號>`，每個裝置命令都帶 `-s`。使用既有 Python 3.12 與 Pillow。

2026-11-16 紀錄方式補充：依 AGENTS 第 19.0 節採簡短文字，不為紀錄另寫 Python 或重複填寫 helper 已自動保存的內容；以下是既有操作命令說明，不是要求另行開發紀錄程式。B 類同款提示依第 15.3 節引用 `skill_bag_full_user_20261116` 樣本，不再額外截圖建檔；當前操作觀察仍保留。

## 首次初始化與身分核對

```powershell
python tools/patrol_guard.py init --session poco-20261116 --authorization '當次使用者的實際授權範圍' --identity-navigation-authorized
python tools/patrol_guard.py run-start --session poco-20261116 --purpose identity
```

保留回傳的 `run_id`、`token`。以下將這三個參數簡記為 `<RUN>`：

```text
--session poco-20261116 --run <run_id> --token <token>
```

```powershell
python tools/patrol_guard.py capture <RUN> --label identity-start
python tools/patrol_guard.py tap <RUN> --mode identity --before '<capture.path>' --screen-state CAMP_READY --target-type identity --target-id open-identity-menu --reason '已從當前原圖確認目標按鈕及導覽用途' --forbidden '[]' --x <原生x> --y <原生y>
```

呼叫者必須實際查看原圖並填寫座標；範例沒有可直接重放的點位。`tap` 回傳 `action_id` 與 `after.path`。結果只標為輸入已送出、視覺結果尚未確認；呼叫者仍須查看後圖。

```powershell
python tools/patrol_guard.py bind-identity <RUN> --evidence '<latest-capture.png>' --service-id '<實際讀到的服務ID>' --display-name '<遊戲暱稱>' --reason '當前實機身分頁面的服務 ID 與授權資料一致'
python tools/patrol_guard.py run-finish <RUN> --status COMPLETED --reason '身分已核對並以畫面確認返回營地'
python tools/patrol_guard.py run-start --session poco-20261116 --purpose patrol
```

身分準備輪次不增加巡視觸發計數。只有成功建立新的 `patrol` 循環才增加 `trigger_count`；第 3、6、9…個循環 `social_due=true`。鎖衝突、暫停、尚未到期與續作均不加計。新循環的 `cycle_id` 與最初 `run_id` 相同；本輔助器續作沿用同一 `run_id`，以 `segment_index`／`resume_history` 記錄執行段。

每個循環必須完成上、右、下、左四方向共 3 圈、每方向檢查幫忙及糖果氣泡、完成當循環到期好友研究，並確認回到有卡比獸與幫忙寶可夢的營地主畫面。只有 `run-finish --status COMPLETED` 驗證必要紀錄後，才保存 `completed_at` 與 `next_due_at = completed_at + 5400 秒`；不再使用固定起點。未完成循環保留 `pending_cycle_run`，`next_due_at` 與 `schedule.next_trigger` 為 null，不因程序結束而開始等待 90 分鐘。

## 舊工作階段更新與續作

以下兩個命令只修改本機狀態，不接觸 ADB；`--user-authorization` 應填入實際已取得且適用的使用者要求，旗標本身不是授權。先完整閱讀現行規則。`migrate-session` 保留 session 的暫停狀態，不會啟動遊戲或排程：

```powershell
python tools/patrol_guard.py migrate-session --session poco-20261116 --user-authorization '<使用者要求改為每循環三圈、完成後90分鐘、取消600秒上限的原指示>'
```

它將舊參數與規則保存於 `migration_history`，待續循環另保存 `original_rules`、`original_timeout_seconds`、`rule_changes`；保留既有 actions、attempts、progress、圈數、帳號交易與好友狀態。舊固定起點、anchor policy、RRULE 等只保留在遷移歷史；現行 schedule 重建為 completion_relative，`scheduler_wakeup=null`。外層排程器另核對並回填真實排程結果，helper 不宣稱已完成重排。`last_completed_at` 只由該 session 已有三圈證據與完成時間的 COMPLETED 循環重建，沒有這類紀錄時為 null。

若既有 session 已有 `pending_cycle_run`，優先使用該輪；否則僅選同 session 最後一筆未完成 patrol。尚有 active run 或 owner 鎖時拒絕遷移，不能藉此接管。AGENTS 所列 `cycles`／`active_cycle_id` 是邏輯狀態：本輔助器以 `runs[run_id].cycle_id` 保存循環本體，以 `sessions[session_id].pending_cycle_run` 索引尚未完成循環，以 `active_run` 表示目前持有輸入權的執行段，沒有建立第二套互相矛盾的 cycle 資料。

只有適用的恢復授權仍有效、人工占用已解除且裝置已可操作時，才續作：

```powershell
python tools/patrol_guard.py run-resume --session poco-20261116 --run '<pending_cycle_run>' --user-authorization '<已取得的恢復指示或適用的已授權續作範圍>'
```

續作取得新 token、保留同 cycle 的嘗試次數、已完成方向／圈數、好友結果與交易額度，不增加啟動次數，也不自動清除 PAUSE／STOP 控制檔。舊原圖及返回營地判定失效，必須重新 capture。規則變更未遷移、owner 鎖未釋放或循環已完成時拒絕續作。此命令不辨識人工占用；呼叫者仍須遵守實際授權及共同檢查，不可憑填入文字自行擴張權限。

## 營地操作

每個動作都要提供最新原圖、目標、原因、畫面分類及禁區。禁區使用原生像素的 `[[left,top,right,bottom], ...]`；營地模式不能傳空清單。`margin` 預設 8 像素，只是呼叫者明確採用的觸控容差，不能當成已完成設施邊距校準。

- `tap --mode camp --target-type body|drop`：僅限中央正方形內的安全點；同一 `target-type:target-id` 最多 2 次。
- `swipe --mode camp --target-type patrol`：提供 `--x1 --y1 --x2 --y2`；起終點及整條路徑須符合正方形與禁區。`--target-id` 應標明本圈、方向階段；同階段最多 24 次。拖曳預設 700 ms。
- `--mode navigation`：只接受 navigation／cancel 類型，允許經授權的選單／安全關閉導覽位於正方形外；仍受原圖、螢幕範圍與呼叫者禁區限制。
- 未完成帳號核對時只接受 `--mode identity`，且初始化必須保存身分導覽授權。
- 前圖必須是同一輪最新、未修改的原生截圖，最多 90 秒，且不能已被前次輸入消耗。90 秒是絕對上限；動畫、目標移動等仍會使更短時間的圖片失效，由呼叫者判斷後重新 capture。
- 不提供批次輸入、按鍵、App 啟動、手機設定、出售、通知或自動重試介面。

### 較早取得觀察圖

一般 `--wait-seconds` 預設 2 秒，下限仍為 1.5 秒。使用者已明確要求加速且最新 session 的 `speed_preference` 記錄該要求時，營地 `body`／`drop` 單次點擊可明確加上 `--fast-observe --wait-seconds 0.5`，以較早取得觀察圖。此旗標不適用巡場拖曳、導覽或身分核對。

授權記錄必須包含有時區的 `requested_at`、`request="Faster bubble/body and berry/ingredient collection"` 與 `policy="shorten observation waits after visual verification; single-step only"`；helper 不自行寫入或推定此授權。每次送出輸入前重新讀取最新 session 並核對，移除或變更此偏好會拒絕 fast-observe。

0.5 秒只是開始觀察的等待值，截圖與狀態檢查仍有耗時。回傳明確保存 `purpose=OBSERVE_ONLY`、`animation_complete=UNKNOWN`；不能把時間經過當成動畫完成。代理必須看新圖，確認技能、彈跳、轉場與目標穩定後才送下一個動作；不穩定時等待並重新 capture。每步前景、亮屏、未鎖、原生常亮、互斥、禁區及新圖驗證全部保留。

狀態檢查中的 power／window／activity 三個唯讀查詢並行，仍逐一核對回傳碼、逾時及結果；`get-state` 先行完成。未改動輸入順序，且操作前、截圖前及截圖後仍各自重新檢查狀態。加速幅度尚未實機量測。

## 記錄與結束

```powershell
python tools/patrol_guard.py record <RUN> --kind action --action-id '<action_id>' --result CONFIRMED --evidence '<run內證據檔案>' --reason '直接觀察到的結果'
python tools/patrol_guard.py record <RUN> --kind direction --direction up --help-checked --candy-checked --boundary-basis two_valid_still_drags --result CONFIRMED --evidence '<最新原圖>' --reason '本方向兩次有效無位移的原圖及比較理由；幫忙和糖果檢查結果'
python tools/patrol_guard.py record <RUN> --kind lap --result CONFIRMED --evidence '<最新原圖>' --reason '本圈上右下左四方向均已完成，實際檢查範圍及略過目標'
python tools/patrol_guard.py record <RUN> --kind social --result CONFIRMED --evidence '<最新原圖>' --reason '已進入好友研究並確認領取／沒有新研究'
python tools/patrol_guard.py record <RUN> --kind camp --result CONFIRMED --evidence '<最新原圖>' --reason '已回到有卡比獸與幫忙寶可夢的營地主畫面'
python tools/patrol_guard.py run-finish <RUN> --status PARTIAL --reason '如實說明完成與未完成部分'
python tools/patrol_guard.py state
```

以上不是可依序直接重播的批次：每個方向都必須實際完成後再紀錄。`direction` 必須依 up → right → down → left 順序逐一保存，且兩類氣泡均已檢查；有經校準的直接邊界證據時可用 `verified_direct_boundary`，並在 reason 說明證據。4 個方向完成後才能記錄該圈 `lap`；一循環最多 3 圈。`boundary` 仍可作一般觀察紀錄，但不能單獨增加圈數。

`record` 保存呼叫者判讀，並未自行辨識遊戲內容。direction／lap／social／camp 必須引用本 run 最新、完整且未修改的原圖。完成還會核對三圈方向序列、到期社群結果、最新返回營地證據；後續任何輸入會使返回營地證據失效。只有全部符合才可使用 `run-finish --status COMPLETED`。`PARTIAL`、`PAUSED` 等狀態保存未完成循環，不能當作完成。

新循環及已授權遷移的舊循環 `timeout_seconds=null`，不再因經過 600 秒而提前結束。ADB 命令逾時、單次觀察等待上限、目標重試上限及停止訊號仍有效；不等於允許無限重試。輔助器僅保存完成後的到期時間，外層控制器須依真實完成結果，透過受支援的排程工具安排一次觸發；不可把狀態欄位當成排程已建立。

## 互斥與限制

- `patrol_data/state/runtime.json` 是唯一權威狀態，讀改寫使用 `patrol_data/locks/state.lock` 的 msvcrt 位元組鎖，再以同目錄暫存檔與 `os.replace` 原子替換。損毀狀態不會重置。
- 每步先取帳號、再取裝置的 `.input.lock`。輪次間的持有權另外保存於 `.owner.json` 和 runtime；這是代理工作階段持有權，不代表短命 CLI 程序一直存活。不得因該 CLI 已結束就刪除 `.owner.json`。
- `run-finish` 僅釋放 token 相符的持有權。`run-resume` 只處理持有權已釋放的未完成循環；沒有自動殘留鎖接管，異常持有權需依 AGENTS.md 另行查證。
- `PAUSE`／`STOP` 控制檔會阻止捕獲與輸入。輸入後失敗會持久標記 session 為 PAUSED；沒有自動恢復。排程停用與使用者聊天停止訊號須由呼叫者轉達，程式不自行操作 Codex 排程。
- 每步只讀遊戲前景、Awake、未鎖狀態，並要求 `dumpsys window` 的 `mHoldScreenWindow` 指向 Pokémon Sleep，否則以 `KEEP_AWAKE_FAILED` 拒絕。回傳原生常亮來源與當下持有視窗，不修改系統設定。這是每步觀察，不能宣稱已持續監控兩輪之間的全部時間。不能完整偵測人工觸控、同一遊戲內人工導覽或其他不遵守鎖協定的程序；呼叫者必須處理人工接管與 UNKNOWN。
- 寶可夢歸屬、身體／掉落物定位、完整禁區、動畫結束、手勢有效性、背景位移與邊界、圈數、社群結果均由呼叫者逐步核對。沒有自動視覺驗證能力，不能單獨無人執行。
- 尚未實作常亮設定變更、輪次間持續監控、供電／電量監控、通知、B 類出售交易、崩潰重開、自動產生每輪 Markdown 摘要與全域索引。不得把這個最小輔助器宣稱為完整 v0.3 執行器。
- 執行時會完整讀取規則並比對本輪 SHA256，但規則內容的閱讀與理解仍由代理完成，不能把讀取雜湊當作代理已理解全文。

離線測試：`python -m unittest discover -s tests -p test_patrol_guard.py -v`。測試使用暫存目錄及 fake ADB，不接觸實機。
