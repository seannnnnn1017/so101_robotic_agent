# so101_robotic_agent：harness ＋ pi0.5 直接控制真實 SO-101

在 Thor 上跑。規劃層是 `robotic agent` 專案的 harness v5（`planner/goal_planner.py`，固定物件清單、只看桌面），
執行層是 `~/pi05_inference` 的 pi0.5 policy server（權重可換），手臂和相機沿用 `~/Desktop/thor_deploy` 的設定。

## 開啟

    ./start.sh          # 網頁：http://100.119.202.45:8770/ （Tailscale 位址；本機也可用 http://127.0.0.1:8770/）

沒有登入機制：同一個 tailnet 裡的裝置都開得到，也都能讓手臂動。

不動手臂的測試（畫面是靜態圖，每個指令假裝執行 6 秒，Qwen 是真的）：

    DRY_RUN=1 UI_PORT=8771 ./start.sh

## 網頁流程

1. **連線**：選權重 → 「連線手臂」。會檢查手臂與相機 → 啟動 policy server（沒開的話約 3 分鐘）→ 手臂慢慢移到起始姿勢 → 待命。
   手臂同時只能給一個程式用：`thor_deploy` 的控制台或別的 rollout 還連著時會拒絕連線。換權重要先「結束連線」。
2. 右邊有兩個分頁：
   - **Agent**：聊天式。在下方輸入任務送出；agent 每一輪會貼出它看到的桌面、判斷結果和要 pi0.5 執行的句子。
     輸入框下方有「YOLO 模式」開關：關（預設）＝每個動作要在對話裡按「執行」手臂才會動；開＝不再詢問直接執行，任務進行中也可以切換。物件固定是 config.json 裡的五種。
   - **單獨測試 pi0.5**：五個按鈕（手術刀／針筒／玻璃瓶／紗布／棉球），按哪個就直接把那一句送給 policy，不經過 Qwen；
     夾爪放開或逾時後自動回原位，下方列出測試紀錄。按鈕下面也可以自己打一句，原樣送給 policy。
3. **停止**：右上「停止並回原位」或 Esc。「強制中斷」等同 Ctrl+C。

## 設定（右上「⚙ 設定」）

- **固定物件類型**（預設開）：只處理 config.json 的五種，其他東西忽略。
  關掉時五種只是起始清單：每次判斷多問一次「桌上還有什麼」，清單外的東西（OOD）會加進清單，由任務文字決定去哪個盒子
  （任務沒指定容器時用「銳器進紅盒、其他進藍籃」），送給 pi0.5 的是同一個句型但沒訓練過，不一定夾得起來。
  這樣加進來的東西連續 3 次沒被看到會移除。名稱裡有 config.json `ignore_words` 的字（box、basket、table、arm…）不會被加進來。
  每輪判斷約 12 秒（固定時約 3 秒）。
- **固定的物件種類**：只固定「有哪些東西」（中文名、英文名），可新增、刪除、改名，按「儲存」後存到 `objects.json`
  （「還原預設」回到 config.json 的五種）。每一種要放到哪個容器不在這裡設：由 Qwen 依 Agent 分頁輸入的任務文字決定；
  任務沒寫容器時（clean up the table）Qwen 改讀 config.json 的預設指示（`task`）。句子固定是
  `Pick up the <英文名> and place it in the <容器>`。單獨測試分頁每一種有兩顆容器按鈕，實心的是訓練過的組合。
- 執行參數：見下方表格。

## 每一輪做什麼

    判斷   手臂在起始姿勢，側面相機一張圖 → Qwen：清單裡每一種還在不在桌上
           （不看盒內：不在桌上的就當作已放好）
    選擇   Qwen 從還在桌上的種類挑下一個；程式換成訓練時的句子（config.json 的 sentence）
    執行   /subtask <句子> ＋ /start；夾爪閉合後「在容器上方」張開 → 再等幾秒 → 結束；或逾時；或按「結束這次嘗試」
           （在桌面上方張開＝東西滑掉／重夾，不算結束，pi0.5 繼續）
    回原位 /reset（lerobot 把手臂帶回起始姿勢）→ 再判斷

桌上沒有清單內的東西就宣告完成。同一種有好幾個不用特別處理：桌上還看得到就繼續夾。

## 檔案

    app.py            網頁伺服器＋harness 迴圈
    rollout_agent.py  lerobot-rollout 的包裝：手臂靜止時也持續更新相機畫面（判斷要用回到原位後的畫面）
    planner/          goal_planner.py、base.py（從 robotic agent 專案複製；base.py 多了 Ollama 後端）
    config.json       任務、物件與句子、Qwen、手臂與相機、時間參數
    arm_pose.py, poses/start.json   從 thor_deploy 複製（起始姿勢）
    index.html        網頁
    servers/          權重資料夾裡沒有對應 yaml 的 checkpoint，會自動在這裡產生一份
    runs/<時間>/      每次任務：每次判斷的側面／腕部畫面、history.json、metadata.json

## 換權重

- 下拉選單列出 `~/pi05_inference/*.yaml` 和 `servers/*.yaml`。
- 新權重：把 checkpoint 資料夾放進 `~/Desktop/so101_pi05_finetune_20261201/`（要有 `model.safetensors` 和 `config.json`），
  重新整理網頁就會出現（自動產生 yaml，port 接續現有的最大值）。

## 可調參數（網頁或 config.json 的 timing）

| 參數 | 預設 | 說明 |
|---|---|---|
| attempt_timeout_s | 45 | 一次嘗試最長幾秒 |
| grip_delta | 12 | 夾爪數值（0–100）比這次嘗試的最高點低這麼多算「閉合」，之後又回升這麼多算「放開」 |
| release_s / post_release_s | 1 / 2 | 放開要持續幾秒；之後再讓 policy 多跑幾秒（讓手臂先離開盒子）才回原位 |
| home_s | 1.5 | 回原位的時間（lerobot 原本固定 3 秒；0.8–5） |
| settle_s | 0.8 | 回到原位後等幾秒才拍照判斷 |
| max_attempts_per_object | 6 | 同一種嘗試這麼多次還在桌上就放棄這一種 |
| max_attempts | 20 | 整個任務的嘗試次數上限 |

## 什麼時候算「這次嘗試結束」

夾爪張開不一定是放好了：東西滑掉時 pi0.5 會張開再夾一次。判斷方式是看張開當下的 shoulder_pan 角度
（config.json `release_zones`）：真實 500 集資料裡，最後放開時紅盒上方是 35–47 度、藍籃上方 58–75 度，
而所有夾取姿勢（−37–26 度）和 85 次中途重夾的張開都低於這個範圍。所以只有在這兩個範圍內張開才算放置並回原位，
其他地方張開記為「重夾」，嘗試繼續到逾時為止。放錯盒子（指令紅盒卻在藍籃上方放開）會寫在結果裡。
盒子位置如果和訓練資料不同，要跟著改 `release_zones`；設定裡可以關掉這個判斷（回到「一張開就結束」）。

## 規劃模型

設定裡可選 `qwen3.8:27b`（預設）或 `qwen3.5:9b`，清單在 config.json `vlm.models`，都跑在 Thor 的 ollama。
開始任務時會把沒選的那個從記憶體卸載。

## 已知限制

- 不驗證東西進了哪個盒子；掉到桌外或被擋住也會被當成放好。
- 清單外的東西不會處理。
- /reset 是關節空間直線回原位；如果夾爪還在盒子裡就回原位可能會碰到盒子，所以有 post_release_s。
- Qwen 27B 佔約 17 GB 記憶體，四個 policy server 同時開著時 Thor 的記憶體會很緊，用不到的 server 請關掉。

## 實驗分頁（完成率紀錄）

「實驗」分頁：填任務文字（預設 clean up the table）和桌上物品數，按「開始一次試驗」。agent 以 YOLO 模式跑完，結束時記一筆到
`experiments.json`：權重、完成物品數／總數、總時間（送出任務到最後一次判斷）、指令次數、結束方式、規劃模型。

- 紀錄依 pi0.5 權重分開統計：試驗次數、全部完成的試驗比例、物品完成率、平均時間。
- 完成數是 Qwen 從側面相機數的（曾在桌上、最後不在桌上），看不到盒子裡面；放錯盒子或掉到桌外時在表格裡直接改數字。
- 可寫備註、刪除單筆、下載 CSV（`/api/experiments.csv`）。每次試驗的照片和過程在 `runs/<編號>/`。

## Qwen 看的範圍與拍照姿勢（設定）

- **Qwen 看的範圍**：在設定裡的側面相機畫面上點出一個多邊形（至少 3 點）。範圍外塗成灰色並裁掉，Qwen 只看得到範圍內，
  用來避免它看到籃子、盒子裡面的東西。對話裡的縮圖是 Qwen 實際看到的畫面；完整畫面另存成 `runs/<編號>/judge_NNN_full.jpg`。
  pi0.5 看到的畫面不受影響。
- **拍照姿勢**：打開後，每次判斷前手臂從起始姿勢移到設定的姿勢（只填要改的關節）再拍照，拍完立刻回起始姿勢，
  pi0.5 仍從起始姿勢開始。設定裡有「測試」按鈕可以先看姿勢對不對。預設角度（`config.json` 的 `photo_pose`）是估計值。
- 兩項設定存在 `view.json`。移動由 `rollout_agent.py` 在 policy 沒有執行時進行（app.py 透過 `/dev/shm/so101_agent/move.json` 要求）。
