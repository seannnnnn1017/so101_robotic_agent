# so101_robotic_agent_sam3：SAM 3 看桌面、Qwen 只讀文字做規劃（實驗版）

這個資料夾是 `~/Desktop/so101_robotic_agent`（2026-12-08 的版本）的副本，只改了「誰看桌面」這一步：

| | 原版 | 這一版 |
|---|---|---|
| 看桌面（哪些物件還在桌上） | Qwen 看側面相機的圖 | SAM 3 用文字提示找每一種物件（`sam3_judge.py`） |
| 理解任務、選下一個動作 | Qwen | Qwen，只讀文字，拿不到圖 |

規則：SAM 3 找到（分數 ≥ 門檻）＝還在桌上；沒找到＝視為已放好。提示詞和門檻在 `config.json` 的 `judge`：

    "judge": {"mode": "sam3", "prompts": {"knife": ["long thin metal tool"], ...}, "threshold": 0.5, "thresholds": {"knife": 0.78, ...}}

`mode` 改成 `vlm`（或啟動時 `JUDGE=vlm ./start.sh`）就回到原版的行為。SAM 3 不認得 "scalpel"、"gauze"、"glass bottle"
這幾個詞（分數是 0），所以提示詞是外觀的說法（long thin metal tool / white cloth / dropper bottle），換物件時要重新挑。

- 網頁 port 是 **8771**（原版 8770），不動手臂的測試：`DRY_RUN=1 UI_PORT=8772 ./start.sh`。
- 手臂同時只能給一個程式用：要在真實手臂上試這一版，先在原版頁面「結束連線」。
- **固定物件類型關掉時**（2026-12-08 加，同日改寫）：每一輪 SAM 3 多跑一個泛用提示詞 `small object`（≥ 0.72），
  扣掉已算給清單五種的遮罩、扣掉貼著畫面邊緣的（盒子邊、手臂底座；遮罩 ≥ 20 % 在邊緣 8 px 內），剩下的就是清單外的東西。
  出現新的東西時才問 Qwen：給整張圖（白框標出）加一張特寫，只要它取名；名稱的主要名詞是容器／桌子／手臂就不處理。
  容器由任務文字決定。之後用**位置**追蹤（沒被夾的東西要在 80 px 內才算同一個），不再用名稱找：
  第一版靠 Qwen 列名、SAM 3 用名稱找，漏了耳機盒（名稱和 earbud 相近被合併）、美工刀（被叫成 scissors 後分數掉到門檻下，
  或被當成清單裡的 knife）、瓶蓋（被叫成 cotton ball）。和清單同名的東西會叫「second knife」。
  驗證：128 張標註圖 0 張誤報清單外物件；今天 10 張真實畫面的清單外物件全部找到；追蹤邏輯有單元測試。
  還沒驗證：真實手臂上夾取途中的追蹤（東西被推動超過 80 px 會重新取名）。
- **手術刀的提示詞**（2026-12-09）：`silver knife` ≥ 0.2 改成 `long thin metal tool` ≥ 0.78。手術刀反射到紅盒變成暗紅色、
  或靠在玻璃瓶旁邊時，`silver knife` 只有 0.00–0.15（實機 101 次判斷、39 張有手術刀，漏 8 張，手術刀還在桌上就宣告完成）。
  新提示詞：有手術刀 ≥ 0.83、沒有 ≤ 0.73（那是螺絲起子，離門檻不遠；美工刀 0.53、剪刀 0.44）；實機 101/101，
  128 張標註圖仍 128/128，之後沒用來挑提示詞的一次任務 7/7。門檻是在這批圖上挑的，偏樂觀。試過的 36 個提示詞裡
  叫名字的（scalpel、surgical knife）幾乎是 0 分，描述外形材質的才有用。
- **貼著畫面邊緣的不算**（2026-12-09，`sam3_judge.drop_border`）：固定的五種也套用，遮罩 ≥ 50 % 在可視區域邊緣 8 px 內就丟掉。
  右緣一條白色的東西會被 `white cloth` 打 0.36–0.69（紗布門檻 0.45），紗布收走後可能一直以為還在。
  第一版門檻用 20 %，把放在畫面下緣、被切掉一部分的紗布（22 %）也丟了，三次判斷說沒有紗布；用實機的區域多邊形量：
  假框 69–100 %，真的物件 ≤ 27 %。本機用灰色區域估可視範圍會低估這個比例，要用 view.json 的多邊形和 `_full.jpg` 量。
- **任務沒寫容器時**（2026-12-08）：容器照場景的預設指示分（銳器 red box、其他 blue basket），但只處理使用者那句話要收的物件
  （另外問 Qwen 一次「這句任務要動哪些物件」，`task_scope`；14 種說法 × 2 組清單 28/28）。以前「把手術刀收起來」會把全部都收走。
  固定物件類型關掉時，清單外的東西先照使用者的原句決定容器（「把剪刀放 blue basket」），原句沒寫才用預設；
  任務只講清單外的東西也不再提前報錯。靠 Qwen 取的名稱和原句對得上，取成別的名字就會被當成不用處理。
- **語音輸入**：輸入框旁的 🎤，用瀏覽器的語音辨識（Chrome／Edge／Safari；Chrome 的辨識在 Google 的伺服器上做，需要網路），
  辨識結果只會填進輸入框，要自己按 Enter 才會送出。瀏覽器只讓 https 或 localhost 的頁面用麥克風，所以要先開一次轉送：

      sudo tailscale serve --bg --https=8443 http://127.0.0.1:8771      # 之後開機會自動恢復；取消：sudo tailscale serve reset

  然後用 `https://miislab.tail1a9a98.ts.net:8443/` 開頁面（port 在 config.json 的 `https_port`）。只有 tailnet 裡的裝置連得到，和原本一樣。
- 每次判斷的圖存成 `runs/<時間>/judge_NNN_sam3.jpg`（有遮罩和分數），頁面上顯示的就是這張。
- 和原版另一個不同：動作剛結束的瞬間按「停止」，原版會乾等 60 秒後報「手臂沒有回到起始姿勢」（停止鍵和主流程都沒送回原位指令）；這一版補上了。
- 權重：`weights/sam3/`（facebook/sam3，gated；Thor 的 HF 帳號沒有授權，是從 Sean 的桌機複製過來的）。

離線評估（原版 2026-12-04 那批 130 張標註圖 ＋ 28 張雜物圖）：

    ~/pi05_inference/venv/bin/python eval_sam3.py          # 寫到 eval_sam3/*.json（所有分數都留著）
    python3 score_sam3.py eval_sam3 ~/Desktop/so101_robotic_agent/runs/_vlm_accuracy_20261204 \
        --prompts "knife=long thin metal tool,syringe=syringe,glass bottle=dropper bottle,gauze=white cloth,cotton ball=cotton ball" \
        --thresholds "knife=0.2,glass bottle=0.4,gauze=0.45"

結果見 `docs/SAM3_EVAL.md`。以下是原版的說明（port 請自行換成 8771）。

---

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
| release_delta | 6 | 在容器上方，夾爪比最緊時張開這麼多（持續 0.3 秒）就算放開。真實資料裡棉球、玻璃瓶常只張開 3–10，用 grip_delta 會漏掉 |
| box_dwell_s | 8 | 夾著東西在容器上方停這麼久仍沒看到放開，就結束這次嘗試；到過容器上方後又離開也會結束 |
| release_s / post_release_s | 1 / 2 | 放開要持續幾秒；之後再讓 policy 多跑幾秒（讓手臂先離開盒子）才回原位 |
| home_s | 1.5 | 回原位的時間（lerobot 原本固定 3 秒；0.8–5） |
| settle_s | 0.8 | 回到原位後等幾秒才拍照判斷 |
| max_attempts_per_object | 6 | 同一種嘗試這麼多次還在桌上就放棄這一種 |
| max_attempts | 20 | 整個任務的嘗試次數上限 |

`config.json` 的 `scene_note` 是一句關於場景的話，會放進「每種物品在哪裡」的問題裡。預設說明桌面鋪著綠色桌布、桌布不是物品
（Qwen 9b 會把空桌布回報成紗布；50 張判斷照片上誤報 11/17 → 0/17）。換桌布要改這句。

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
- **拍照姿勢**：打開後，每次嘗試結束手臂直接移到設定的姿勢（只填要改的關節）拍照，拍完才回起始姿勢，
  pi0.5 仍從起始姿勢開始（第一次判斷時手臂在起始姿勢，會先移到拍照姿勢）。按停止時手臂直接回起始姿勢。設定裡有「測試」按鈕可以先看姿勢對不對。預設角度（`config.json` 的 `photo_pose`）是估計值。
- 兩項設定存在 `view.json`。移動由 `rollout_agent.py` 在 policy 沒有執行時進行（app.py 透過 `/dev/shm/so101_agent/move.json` 要求）。

架構說明頁（`docs/index.html`）在主網頁的 `/docs`，頁面右上角有「架構說明」連結。
