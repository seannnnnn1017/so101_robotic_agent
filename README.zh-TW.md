<p align="center"><a href="README.md">English</a> | <b>繁體中文</b></p>

# so101_robotic_agent

真實 SO-101 手臂的桌面整理 agent：使用者用一句話下任務，系統反覆「看桌面 → 選下一樣 → 夾取放置」直到完成。
在 Jetson Thor 上跑，三個模型各做一件事：

| 角色 | 模型 | 輸入 | 輸出 |
|---|---|---|---|
| 看桌面 | SAM 3（`sam3_judge.py`） | 側面相機一張圖、每種物件一個文字提示 | 每種物件還在不在桌上 |
| 理解任務、選下一步 | Qwen（Ollama，`planner/goal_planner.py`） | 任務文字、桌面狀態（**只有文字，不看圖**） | 下一個要夾的物件，或宣告完成 |
| 動手 | pi0.5（`~/pi05_inference` 的 policy server） | 側面與腕部相機、關節角度、一句指令 | 關節目標 |

原本的版本由 Qwen 直接看圖判斷桌面（tag `vlm-judge-20261204`）；這一版改由 SAM 3 判斷，Qwen 只讀文字。
比較結果見 [評估](#評估)。

## 架構

![系統架構](docs/architecture.png)

**圖 1　系統架構。** (a) 每個任務開始時，Qwen 把使用者的句子轉成目標 *G*：每種物件要去哪個容器，或不處理。
(b) 之後每一輪：手臂在起始姿勢時側面相機拍一張圖，SAM 3 用文字提示找出每種物件，經過規則過濾後得到桌面狀態 *S*；
Qwen 只讀 *S*、*G* 和先前的嘗試紀錄，選出下一個物件；程式把它套進訓練時的固定句型交給 pi0.5 執行；
夾爪在容器上方放開（或逾時）後手臂回到起始姿勢，進入下一輪。虛線是「固定物件類型」關掉時才有的路徑：
SAM 3 另外找出清單外的東西，由 Qwen 看特寫取名後加入清單。圖由 `docs/make_architecture.py` 產生。

## 場景

![場景](docs/media/scene.jpg)

**圖 2　場景與相機畫面。** 桌面鋪綠色桌布，上面是五種物件：手術刀、針筒、玻璃瓶（滴管瓶）、紗布、棉球；後方是紅色銳器盒和藍色籃子。
(a) 固定在側面的 RealSense D435i 的完整畫面，pi0.5 看的是這張。(b) 裝在夾爪上的腕部相機。
(c) 交給 SAM 3 的畫面：只留設定裡圈出的桌面範圍（看不到盒子和籃子裡面），疊上它找到的遮罩與分數。

![一次任務的逐輪判斷](docs/media/rounds.jpg)

**圖 3　一次真實任務的逐輪判斷**（2026-12-09，任務「清空桌面」，權重 `pi05_simold979_simnew901_real500x2_14000steps`，112.8 秒完成）。
每一格是該輪 SAM 3 看到的桌面，下面是 Qwen 選的下一步。桌上的東西從 5 樣減到 0 樣後宣告完成。

![遙控示範](docs/media/demo_teleop.gif)

**影片 1　五個任務的動作**（[mp4](docs/media/demo_teleop.mp4)）。左：側面相機，右：腕部相機，2 倍速。
這是訓練資料 `real_500` 裡的**人工遙控示範**（每個任務一筆），用來說明場景和動作的樣子，**不是 agent 自主執行的錄影**；
平台目前只存每一輪判斷的靜態畫面，沒有錄執行過程。

## 快速開始

    ./start.sh                              # 真實手臂，http://100.119.202.45:8771/（Tailscale 位址）
    DRY_RUN=1 UI_PORT=8772 ./start.sh       # 不動手臂：畫面是靜態圖，每個指令假裝執行 6 秒，SAM 3 和 Qwen 是真的
    DRY_RUN=1 DRY_RUN_IMAGE=<jpg> UI_PORT=8772 ./start.sh     # 指定那張靜態圖（例如 runs/<時間>/judge_001_full.jpg）
    JUDGE=vlm ./start.sh                    # 回到由 Qwen 看圖判斷桌面

- 沒有登入機制：同一個 tailnet 裡的裝置都開得到，也都能讓手臂動。
- 手臂同時只能給一個程式用。別的程式（`thor_deploy` 的控制台、另一份 agent）還連著時會拒絕連線。
- Thor 重開機後 `/dev/ttyACM0` 要重新給權限：`sudo chmod 666 /dev/ttyACM0`。
- SAM 3 權重放在 `weights/sam3/`（facebook/sam3，Hugging Face 上要申請授權），不在 repo 裡。

### 語音輸入

輸入框旁的麥克風按鈕用瀏覽器的語音辨識（Chrome／Edge／Safari；Chrome 的辨識在 Google 的伺服器上做，需要網路）。
辨識結果只會填進輸入框，要自己按 Enter 才送出。瀏覽器只讓 https 或 localhost 的頁面用麥克風，所以要先開一次轉送：

    sudo tailscale serve --bg --https=8443 http://127.0.0.1:8771      # 開機後自動恢復；取消：sudo tailscale serve reset

然後用 `https://miislab.tail1a9a98.ts.net:8443/` 開頁面（port 在 config.json 的 `https_port`）。只有 tailnet 裡的裝置連得到。

## 網頁流程

1. **連線**：選權重 → 「連線手臂」。檢查手臂與相機 → 啟動 policy server（還沒開的話約 3.5 分鐘）→ 手臂慢慢移到起始姿勢 → 待命。
   換權重要先「結束連線」。
2. **Agent 分頁**：在下方輸入任務送出。每一輪會貼出 SAM 3 看到的桌面（有遮罩和分數）、判斷結果、要 pi0.5 執行的句子。
   「YOLO 模式」關（預設）＝每個動作要按「執行」手臂才會動；開＝不詢問直接執行，任務進行中也可以切換。
3. **單獨測試 pi0.5 分頁**：每種物件兩顆容器按鈕（實心的是訓練過的組合），按下去直接把那一句送給 policy，不經過 Qwen；
   也可以自己打一句原樣送出。夾爪放開或逾時後自動回原位。
4. **實驗分頁**：見[實驗紀錄](#實驗紀錄)。
5. **停止**：右上「停止並回原位」或 Esc。「強制中斷」等同 Ctrl+C。

架構說明頁（`docs/index.html`）在主網頁的 `/docs`。

## 每一輪做什麼

    判斷    手臂在起始姿勢，側面相機一張圖 → SAM 3：清單裡每一種還在不在桌上
            （不看盒內：沒找到的就當作已放好）
    選擇    Qwen 讀桌面狀態和目標（只有文字），從還在桌上、任務要收的種類挑下一個
    執行    程式組出訓練時的句子 Pick up the <英文名> and place it in the <容器>，/subtask <句子> ＋ /start
            夾爪閉合後「在容器上方」張開 → 再等幾秒 → 結束；或逾時；或按「結束這次嘗試」
    回原位  /reset（lerobot 把手臂帶回起始姿勢）→ 再判斷

任務要收的東西都不在桌上就宣告完成。同一種有好幾個不用特別處理：桌上還找得到就繼續夾。

## 桌面判斷（SAM 3）

每張圖跑一次影像編碼器，每個提示詞再跑一次解碼器。Thor 上五個提示詞約 0.5–0.75 秒。設定在 `config.json` 的 `judge`：

| 物件 | 提示詞 | 門檻 |
|---|---|---|
| knife（手術刀） | `long thin metal tool` | 0.78 |
| syringe（針筒） | `syringe` | 0.5 |
| glass bottle（玻璃瓶） | `dropper bottle` | 0.4 |
| gauze（紗布） | `white cloth` | 0.45 |
| cotton ball（棉球） | `cotton ball` | 0.5 |

SAM 3 對 "scalpel"、"gauze"、"glass bottle" 這些名稱幾乎是 0 分，所以提示詞用的是外形和材質的說法。**換物件要重新挑提示詞和門檻。**

找到的實例再經過三條規則（`sam3_judge.py`）：

- **門檻**：分數 ≥ 該種的門檻才算在桌上。
- **一塊遮罩只算一種**（`_exclusive`）：兩種的遮罩幾乎重疊（IoU ≥ 0.6）時只留分數高的。針筒也會被 `dropper bottle` 打到 0.6。
- **貼著可視區域邊緣的不算**（`drop_border`）：遮罩有一半以上落在邊緣 8 px 內就丟掉。伸進畫面的盒子邊、手臂底座不是桌上的東西；
  右緣一條白色的東西會被 `white cloth` 打到 0.36–0.69，紗布收走後會讓系統以為還在。用實機的區域多邊形量：這類假框 69–100 %，
  放在畫面下緣被切掉一部分的真物件 ≤ 27 %。

每次判斷的圖存成 `runs/<時間>/judge_NNN_sam3.jpg`，頁面上顯示的就是這張。

### 固定物件類型關掉時（open list）

設定裡的「固定物件類型」預設是開的：只處理清單裡的種類，其他東西忽略。關掉後清單只是起始清單：

1. 每一輪 SAM 3 多跑一個泛用提示詞 `small object`（≥ 0.72）。扣掉已經算給清單種類的遮罩、扣掉貼邊的，剩下的就是清單外的東西。
2. 出現**新的**東西時才問 Qwen：給整張圖（白框標出）加一張特寫，只要它取名。名稱的主要名詞是容器、桌子、手臂就不處理
   （`red box` 是盒子，`box cutter` 不是）。和清單同名的會叫 `second knife`。
3. 它要去哪個容器由任務文字決定（見下一節）。
4. 之後用**位置**追蹤，不用名稱找：沒被夾的東西要在 80 px 內才算同一個。

只有出現新東西的那一輪會多幾秒（一樣約 10 秒），其他輪和固定時一樣快。pi0.5 沒學過那些物件的句子，不一定夾得起來。

## 任務理解（Qwen）

任務開始時 Qwen 把句子轉成目標（`parse_task`）：每種物件要去哪個容器，以及先後、數量、不要碰等限制。容器不存在設定裡，一律由句子決定。

- **句子有寫容器**（「把手術刀放到藍色籃子」）：照句子。
- **句子沒寫容器**（「把手術刀收起來」「幫我清空桌面」）：容器照場景的預設指示分（config.json `task`：銳器 red box、其他 blue basket），
  但只處理句子要收的物件。程式另外問 Qwen 一次「這句任務要動哪些物件」（`task_scope`），不在範圍內的不處理。
- **清單外的東西**（open list）：先照使用者的原句決定容器（「把剪刀放 blue basket」）；原句沒給它容器、但有要收它時，才用預設指示。
  這條路靠 Qwen 取的名稱和原句對得上，取成別的名字就會被當成不用處理。

固定物件類型開著時，任務裡的東西如果不在清單內，會直接報錯並提示去關掉這個開關。

規劃模型可選 `qwen3.8:27b`（預設）或 `qwen3.5:9b`（config.json `vlm.models`），都跑在 Thor 的 Ollama；開始任務時會把沒選的那個從記憶體卸載。

## 什麼時候算「這次嘗試結束」

夾爪張開不一定是放好了：東西滑掉時 pi0.5 會張開再夾一次。判斷方式是看張開當下的 shoulder_pan 角度（config.json `release_zones`）。
真實 500 集資料裡，最後放開時紅盒上方是 35–47 度、藍籃上方 58–75 度，所有夾取姿勢（−37–26 度）和 85 次中途重夾的張開都低於這個範圍。
所以只有在這兩個範圍內張開才算放置並回原位，其他地方張開記為「重夾」，嘗試繼續到逾時為止。
放錯盒子（指令紅盒卻在藍籃上方放開）會寫在結果裡。

盒子位置和訓練資料不同時要跟著改 `release_zones`；設定裡可以關掉這個判斷（回到「一張開就結束」）。

## 設定（右上「⚙ 設定」）

- **固定物件類型**：見上面 [open list](#固定物件類型關掉時open-list)。
- **固定的物件種類**：只固定「有哪些東西」（中文名、英文名），可新增、刪除、改名，儲存到 `objects.json`；「還原預設」回到 config.json 的五種。
  新增的種類沒有自己的提示詞時，SAM 3 直接用英文名去找。
- **看的範圍**：在側面相機畫面上點出一個多邊形（至少 3 點）。範圍外塗成灰色並裁掉，SAM 3 和 Qwen 只看得到範圍內，
  用來避開籃子和盒子裡的東西。pi0.5 看到的畫面不受影響。完整畫面另存成 `runs/<時間>/judge_NNN_full.jpg`。
- **拍照姿勢**：打開後，每次嘗試結束手臂先移到設定的姿勢拍照，拍完才回起始姿勢；pi0.5 仍從起始姿勢開始。
  設定裡有「測試」按鈕。預設角度（config.json `photo_pose`）是估計值。
- 看的範圍和拍照姿勢存在 `view.json`。移動由 `rollout_agent.py` 在 policy 沒有執行時進行。

### 執行參數（網頁或 config.json 的 `timing`）

| 參數 | 預設 | 說明 |
|---|---|---|
| attempt_timeout_s | 45 | 一次嘗試最長幾秒 |
| grip_delta | 12 | 夾爪數值（0–100）比這次嘗試的最高點低這麼多算「閉合」，之後又回升這麼多算「放開」 |
| release_delta | 6 | 在容器上方，夾爪比最緊時張開這麼多（持續 0.3 秒）就算放開。棉球、玻璃瓶常只張開 3–10，用 grip_delta 會漏掉 |
| box_dwell_s | 8 | 夾著東西在容器上方停這麼久仍沒看到放開，就結束這次嘗試；到過容器上方後又離開也會結束 |
| release_s / post_release_s | 1 / 2 | 放開要持續幾秒；之後再讓 policy 多跑幾秒（讓手臂先離開盒子）才回原位 |
| home_s | 1.5 | 回原位的時間（0.8–5） |
| settle_s | 0.8 | 回到原位後等幾秒才拍照判斷 |
| max_attempts_per_object | 6 | 同一種嘗試這麼多次還在桌上就放棄這一種 |
| max_attempts | 20 | 整個任務的嘗試次數上限 |

`scene_note` 是一句關於場景的話，只在 `JUDGE=vlm` 時用（放進 Qwen 看圖的問題裡）。

## 換權重

- 下拉選單列出 `~/pi05_inference/*.yaml` 和 `servers/*.yaml`。
- 新權重：把 checkpoint 資料夾放進 `~/Desktop/so101_pi05_finetune_20261201/`（要有 `model.safetensors` 和 `config.json`），
  重新整理網頁就會出現（自動產生 yaml，port 接續現有的最大值）。

## 訓練資料與權重

資料和權重太大（資料約 7 GB、權重 62 GB），不在這個 repo 裡，放在實驗室 NAS 的 `Student_Work/Sean/so101/`。
其中兩項另外放在 Hugging Face 的私有 repo（需要擁有者開權限才看得到）：

- 真實資料 `real_500`：[`op23756778/so101_5tasks_real500`](https://huggingface.co/datasets/op23756778/so101_5tasks_real500)（dataset；`robot/` 裡有 follower 校正檔和起始姿勢）
- 目前使用的權重：[`op23756778/pi05_so101_simold979_simnew901_real500x2_14000steps`](https://huggingface.co/op23756778/pi05_so101_simold979_simnew901_real500x2_14000steps)（model）

### 資料（`so101/data/`）

全部是 LeRobot v3.0 格式、10 Hz、相機 `observation.images.third`／`.wrist`（640×480）、6 維關節
（`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`；前五軸是度，夾爪 0–100）。

| 資料夾 | 內容 | 筆數／幀數 | 大小 |
|---|---|---|---|
| `real_500` | 真實手臂遙控示範，5 個任務各 100 筆（含 `real_50` 那 50 筆） | 500／67,088 | 621 MB |
| `real_50` | 最早的 50 筆（5 個任務各 10 筆）；內含 follower 校正檔 `so101_calibration/` | 50／8,717 | 79 MB |
| `sim_old_979` | Isaac Sim 模擬，IK 腳本自動收集，只留成功的；起始姿勢與實機不同 | 979／288,883 | 3.3 GB |
| `sim_new_901` | 同上，起始姿勢、關節上下限、夾爪刻度已對齊實機 | 901／259,391 | 2.9 GB |
| `sim_scene` | 模擬場景檔 `so101_box_scene.usdz` | – | 65 MB |

`real_500` 的五個任務（每筆＝從起始姿勢出發，夾起物件，放進容器，鬆開夾爪）：

| episode | 任務句子 | 每筆長度（中位數） |
|---|---|---|
| 0–99 | Pick up the syringe and place it in the red box | 11.2 秒 |
| 100–199 | Pick up the glass bottle and place it in the blue basket | 12.8 秒 |
| 200–299 | Pick up the gauze and place it in the blue basket | 14.3 秒 |
| 300–399 | Pick up the cotton ball and place it in the blue basket | 13.8 秒 |
| 400–499 | Pick up the knife and place it in the red box | 11.9 秒 |

模擬資料只有針筒、滴管瓶、手術刀柄三種，沒有紗布和棉球。

### 權重（`so101/weight/`）

全部從 `lerobot/pi05_base` 全模型微調（lerobot 0.7.1、bfloat16、影像增強開啟、等效 batch 128、學習率 5e-5），每次預測 50 步（5 秒）。
每個資料夾是一個可直接載入的 checkpoint（`model.safetensors` 9.35 GB＋設定與 processor 檔＋`train.log`）。

| 資料夾 | 訓練資料 | 步數 | 最終訓練 loss |
|---|---|---|---|
| `pi05_real50_1200steps_20261201` | 真實 50 筆 | 1,200 | 0.012 |
| `pi05_simold450_real50x8_3000steps_20261201` | 舊模擬 450 筆＋真實 50 筆×8 | 3,000 | 0.006 |
| `pi05_real500_6000steps_20261202` | 真實 500 筆 | 6,000 | 0.007 |
| `pi05_simold979_real500x2_9000steps_20261202` | 舊模擬 979 筆＋真實 500 筆×2 | 9,000 | 0.005 |
| **`pi05_simold979_simnew901_real500x2_14000steps_20261202`** | 舊模擬 979＋新模擬 901＋真實 500 筆×2 | 14,000 | 0.004 |
| `pi05_simnew901_real500x2_9000steps_20261203` | 新模擬 901 筆＋真實 500 筆×2 | 9,000 | 0.005 |
| `pi05_simold979_simnew901_only_11000steps_20261203` | 舊模擬 979＋新模擬 901，不含真實資料（消融用） | 11,000 | 0.003 |

- 粗體那個是目前在手臂上使用的（policy server 設定 `server_allsim.yaml`），圖 3 的任務就是用它跑的。
- 「×8」「×2」是真實資料在混合資料集裡重複的份數，用來把真實資料的幀數佔比拉到約三分之一。
- loss 是訓練 loss，沒有留驗證集；不同資料集之間不能直接比較，也不代表實機成功率。
- 推論時要用錄製時同一份 follower 校正檔（`data/real_50/so101_calibration/my_follower.json`）。
- 各權重的細節（訓練機器、SHA-256、資料轉換的差異）在 NAS 的 `so101/weight/README.md`。

## 實驗紀錄

「實驗」分頁：填任務文字和桌上物品數，按「開始一次試驗」。agent 以 YOLO 模式跑完，結束時記一筆到 `experiments.json`：
權重、完成物品數／總數、總時間、指令次數、結束方式、規劃模型。

- 依 pi0.5 權重分開統計：試驗次數、全部完成的比例、物品完成率、平均時間。
- 完成數是從側面相機數的（曾在桌上、最後不在桌上），看不到盒子裡面；放錯盒子或掉到桌外時在表格裡直接改數字。
- 可寫備註、刪除單筆、下載 CSV（`/api/experiments.csv`）。每次試驗的照片和過程在 `runs/<時間>/`。

## 評估

題目都是「五種物件各自還在不在桌上」，一張圖五種全對才算對。

**離線，2026-12-04 的標註圖**（細節和注意事項在 [`docs/SAM3_EVAL.md`](docs/SAM3_EVAL.md)）：

| 測試 | SAM 3 | Qwen 3.5 9b | Qwen 3.8 27b |
|---|---|---|---|
| 原圖（128 張） | 128 | 128 | 122 |
| 雜物（27 張） | 12 | 16 | 5 |
| 每次判斷 | 0.5–0.75 秒（Thor） | 2.5 秒 | 4.1 秒 |

**實機畫面，2026-12-08–09 的 101 次判斷**（39 張有手術刀）：手術刀有無判斷對 92 張（`silver knife`）→ 101 張（`long thin metal tool`）。
之後一次沒用來挑提示詞的任務 7/7。

讀這些數字要注意：

- SAM 3 的提示詞和門檻是在同一批圖上挑的，所以對 SAM 3 偏樂觀。
- 雜物是弱點：透明手套會被當成紗布，美工刀、鉗子的畫面會多報棉球。錯誤以「多報」為主，後果是對不存在的物件下指令。
- 螺絲起子在 `long thin metal tool` 下有 0.70–0.73，離門檻 0.78 不遠（美工刀 0.53、剪刀 0.44）。

重跑離線評估：

    ~/pi05_inference/venv/bin/python eval_sam3.py          # 每個實例的分數寫到 eval_sam3/*.json
    python3 score_sam3.py eval_sam3 <標註資料夾 _vlm_accuracy_20261204> \
        --prompts "knife=long thin metal tool,syringe=syringe,glass bottle=dropper bottle,gauze=white cloth,cotton ball=cotton ball" \
        --thresholds "knife=0.78,glass bottle=0.4,gauze=0.45"

離線評估有套用「一塊遮罩只算一種」，沒有套用「貼邊不算」（那批圖沒有存可視區域的多邊形）。

## 檔案

    app.py              網頁伺服器＋agent 迴圈（任務理解、open list、嘗試結束的判斷）
    sam3_judge.py       SAM 3 桌面判斷：偵測、遮罩互斥、貼邊規則、清單外物件、標註圖
    planner/            goal_planner.py（目標解析與選擇）、base.py（模型後端，含 Ollama）
    rollout_agent.py    lerobot-rollout 的包裝：手臂靜止時也持續更新相機畫面
    index.html          網頁
    config.json         任務、物件、提示詞與門檻、Qwen、手臂與相機、時間參數
    arm_pose.py, poses/start.json    起始姿勢
    eval_sam3.py, score_sam3.py      離線評估
    docs/               architecture.png／.svg、make_architecture.py、SAM3_EVAL.md、index.html（/docs 頁）
    servers/            權重資料夾裡沒有對應 yaml 的 checkpoint，會自動在這裡產生一份
    runs/<時間>/        每次任務：每次判斷的畫面（_full／_third／_wrist／_sam3）、history.json、metadata.json

## 已知限制

- 不驗證東西進了哪個盒子；掉到桌外或被擋住也會被當成放好。
- 物件被別的東西完全蓋住時 SAM 3 找不到，會被當成已放好。
- 提示詞和門檻是針對這組物件、這塊綠色桌布和這個相機位置挑的。
- open list 在真實手臂上夾取途中的追蹤還沒完整驗證：沒被夾的東西被推動超過 80 px 會被當成新東西重新取名。
- `/reset` 是關節空間直線回原位；夾爪還在盒子裡就回原位可能會碰到盒子，所以有 `post_release_s`。
- Qwen 27B 佔約 17 GB 記憶體，多個 policy server 同時開著時 Thor 的記憶體會很緊，用不到的 server 請關掉。

## 貢獻者

- HSIANG YU-HSIANG 向宇翔（[@seannnnnn1017](https://github.com/seannnnnn1017)）
- ZHONG ZI-HENG 鐘子恒（[@Zhong-Zi-Zeng](https://github.com/Zhong-Zi-Zeng)）
- DAI LI-HONG 戴立紘（[@lihong0324](https://github.com/lihong0324)）
- LAI GUAN-RU 賴冠儒（[@GuanRuLai](https://github.com/GuanRuLai)）
- KYLE HSU（[@Kylehsu0225](https://github.com/Kylehsu0225)）

## 變更紀錄

- **2026-12-09**　手術刀提示詞 `silver knife` ≥ 0.2 → `long thin metal tool` ≥ 0.78。手術刀反射到紅盒變成暗紅色、或靠在玻璃瓶旁邊時，
  舊提示詞只有 0.00–0.15，手術刀還在桌上就宣告完成。試過的 36 個提示詞裡，叫名字的（scalpel、surgical knife）幾乎是 0 分。
- **2026-12-09**　固定的五種也套用「貼邊不算」。第一版門檻用 20 %，把放在畫面下緣的紗布（22 %）也丟了，同日改成 50 %。
  量這個比例要用 `view.json` 的多邊形和 `_full.jpg`；用畫面上的灰色區域估可視範圍會低估。
- **2026-12-08**　任務沒寫容器時只處理句子要收的物件（以前「把手術刀收起來」會全部收走）；清單外的東西照原句決定容器。
- **2026-12-08**　open list 改成 SAM 3 用泛用提示詞找、Qwen 只取名、用位置追蹤。第一版是 Qwen 列名、SAM 3 用名稱找，
  漏了耳機盒（名稱和 earbud 相近被合併）、美工刀（被叫成 scissors 後分數掉到門檻下，或被當成清單裡的 knife）、瓶蓋（被叫成 cotton ball）。
- **2026-12-08**　SAM 3 取代 Qwen 看桌面；語音輸入；動作剛結束的瞬間按「停止」不再乾等 60 秒。
- **2026-12-04**　原版：Qwen 看圖判斷桌面（tag `vlm-judge-20261204`）。
